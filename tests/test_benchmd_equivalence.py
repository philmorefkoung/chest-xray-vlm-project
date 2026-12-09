"""Adversarial checks for equivalence audits: counts alone must not suffice."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audit_benchmd_equivalence import (
    compare_frames, compare_function_asts, compare_nested_subsets,
    reference_patient_subset, report_reference_linkage, scientific_cache_identity,
    sha256, validate_output_directory, verify_report_archives,
)
from continue_pretrain import report_member_for_identity
from vlm_data import LABELS


def fixture(count=101):
    # Entirely synthetic identifiers. Multiple images per patient exercise
    # selection by patient rather than taking a prefix of image rows.
    rows = []
    for patient in range(1, count + 1):
        for view in ("AP", "PA"):
            rows.append({"dataset": "mimic", "image_id": f"synthetic-{patient}-{view}",
                         "patient_id": str(patient), "study_id": str(1000 + patient),
                         "split": "train", "path": f"synthetic/{patient}/{view}.jpg", "view": view,
                         **{name: str((patient + index) % 2) for index, name in enumerate(LABELS)}})
    return pd.DataFrame(rows)


class EquivalenceTests(unittest.TestCase):
    def test_label_swap_fails_despite_equal_prevalence(self):
        reference = fixture(4)
        changed = reference.copy()
        changed[[LABELS[0], LABELS[1]]] = changed[[LABELS[1], LABELS[0]]].to_numpy()
        self.assertEqual(reference[LABELS].astype(int).sum().tolist(),
                         changed[LABELS].astype(int).sum().tolist())
        result = compare_frames(reference, changed)
        self.assertFalse(result["equal"])
        self.assertEqual(result["field_mismatch_counts"][LABELS[0]], 8)
        self.assertNotIn("synthetic", json.dumps(result))

    def test_reordering_fails_with_same_set_and_counts(self):
        reference = fixture(3)
        self.assertFalse(compare_frames(reference, reference.iloc[::-1])["equal"])
        self.assertFalse(compare_frames(reference, reference[list(reversed(reference.columns))])["equal"])
        self.assertFalse(compare_frames(reference, reference.iloc[:-1])["equal"])

    def test_nested_fractions_detect_changed_seed_and_wrong_unit(self):
        reference = fixture()
        correct = compare_nested_subsets(reference, reference, reference_patient_subset)
        self.assertTrue(all(item["equal"] for item in correct))
        self.assertEqual([(item["patients"], item["images"]) for item in correct],
                         [(2, 4), (11, 22), (101, 202)])
        different_seed = lambda frame, fraction, seed: reference_patient_subset(frame, fraction, seed + 1)
        self.assertFalse(all(item["equal"] for item in
                             compare_nested_subsets(reference, reference, different_seed)))
        def one_view_only(frame, fraction, seed):
            indices, patients = reference_patient_subset(frame, fraction, seed)
            return indices[::2], patients
        self.assertFalse(all(item["equal"] for item in
                             compare_nested_subsets(reference, reference, one_view_only)))

    def test_cache_runtime_path_allowed_but_source_and_indices_bound(self):
        reference = fixture(3)
        cached = reference.copy()
        cached["cache_path"] = "relocated/cache/images.npy"
        cached["cache_index"] = np.arange(len(cached)).astype(str)
        self.assertTrue(scientific_cache_identity(reference, cached)["equal"])
        changed = cached.copy()
        changed["cache_index"] = changed.cache_index.iloc[::-1].to_numpy()
        self.assertFalse(scientific_cache_identity(reference, changed)["equal"])
        cached["source_path"] = cached.path
        cached["path"] = "runtime-image-reference"
        self.assertTrue(scientific_cache_identity(reference, cached)["equal"])
        cached.loc[0, "source_path"] = "wrong-source.jpg"
        self.assertFalse(scientific_cache_identity(reference, cached)["equal"])

    def test_report_member_and_test_leakage_are_detected(self):
        cached = fixture(3)
        cached.loc[cached.patient_id.eq("3"), "split"] = "test"
        reports = cached.loc[cached.split.eq("train")].copy()
        reports["report_path"] = "synthetic.zip"
        reports["report_member"] = [report_member_for_identity(p, s)
                                     for p, s in zip(reports.patient_id, reports.study_id)]
        self.assertTrue(report_reference_linkage(cached, reports)["equal"])
        changed = reports.copy()
        changed.loc[changed.index[0], "report_member"] = "files/p99/p999/s999.txt"
        self.assertFalse(report_reference_linkage(cached, changed)["equal"])
        changed = pd.concat([reports, reports.iloc[:1]], ignore_index=True)
        changed.loc[changed.index[-1], "split"] = "test"
        self.assertFalse(report_reference_linkage(cached, changed)["equal"])

    def test_archive_hash_and_members_checked_without_text_read(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "synthetic.zip"
            member = report_member_for_identity("1", "1001")
            with zipfile.ZipFile(archive, "w") as stream:
                stream.writestr(member, "synthetic test fixture")
            reports = pd.DataFrame({"report_path": [str(archive)], "report_member": [member]})
            provenance = {"report_archives": [{"path": str(archive), "sha256": sha256(archive),
                                               "size_bytes": archive.stat().st_size, "member_count": 1}]}
            with patch.object(zipfile.ZipFile, "read", side_effect=AssertionError("text read")):
                self.assertTrue(verify_report_archives(reports, provenance, root)[0]["equal"])
            provenance["report_archives"][0]["sha256"] = "0" * 64
            self.assertFalse(verify_report_archives(reports, provenance, root)[0]["equal"])
            reports.loc[0, "report_member"] = "missing.txt"
            self.assertFalse(verify_report_archives(reports, provenance, root)[0]["members_valid"])

    def test_output_guard_preserves_inputs_and_rejects_public_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            private = root / "work"
            frozen = private / "frozen"
            frozen.mkdir(parents=True)
            protected_file = frozen / "data.csv"
            protected_file.write_text("unchanged", encoding="utf-8")
            target = private / "new_audit"
            self.assertEqual(validate_output_directory(target, [frozen], [private]), target)
            self.assertFalse(target.exists())
            for invalid in (frozen, frozen / "nested", private, root / "results" / "audit"):
                with self.assertRaises(ValueError):
                    validate_output_directory(invalid, [frozen], [private])
            target.mkdir()
            with self.assertRaises(ValueError):
                validate_output_directory(target, [frozen], [private])
            self.assertEqual(protected_file.read_text(encoding="utf-8"), "unchanged")

    def test_ast_check_detects_changed_subset_logic(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            before, after = root / "before.py", root / "after.py"
            before.write_text("def training_patient_subset(frame, fraction, subset_seed=42):\n    return subset_seed\n", encoding="utf-8")
            after.write_text("# formatting may change\ndef training_patient_subset(frame,fraction,subset_seed=42):\n    return subset_seed\n", encoding="utf-8")
            self.assertTrue(compare_function_asts(before, after)["training_patient_subset"])
            after.write_text("def training_patient_subset(frame, fraction, subset_seed=43):\n    return subset_seed\n", encoding="utf-8")
            self.assertFalse(compare_function_asts(before, after)["training_patient_subset"])


if __name__ == "__main__":
    unittest.main()
