"""Synthetic-only tests for the full-run gates and independent result analyzer.

No clinical data, real model fitting, GPU job, or external service is used.
All generated prediction/history/report fixtures live in temporary work/ paths.
"""
from __future__ import annotations

from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "src"
(ROOT / "work").mkdir(exist_ok=True)
sys.path.insert(0, str(CODE))

import analyze_full_results as analysis
import prepare_full_cohort as cohort
import run_full_project as pipeline
from run_experiments import evaluate
from vlm_data import LABELS


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def make_prediction_fixture(directory):
    """Create 112 programmed prediction panels, explicitly unrelated to data."""
    rows = []
    for dataset, split in analysis.PANELS:
        for image in range(8):
            study = image if dataset == "vindr" else image // 2
            patient = study if dataset == "vindr" else study // 2
            prefix = f"{dataset}_{split}"
            row = {"dataset": dataset, "split": split, "image_id": f"{prefix}_image{image}",
                   "patient_id": f"{prefix}_patient{patient}", "study_id": f"{prefix}_study{study}",
                   "path": f"SYNTHETIC_ONLY/{prefix}/{image}.png", "view": "PA", "sex": "M", "age": 40}
            row.update({label: (0 if dataset == "vindr" and label == "Edema" else study % 2) for label in LABELS})
            rows.append(row)
    frame = pd.DataFrame(rows)
    manifest = directory / "synthetic_manifest.csv"
    frame.to_csv(manifest, index=False)
    frame.attrs["manifest_sha256"] = analysis.sha(manifest)
    root = directory / "synthetic_results"
    metric_cache = {}

    def result(folder, method, fraction, dataset, split, suite=False):
        indices = np.flatnonzero((frame.dataset.eq(dataset) & frame.split.eq(split)).to_numpy())
        part = frame.iloc[indices].reset_index(drop=True)
        labels = part[LABELS].to_numpy(dtype=np.float32)
        # DenseNet wins validation; Swin wins external tests among conventional
        # models. This deliberately tests validation-only comparator selection.
        perfect = (method not in analysis.VISION
                   or (dataset == "mimic" and split == "validate" and method == "densenet121")
                   or (split == "test" and method == "swin_t"))
        logits = (labels * 2 - 1) * 3 if perfect else np.tile(np.linspace(-1, 1, 8)[:, None], (1, 5))
        logits = np.asarray(logits, dtype=np.float32)
        key = (dataset, split, perfect)
        if key not in metric_cache:
            metric_cache[key] = evaluate(part, logits, bootstraps=2, seed=42)
        record = copy.deepcopy(metric_cache[key])
        record.update(method=method, fraction=fraction, dataset=dataset, split=split,
                      selected_epoch=None if method.startswith("zero_shot") else 2,
                      synthetic_fixture=True)
        filename = f"predictions_{method}_{dataset}_{split}.npz" if suite else f"predictions_{dataset}_{split}.npz"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / filename
        np.savez_compressed(path, logits=logits, row_index=indices,
                            image_id=part.image_id.to_numpy(dtype=str),
                            manifest_sha256=np.asarray(frame.attrs["manifest_sha256"]))
        record["predictions_sha256"] = analysis.sha(path)
        if suite:
            record["predictions_file"] = filename
        return record

    for tag in ("original", "continued"):
        folder = root / ("vlm_" + tag)
        records = []
        for method, fraction in [(f"linear_probe_{fraction:g}", fraction) for fraction in analysis.FRACTIONS] + [
                ("zero_shot_primary", 0.0), ("zero_shot_wording_sensitivity", 0.0)]:
            records.extend(result(folder, method, fraction, dataset, split, suite=True)
                           for dataset, split in analysis.PANELS)
        write_json(folder / "results.json", records)
        write_json(folder / "completed.json", {"complete": True, "synthetic_fixture": True})
        fits, histories = [], []
        for fraction in analysis.FRACTIONS:
            fits.append({"fraction": fraction, "selected_epoch": 2})
            histories.extend({"fraction": fraction, "epoch": epoch, "training_loss": 0.9 - epoch / 10,
                              "validation_loss": 0.85 - epoch / 10, "validation_macro_auroc": 0.5 + epoch / 10}
                             for epoch in (1, 2))
        write_json(folder / "fits.json", fits)
        pd.DataFrame(histories).to_csv(folder / "training_history.csv", index=False)

    for method in analysis.VISION + ["vlm_lora"]:
        for fraction in analysis.FRACTIONS:
            folder = root / "image_models" / method / ("fraction_" + f"{fraction:g}".replace(".", "p"))
            records = [result(folder, method, fraction, dataset, split) for dataset, split in analysis.PANELS]
            write_json(folder / "results.json", records)
            write_json(folder / "completed.json", {"status": "completed", "synthetic_fixture": True})
            write_json(folder / "protocol.json", {"method": method, "selected_epoch": 2,
                       "arguments": {"fraction": fraction, "epochs": 2}, "synthetic_fixture": True})
            pd.DataFrame([{"epoch": epoch, "training_loss": 0.9 - epoch / 10,
                           "validation_loss": 0.85 - epoch / 10, "validation_macro_auroc": 0.5 + epoch / 10}
                          for epoch in (1, 2)]).to_csv(folder / "training_history.csv", index=False)
            (folder / "best.pt").write_bytes(b"synthetic checkpoint hash fixture only; not a torch model")
    contrast = root / "contrastive_continuation"
    contrast.mkdir(parents=True)
    pd.DataFrame({"epoch": [1, 2, 3], "train_loss": [1.1, 0.9, 0.8],
                  "validation_loss": [1.0, 0.8, 0.85], "validation_macro_auroc": [0.5, 0.6, 0.55]}).to_csv(contrast / "history.csv", index=False)
    write_json(contrast / "completed.json", {"selected_epoch": 2, "synthetic_fixture": True})
    (contrast / "best.pt").write_bytes(b"synthetic contrastive checkpoint hash fixture only")
    plan = directory / "synthetic_plan.json"
    write_json(plan, {"trainable_fits": 25, "synthetic_fixture": True})
    return frame, root, manifest, plan


class PipelineGateTest(unittest.TestCase):
    def test_live_previous_child_prevents_duplicate_stage_launch(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "work", prefix="worker-child-test-") as temporary:
            root = Path(temporary); output = root / "out"
            write_json(output / "pipeline_status.json", {"active_pid": 123456})
            with patch.object(pipeline, "WORK", root / "worker"), patch.object(pipeline, "OUT", output), \
                    patch.object(pipeline, "process_alive", return_value=True) as alive, \
                    patch.object(pipeline, "execute_stage") as execute, \
                    patch.object(sys, "argv", ["run_full_project.py", "--check-ready-once"]):
                with self.assertRaisesRegex(RuntimeError, "duplicate GPU job"):
                    pipeline.main()
                alive.assert_called_once_with(123456)
                execute.assert_not_called()

    def test_download_wait_and_failed_states_are_closed(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "work", prefix="gate-test-") as temporary:
            root = Path(temporary); download = root / "downloads"; output = root / "out"
            download.mkdir()
            status, validation = download / "status.json", download / "download_validation.json"
            write_json(status, {"status": "waiting_existing_download"})
            with patch.object(pipeline, "DOWNLOAD", download), patch.object(pipeline, "OUT", output):
                self.assertFalse(pipeline.wait_downloads({}, once=True))
                sleeps = []
                def become_verified(seconds):
                    sleeps.append(seconds)
                    write_json(validation, {"status": "passed"})
                    write_json(status, {"status": "complete"})
                with patch.object(pipeline.time, "sleep", side_effect=become_verified):
                    state = {}
                    self.assertTrue(pipeline.wait_downloads(state, once=False))
                self.assertEqual(sleeps, [30])
                self.assertEqual(state["download_validation_sha256"], analysis.sha(validation))
                write_json(validation, {"status": "failed"})
                with self.assertRaises(RuntimeError):
                    pipeline.wait_downloads({}, once=True)
                write_json(status, {"status": "failed"})
                with self.assertRaises(RuntimeError):
                    pipeline.wait_downloads({}, once=True)

    def test_prepare_rejects_unverified_or_wrong_release_before_manifests(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "work", prefix="cohort-gate-test-") as temporary:
            root = Path(temporary); status = root / "status.json"; validation = root / "validation.json"
            base = {"status": "passed", "jpg_inventory": {"actual_count": 377110, "actual_bytes": 612235462201},
                    "report_archive": {"sha256_matches": True}}
            cases = [("waiting_existing_download", base), ("complete", {**base, "status": "failed"}),
                     ("complete", {**base, "jpg_inventory": {"actual_count": 5, "actual_bytes": 612235462201}}),
                     ("complete", {**base, "report_archive": {"sha256_matches": False}})]
            for state, evidence in cases:
                with self.subTest(state=state, evidence=evidence):
                    write_json(status, {"status": state}); write_json(validation, evidence)
                    with self.assertRaises(ValueError):
                        cohort.prepare(root / "absent_manifests", status, validation, root / "all.csv", root / "ready.json")
                    self.assertFalse((root / "ready.json").exists())


class FullAnalysisTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(dir=ROOT / "work", prefix="analysis-matrix-test-")
        cls.directory = Path(cls.temporary.name)
        cls.frame, cls.results, cls.manifest, cls.plan = make_prediction_fixture(cls.directory)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_complete_112_panels_and_validation_only_pairing(self):
        table, predictions, checks, labels, _ = analysis.load_and_audit(self.frame, self.results, bootstrap=2)
        self.assertEqual(len(table), 112); self.assertEqual(len(predictions), 112)
        self.assertEqual(len(checks), 112); self.assertEqual(len(labels), 560)
        vindr = table[table.dataset.eq("vindr")]
        self.assertTrue(vindr.macro_auroc.isna().all())
        self.assertTrue(vindr.macro_auprc.isna().all())
        self.assertTrue(vindr.supplemental_macro4_auroc.notna().all())
        with redirect_stdout(io.StringIO()):
            paired = analysis.paired_comparisons(table, predictions, bootstraps=2)
        self.assertEqual(len(paired), 45)
        self.assertEqual(set(paired.baseline), {"densenet121"})
        self.assertTrue(paired.requested_replicates.eq(2).all())
        self.assertTrue(paired.valid_replicates.le(2).all())

    def test_tampered_prediction_hash_index_and_manifest_are_rejected(self):
        result_file = self.results / "vlm_original" / "results.json"
        original_results = result_file.read_bytes()
        records = json.loads(original_results)
        prediction = result_file.parent / records[0]["predictions_file"]
        original_prediction = prediction.read_bytes()
        with np.load(prediction, allow_pickle=False) as data:
            original_arrays = {name: data[name].copy() for name in data.files}
        try:
            records[0]["predictions_sha256"] = "0" * 64
            write_json(result_file, records)
            with self.assertRaisesRegex(ValueError, "Prediction SHA mismatch"):
                analysis.load_and_audit(self.frame, self.results, bootstrap=2)
            for field, replacement, message in [
                    ("row_index", original_arrays["row_index"][::-1], "cohort index mismatch"),
                    ("manifest_sha256", np.asarray("wrong-manifest"), "manifest mismatch")]:
                arrays = dict(original_arrays); arrays[field] = replacement
                np.savez_compressed(prediction, **arrays)
                records[0]["predictions_sha256"] = analysis.sha(prediction)
                write_json(result_file, records)
                with self.assertRaisesRegex(ValueError, message):
                    analysis.load_and_audit(self.frame, self.results, bootstrap=2)
        finally:
            result_file.write_bytes(original_results)
            prediction.write_bytes(original_prediction)

    def test_full_cli_plots_25_histories_and_report(self):
        arguments = [str(CODE / "analyze_full_results.py"), "--manifest", str(self.manifest),
                     "--results-root", str(self.results), "--plan", str(self.plan), "--bootstrap", "2"]
        with patch.object(sys, "argv", arguments), redirect_stdout(io.StringIO()):
            analysis.main()
        output = self.results / "analysis"
        complete = json.loads((output / "completed.json").read_text())
        self.assertEqual(complete["result_panels"], 112)
        self.assertEqual(complete["trained_fits"], 25)
        self.assertEqual(len(list(output.glob("training_*.png"))), 25)
        self.assertEqual(len(list(output.glob("*_label_efficiency.png"))), 4)
        report = (output / "EXPERIMENT_REPORT.txt").read_text()
        self.assertNotIn("1000 resamples", report, "Report must describe --bootstrap2 accurately")
        self.assertIn("VinDr has zero edema-positive", report)

    def test_no_valid_bootstrap_replicates_are_not_reported_as_no_difference(self):
        table, _, _, _, _ = analysis.load_and_audit(self.frame, self.results, bootstrap=2)
        paired = pd.DataFrame([{"fraction": .01, "dataset": "mimic", "baseline": "densenet121",
                                "vlm": "original_probe", "metric": "macro_auroc",
                                "delta_vlm_minus_baseline": 0.1, "low": None, "high": None,
                                "valid_replicates": 0, "requested_replicates": 2}])
        output = self.directory / "unavailable_interval_report"
        output.mkdir(exist_ok=True)
        analysis.report(table, paired, [], self.results, output, bootstrap=2)
        report = (output / "EXPERIMENT_REPORT.txt").read_text()
        self.assertIn("interval unavailable", report)
        self.assertNotIn("interval includes no difference", report)


if __name__ == "__main__":
    unittest.main(verbosity=2)
