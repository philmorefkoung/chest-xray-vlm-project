"""Rebuild cohorts and audit a BenchMD harmonization port without retraining.

This reads source CSVs, directory entries, VinDr demographic headers, the report
ZIP bytes/central directory, and cache receipts. It does not decode images,
read report text, recompute text deduplication, or load a model. Generated
manifests remain private under a fresh work/ or runs/ directory. Only audit.json
is designed for publication: it contains aggregate counts, checks and hashes.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd

import benchmd_harmonization
import vlm_data

DATASETS = ("mimic", "chexpert", "vindr")
FRACTIONS = (0.01, 0.1, 1.0)
UNCHANGED_FUNCTIONS = (
    "enumerate_images", "cohort_counts", "patient_overlap", "make_mimic",
    "canonical_chexpert_path", "make_chexpert", "make_vindr",
    "read_vindr_demographics", "load_rgb", "training_patient_subset",
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def value_digest(values):
    encoded = json.dumps(list(values), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def read_frame(path):
    # Literal empty cells are preserved; labels and IDs cannot be silently
    # coerced or reordered by pandas type inference during comparison.
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def compare_frames(reference, candidate):
    """Compare all ordered fields, returning no individual identities/values."""
    columns_equal = list(reference.columns) == list(candidate.columns)
    rows_equal = len(reference) == len(candidate)
    mismatch = {}
    if rows_equal:
        for column in reference.columns.intersection(candidate.columns):
            left = reference[column].fillna("").astype(str).to_numpy()
            right = candidate[column].fillna("").astype(str).to_numpy()
            count = int(np.count_nonzero(left != right))
            if count:
                mismatch[str(column)] = count
    return {"equal": bool(columns_equal and rows_equal and not mismatch),
            "column_order_equal": columns_equal, "row_count_equal": rows_equal,
            "reference_rows": len(reference), "candidate_rows": len(candidate),
            "field_mismatch_counts": mismatch}


def reference_patient_subset(frame, fraction, subset_seed=42):
    """Frozen, independently retained patient-prefix rule, not current helper."""
    eligible = (frame.dataset == "mimic") & (frame.split == "train")
    ordered = sorted(frame.loc[eligible, "patient_id"].astype(str).unique())
    if not ordered or not 0 < fraction <= 1:
        raise ValueError("Cannot select the requested training fraction")
    permutation = np.random.default_rng(subset_seed).permutation(ordered)
    selected = permutation[:max(1, math.ceil(fraction * len(ordered)))]
    indices = np.flatnonzero(eligible & frame.patient_id.astype(str).isin(selected))
    return indices, selected


def compare_nested_subsets(reference, candidate, selector, seed=42):
    result = []
    previous = set()
    for fraction in FRACTIONS:
        old_rows, old_patients = reference_patient_subset(reference, fraction, seed)
        new_rows, new_patients = selector(candidate, fraction, seed)
        old_patients = np.asarray(old_patients, dtype=str)
        new_patients = np.asarray(new_patients, dtype=str)
        selected = candidate.iloc[new_rows]
        nested = previous.issubset(set(new_patients))
        previous = set(new_patients)
        identities_equal = compare_frames(reference.iloc[old_rows], selected)["equal"]
        patients_equal = np.array_equal(old_patients, new_patients)
        indices_equal = np.array_equal(old_rows, new_rows)
        result.append({"fraction": fraction, "subset_seed": seed,
                       "equal": bool(patients_equal and indices_equal and identities_equal and nested),
                       "ordered_patients_equal": bool(patients_equal),
                       "global_row_indices_equal": bool(indices_equal),
                       "all_selected_fields_equal": identities_equal, "nested": nested,
                       "patients": len(new_patients), "images": len(new_rows),
                       "studies": int(selected.study_id.nunique()),
                       "selected_patient_ids_sha256": value_digest(new_patients.tolist()),
                       "global_row_indices_sha256": value_digest(np.asarray(new_rows).tolist())})
    return result


def compare_function_asts(reference_path, candidate_path):
    """Ignore comments/formatting while checking out-of-scope logic unchanged."""
    def functions(path):
        tree = ast.parse(Path(path).read_text(encoding="utf-8-sig"))
        return {node.name: ast.dump(node, include_attributes=False)
                for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    old, new = functions(reference_path), functions(candidate_path)
    return {name: name in old and name in new and old[name] == new[name]
            for name in UNCHANGED_FUNCTIONS}


def validate_output_directory(output, protected, private_roots=None):
    """Fail before any write if an output could modify input or public assets."""
    output = Path(output).resolve()
    if private_roots is None:
        repository = Path(__file__).resolve().parents[1]
        private_roots = [base / name for base in (Path.cwd(), repository)
                         for name in ("work", "runs")]
    roots = [Path(root).resolve() for root in private_roots]
    if not any(output != root and output.is_relative_to(root) for root in roots):
        raise ValueError("Output must be a fresh subdirectory of work/ or runs/")
    for item in protected:
        item = Path(item).resolve()
        if output == item or output.is_relative_to(item) or item.is_relative_to(output):
            raise ValueError("Output overlaps a protected input")
    if output.exists():
        raise ValueError("Output already exists; choose a new audit directory")
    return output


def scientific_cache_identity(source, cached):
    """Allow a runtime cache path, but require the preserved raw source identity."""
    fields = list(source.columns)
    view = cached.copy()
    if "source_path" in view:
        view["path"] = view["source_path"]
    if not set(fields) <= set(view):
        return {"equal": False, "reason": "cached manifest lacks source columns"}
    comparison = compare_frames(source, view[fields])
    try:
        indices = pd.to_numeric(cached.cache_index, errors="raise").to_numpy()
        index_equal = np.array_equal(indices, np.arange(len(source)))
    except (AttributeError, TypeError, ValueError):
        index_equal = False
    comparison["cache_index_order_equal"] = bool(index_equal)
    comparison["equal"] = comparison["equal"] and bool(index_equal)
    comparison["runtime_cache_path_excluded_from_scientific_identity"] = True
    return comparison


def report_reference_linkage(cached, reports):
    """Check all train/validation rows and exact canonical member references."""
    from continue_pretrain import _identity, report_member_for_identity
    expected = cached.loc[cached.dataset.eq("mimic") &
                          cached.split.isin(["train", "validate"])].copy()
    for name, prefix in (("patient_id", "p"), ("study_id", "s")):
        expected[name] = expected[name].map(lambda value: _identity(value, prefix))
    # cache_path can be relocated; the raw source identity and cache index
    # must still match. The frozen CSV SHA is checked separately by run_audit.
    columns = [name for name in expected if name != "cache_path"]
    if not set(columns) <= set(reports):
        return {"equal": False, "reason": "report manifest lacks source columns"}
    linked = compare_frames(expected[columns], reports[columns])
    canonical_members = [report_member_for_identity(patient, study)
                         for patient, study in zip(reports.patient_id, reports.study_id)]
    member_equal = ("report_member" in reports and
                    np.array_equal(reports.report_member.to_numpy(), canonical_members))
    linked.update({"canonical_members_equal": bool(member_equal),
                   "unique_studies": int(reports[["patient_id", "study_id"]].drop_duplicates().shape[0]),
                   "test_rows": int(reports.split.eq("test").sum())})
    linked["equal"] = linked["equal"] and bool(member_equal) and not linked["test_rows"]
    return linked


def verify_report_archives(reports, provenance, manifest_parent):
    """Hash compressed ZIP bytes and inspect member metadata, never text."""
    def absolute(value):
        path = Path(value)
        return (path if path.is_absolute() else Path(manifest_parent) / path).resolve()
    expected = {absolute(item["path"]): item for item in provenance.get("report_archives", [])}
    aliases = {value: absolute(value) for value in reports.report_path.unique()}
    referenced = set(aliases.values())
    if not expected or referenced != set(expected):
        raise ValueError("Report archive references differ from their provenance")
    output = []
    for path, receipt in expected.items():
        members = reports.loc[reports.report_path.map(aliases).eq(path), "report_member"].unique()
        archive_hash = sha256(path)
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            unique_names = len(names) == len(set(names))
            all_members_valid = unique_names
            for name in members:
                try:
                    info = archive.getinfo(name)
                    all_members_valid &= not info.is_dir() and info.file_size > 0
                except KeyError:
                    all_members_valid = False
            members_count_equal = len(names) == receipt["member_count"]
        sizes_equal = path.stat().st_size == receipt["size_bytes"]
        hash_equal = archive_hash == receipt["sha256"]
        output.append({"sha256": archive_hash, "expected_sha256": receipt["sha256"],
                       "sha256_equal": hash_equal, "size_bytes_equal": sizes_equal,
                       "archive_member_count": len(names), "member_count_equal": members_count_equal,
                       "unique_requested_members": len(members), "members_valid": bool(all_members_valid),
                       "equal": bool(hash_equal and sizes_equal and members_count_equal and all_members_valid),
                       "report_contents_read": False})
    return output


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_audit(args):
    protected = [args.data_root, args.frozen_manifest_dir, args.cached_manifest.parent,
                 args.report_manifest.parent]
    if args.reference_source:
        protected.append(args.reference_source)
    output = validate_output_directory(args.output_dir, protected)
    output.mkdir(parents=True)
    result = {"schema_version": 1, "status": "running", "stage": "source_integrity",
              "scope": "full raw-metadata cohort rebuild and frozen artifact linkage",
              "labels": list(vlm_data.LABELS), "checks": {}, "cohorts": {},
              "limitations": ["No retraining or model inference was performed.",
                              "Image pixels were not decoded or fully rehashed. Cache receipts, bitmap/checksum tables, file size/mtime and row mapping were verified.",
                              "Report text and report deduplication were not recomputed. Archive bytes, member references and frozen provenance were verified."],
              "code_sha256": {"audit_benchmd_equivalence.py": sha256(__file__),
                              "benchmd_harmonization.py": sha256(benchmd_harmonization.__file__),
                              "vlm_data.py": sha256(vlm_data.__file__)}}
    checks = result["checks"]
    try:
        original_audit_path = args.frozen_manifest_dir / "data_audit.json"
        original_audit = json.loads(original_audit_path.read_text(encoding="utf-8"))
        result["inputs_sha256"] = {"frozen_data_audit": sha256(original_audit_path),
                                   "frozen_combined_manifest": sha256(args.frozen_manifest_dir / "all_manifest.csv"),
                                   "cached_manifest": sha256(args.cached_manifest),
                                   "report_manifest": sha256(args.report_manifest)}
        checks["label_order"] = original_audit["labels"] == list(vlm_data.LABELS)
        if args.reference_source:
            result["code_sha256"]["reference_vlm_data.py"] = sha256(args.reference_source)
            result["unchanged_function_asts"] = compare_function_asts(args.reference_source, vlm_data.__file__)
            checks["out_of_scope_functions_unchanged"] = all(result["unchanged_function_asts"].values())
        else:
            result["limitations"].append("No pre-port source snapshot was supplied for unchanged-function AST verification.")

        frames = []
        regenerated_audit = {"labels": list(vlm_data.LABELS), "datasets": {}}
        for name in DATASETS:
            result["stage"] = "rebuild_" + name
            write_json(output / "audit.json", result)
            frame, details = getattr(vlm_data, "make_" + name)(args.data_root / name)
            destination = output / (name + "_manifest.csv")
            frame.to_csv(destination, index=False)
            frozen_path = args.frozen_manifest_dir / destination.name
            frozen = read_frame(frozen_path)
            rebuilt = read_frame(destination)
            comparison = compare_frames(frozen, rebuilt)
            before = original_audit["datasets"][name]
            frozen_hash = sha256(frozen_path)
            checks[name + "_frozen_manifest_receipt"] = frozen_hash == before["manifest_sha256"]
            checks[name + "_all_ordered_fields"] = comparison["equal"]
            checks[name + "_source_metadata_sha256"] = before["metadata_sha256"] == details["metadata_sha256"]
            # Source counts, missing-row exclusions, uncertainty decisions,
            # demographic values and all other audit fields must also agree.
            old_details = {key: value for key, value in before.items() if key != "manifest_sha256"}
            checks[name + "_all_audit_fields"] = old_details == details
            result["cohorts"][name] = {"comparison": comparison,
                "counts": details["locally_available"], "source_metadata_sha256": details["metadata_sha256"],
                "frozen_manifest_sha256": frozen_hash, "regenerated_manifest_sha256": sha256(destination)}
            details["manifest_sha256"] = sha256(destination)
            regenerated_audit["datasets"][name] = details
            # Mirror prepare_full_cohort.py CSV reading before concatenation.
            frames.append(pd.read_csv(destination, dtype={"patient_id": str, "study_id": str, "image_id": str}))
            print(json.dumps({"stage": result["stage"], "rows": len(frame), "equal": comparison["equal"]}), flush=True)
        write_json(output / "regenerated_data_audit.json", regenerated_audit)
        combined_path = output / "all_manifest.csv"
        pd.concat(frames, ignore_index=True).to_csv(combined_path, index=False)
        frozen_combined = read_frame(args.frozen_manifest_dir / "all_manifest.csv")
        combined = read_frame(combined_path)
        result["combined_comparison"] = compare_frames(frozen_combined, combined)
        checks["combined_all_ordered_fields"] = result["combined_comparison"]["equal"]
        result["regenerated_combined_manifest_sha256"] = sha256(combined_path)
        result["nested_subsets"] = compare_nested_subsets(frozen_combined, combined, vlm_data.training_patient_subset)
        checks["nested_training_fractions"] = all(item["equal"] for item in result["nested_subsets"])

        result["stage"] = "cache_identity"
        write_json(output / "audit.json", result)
        cached = read_frame(args.cached_manifest)
        result["cache_scientific_identity"] = scientific_cache_identity(frozen_combined, cached)
        checks["cache_all_source_fields"] = result["cache_scientific_identity"]["equal"]
        checks["cache_source_sha256"] = bool(cached.cache_source_manifest_sha256.eq(
            result["inputs_sha256"]["frozen_combined_manifest"]).all())
        from image_cache import verify_cache_manifest
        cache_receipt = verify_cache_manifest(args.cached_manifest)
        result["cache_verification"] = {
            "rows_verified": cache_receipt["rows_verified"],
            "geometry_version": cache_receipt["geometry_version"],
            "sources": [{key: value for key, value in item.items() if key != "cache_path"}
                        for item in cache_receipt["sources"]],
            "all_pixel_bytes_rehashed": False,
        }
        checks["cache_receipts_and_mapping"] = cache_receipt["rows_verified"] == len(frozen_combined)

        result["stage"] = "report_references"
        write_json(output / "audit.json", result)
        reports = read_frame(args.report_manifest)
        provenance_path = args.report_manifest.with_suffix(args.report_manifest.suffix + ".provenance.json")
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        result["inputs_sha256"]["report_provenance"] = sha256(provenance_path)
        checks["report_manifest_receipt"] = provenance["report_manifest_sha256"] == result["inputs_sha256"]["report_manifest"]
        checks["report_source_manifest_receipt"] = provenance["source_manifest_sha256"] == result["inputs_sha256"]["cached_manifest"]
        checks["report_provenance_row_count"] = provenance["image_rows"] == len(reports)
        result["report_linkage"] = report_reference_linkage(cached, reports)
        checks["report_all_ordered_fields_and_members"] = result["report_linkage"]["equal"]
        result["report_archives"] = verify_report_archives(reports, provenance, args.report_manifest.parent)
        checks["report_archive_hashes_and_members"] = all(item["equal"] for item in result["report_archives"])
        result["stage"] = "finished"
        result["status"] = "passed" if all(checks.values()) else "failed"
    except Exception as error:
        # Exceptions from dataset readers can contain individual paths/IDs.
        # Never copy that text or a traceback into the publication-safe report.
        result["status"] = "failed"
        result["error_type"] = type(error).__name__
        result["error"] = "Audit stopped at the recorded stage; inspect inputs locally. Private exception details were omitted."
    write_json(output / "audit.json", result)
    print(json.dumps({"status": result["status"], "stage": result["stage"],
                      "failed_checks": [key for key, value in checks.items() if not value]}), flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--frozen-manifest-dir", required=True, type=Path)
    parser.add_argument("--cached-manifest", required=True, type=Path)
    parser.add_argument("--report-manifest", required=True, type=Path)
    parser.add_argument("--reference-source", type=Path, help="Optional pre-port vlm_data.py for unchanged-function AST checks")
    parser.add_argument("--output-dir", required=True, type=Path, help="Fresh private work/ or runs/ subdirectory")
    args = parser.parse_args(argv)
    try:
        result = run_audit(args)
    except ValueError as error:
        parser.error(str(error))  # Output-guard errors contain no input values.
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
