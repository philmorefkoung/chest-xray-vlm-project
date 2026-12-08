"""Audited five-finding CXR adapters for the course project.

BenchMD supplies the target semantics and U-zero convention; these adapters
correct its positional label mapping, split merging and image-order issues.
No source dataset is changed. Manifests include only files present locally.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

LABELS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def enumerate_images(root, suffixes=IMAGE_SUFFIXES):
    """One directory traversal; no per-record filesystem existence calls."""
    result = {}
    for directory, subdirs, names in os.walk(root):
        subdirs[:] = [d for d in subdirs if not d.startswith(".")]
        for name in names:
            path = Path(directory) / name
            if path.suffix.lower() in suffixes:
                key = path.stem
                if key in result:
                    raise ValueError(f"Duplicate image identifier in {root}: {key}")
                result[key] = os.path.abspath(path)
    return result


def harmonize_labels(frame, mapping=None):
    """Select columns by NAME. Missing entries/-1 become zero, not missing rows."""
    mapping = mapping or {name: name for name in LABELS}
    missing = [mapping[name] for name in LABELS if mapping[name] not in frame]
    if missing:
        raise ValueError(f"Required label columns absent: {missing}")
    result = pd.DataFrame(index=frame.index)
    policy_counts = {}
    for name in LABELS:
        values = pd.to_numeric(frame[mapping[name]], errors="raise")
        invalid = values.notna() & ~values.isin([-1, 0, 1])
        if invalid.any():
            raise ValueError(f"Unexpected values in {name}: {int(invalid.sum())} entries")
        policy_counts[name] = {"uncertain_to_zero": int(values.eq(-1).sum()),
                               "unmentioned_to_zero": int(values.isna().sum())}
        result[name] = values.eq(1).astype(np.int8)
    return result, policy_counts


def cohort_counts(frame):
    out = {"images": int(len(frame)), "patients": int(frame.patient_id.nunique()),
           "studies": int(frame.study_id.nunique()),
           "positive_images": {name: int(frame[name].sum()) for name in LABELS}}
    if "split" in frame:
        out["by_split"] = {
            str(split): {"images": int(len(part)), "patients": int(part.patient_id.nunique()),
                         "studies": int(part.study_id.nunique()),
                         "positive_images": {name: int(part[name].sum()) for name in LABELS}}
            for split, part in frame.groupby("split", dropna=False)
        }
    if "view" in frame:
        out["views"] = {str(k): int(v) for k, v in frame.view.fillna("unknown").value_counts().items()}
    return out


def patient_overlap(frame):
    sets = {str(split): set(part.patient_id) for split, part in frame.groupby("split")}
    names = sorted(sets)
    overlaps = {f"{a}__{b}": len(sets[a] & sets[b])
                for i, a in enumerate(names) for b in names[i + 1:]}
    if any(overlaps.values()):
        raise ValueError(f"MIMIC patient leakage across official splits: {overlaps}")
    return overlaps


def make_mimic(root):
    root = Path(root)
    files = {"split": root / "mimic-cxr-2.0.0-split.csv.gz",
             "metadata": root / "mimic-cxr-2.0.0-metadata.csv.gz",
             "labels": root / "mimic-cxr-2.0.0-chexpert.csv.gz"}
    splits = pd.read_csv(files["split"], dtype={"dicom_id": str, "subject_id": str, "study_id": str})
    meta = pd.read_csv(files["metadata"], dtype={"dicom_id": str, "subject_id": str, "study_id": str})
    labels = pd.read_csv(files["labels"], dtype={"subject_id": str, "study_id": str})
    if splits.dicom_id.duplicated().any() or meta.dicom_id.duplicated().any():
        raise ValueError("MIMIC metadata/split has duplicate dicom_id")
    if labels.duplicated(["subject_id", "study_id"]).any():
        raise ValueError("MIMIC labels contain duplicate study keys")
    label_values, uncertainty = harmonize_labels(labels)
    labels = pd.concat([labels[["subject_id", "study_id"]], label_values], axis=1)
    common = [c for c in ("dicom_id", "subject_id", "study_id") if c in meta]
    full = splits.merge(meta, on=common, how="left", validate="one_to_one", indicator="_metadata_match")
    missing_metadata = int(full._metadata_match.ne("both").sum())
    full = full.loc[full.ViewPosition.isin(["AP", "PA"])].copy()
    full = full.merge(labels, on=["subject_id", "study_id"], how="left", validate="many_to_one", indicator="_label_match")
    missing_label_rows = int(full._label_match.ne("both").sum())
    eligible = full.loc[full._label_match.eq("both")].copy()
    eligible = eligible.rename(columns={"subject_id": "patient_id", "ViewPosition": "view", "dicom_id": "image_id"})
    if not set(eligible.split.unique()) <= {"train", "validate", "test"}:
        raise ValueError("Unexpected MIMIC split values")
    overlap = patient_overlap(eligible)
    paths = enumerate_images(root / "files")
    eligible["path"] = eligible.image_id.map(paths)
    available = eligible.loc[eligible.path.notna()].copy()
    available["dataset"] = "mimic"
    available[LABELS] = available[LABELS].astype(np.int8)
    columns = ["dataset", "image_id", "patient_id", "study_id", "split", "path", "view"] + LABELS
    # Sex and age are not in standard JPG metadata. Retain them if a supplied file contains them.
    for source, target in [("PatientSex", "sex"), ("Sex", "sex"), ("PatientAge", "age"), ("Age", "age")]:
        if source in available and target not in available:
            available[target] = available[source]
            columns.append(target)
    available = available[columns].sort_values(["split", "patient_id", "study_id", "image_id"]).reset_index(drop=True)
    audit = {"metadata_sha256": {k: sha256(v) for k, v in files.items()},
             "policy": "Named five labels; uncertain and unmentioned values become 0 (BenchMD U-zero). Entire missing label rows excluded.",
             "source_split_images": int(len(splits)), "source_labeled_studies": int(len(labels)),
             "missing_metadata_rows": missing_metadata,
             "frontal_images_with_entire_label_row_missing_excluded": missing_label_rows,
             "enumerated_local_image_files": len(paths),
             "local_images_not_in_frontal_labeled_cohort": len(set(paths) - set(eligible.image_id)),
             "official_eligible_frontal": cohort_counts(eligible), "locally_available": cohort_counts(available),
             "patient_split_overlap": overlap, "uncertainty_counts_all_source_studies": uncertainty}
    return available, audit


def canonical_chexpert_path(series):
    """The official labels use CheXpert-v1.0; local images use CheXpert."""
    return series.astype(str).str.replace("\\", "/", regex=False).str.replace(r"^CheXpert(?:-v1\.0(?:-small)?)?/", "", regex=True).str.strip("/")


def make_chexpert(root):
    root = Path(root)
    truth_path, index_path = root / "groundtruth.csv", root / "test_image_index.csv"
    truth, index = pd.read_csv(truth_path), pd.read_csv(index_path)
    truth["study_id"] = canonical_chexpert_path(truth.Study)
    if truth.study_id.duplicated().any():
        raise ValueError("CheXpert groundtruth has duplicate studies")
    values, uncertainty = harmonize_labels(truth)
    truth = pd.concat([truth[["study_id"]], values], axis=1)
    index["relative_path"] = canonical_chexpert_path(index.Path)
    index["study_id"] = index.relative_path.str.rsplit("/", n=1).str[0]
    if index.relative_path.duplicated().any():
        raise ValueError("CheXpert image index has duplicate paths")
    joined = index.merge(truth, on="study_id", how="left", validate="many_to_one", indicator=True)
    missing_labels = int(joined._merge.ne("both").sum())
    if missing_labels:
        raise ValueError(f"CheXpert image index has {missing_labels} images without study labels")
    # Cross-check the expanded image-level labels when provided, without trusting row order.
    expanded_check = {"present": (root / "test_labels.csv").is_file()}
    if expanded_check["present"]:
        expanded = pd.read_csv(root / "test_labels.csv")
        expanded["relative_path"] = canonical_chexpert_path(expanded.Path)
        expanded_values, _ = harmonize_labels(expanded)
        comparison = pd.concat([expanded[["relative_path"]], expanded_values], axis=1).merge(
            joined[["relative_path"] + LABELS], on="relative_path", how="outer", suffixes=("_expanded", "_truth"),
            validate="one_to_one", indicator=True)
        mismatch = comparison._merge.ne("both")
        for label in LABELS:
            mismatch |= comparison[label + "_expanded"].ne(comparison[label + "_truth"])
        expanded_check.update({"rows": len(expanded), "disagreement_rows": int(mismatch.sum()),
                               "sha256": sha256(root / "test_labels.csv")})
        if mismatch.any():
            raise ValueError("CheXpert expanded test labels disagree with official study groundtruth/index")
    frontal = joined.loc[joined["Frontal/Lateral"].str.lower().eq("frontal")].copy()
    # Enumerate relative paths (filenames repeat across patients, so do not key by stem).
    paths = {}
    for folder in [root / "CheXpert" / "test", root / "CheXpert-v1.0" / "test"]:
        if not folder.is_dir():
            continue
        for directory, _, names in os.walk(folder):
            for name in names:
                p = Path(directory) / name
                if p.suffix.lower() in IMAGE_SUFFIXES:
                    key = "test/" + p.relative_to(folder).as_posix()
                    paths.setdefault(key, os.path.abspath(p))
    frontal["path"] = frontal.relative_path.map(paths)
    frontal["image_id"] = frontal.relative_path
    frontal["patient_id"] = frontal.study_id.str.extract(r"(patient[^/]+)", expand=False)
    if frontal.patient_id.isna().any():
        raise ValueError("Cannot parse CheXpert patient identifier")
    frontal["view"] = frontal["AP/PA"] if "AP/PA" in frontal else "Frontal-unspecified"
    frontal["split"] = "test"
    frontal["dataset"] = "chexpert"
    for source, target in [("Sex", "sex"), ("Age", "age")]:
        if source in frontal:
            frontal[target] = frontal[source]
    columns = ["dataset", "image_id", "patient_id", "study_id", "split", "path", "view"] + LABELS + [c for c in ["sex", "age"] if c in frontal]
    available = frontal.loc[frontal.path.notna(), columns].sort_values("image_id").reset_index(drop=True)
    audit = {"metadata_sha256": {"groundtruth": sha256(truth_path), "index": sha256(index_path)},
             "label_provenance": "Official CheXpert test study groundtruth; image labels joined by normalized study path.",
             "source_labeled_studies": len(truth), "source_index_images": len(index),
             "official_frontal": cohort_counts(frontal), "locally_available": cohort_counts(available),
             "expanded_labels_crosscheck": expanded_check, "uncertainty_counts": uncertainty,
             "ap_pa_available": "AP/PA" in frontal}
    return available, audit


def make_vindr(root):
    root = Path(root)
    labels_path = root / "annotations" / "image_labels_test.csv"
    source = pd.read_csv(labels_path, dtype={"image_id": str})
    if source.image_id.duplicated().any():
        raise ValueError("VinDr consensus test CSV has duplicate image IDs")
    mapping = {name: name for name in LABELS}
    mapping["Pleural Effusion"] = "Pleural effusion"
    values, uncertainty = harmonize_labels(source, mapping)
    frame = pd.concat([source[["image_id"]], values], axis=1)
    frame["dataset"], frame["split"], frame["view"] = "vindr", "test", "PA"
    frame["study_id"] = frame.image_id
    # No identifiable subject link is released; this is an image cluster, not a verified patient ID.
    frame["patient_id"] = "image:" + frame.image_id
    paths = enumerate_images(root / "test", {".dicom", ".dcm"})
    frame["path"] = frame.image_id.map(paths)
    columns = ["dataset", "image_id", "patient_id", "study_id", "split", "path", "view"] + LABELS
    available = frame.loc[frame.path.notna(), columns].sort_values("image_id").reset_index(drop=True)
    demographics = [read_vindr_demographics(path) for path in available.path]
    available["age"] = [record["age"] for record in demographics]
    available["sex"] = [record["sex"] for record in demographics]
    ages = available.age.fillna("").astype(str)
    sexes = available.sex.fillna("").astype(str)
    audit = {"metadata_sha256": sha256(labels_path), "label_mapping": mapping,
             "label_provenance": "PhysioNet VinDr-CXR consensus test image-level annotations.",
             "official_test": cohort_counts(frame), "locally_available": cohort_counts(available),
             "patient_id_limitation": "Image identifiers serve as bootstrap clusters; patient linkage is unavailable.",
             "view_provenance": "Official VinDr-CXR release documents all released images as PA.",
             "uncertainty_counts": uncertainty,
             "demographics": {
                 "source": "Available local VinDr test DICOM headers: PatientAge and PatientSex only; pixels not read.",
                 "header_reads": len(available), "age_available": int(ages.ne("").sum()),
                 "sex_available": int(sexes.ne("").sum()),
                 "age_in_years_usable": int(ages.str.fullmatch(r"[0-9]+Y").sum()),
                 "age_unit_counts": {str(unit): int(count) for unit, count in ages.loc[ages.ne("")].str.extract(r"([DWMY])$", expand=False).fillna("unrecognized").value_counts().items()},
                 "age_policy": "Original DICOM age string and units retained. Only numeric ages ending in Y are treated as years; D/W/M are not inferred as years.",
                 "sex_policy": "Trim whitespace and uppercase observed values; missing values remain missing."}}
    return available, audit


def read_vindr_demographics(path):
    """Read only age/sex attributes, retaining age units and missingness."""
    import pydicom
    header = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=["PatientAge", "PatientSex"])
    raw_age = getattr(header, "PatientAge", None)
    raw_sex = getattr(header, "PatientSex", None)
    age = str(raw_age).strip() if raw_age is not None else ""
    sex = str(raw_sex).strip().upper() if raw_sex is not None else ""
    return {"age": age or None, "sex": sex or None}


def load_rgb(path):
    """Render DICOM using modality/VOI LUT, normalize finite range, honor polarity."""
    path = Path(path)
    if path.suffix.lower() not in {".dcm", ".dicom"}:
        with Image.open(path) as image:
            return image.convert("RGB")
    import pydicom
    try:
        from pydicom.pixels import apply_modality_lut, apply_voi_lut
    except ImportError:
        from pydicom.pixel_data_handlers.util import apply_modality_lut, apply_voi_lut
    dicom = pydicom.dcmread(path)
    pixels = dicom.pixel_array
    if pixels.ndim != 2:
        raise ValueError(f"Expected single-frame monochrome CXR, got {pixels.shape}")
    pixels = apply_modality_lut(pixels, dicom)
    pixels = np.asarray(apply_voi_lut(pixels, dicom), dtype=np.float32)
    valid = np.isfinite(pixels)
    if not valid.any():
        raise ValueError("DICOM contains no finite pixels")
    low, high = float(pixels[valid].min()), float(pixels[valid].max())
    if high <= low:
        raise ValueError("DICOM has constant pixel intensity")
    pixels = np.nan_to_num((pixels - low) / (high - low), nan=0., posinf=1., neginf=0.)
    if str(getattr(dicom, "PhotometricInterpretation", "MONOCHROME2")) == "MONOCHROME1":
        pixels = 1. - pixels
    return Image.fromarray(np.round(np.clip(pixels, 0., 1.) * 255).astype(np.uint8)).convert("RGB")


class CXRDataset:
    """PyTorch-compatible map dataset; transform is model-specific preprocessing."""
    def __init__(self, manifest, transform=None):
        self.frame = pd.read_csv(manifest, dtype={"patient_id": str, "study_id": str, "image_id": str}) if isinstance(manifest, (str, Path)) else manifest.reset_index(drop=True).copy()
        self.transform = transform
        self.labels = self.frame[LABELS].to_numpy(dtype=np.float32)
        self.cached = "cache_path" in self.frame and "cache_index" in self.frame
        if self.cached:
            from image_cache import verify_cache_manifest
            verify_cache_manifest(self.frame)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        if self.cached:
            from image_cache import load_cached_image
            image = load_cached_image(row)
        else:
            image = load_rgb(row.path)
        if self.transform is not None:
            image = self.transform(image)
        return image, self.labels[index], index


def training_patient_subset(frame, fraction, subset_seed=42):
    """Return global row indices and nested, seeded official-training patients."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0,1]")
    train = frame.dataset.eq("mimic") & frame.split.eq("train")
    patients = np.random.default_rng(subset_seed).permutation(sorted(frame.loc[train, "patient_id"].astype(str).unique()))
    if not len(patients):
        raise ValueError("No MIMIC training patients")
    chosen = patients[:max(1, math.ceil(fraction * len(patients)))]
    indices = np.flatnonzero(train.to_numpy() & frame.patient_id.astype(str).isin(chosen).to_numpy())
    return indices, chosen


def require_complete_cohort(frame, audit_path=None, allow_partial=False):
    """Fail closed before full experiments if official eligible cohorts are incomplete.

    The audit is generated from official metadata by this module. Full scope is
    all eligible frontal images having a source study-label row, rather than
    unlabelable studies. Labels are checked against audited counts by split.
    """
    required = {"dataset", "image_id", "patient_id", "study_id", "split", "path", "view", *LABELS}
    if not required <= set(frame):
        raise ValueError(f"Manifest columns missing: {sorted(required - set(frame))}")
    if frame.duplicated(["dataset", "image_id"]).any():
        raise ValueError("Manifest contains duplicate dataset/image IDs")
    if not np.isin(frame[LABELS].to_numpy(), [0, 1]).all():
        raise ValueError("Manifest labels must be finite binary values")
    mimic = frame.loc[frame.dataset.eq("mimic")]
    patient_overlap(mimic)
    problems = []
    audit = None
    if audit_path is None:
        problems.append("No official-metadata completeness audit supplied")
    else:
        audit = json.loads(Path(audit_path).read_text(encoding="utf-8"))
        for name, expected_key in [("mimic", "official_eligible_frontal"), ("chexpert", "official_frontal"), ("vindr", "official_test")]:
            if name not in audit.get("datasets", {}) or expected_key not in audit["datasets"][name]:
                problems.append(f"Audit lacks full expected cohort for {name}")
                continue
            expected = audit["datasets"][name][expected_key]
            actual = cohort_counts(frame.loc[frame.dataset.eq(name)])
            for field in ["images", "patients", "studies", "positive_images", "by_split"]:
                if actual.get(field) != expected.get(field):
                    problems.append(f"{name}: manifest {field} differs from official eligible cohort")
        expected_splits = {"train", "validate", "test"}
        if set(mimic.split.unique()) != expected_splits:
            problems.append("MIMIC train, validate and test must all be present")
        for dataset in ["chexpert", "vindr"]:
            if not ((frame.dataset == dataset) & (frame.split == "test")).any():
                problems.append(f"Missing {dataset} external test cohort")
    if problems and not allow_partial:
        raise ValueError("Full-cohort guard rejected this manifest: " + "; ".join(problems) + ". Use --allow-partial only for an explicitly labeled pilot.")
    return {"complete": not problems, "scope": "full official eligible frontal cohorts" if not problems else "PARTIAL PILOT",
            "audit_sha256": sha256(audit_path) if audit_path else None,
            "limitations": problems, "allow_partial": bool(allow_partial)}


def main():
    parser = argparse.ArgumentParser(description="Create audited local CXR manifests without changing source data.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    audit = {"labels": LABELS, "scope": "Available local files; not automatically the complete datasets.",
             "benchmd_source": "https://github.com/rajpurkarlab/BenchMD/tree/main/src/datasets/chest_xray",
             "datasets": {}}
    for name, builder in [("mimic", make_mimic), ("chexpert", make_chexpert), ("vindr", make_vindr)]:
        frame, details = builder(args.data_root / name)
        destination = args.output_dir / f"{name}_manifest.csv"
        frame.to_csv(destination, index=False)
        details["manifest_sha256"] = sha256(destination)
        audit["datasets"][name] = details
        print(json.dumps({"dataset": name, "available_images": len(frame), "manifest": str(destination)}, sort_keys=True), flush=True)
    (args.output_dir / "data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
