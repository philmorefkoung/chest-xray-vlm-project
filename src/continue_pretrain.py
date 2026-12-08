"""Continue-pretrain BiomedCLIP on real MIMIC-CXR image/report pairs.

Example (run from this directory):
  python continue_pretrain.py --manifest report_manifest.csv \
      --official-split-csv mimic-cxr-2.0.0-split.csv.gz --epochs 3

Required manifest columns: path,patient_id,study_id,split,report_path.
Paths may be absolute or relative to the manifest. Report files must contain
actual deidentified radiology report text, not templates generated from labels.
Alternatively, report_path may name the official report ZIP when the optional
report_member column gives its exact files/pXX/pSUBJECT/sSTUDY.txt member.
Archives stay open during validation; members are decoded without extraction.
Only train and validate rows are used; official test rows are never loaded.
Membership is verified against the original MIMIC-CXR split file. One image
per study is retained; duplicate normalized report text is removed within each
split, and training studies whose text also appears in validation are excluded.
Validation is retained. These conservative exclusions and
the resulting cohort counts are recorded in config.json. This command does
not download datasets and checks them before loading a pretrained model.

Restore the best adapter checkpoint for later inference/adaptation:
  from continue_pretrain import load_pretrained_checkpoint
  model, preprocess, tokenizer, loss_module, metadata = \
      load_pretrained_checkpoint('contrastive_run/best.pt', device='cuda')

The loader recreates BiomedCLIP, verifies its frozen-weight SHA256, injects the
saved exact LoRA layer mapping, and restores adapter and temperature weights.
It returns the model in eval mode. best.pt is an inference/adaptation checkpoint;
last.pt additionally stores optimizer, RNG, batch progress and history for
--resume. Neither checkpoint contains report text or images.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict, deque
from dataclasses import dataclass
import gzip
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import random
import re
import stat
import sys
import time
import unicodedata
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_COLUMNS = {"path", "patient_id", "study_id", "split", "report_path"}


@dataclass(frozen=True)
class Pair:
    path: str
    patient_id: str
    study_id: str
    split: str
    report: str
    report_hash: str
    cache_path: str = ""
    cache_index: int = -1
    cache_source_manifest_sha256: str = ""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _identity(value: str, prefix: str) -> str:
    value = str(value).strip()
    if value.startswith(prefix):
        value = value[1:]
    if re.fullmatch(r"\d+\.0", value):
        value = value[:-2]
    if not value or not value.isdigit():
        raise ValueError(f"Invalid MIMIC {prefix}-identifier: {value!r}")
    return str(int(value))


def _read_csv(path: Path):
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    return opener(path, "rt", encoding="utf-8-sig", newline="")


def _resolve_file(value: str, parent: Path) -> Path:
    """Make a lexical absolute path without probing every ancestor on disk.

    Image existence/readability is checked by the validator/loader. ZIP paths
    receive filesystem canonicalization once in ReportArchiveCache instead.
    """
    if not str(value).strip():
        raise ValueError("An image/report path is blank in the manifest")
    path = Path(value)
    return Path(os.path.abspath(path if path.is_absolute() else parent / path))


def report_member_for_identity(patient: str, study: str) -> str:
    """Canonical member name in the official MIMIC-CXR reports ZIP."""
    patient, study = _identity(patient, "p"), _identity(study, "s")
    return f"files/p{patient[:2]}/p{patient}/s{study}.txt"


class ReportArchiveCache:
    """Open/index each report ZIP once and validate every declared member.

    No extraction occurs. Reading a complete member with ZipFile.read validates
    its CRC. Archive hashes are calculated at most once per cache lifetime.
    """

    def __init__(self):
        self.archives = {}
        self.path_aliases = {}
        self.file_identities = {}
        self.initial_stats = {}
        self.archive_hashes = {}
        self.read_counts = defaultdict(int)
        self.provenance = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        for archive in self.archives.values():
            archive.close()

    def canonical_path(self, archive_path: Path) -> Path:
        """Resolve/stat each input archive alias once, then use memory only.

        Filesystem identity also coalesces hard-link aliases where supported.
        The first canonical pathname is retained for provenance and hashing.
        """
        alias = Path(archive_path)
        if not alias.is_absolute():
            alias = Path(os.path.abspath(alias))
        if alias in self.path_aliases:
            return self.path_aliases[alias]
        resolved = alias.resolve()
        canonical = resolved
        if canonical in self.path_aliases:
            canonical = self.path_aliases[canonical]
        else:
            try:
                metadata = canonical.stat()
            except FileNotFoundError as error:
                raise FileNotFoundError(f"Report archive missing: {canonical}. Restore the authorized MIMIC-CXR reports ZIP.") from error
            if not stat.S_ISREG(metadata.st_mode):
                raise ValueError(f"Report archive is not a regular file: {canonical}")
            identity = (metadata.st_dev, metadata.st_ino)
            if metadata.st_ino and identity in self.file_identities:
                canonical = self.file_identities[identity]
            else:
                if metadata.st_ino:
                    self.file_identities[identity] = canonical
                self.initial_stats[canonical] = (metadata.st_size, metadata.st_mtime_ns)
            self.path_aliases[resolved] = canonical
        self.path_aliases[alias] = canonical
        return canonical

    def _archive(self, archive_path: Path) -> zipfile.ZipFile:
        archive_path = self.canonical_path(archive_path)
        if archive_path not in self.archives:
            try:
                archive = zipfile.ZipFile(archive_path, "r")
            except zipfile.BadZipFile as error:
                raise ValueError(f"Invalid report ZIP: {archive_path}") from error
            names = archive.namelist()
            if len(names) != len(set(names)):
                archive.close()
                raise ValueError(f"Report ZIP has duplicate member names: {archive_path}")
            self.archives[archive_path] = archive
            self.provenance = None
        return self.archives[archive_path]

    def validate_member(self, archive_path: Path, member: str, patient: str, study: str):
        member_path = PurePosixPath(member)
        if (not member or "\\" in member or ":" in member
                or member_path.is_absolute() or any(part in {"", ".", ".."} for part in member.split("/"))):
            raise ValueError(f"Unsafe report_member declared for patient/study {patient}/{study}")
        expected = report_member_for_identity(patient, study)
        if member != expected:
            raise ValueError(f"report_member must match its patient/study exactly: expected {expected}")
        archive = self._archive(archive_path)
        try:
            info = archive.getinfo(member)
        except KeyError as error:
            raise FileNotFoundError(f"Report ZIP member missing: {archive_path} :: {member}") from error
        if info.is_dir() or (info.external_attr >> 16) & 0o170000 == 0o120000:
            raise ValueError(f"Report member is not a regular file: {member}")
        if info.flag_bits & 0x1:
            raise ValueError(f"Encrypted report member is unsupported: {member}")
        return info

    def read_text(self, archive_path: Path, member: str, patient: str, study: str) -> str:
        archive_path = self.canonical_path(archive_path)
        self.validate_member(archive_path, member, patient, study)
        try:
            # read() consumes the entire member and checks its stored CRC.
            text = self.archives[archive_path].read(member).decode("utf-8-sig")
            self.read_counts[archive_path] += 1
            self.provenance = None
            return text
        except (zipfile.BadZipFile, UnicodeDecodeError, RuntimeError) as error:
            raise ValueError(f"Cannot read/CRC-verify UTF-8 report {archive_path} :: {member}: {error}") from error

    def archive_provenance(self) -> list[dict]:
        if self.provenance is None:
            result = []
            for path, archive in sorted(self.archives.items(), key=lambda item: str(item[0])):
                before = path.stat()
                if (before.st_size, before.st_mtime_ns) != self.initial_stats[path]:
                    raise ValueError(f"Report archive changed during validation: {path}")
                if path not in self.archive_hashes:
                    self.archive_hashes[path] = file_sha256(path)
                digest = self.archive_hashes[path]
                after = path.stat()
                if (after.st_size, after.st_mtime_ns) != self.initial_stats[path]:
                    raise ValueError(f"Report archive changed during hashing: {path}")
                result.append({"path": str(path), "sha256": digest, "size_bytes": before.st_size,
                               "member_count": len(archive.infolist()), "crc_validation_on_read": True,
                               "report_reads_with_crc_verified": self.read_counts[path]})
            self.provenance = result
        return self.provenance


def _load_manifest_report_pairs(manifest_path: Path, official: dict):
    candidates, ignored_test = [], 0
    resolved_reports = {}
    checked_report_files = set()
    checked_images = set()
    cache_audit = None
    with ReportArchiveCache() as archives:
        with _read_csv(manifest_path) as handle:
            reader = csv.DictReader(handle)
            missing = REQUIRED_COLUMNS.difference(reader.fieldnames or [])
            if missing:
                raise ValueError("Report manifest is missing columns: " + ", ".join(sorted(missing)))
            cached = {"cache_path", "cache_index"}.issubset(reader.fieldnames or [])
            if cached:
                from image_cache import verify_cache_manifest
                cache_audit = verify_cache_manifest(manifest_path)
            for line_number, row in enumerate(reader, 2):
                split = row["split"].strip()
                if split == "test":
                    ignored_test += 1
                    continue
                if split not in {"train", "validate"}:
                    raise ValueError(f"Manifest line {line_number}: split must be train, validate, or test")
                patient = _identity(row["patient_id"], "p")
                study = _identity(row["study_id"], "s")
                if official.get((patient, study)) != split:
                    raise ValueError(f"Manifest line {line_number} does not match the official patient/study split")
                image = _resolve_file(row["path"], manifest_path.parent)
                raw_report = row["report_path"]
                if raw_report not in resolved_reports:
                    resolved_reports[raw_report] = _resolve_file(raw_report, manifest_path.parent)
                report = resolved_reports[raw_report]
                member = (row.get("report_member") or "").strip()
                if not cached and image not in checked_images:
                    if not image.is_file():
                        raise FileNotFoundError(f"Image missing at manifest line {line_number}: {image}. Restore the MIMIC-CXR JPG images.")
                    checked_images.add(image)
                if member:
                    report = archives.canonical_path(report)
                    resolved_reports[raw_report] = report
                    archives.validate_member(report, member, patient, study)
                else:
                    if report.suffix.lower() == ".zip":
                        raise ValueError(f"Manifest line {line_number}: ZIP report_path requires an exact report_member column")
                    if report not in checked_report_files:
                        if not report.is_file():
                            raise FileNotFoundError(f"Report missing at manifest line {line_number}: {report}. Restore actual MIMIC-CXR reports; do not substitute label-generated text.")
                        checked_report_files.add(report)
                cache_fields = (row["cache_path"], int(row["cache_index"]), row["cache_source_manifest_sha256"]) if cached else ("", -1, "")
                candidates.append((split, patient, study, str(image), report, member, cache_fields))
        if not candidates:
            raise ValueError("The manifest has no train/validate image-report pairs")

        study_records = {}
        reports_by_source = {}
        for split, patient, study, image, report_path, member, cache_fields in sorted(candidates, key=lambda x: x[:4]):
            key = (split, patient, study)
            source = (report_path, member)
            if source not in reports_by_source:
                text = (archives.read_text(report_path, member, patient, study) if member
                        else report_path.read_text(encoding="utf-8-sig")).strip()
                if not text:
                    raise ValueError(f"Empty report: {report_path}" + (f" :: {member}" if member else ""))
                normalized = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip().casefold()
                reports_by_source[source] = (text, hashlib.sha256(normalized.encode("utf-8")).hexdigest())
            text, report_hash = reports_by_source[source]
            if key in study_records:
                if study_records[key].report_hash != report_hash:
                    raise ValueError("A study has conflicting reports; provide one canonical report per study")
                continue
            study_records[key] = Pair(image, patient, study, split, text, report_hash, *cache_fields)
        provenance = archives.archive_provenance()
    return study_records, len(candidates), ignored_test, provenance, cache_audit


def validate_manifest(manifest_path: Path, official_path: Path) -> tuple[dict[str, list[Pair]], dict]:
    """Validate official patient/study membership and create report-unique pairs."""
    manifest_path, official_path = manifest_path.resolve(), official_path.resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Report manifest not found: {manifest_path}. Restore/download the authorized "
            "MIMIC-CXR radiology reports and create a CSV with columns "
            "path,patient_id,study_id,split,report_path. Images/label CSVs alone "
            "cannot run image-report contrastive pretraining.")
    if not official_path.is_file():
        raise FileNotFoundError(
            f"Official split file not found: {official_path}. Supply the original "
            "mimic-cxr-2.0.0-split.csv.gz (or its uncompressed CSV) to verify patient membership.")

    official = {}
    official_patient_splits = defaultdict(set)
    with _read_csv(official_path) as handle:
        reader = csv.DictReader(handle)
        if not {"subject_id", "study_id", "split"}.issubset(reader.fieldnames or []):
            raise ValueError("Official split CSV must contain subject_id,study_id,split")
        for row in reader:
            patient = _identity(row["subject_id"], "p")
            study = _identity(row["study_id"], "s")
            split = row["split"].strip()
            if split not in {"train", "validate", "test"}:
                raise ValueError(f"Unknown official split: {split!r}")
            key = (patient, study)
            if key in official and official[key] != split:
                raise ValueError("Official split file assigns one study to multiple splits")
            official[key] = split
            official_patient_splits[patient].add(split)
    if any(len(splits) > 1 for splits in official_patient_splits.values()):
        raise ValueError("Official split file contains patients across multiple splits; cannot proceed")

    study_records, candidate_count, ignored_test, archive_provenance, cache_audit = _load_manifest_report_pairs(manifest_path, official)

    hashes_by_split = {split: {pair.report_hash for pair in study_records.values() if pair.split == split}
                       for split in ("train", "validate")}
    cross_report_overlap = hashes_by_split["train"] & hashes_by_split["validate"]
    excluded_overlap = [{"patient_id": pair.patient_id, "study_id": pair.study_id, "report_sha256": pair.report_hash}
                        for pair in study_records.values() if pair.split == "train" and pair.report_hash in cross_report_overlap]

    splits = {"train": [], "validate": []}
    seen = {"train": set(), "validate": set()}
    for pair in study_records.values():
        if pair.split == "train" and pair.report_hash in cross_report_overlap:
            continue
        if pair.report_hash in seen[pair.split]:
            continue
        splits[pair.split].append(pair)
        seen[pair.split].add(pair.report_hash)
    patients = {split: {pair.patient_id for pair in pairs} for split, pairs in splits.items()}
    if patients["train"] & patients["validate"]:
        raise ValueError("Patient leakage between train and validation")
    for split in splits:
        if len(patients[split]) < 2:
            raise ValueError(f"Need at least two distinct {split} patients with unique actual reports")
    audit = {
        "manifest": str(manifest_path), "manifest_sha256": file_sha256(manifest_path),
        "official_split_csv": str(official_path), "official_split_sha256": file_sha256(official_path),
        "candidate_image_rows": candidate_count, "ignored_test_rows": ignored_test,
        "report_archives": archive_provenance,
        "image_cache": cache_audit,
        "cross_split_duplicate_report_hashes_before_exclusion": len(cross_report_overlap),
        "excluded_training_studies_with_validation_report_text": excluded_overlap,
        "unique_studies_before_report_deduplication": len(study_records),
        "pairs_after_study_and_report_deduplication": {split: len(pairs) for split, pairs in splits.items()},
        "patients_after_deduplication": {split: len(ids) for split, ids in patients.items()},
        "same_patient_cross_split_overlap": 0, "normalized_report_cross_split_overlap": 0,
        "image_selection": "lexicographically first path per study; manifest must contain frontal images only",
        "report_deduplication": "NFKC, casefold, collapsed whitespace; one study per unique report within each split",
    }
    membership = {split: [{"path": p.path, "patient_id": p.patient_id, "study_id": p.study_id,
                          "report_sha256": p.report_hash, "cache_index": p.cache_index,
                          "cache_source_manifest_sha256": p.cache_source_manifest_sha256} for p in pairs]
                  for split, pairs in splits.items()}
    audit["paired_membership_sha256"] = hashlib.sha256(json.dumps(membership, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return splits, audit


def make_batches(pairs: list[Pair], batch_size: int, seed: int) -> tuple[list[list[int]], int]:
    """Each batch has at most one study per patient and at least two pairs."""
    rng = random.Random(seed)
    by_patient = defaultdict(list)
    for index, pair in enumerate(pairs):
        by_patient[pair.patient_id].append(index)
    for indices in by_patient.values():
        rng.shuffle(indices)
    patients = list(by_patient)
    rng.shuffle(patients)
    queue = deque(patients)
    batches = []
    while len(queue) >= 2:
        selected = [queue.popleft() for _ in range(min(batch_size, len(queue)))]
        batch = [by_patient[patient].pop() for patient in selected]
        batches.append(batch)
        queue.extend(patient for patient in selected if by_patient[patient])
    dropped = sum(len(by_patient[patient]) for patient in queue)
    return batches, dropped


class ReportDataset:
    def __init__(self, pairs: list[Pair], preprocess):
        self.pairs = pairs
        self.preprocess = preprocess

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        from PIL import Image
        pair = self.pairs[index]
        if pair.cache_path:
            from image_cache import load_cached_image
            tensor = self.preprocess(load_cached_image({"cache_path": pair.cache_path, "cache_index": pair.cache_index}))
        else:
            with Image.open(pair.path) as image:
                tensor = self.preprocess(image.convert("RGB"))
        return tensor, pair.report


def collate_pairs(batch):
    import torch
    images, reports = zip(*batch)
    return torch.stack(images), list(reports)


def model_sha256(model) -> str:
    """Hash the exact baseline tensor values, names, shapes, and dtypes."""
    import torch
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(str((tuple(tensor.shape), tensor.dtype)).encode("ascii"))
        raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        digest.update(memoryview(raw.numpy()))
    return digest.hexdigest()


def load_pretrained_checkpoint(checkpoint_path: str | Path, device: str = "cuda"):
    """Restore adapters + learned temperature over the verified original model.

    Returns (model, preprocess, tokenizer, criterion, checkpoint_metadata).
    Raise if the currently available base model differs from the saved digest.
    """
    import torch
    from runtime import load_biomedclip_base, MODEL_ID
    from vlm_training import inject_lora, SymmetricInfoNCE
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") not in {"vlm-course-report-lora-v1", "vlm-course-report-lora-v2"}:
        raise ValueError("Unsupported contrastive checkpoint format")
    config = checkpoint["config"]
    if config["model_id"] != MODEL_ID:
        raise ValueError("Checkpoint model ID does not match runtime.MODEL_ID")
    model, preprocess, tokenizer = load_biomedclip_base(device=device)
    if model_sha256(model) != config["base_model_sha256"]:
        raise ValueError("Pretrained base weight digest mismatch; restore the original BiomedCLIP weights")
    inject_lora(model, rank=config["rank"], alpha=config["alpha"],
                dropout=config["dropout"], target_names=config["lora_layers"])
    expected = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    if set(checkpoint["adapter_state"]) != expected:
        raise ValueError("Saved adapter weights do not match the recorded LoRA mapping")
    model.load_state_dict(checkpoint["adapter_state"], strict=False)
    criterion = SymmetricInfoNCE(temperature=config["initial_temperature"]).to(device)
    criterion.load_state_dict(checkpoint["criterion_state"])
    with torch.no_grad():
        model.logit_scale.copy_(criterion.logit_scale.clamp(criterion.min_log_scale, criterion.max_log_scale))
    model.eval()
    return model, preprocess, tokenizer, criterion, checkpoint


def _write_json(path: Path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _run_epoch(model, criterion, tokenizer, dataset, batches, device,
               context_length, workers, amp, optimizer=None, *, start_batch=0,
               initial_stats=None, checkpoint_callback=None, checkpoint_steps=250):
    import torch
    from torch.nn import functional as F
    training = optimizer is not None
    model.train(training)
    criterion.train(training)
    loader = torch.utils.data.DataLoader(dataset, batch_sampler=batches[start_batch:],
                                        num_workers=workers, collate_fn=collate_pairs,
                                        pin_memory=device.startswith("cuda"),
                                        generator=torch.Generator().manual_seed(7919))
    stats = dict(initial_stats or {"weighted_loss": 0.0, "count": 0, "retrieved": 0.0})
    trainable = [p for p in model.parameters() if p.requires_grad] + list(criterion.parameters())
    for batch_number, (images, reports) in enumerate(loader, start=start_batch + 1):
        images = images.to(device, non_blocking=True)
        tokens = tokenizer(reports, context_length=context_length).to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.autocast(
                device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=amp):
            image_features = model.encode_image(images, normalize=True)
            text_features = model.encode_text(tokens, normalize=True)
            loss = criterion(image_features, text_features)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite contrastive loss; no checkpoint was selected from this epoch")
        if training:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
            optimizer.step()
            criterion.clamp_logit_scale_()
        with torch.no_grad():
            logits = F.normalize(image_features.float(), dim=-1) @ F.normalize(text_features.float(), dim=-1).T
            target = torch.arange(len(images), device=logits.device)
            stats["retrieved"] += 0.5 * float((logits.argmax(1) == target).sum() + (logits.argmax(0) == target).sum())
        stats["weighted_loss"] += float(loss.detach()) * len(images)
        stats["count"] += len(images)
        if checkpoint_callback is not None and (batch_number % checkpoint_steps == 0 or batch_number == len(batches)):
            checkpoint_callback(dict(stats), batch_number)
            print(json.dumps({"stage": "contrastive_train", "batch": batch_number, "batches": len(batches),
                              "running_loss": stats["weighted_loss"] / stats["count"]}), flush=True)
    if not stats["count"]:
        raise ValueError("No eligible contrastive batches remain")
    return {"loss": stats["weighted_loss"] / stats["count"],
            "symmetric_batch_retrieval_top1": stats["retrieved"] / stats["count"], "pairs": stats["count"],
            "batches": len(batches), "min_batch_size": min(map(len, batches)),
            "max_batch_size": max(map(len, batches))}


def _rng_state():
    import numpy as np
    import torch
    numpy_state = np.random.get_state()
    return {"python": random.getstate(), "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "numpy": {"kind": numpy_state[0], "keys": numpy_state[1].tolist(), "position": numpy_state[2],
                      "has_gauss": numpy_state[3], "cached_gaussian": numpy_state[4]}}


def _restore_rng_state(state):
    import numpy as np
    import torch
    random.setstate(state["python"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if state["torch_cuda"]:
        torch.cuda.set_rng_state_all([value.cpu() for value in state["torch_cuda"]])
    values = state["numpy"]
    np.random.set_state((values["kind"], np.asarray(values["keys"], dtype=np.uint32), values["position"],
                         values["has_gauss"], values["cached_gaussian"]))


def _atomic_torch_save(value, path):
    import torch
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def _classification_validation(model, criterion, tokenizer, frame, preprocess, args, amp):
    """Fixed prompts on all official MIMIC validation images, averaged by study."""
    import numpy as np
    import torch
    from vlm_data import CXRDataset, LABELS
    from vlm_metrics import aggregate_study_logits, multilabel_metrics
    positive = [f"A chest x-ray showing {label.lower()}." for label in LABELS]
    negative = [f"A chest x-ray without {label.lower()}." for label in LABELS]
    dataset = CXRDataset(frame, preprocess)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                                        num_workers=args.workers, pin_memory=args.device.startswith("cuda"),
                                        generator=torch.Generator().manual_seed(7927))
    model.eval()
    predictions = []
    with torch.inference_mode():
        with torch.autocast(torch.device(args.device).type, dtype=torch.bfloat16, enabled=amp):
            text = model.encode_text(tokenizer(positive + negative, context_length=args.context_length).to(args.device), normalize=True).float()
        direction = text[:len(LABELS)] - text[len(LABELS):]
        scale = criterion.logit_scale.float().clamp(criterion.min_log_scale, criterion.max_log_scale).exp()
        for images, _, _ in loader:
            with torch.autocast(torch.device(args.device).type, dtype=torch.bfloat16, enabled=amp):
                features = model.encode_image(images.to(args.device, non_blocking=True), normalize=True).float()
            predictions.append((scale * (features @ direction.T)).cpu().numpy())
    metadata, scores = aggregate_study_logits(frame, np.concatenate(predictions))
    metrics = multilabel_metrics(metadata[LABELS].to_numpy(dtype=float), scores)
    metrics.update({"image_count": len(frame), "study_count": len(metadata),
                    "cohort": "all official MIMIC validation images in source manifest; no report-text deduplication",
                    "score": "learned inverse temperature times positive-minus-negative text cosine; image logits averaged within study"})
    return metrics


def run(args):
    if args.epochs < 1 or args.batch_size < 2 or args.workers < 0 or args.checkpoint_steps < 1:
        raise ValueError("Require epochs >= 1, batch-size >= 2, and workers >= 0")
    if not 1 <= args.context_length <= 256:
        raise ValueError("BiomedCLIP context-length must be between 1 and 256")
    if not math.isfinite(args.learning_rate) or not math.isfinite(args.weight_decay) or args.learning_rate <= 0 or args.weight_decay < 0:
        raise ValueError("Learning rate must be positive and weight decay nonnegative")
    if args.rank < 1 or not math.isfinite(args.alpha) or args.alpha <= 0 or not 0 <= args.dropout < 1:
        raise ValueError("Require rank >= 1, positive finite alpha, and dropout in [0, 1)")
    if args.cpu_threads < 1:
        raise ValueError("cpu-threads must be positive")
    destination = args.output_dir.resolve()
    if destination.exists() and any(destination.iterdir()) and not args.resume:
        raise ValueError(f"Output directory is not empty: {destination}. Choose a new directory to preserve existing runs.")
    if args.resume and not (destination / "last.pt").is_file():
        raise FileNotFoundError("--resume requires an existing last.pt in the selected output directory")
    splits, audit = validate_manifest(args.manifest, args.official_split_csv)

    import numpy as np
    import pandas as pd
    import torch
    from runtime import MODEL_ID, MODEL_REVISION, load_biomedclip_base
    from vlm_data import LABELS
    from vlm_training import inject_lora, SymmetricInfoNCE, trainable_parameter_counts
    frame = pd.read_csv(args.manifest, dtype={"patient_id": str, "study_id": str, "image_id": str})
    validation_frame = frame.loc[frame.split.eq("validate")].copy().reset_index(drop=True)
    validation_frame["path"] = [str(_resolve_file(value, args.manifest.resolve().parent)) for value in validation_frame.path]
    if "dataset" not in validation_frame:
        validation_frame["dataset"] = "mimic"
    if not validation_frame.dataset.eq("mimic").all() or not set(LABELS).issubset(validation_frame.columns):
        raise ValueError("Classification trajectory needs the five original MIMIC validation label columns")
    for label in LABELS:
        validation_frame[label] = pd.to_numeric(validation_frame[label], errors="raise")
    if not np.isin(validation_frame[LABELS].to_numpy(), [0, 1]).all():
        raise ValueError("Validation labels must already follow the fixed binary harmonization policy")
    classification_membership = validation_frame[["path", "patient_id", "study_id", "split"] + list(LABELS)].to_csv(index=False)
    validation_membership_sha = hashlib.sha256(classification_membership.encode()).hexdigest()
    protocol = {"format": "vlm-course-contrastive-protocol-v2", "model_revision": MODEL_REVISION,
                "manifest_sha256": audit["manifest_sha256"], "official_split_sha256": audit["official_split_sha256"],
                "paired_membership_sha256": audit["paired_membership_sha256"], "classification_validation_sha256": validation_membership_sha,
                "archive_sha256": [item["sha256"] for item in audit["report_archives"]],
                "epochs": args.epochs, "batch_size": args.batch_size, "rank": args.rank, "alpha": args.alpha,
                "dropout": args.dropout, "learning_rate": args.learning_rate, "weight_decay": args.weight_decay,
                "context_length": args.context_length, "seed": args.seed, "amp_requested": not args.no_amp,
                "device": args.device, "workers": args.workers, "cpu_threads": args.cpu_threads,
                "torch_version": str(torch.__version__), "checkpoint_selection": "minimum validation InfoNCE",
                "zero_shot_prompts": {"positive": [f"A chest x-ray showing {label.lower()}." for label in LABELS],
                                      "negative": [f"A chest x-ray without {label.lower()}." for label in LABELS]}}
    protocol_sha = hashlib.sha256(json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    resumed = torch.load(destination / "last.pt", map_location="cpu", weights_only=True) if args.resume else None
    if resumed and (resumed.get("format") != "vlm-course-report-lora-v2" or resumed.get("protocol_sha256") != protocol_sha):
        raise ValueError("Resume protocol/membership hash mismatch; do not mix changed data, splits, schedules or model revisions")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; use --device cpu for a small check")
    torch.set_num_threads(args.cpu_threads)
    model, preprocess, tokenizer = load_biomedclip_base(device=args.device)
    base_digest = model_sha256(model)
    pretrained_temperature = float(model.logit_scale.detach().float().exp().reciprocal().cpu())
    initial_temperature = min(1000.0, max(0.01, pretrained_temperature))
    lora_layers = inject_lora(model, rank=args.rank, alpha=args.alpha,
                              dropout=args.dropout, include_text=True)
    if not any(".attn." in name for name in lora_layers) or not any(".attention." in name for name in lora_layers):
        raise ValueError("LoRA must match both image and text attention; inspect the loaded model architecture")
    criterion = SymmetricInfoNCE(temperature=initial_temperature).to(args.device)
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.requires_grad], "weight_decay": args.weight_decay},
        {"params": list(criterion.parameters()), "weight_decay": 0.0},
    ], lr=args.learning_rate)
    amp = args.device.startswith("cuda") and torch.cuda.is_bf16_supported() and not args.no_amp
    config = {
        "model_id": MODEL_ID, "base_model_sha256": base_digest,
        "loader_provenance": model.loader_provenance, "protocol": protocol, "protocol_sha256": protocol_sha,
        "rank": args.rank, "alpha": args.alpha, "dropout": args.dropout,
        "lora_layers": lora_layers, "parameter_counts": trainable_parameter_counts(model),
        "pretrained_temperature": pretrained_temperature, "initial_temperature": initial_temperature,
        "temperature_parameter_count": 1, "seed": args.seed, "epochs": args.epochs,
        "batch_size": args.batch_size, "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay, "context_length": args.context_length,
        "device": args.device, "amp_bfloat16": amp, "torch_version": str(torch.__version__),
        "preprocess": str(preprocess), "data_audit": audit,
        "checkpoint_selection": "minimum validation symmetric InfoNCE loss",
        "retrieval_metric": "symmetric top-1 within fixed validation batches; not full-corpus retrieval",
        "batch_policy": "at most one study per patient; unique normalized report text; final singleton-patient remainder omitted",
        "report_input": "actual report text tokenized/truncated to context_length; no label-generated text",
        "official_test_usage": "none",
        "classification_validation_images": len(validation_frame), "classification_validation_membership_sha256": validation_membership_sha,
        "classification_validation_policy": "full original official validation cohort, before report dedup; fixed five paired prompts; study-mean logits",
    }
    datasets = {split: ReportDataset(pairs, preprocess) for split, pairs in splits.items()}
    validation_batches, validation_dropped = make_batches(splits["validate"], args.batch_size, args.seed + 100000)
    destination.mkdir(parents=True, exist_ok=True)
    history, best, best_epoch = [], math.inf, None
    start_epoch, resume_batch, resume_stats = 1, 0, None
    if resumed:
        if resumed["config"]["base_model_sha256"] != base_digest or resumed["config"]["lora_layers"] != lora_layers:
            raise ValueError("Resume pretrained tensors or LoRA mapping mismatch")
        model.load_state_dict(resumed["adapter_state"], strict=False)
        criterion.load_state_dict(resumed["criterion_state"])
        optimizer.load_state_dict(resumed["optimizer_state"])
        history, best, best_epoch = resumed["history"], resumed["best_validation_loss"], resumed["best_epoch"]
        start_epoch = resumed["epoch"] + (resumed["phase"] == "epoch_complete")
        resume_batch = resumed["next_batch"] if resumed["phase"] == "train" else 0
        resume_stats = resumed.get("training_accumulator") if resume_batch else None
        _restore_rng_state(resumed["rng_state"])
    _write_json(destination / "config.json", config)

    def snapshot(epoch, *, phase, next_batch=0, accumulator=None, include_optimizer=True):
        saved = {"format": "vlm-course-report-lora-v2", "config": config, "protocol_sha256": protocol_sha,
                 "epoch": epoch, "phase": phase, "next_batch": next_batch, "training_accumulator": accumulator,
                 "validation_loss": best, "best_validation_loss": best, "best_epoch": best_epoch, "history": history,
                 "adapter_state": {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad},
                 "criterion_state": {name: value.detach().cpu().clone() for name, value in criterion.state_dict().items()}}
        if include_optimizer:
            saved.update({"optimizer_state": optimizer.state_dict(), "rng_state": _rng_state()})
        return saved

    if not resumed:
        _atomic_torch_save(snapshot(1, phase="train"), destination / "last.pt")
    for epoch in range(start_epoch, args.epochs + 1):
        start = time.monotonic()
        train_batches, train_dropped = make_batches(splits["train"], args.batch_size, args.seed + epoch)
        def checkpoint_progress(accumulator, next_batch):
            _atomic_torch_save(snapshot(epoch, phase="train", next_batch=next_batch, accumulator=accumulator), destination / "last.pt")
        training = _run_epoch(model, criterion, tokenizer, datasets["train"], train_batches,
                              args.device, args.context_length, args.workers, amp, optimizer,
                              start_batch=resume_batch if epoch == start_epoch else 0,
                              initial_stats=resume_stats if epoch == start_epoch else None,
                              checkpoint_callback=checkpoint_progress, checkpoint_steps=args.checkpoint_steps)
        validation = _run_epoch(model, criterion, tokenizer, datasets["validate"], validation_batches,
                                args.device, args.context_length, args.workers, amp)
        discrimination = _classification_validation(model, criterion, tokenizer, validation_frame, preprocess, args, amp)
        _write_json(destination / f"validation_metrics_epoch_{epoch:03d}.json", discrimination)
        record = {"epoch": epoch, "train_loss": training["loss"], "validation_loss": validation["loss"],
                  "validation_symmetric_batch_retrieval_top1": validation["symmetric_batch_retrieval_top1"],
                  "validation_macro_auroc": discrimination["macro_auroc"],
                  "validation_macro_average_precision": discrimination["macro_average_precision"],
                  "validation_classification_images": discrimination["image_count"],
                  "validation_classification_studies": discrimination["study_count"],
                  "temperature": float(criterion.temperature.detach().cpu()),
                  "train_pairs": training["pairs"], "validation_pairs": validation["pairs"],
                  "train_omitted_patient_remainder": train_dropped,
                  "validation_omitted_patient_remainder": validation_dropped,
                  "validation_min_batch_size": validation["min_batch_size"],
                  "validation_max_batch_size": validation["max_batch_size"],
                  "seconds": time.monotonic() - start, "selected": validation["loss"] < best}
        if record["selected"]:
            best = validation["loss"]
            best_epoch = epoch
        history.append(record)
        if record["selected"]:
            _atomic_torch_save(snapshot(epoch, phase="epoch_complete", include_optimizer=False), destination / "best.pt")
        _atomic_torch_save(snapshot(epoch, phase="epoch_complete"), destination / "last.pt")
        _write_json(destination / "history.json", history)
        with (destination / "history.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(record))
            writer.writeheader()
            writer.writerows(history)
        print(json.dumps(record, allow_nan=False), flush=True)
    if not history or best_epoch is None or not (destination / "best.pt").is_file():
        raise RuntimeError("Training ended without a selected validation checkpoint")
    _write_json(destination / "completed.json", {"status": "complete", "selected_epoch": best_epoch,
                "selected_validation_loss": best, "checkpoint": str(destination / "best.pt"),
                "checkpoint_sha256": file_sha256(destination / "best.pt")})
    return 0


def parser():
    argument_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argument_parser.add_argument("--manifest", type=Path, required=True, help="CSV with real report_path and image path per official patient/study")
    argument_parser.add_argument("--official-split-csv", type=Path, required=True, help="Original MIMIC-CXR split CSV or CSV.GZ")
    argument_parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs" / "contrastive_run")
    argument_parser.add_argument("--epochs", type=int, default=3)
    argument_parser.add_argument("--batch-size", type=int, default=32)
    argument_parser.add_argument("--rank", type=int, default=8)
    argument_parser.add_argument("--alpha", type=float, default=16.0)
    argument_parser.add_argument("--dropout", type=float, default=0.0)
    argument_parser.add_argument("--learning-rate", type=float, default=1e-4)
    argument_parser.add_argument("--weight-decay", type=float, default=0.01)
    argument_parser.add_argument("--context-length", type=int, default=256)
    argument_parser.add_argument("--seed", type=int, default=17)
    argument_parser.add_argument("--workers", type=int, default=0)
    argument_parser.add_argument("--cpu-threads", type=int, default=8)
    argument_parser.add_argument("--device", default="cuda")
    argument_parser.add_argument("--no-amp", action="store_true")
    argument_parser.add_argument("--resume", action="store_true", help="Restore last.pt optimizer/RNG/batch/history after exact protocol and membership checks")
    argument_parser.add_argument("--checkpoint-steps", type=int, default=250)
    return argument_parser


def main():
    args = parser().parse_args()
    try:
        return run(args)
    except (FileNotFoundError, ValueError, OSError) as error:
        print(f"Pretraining cannot start: {error}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
