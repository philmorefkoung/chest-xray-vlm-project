"""Verified, resumable uint8 RGB224 cache for the common CXR image geometry.

Build only after a real download/cohort verification receipt exists:
  python image_cache.py --manifest all_manifest.csv --verification ready_for_cache.json
      --output-dir ../../work/image_cache [--resume]

The receipt must bind this manifest SHA256 and state ready_for_cache plus
download_verification_passed, cohort_validation_passed, and
all_required_paths_present. This stage then decodes every image itself.
Consumers use verify_cache_manifest(df_or_path) once and load_cached_image(row).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import zlib

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
GEOMETRY_VERSION = "rgb-shortest224-pil-bicubic-center224-v1"
IDENTITY_COLUMNS = ("path", "dataset", "patient_id", "study_id", "split")
_STORES = {}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _absolute(value, parent=None):
    value = Path(str(value))
    if not value.is_absolute():
        value = (parent or Path.cwd()) / value
    return Path(os.path.abspath(value))


def _cell(value, column):
    text = "" if value is None or pd.isna(value) else str(value)
    if column == "path":
        return os.path.normcase(str(_absolute(text)))
    if column in {"patient_id", "study_id"} and text.endswith(".0") and text[:-2].isdigit():
        return text[:-2]
    return text


def resize_center_rgb224(image):
    """Match torchvision Resize(224,BICUBIC), CenterCrop(224) on RGB PIL."""
    image = image.convert("RGB")
    width, height = image.size
    if min(width, height) <= 0:
        raise ValueError("Image has an invalid size")
    if width <= height:
        size = (224, int(224 * height / width))
    else:
        size = (int(224 * width / height), 224)
    if image.size != size:
        image = image.resize(size, resample=Image.Resampling.BICUBIC)
    left, top = int(round((size[0] - 224) / 2.0)), int(round((size[1] - 224) / 2.0))
    return image.crop((left, top, left + 224, top + 224))


def _decode(item):
    index, path = item
    from vlm_data import load_rgb
    image = load_rgb(path)
    array = np.asarray(resize_center_rgb224(image), dtype=np.uint8)
    if array.shape != (224, 224, 3):
        raise ValueError(f"Unexpected decoded shape at source row {index}: {array.shape}")
    return index, array, zlib.crc32(array.tobytes())


def _read_frame(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _load_store(cache_path):
    cache_path = _absolute(cache_path)
    key = str(cache_path)
    if key in _STORES:
        return _STORES[key]
    directory = cache_path.parent
    complete_path = directory / "completed.json"
    metadata_path = directory / "cache_metadata.json"
    if not complete_path.is_file() or not metadata_path.is_file():
        raise ValueError(f"Image cache is incomplete: {directory}; resume the cache builder first")
    complete = json.loads(complete_path.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if complete.get("status") != "complete" or complete.get("all_images_decoded") is not True:
        raise ValueError("Cache completion receipt does not confirm every image was decoded")
    if metadata.get("geometry_version") != GEOMETRY_VERSION:
        raise ValueError("Unsupported image cache geometry")
    if sha256(metadata_path) != complete["metadata_sha256"]:
        raise ValueError("Image cache metadata changed after completion")
    manifest_path = directory / "cached_manifest.csv"
    if sha256(manifest_path) != complete["cached_manifest_sha256"]:
        raise ValueError("Cached manifest changed after completion")
    source_path = Path(metadata["source_manifest"])
    if sha256(source_path) != metadata["source_manifest_sha256"]:
        raise ValueError("Original source manifest changed after cache construction")
    if complete["source_manifest_sha256"] != metadata["source_manifest_sha256"]:
        raise ValueError("Cache/source hash mismatch")
    if sha256(directory / "done.npy") != complete["done_sha256"] or sha256(directory / "crc32.npy") != complete["crc32_sha256"]:
        raise ValueError("Cache completion bitmap or image checksums changed")
    details = cache_path.stat()
    if details.st_size != complete["images_file_bytes"] or details.st_mtime_ns != complete["images_mtime_ns"]:
        raise ValueError("Cached image file changed after completion")
    image_array = np.load(cache_path, mmap_mode="r", allow_pickle=False)
    done = np.load(directory / "done.npy", mmap_mode="r", allow_pickle=False)
    checksums = np.load(directory / "crc32.npy", mmap_mode="r", allow_pickle=False)
    count = metadata["row_count"]
    if image_array.shape != (count, 224, 224, 3) or image_array.dtype != np.uint8:
        raise ValueError("Cached pixel array has wrong shape or dtype")
    if done.shape != (count,) or not bool(done.all()) or checksums.shape != (count,):
        raise ValueError("Not all cache rows are complete")
    mapping = pd.read_csv(manifest_path, dtype=str, keep_default_na=False,
                          usecols=list(IDENTITY_COLUMNS) + ["cache_index", "cache_path", "cache_source_manifest_sha256"])
    if len(mapping) != count or not np.array_equal(mapping.cache_index.astype(np.int64).to_numpy(), np.arange(count)):
        raise ValueError("Cache index order does not match the original manifest")
    if not mapping.cache_source_manifest_sha256.eq(metadata["source_manifest_sha256"]).all():
        raise ValueError("Cache row source hashes disagree")
    identities = {column: mapping[column].map(lambda value, col=column: _cell(value, col)).to_numpy()
                  for column in IDENTITY_COLUMNS}
    store = {"images": image_array, "checksums": checksums, "metadata": metadata,
             "identities": identities, "completion": complete}
    _STORES[key] = store
    return store


def verify_cache_manifest(df_or_path):
    """Verify full cache provenance once and each supplied subset's row mapping.

    Patient fractions and train/validation subsets are accepted. Their cache
    indices, paths, patient/study IDs, dataset and split must match the exact
    original global row mapping; the subset itself need not have the full hash.
    """
    frame = _read_frame(df_or_path) if isinstance(df_or_path, (str, Path)) else df_or_path
    required = set(IDENTITY_COLUMNS) | {"cache_path", "cache_index", "cache_source_manifest_sha256"}
    if not required.issubset(frame.columns):
        raise ValueError("Cache manifest lacks required mapping/provenance columns: " + ", ".join(sorted(required - set(frame.columns))))
    if frame.empty:
        return {"rows_verified": 0, "geometry_version": GEOMETRY_VERSION, "sources": []}
    verified = []
    for path, subset in frame.groupby("cache_path", sort=False, dropna=False):
        if pd.isna(path) or not str(path):
            raise ValueError("Cache path is missing in one or more rows")
        store = _load_store(path)
        numeric = pd.to_numeric(subset.cache_index, errors="raise").to_numpy(dtype=float)
        if not np.isfinite(numeric).all() or not np.equal(numeric, np.floor(numeric)).all():
            raise ValueError("Cache indices must be finite integers")
        indices = numeric.astype(np.int64)
        if ((indices < 0) | (indices >= store["metadata"]["row_count"])).any():
            raise ValueError("Cache index is outside its source manifest")
        for column in IDENTITY_COLUMNS:
            observed = subset[column].map(lambda value, col=column: _cell(value, col)).to_numpy()
            if not np.array_equal(observed, store["identities"][column][indices]):
                raise ValueError(f"Cache index/source {column} mapping mismatch")
        if not subset.cache_source_manifest_sha256.eq(store["metadata"]["source_manifest_sha256"]).all():
            raise ValueError("Subset cache source manifest hash mismatch")
        verified.append({"cache_path": str(_absolute(path)), "source_manifest_sha256": store["metadata"]["source_manifest_sha256"],
                         "cached_manifest_sha256": store["completion"]["cached_manifest_sha256"]})
    return {"rows_verified": len(frame), "geometry_version": GEOMETRY_VERSION, "sources": verified}


def load_cached_image(row):
    """Return a PIL RGB224 image; open mappings and verify provenance once/worker."""
    get = row.get if hasattr(row, "get") else lambda key: getattr(row, key)
    store = _load_store(get("cache_path"))
    index = int(get("cache_index"))
    if not 0 <= index < len(store["images"]):
        raise ValueError("Cached image index out of bounds")
    array = np.array(store["images"][index], copy=True)
    if zlib.crc32(array.tobytes()) != int(store["checksums"][index]):
        raise ValueError(f"Cached pixel CRC mismatch at row {index}")
    return Image.fromarray(array)


def build_cache(args):
    source, destination = args.manifest.resolve(), args.output_dir.resolve()
    if args.workers < 1 or args.flush_rows < 1 or args.min_free_gb < 20:
        raise ValueError("Require workers/flush-rows >=1 and min-free-gb >=20")
    source_hash = sha256(source)
    receipt = json.loads(args.verification.read_text(encoding="utf-8"))
    if receipt.get("status") != "ready_for_cache" or receipt.get("manifest_sha256") != source_hash:
        raise ValueError("A ready_for_cache receipt bound to this exact source manifest is required")
    if not all(receipt.get(key) is True for key in ("download_verification_passed", "cohort_validation_passed", "all_required_paths_present")):
        raise ValueError("Download, cohort, and required-path verification must pass before caching")
    frame = _read_frame(source)
    if not set(IDENTITY_COLUMNS).issubset(frame.columns) or frame.empty:
        raise ValueError("Source manifest must contain nonempty path/dataset/patient_id/study_id/split rows")
    frame["path"] = [str(_absolute(path, source.parent)) for path in frame.path]
    count = len(frame)
    pixels_path, bitmap_path, crc_path = destination / "images.npy", destination / "done.npy", destination / "crc32.npy"
    metadata_path = destination / "cache_metadata.json"
    metadata = {"format": "vlm-rgb-cache-v1", "source_manifest": str(source), "source_manifest_sha256": source_hash,
                "verification_receipt": str(args.verification.resolve()), "verification_receipt_sha256": sha256(args.verification),
                "geometry_version": GEOMETRY_VERSION, "row_count": count, "shape": [count, 224, 224, 3],
                "dtype": "uint8", "resize": "shortest edge224 PIL bicubic; center crop224; RGB", "identity_columns": list(IDENTITY_COLUMNS)}
    if destination.exists() and any(destination.iterdir()) and not args.resume:
        raise ValueError("Cache directory is nonempty; use --resume to retain verified rows")
    destination.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(destination).free
    extra_required = 0 if args.resume and pixels_path.is_file() else count * 224 * 224 * 3 + count * 5 + 256 * 1024 * 1024
    if free < extra_required + args.min_free_gb * 1024 ** 3:
        raise OSError(f"Insufficient free disk space: need {extra_required / 1024**3:.2f} GiB for cache plus {args.min_free_gb} GiB reserved")
    if args.resume and metadata_path.is_file():
        previous = json.loads(metadata_path.read_text(encoding="utf-8"))
        if previous != metadata:
            raise ValueError("Resume cache protocol, source manifest, or verification receipt differs")
        if (destination / "completed.json").is_file():
            _STORES.pop(str(pixels_path), None)
            verify_cache_manifest(destination / "cached_manifest.csv")
            print(json.dumps({"status": "already_complete", "rows": count}), flush=True)
            return 0
        images = np.load(pixels_path, mmap_mode="r+", allow_pickle=False)
        done = np.load(bitmap_path, mmap_mode="r+", allow_pickle=False)
        checksums = np.load(crc_path, mmap_mode="r+", allow_pickle=False)
        if images.shape != (count, 224, 224, 3) or images.dtype != np.uint8 or done.shape != (count,) or checksums.shape != (count,):
            raise ValueError("Resume cache arrays have incorrect shapes/dtypes")
    else:
        images = np.lib.format.open_memmap(pixels_path, mode="w+", dtype=np.uint8, shape=(count, 224, 224, 3))
        done = np.lib.format.open_memmap(bitmap_path, mode="w+", dtype=np.bool_, shape=(count,)); done[:] = False; done.flush()
        checksums = np.lib.format.open_memmap(crc_path, mode="w+", dtype=np.uint32, shape=(count,)); checksums[:] = 0; checksums.flush()
        _write_json(metadata_path, metadata)
    frame["cache_path"] = str(pixels_path)
    frame["cache_index"] = np.arange(count)
    frame["cache_source_manifest_sha256"] = source_hash
    frame.to_csv(destination / "cached_manifest.csv", index=False)
    pending = np.flatnonzero(~done)
    started = time.monotonic()
    completed_at_start = int(done.sum())
    completed_count = completed_at_start
    print(json.dumps({"status": "building", "rows": count, "already_done": completed_at_start, "pending": len(pending)}), flush=True)
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for offset in range(0, len(pending), args.flush_rows):
                indices = pending[offset:offset + args.flush_rows]
                work = [(int(index), frame.iloc[int(index)].path) for index in indices]
                for index, array, checksum in pool.map(_decode, work):
                    images[index] = array
                    checksums[index] = checksum
                # Flush pixel/checksum writes before marking rows durably done.
                images.flush(); checksums.flush()
                done[indices] = True; done.flush()
                completed_count = completed_at_start + offset + len(indices)
                progress = {"status": "building", "completed_rows": completed_count, "total_rows": count,
                            "seconds_this_invocation": time.monotonic() - started}
                _write_json(destination / "progress.json", progress)
                if offset % (args.flush_rows * 16) == 0 or completed_count == count:
                    print(json.dumps(progress), flush=True)
        if not bool(done.all()):
            raise RuntimeError("Cache bitmap remains incomplete after decode loop")
        images.flush(); checksums.flush(); done.flush()
        # Windows may finalize file timestamps only when the writer closes.
        for array in (images, checksums, done):
            array._mmap.close()
        image_info = pixels_path.stat()
        complete = {"status": "complete", "all_images_decoded": True, "rows": count,
                    "source_manifest_sha256": source_hash, "cached_manifest_sha256": sha256(destination / "cached_manifest.csv"),
                    "metadata_sha256": sha256(metadata_path), "done_sha256": sha256(bitmap_path), "crc32_sha256": sha256(crc_path),
                    "images_file_bytes": image_info.st_size, "images_mtime_ns": image_info.st_mtime_ns,
                    "geometry_version": GEOMETRY_VERSION, "seconds_this_invocation": time.monotonic() - started}
        _write_json(destination / "completed.json", complete)
        (destination / "failed.json").unlink(missing_ok=True)
        print(json.dumps(complete), flush=True)
    except Exception as error:
        _write_json(destination / "failed.json", {"status": "failed", "error": str(error), "completed_rows": completed_count})
        raise
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--verification", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "work" / "image_cache")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--flush-rows", type=int, default=128)
    parser.add_argument("--min-free-gb", type=float, default=20)
    args = parser.parse_args()
    try:
        return build_cache(args)
    except Exception as error:
        print(f"Image cache failed: {error}", flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
