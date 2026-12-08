"""Join real MIMIC-CXR reports to an audited image manifest, without extraction.

Use --report-root for individual files or --report-archive for the official
MIMIC-CXR reports ZIP. With neither, infer individual report files alongside
each image's study directory. No labels are used to generate report text.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from continue_pretrain import (ReportArchiveCache, _identity, _resolve_file, file_sha256,
                               report_member_for_identity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--report-root", type=Path,
                         help="Report release root containing files/pXX/pSUBJECT/sSTUDY.txt")
    sources.add_argument("--report-archive", type=Path,
                         help="Official report ZIP; members are referenced directly and never extracted")
    args = parser.parse_args()
    source_manifest, output = args.manifest.resolve(), args.output.resolve()
    if source_manifest == output:
        raise SystemExit("Choose a separate output file to preserve the audited image manifest.")
    df = pd.read_csv(source_manifest, dtype={"patient_id": str, "study_id": str})
    required = {"dataset", "path", "patient_id", "study_id", "split"}
    if not required.issubset(df.columns):
        raise SystemExit("Image manifest is missing columns: " + ", ".join(sorted(required - set(df.columns))))
    df = df[df.dataset.eq("mimic") & df.split.isin(["train", "validate"])].copy()
    if df.empty:
        raise SystemExit("No MIMIC train/validate image rows found; no output written.")
    df["patient_id"] = [_identity(value, "p") for value in df.patient_id]
    df["study_id"] = [_identity(value, "s") for value in df.study_id]
    # Audited image paths only need lexical normalization here. Path.resolve()
    # probes ancestors on disk and is expensive across hundreds of thousands
    # of images while the source drive is busy. Actual image checks remain in
    # continue_pretrain.py and the image loader.
    df["path"] = [str(_resolve_file(value, source_manifest.parent)) for value in df.path]
    archives_provenance = []
    if args.report_archive:
        archive_path = _resolve_file(str(args.report_archive), Path.cwd())
        members = [report_member_for_identity(row.patient_id, row.study_id) for row in df.itertuples()]
        with ReportArchiveCache() as archives:
            archive_path = archives.canonical_path(archive_path)
            # Validate each unique study once; do not read report contents here.
            for row in df.drop_duplicates(["patient_id", "study_id"]).itertuples():
                member = report_member_for_identity(row.patient_id, row.study_id)
                archives.validate_member(archive_path, member, row.patient_id, row.study_id)
            archives_provenance = archives.archive_provenance()
        df["report_path"] = str(archive_path)
        df["report_member"] = members
        mode = "official_zip_members_without_extraction"
    else:
        root = args.report_root.resolve() if args.report_root else None
        paths = [(root / report_member_for_identity(row.patient_id, row.study_id)
                  if root else Path(row.path).parent.with_suffix(".txt")) for row in df.itertuples()]
        existence = {path: path.is_file() for path in set(paths)}
        missing_count = sum(not existence[path] for path in paths)
        if missing_count:
            raise SystemExit(f"{missing_count} image rows lack real reports. Restore MIMIC-CXR report files or use --report-archive; do not substitute label-generated text. No output written.")
        df["report_path"] = [str(path) for path in paths]
        if "report_member" in df.columns:
            df = df.drop(columns=["report_member"])
        mode = "individual_report_files"
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    provenance = {
        "source_manifest": str(source_manifest), "source_manifest_sha256": file_sha256(source_manifest),
        "report_manifest": str(output), "report_manifest_sha256": file_sha256(output),
        "mode": mode, "image_rows": len(df), "report_archives": archives_provenance,
        "contents_read": False, "official_patient_membership_check": "required by continue_pretrain.py before fitting",
    }
    output.with_suffix(output.suffix + ".provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(df)} paired image rows ({mode}); continue_pretrain.py verifies official splits and deduplicates studies/report text before fitting.")


if __name__ == "__main__":
    main()
