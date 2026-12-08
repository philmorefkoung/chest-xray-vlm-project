"""Verify an independently obtained, authorized MIMIC-CXR download offline.

This command never downloads files or reads credentials. It checks the complete
JPG inventory, all report ZIP CRCs, the pinned report archive SHA256, all supplied
root metadata checksums and gzip CRCs, and a seeded sample of JPG checksums.
Image decoding is performed later by image_cache.py, not claimed by this check.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import random
import re
import sys
import zipfile

EXPECTED_JPG_COUNT = 377110
EXPECTED_JPG_BYTES = 612235462201
REPORT_SHA256 = '8c654ccfa6d94a45a234ab54cce4ae404b8d0597ad09ea7242a83df46575fbeb'
REPORT_TEXT_COUNT = 227835
JPG_RELATIVE = re.compile(r'files/p\d+/p\d+/s\d+/[A-Za-z0-9-]+\.jpg$')
HASH_LINE = re.compile(r'^([0-9a-fA-F]{64})\s+\*?(.+?)\s*$')
REQUIRED_METADATA = (
    'mimic-cxr-2.0.0-metadata.csv.gz',
    'mimic-cxr-2.0.0-split.csv.gz',
    'mimic-cxr-2.0.0-chexpert.csv.gz',
)


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def safe_relative_path(root, relative):
    relative = relative.replace('\\', '/')
    parts = PurePosixPath(relative).parts
    if (not parts or PurePosixPath(relative).is_absolute()
            or any(part in {'.', '..'} or ':' in part for part in parts)):
        raise ValueError('Unsafe path in official checksum manifest')
    path = Path(root).joinpath(*parts)
    # Metadata and sampled-file reads are few; canonicalize them to reject links
    # escaping the declared dataset without resolving all 377,110 image paths.
    if not path.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError('Checksum path escapes the declared dataset directory')
    return path


def jpg_inventory(folder):
    if not folder.is_dir():
        raise FileNotFoundError(f'Missing MIMIC JPG directory: {folder}')
    count = size = 0
    pending = [folder]
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                if entry.is_symlink():
                    raise ValueError('Symbolic links are not supported inside the verified JPG tree')
                if entry.is_dir(follow_symlinks=False):
                    pending.append(entry.path)
                elif entry.name.lower().endswith('.jpg'):
                    count += 1
                    size += entry.stat(follow_symlinks=False).st_size
    return {'jpg_count': count, 'jpg_bytes': size}


def verify(data_root, output_dir, sample_jpgs=32):
    """Write fail-closed worker receipts; return the detailed validation record."""
    if sample_jpgs < 1:
        raise ValueError('--sample-jpgs must be positive')
    data_root = Path(data_root).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    started = utc()
    result = {
        'status': 'verifying', 'started_utc': started, 'data_root': str(data_root),
        'failures': [], 'verification_scope': {
            'jpg_inventory': 'complete count and total bytes',
            'reports': 'pinned archive SHA256, complete ZIP member CRCs and report count',
            'metadata': 'all root CSV.gz files declared in the local official checksum manifest, SHA256 and gzip CRC',
            'jpg_content': 'seeded checksum sample; image decoding occurs in the subsequent cache stage',
            'checksum_manifest': 'local official SHA256SUMS.txt; digest recorded, no remote authentication attempted',
        },
    }
    status = {'status': 'verifying', 'started_utc': started, 'destination': str(data_root),
              'mode': 'offline_existing_files', 'note': 'No transfer or network access is performed.'}
    write_json(output_dir / 'status.json', status)
    write_json(output_dir / 'download_validation.json', result)
    try:
        inventory = jpg_inventory(data_root / 'files')
        result['jpg_inventory'] = {
            'actual_count': inventory['jpg_count'], 'expected_count': EXPECTED_JPG_COUNT,
            'actual_bytes': inventory['jpg_bytes'], 'expected_bytes': EXPECTED_JPG_BYTES,
            'count_matches': inventory['jpg_count'] == EXPECTED_JPG_COUNT,
            'bytes_match': inventory['jpg_bytes'] == EXPECTED_JPG_BYTES,
        }
        if inventory['jpg_count'] != EXPECTED_JPG_COUNT:
            result['failures'].append(f"Expected {EXPECTED_JPG_COUNT} JPGs; found {inventory['jpg_count']}")
        if inventory['jpg_bytes'] != EXPECTED_JPG_BYTES:
            result['failures'].append(f"Expected {EXPECTED_JPG_BYTES} JPG bytes; found {inventory['jpg_bytes']}")

        archive = data_root / 'mimic-cxr-reports.zip'
        archive_hash = sha256(archive)
        report = {'path': str(archive), 'bytes': archive.stat().st_size,
                  'expected_sha256': REPORT_SHA256, 'actual_sha256': archive_hash,
                  'sha256_matches': archive_hash == REPORT_SHA256}
        result['report_archive'] = report
        if not report['sha256_matches']:
            result['failures'].append('Report archive SHA256 does not match the recorded official archive')
        with zipfile.ZipFile(archive) as package:
            members = [member for member in package.infolist() if not member.is_dir()]
            report['text_report_count'] = sum(member.filename.endswith('.txt') for member in members)
            report['file_count'] = len(members)
            report['uncompressed_bytes'] = sum(member.file_size for member in members)
            report['first_bad_crc_member'] = package.testzip()
            report['all_zip_member_crcs_pass'] = report['first_bad_crc_member'] is None
        if not report['all_zip_member_crcs_pass']:
            result['failures'].append('Report archive has a corrupt ZIP member')
        if report['text_report_count'] != REPORT_TEXT_COUNT:
            result['failures'].append(f'Expected {REPORT_TEXT_COUNT} report text files')

        checksum_manifest = data_root / 'SHA256SUMS.txt'
        result['checksum_manifest_sha256'] = sha256(checksum_manifest)
        metadata, samples = {}, []
        jpg_count = 0
        rng = random.Random(42)
        with checksum_manifest.open(encoding='utf-8-sig') as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                match = HASH_LINE.fullmatch(line.strip())
                if match is None:
                    raise ValueError(f'Malformed official checksum manifest line {line_number}')
                expected, relative = match.groups()
                relative = relative.replace('\\', '/')
                # Reject unsafe declarations even if they will not be sampled.
                parts = PurePosixPath(relative).parts
                if (not parts or PurePosixPath(relative).is_absolute()
                        or any(part in {'.', '..'} or ':' in part for part in parts)):
                    raise ValueError('Unsafe path in official checksum manifest')
                if JPG_RELATIVE.fullmatch(relative):
                    jpg_count += 1
                    item = (relative, expected.lower())
                    if len(samples) < sample_jpgs:
                        samples.append(item)
                    else:
                        selected = rng.randrange(jpg_count)
                        if selected < sample_jpgs:
                            samples[selected] = item
                elif '/' not in relative and relative.endswith('.csv.gz'):
                    if relative in metadata:
                        raise ValueError(f'Duplicate metadata checksum: {relative}')
                    metadata[relative] = expected.lower()
        result['checksum_manifest_jpg_count'] = jpg_count
        if jpg_count != EXPECTED_JPG_COUNT:
            result['failures'].append('Official checksum manifest has an unexpected JPG count')
        missing = set(REQUIRED_METADATA) - set(metadata)
        if missing:
            raise ValueError('Official checksum manifest lacks required metadata: ' + ', '.join(sorted(missing)))
        result['metadata'] = []
        for relative, expected in sorted(metadata.items()):
            path = safe_relative_path(data_root, relative)
            actual = sha256(path)
            with gzip.open(path, 'rb') as handle:
                for _ in iter(lambda: handle.read(1024 * 1024), b''):
                    pass
            passed = actual == expected
            result['metadata'].append({'name': relative, 'expected_sha256': expected,
                                             'actual_sha256': actual, 'sha256_matches': passed,
                                             'gzip_crc_pass': True})
            if not passed:
                result['failures'].append('Metadata SHA256 mismatch: ' + relative)
        sample_results = []
        for relative, expected in sorted(samples):
            actual = sha256(safe_relative_path(data_root, relative))
            sample_results.append({'path': relative, 'expected_sha256': expected,
                                   'actual_sha256': actual, 'sha256_matches': actual == expected})
            if actual != expected:
                result['failures'].append('Sampled JPG SHA256 mismatch: ' + relative)
        result['jpg_hash_sample'] = {'seed': 42, 'sample_size': len(sample_results),
                                     'files': sample_results,
                                     'all_pass': all(item['sha256_matches'] for item in sample_results)}
    except Exception as error:
        result['failures'].append(f'{type(error).__name__}: {error}')
    result['status'] = 'failed' if result['failures'] else 'passed'
    result['finished_utc'] = utc()
    write_json(output_dir / 'download_validation.json', result)
    status.update(status='complete' if result['status'] == 'passed' else 'failed',
                  finished_utc=result['finished_utc'], failures=result['failures'])
    write_json(output_dir / 'status.json', status)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True,
                        help='MIMIC directory containing files/, reports ZIP, metadata and SHA256SUMS.txt.')
    parser.add_argument('--output-dir', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'work' / 'download_verification')
    parser.add_argument('--sample-jpgs', type=int, default=32)
    args = parser.parse_args(argv)
    result = verify(args.data_root, args.output_dir, args.sample_jpgs)
    print(json.dumps({'status': result['status'], 'failures': result['failures'],
                      'receipt': str(args.output_dir / 'download_validation.json')}, indent=2))
    return 0 if result['status'] == 'passed' else 1


if __name__ == '__main__':
    sys.exit(main())
