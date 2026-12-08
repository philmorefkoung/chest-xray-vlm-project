"""Gate the full experiment cohort on the completed download and official splits."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from vlm_data import require_complete_cohort

LABELS = ['Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema', 'Pleural Effusion']

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def prepare(manifest_dir, download_status, download_validation, output, receipt):
    status = json.loads(Path(download_status).read_text())
    verified = json.loads(Path(download_validation).read_text())
    if status.get('status') != 'complete' or verified.get('status') != 'passed':
        raise ValueError('Full experiments require completed, verified downloads.')
    inv = verified.get('jpg_inventory', {})
    if inv.get('actual_count') != 377110 or inv.get('actual_bytes') != 612235462201:
        raise ValueError('Verified JPG inventory does not match the official full release.')
    if not verified.get('report_archive', {}).get('sha256_matches'):
        raise ValueError('The real MIMIC report archive has not passed SHA256 verification.')
    directory = Path(manifest_dir)
    audit_path = directory / 'data_audit.json'
    audit = json.loads(audit_path.read_text())
    if audit.get('labels') != LABELS:
        raise ValueError('Unexpected target definitions/order.')
    mimic_audit = audit['datasets']['mimic']
    if any(mimic_audit['patient_split_overlap'].values()):
        raise ValueError('MIMIC patient leakage.')
    frames = []
    for name in ['mimic', 'chexpert', 'vindr']:
        if digest(directory / f'{name}_manifest.csv') != audit['datasets'][name]['manifest_sha256']:
            raise ValueError(f'Manifest does not match the source audit: {name}')
        f = pd.read_csv(directory / f'{name}_manifest.csv',
                        dtype={'patient_id': str, 'study_id': str, 'image_id': str})
        if not set(LABELS).issubset(f) or not f[LABELS].isin([0, 1]).all().all():
            raise ValueError(f'Invalid harmonized labels: {name}')
        if f.image_id.duplicated().any() or f.path.isna().any():
            raise ValueError(f'Duplicate image IDs or missing paths: {name}')
        if name != 'mimic' and set(f.split) != {'test'}:
            raise ValueError(f'External fitting data must not enter this cohort: {name}')
        frames.append(f)
    mimic, chexpert, vindr = frames
    for split, expected in mimic_audit['official_eligible_frontal']['by_split'].items():
        f = mimic[mimic.split.eq(split)]
        actual = {'images': len(f), 'patients': f.patient_id.nunique(), 'studies': f.study_id.nunique()}
        if any(actual[k] != expected[k] for k in actual):
            raise ValueError(f'Incomplete official MIMIC {split}: {actual} versus {expected}')
    if set(mimic.split) != {'train', 'validate', 'test'}:
        raise ValueError('All three official MIMIC partitions are required.')
    if len(chexpert) != 518 or chexpert.study_id.nunique() != 500 or len(vindr) != 3000:
        raise ValueError('Expected complete frontal external test cohorts are missing.')
    combined = pd.concat(frames, ignore_index=True)
    require_complete_cohort(combined, audit_path)
    if not combined.view.isin(['AP', 'PA', 'Frontal-unspecified']).all():
        raise ValueError('Only verified frontal images may enter the main cohort.')
    if not mimic.view.isin(['AP', 'PA']).all():
        raise ValueError('MIMIC main analysis requires explicit AP/PA views.')
    if not vindr.view.eq('PA').all():
        raise ValueError('Unexpected VinDr view metadata.')
    if not chexpert.view.isin(['AP', 'PA', 'Frontal-unspecified']).all():
        raise ValueError('Unexpected CheXpert frontal view metadata.')
    if combined.duplicated(['dataset', 'image_id']).any():
        raise ValueError('Duplicate dataset/image keys.')
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output, index=False)
    result = {
        'status': 'ready_for_cache', 'manifest_sha256': digest(output),
        'download_verification_passed': True, 'cohort_validation_passed': True,
        'all_required_paths_present': True,
        'image_decoding_status': 'Pending: the cache stage must decode every retained image.',
        'download_validation_sha256': digest(download_validation),
        'data_audit_sha256': digest(audit_path),
        'labels': LABELS, 'images': len(combined),
        'counts': {name: int(len(f)) for name, f in zip(['mimic', 'chexpert', 'vindr'], frames)},
        'vinDr_edema_positives': int(vindr.Edema.sum()),
        'vinDr_primary_macro_note': 'Five-label macro AUROC is undefined if Edema has no positive test examples; preserve per-label results and a separately named fixed four-label supplement.',
    }
    Path(receipt).write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    return result

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest-dir', required=True)
    p.add_argument('--download-status', required=True)
    p.add_argument('--download-validation', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--receipt', required=True)
    args = p.parse_args()
    print(json.dumps(prepare(args.manifest_dir, args.download_status, args.download_validation,
                             args.output, args.receipt), indent=2))

if __name__ == '__main__':
    main()
