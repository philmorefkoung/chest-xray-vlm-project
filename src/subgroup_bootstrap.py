"""Reproduce exploratory Table 5 intervals from frozen predictions, without fitting.

Defaults preserve the original 1,000-replicate, seed-42 analysis: AP-only and
PA-only MIMIC studies (patient clusters), then VinDr sex F/M/O and age <60/>=60
images. Models share draws within a stratum; no paired comparison between strata
is performed. Output contains aggregate statistics and artifact hashes only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PureWindowsPath
import re

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from vlm_data import LABELS
from vlm_metrics import StudyAggregator, age_in_years

ROOT = Path(__file__).resolve().parents[1]
METHODS = ('densenet121', 'continued_probe')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def required_file(path, description):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Missing {description}: {path}. Supply the matching manifest and completed frozen evaluation outputs; no training is run by this command.')
    return path


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def weighted_metrics(y, scores, weights):
    """Tie-aware AUROC/AP, exactly equivalent to repeating rows by their weights."""
    y, scores, weights = np.asarray(y, dtype=float), np.asarray(scores, dtype=float), np.asarray(weights, dtype=float)
    if (y.ndim != 2 or not len(y) or not y.shape[1] or y.shape != scores.shape
            or weights.ndim != 2 or weights.shape[1] != len(y)):
        raise ValueError('Expected nonempty matching N-by-label arrays and replicate-by-N weights')
    if (not np.isin(y, [0, 1]).all() or not np.isfinite(scores).all()
            or not np.isfinite(weights).all() or (weights < 0).any()):
        raise ValueError('Metrics require binary labels, finite scores, and finite nonnegative weights')
    aucs, aps = [], []
    for j in range(y.shape[1]):
        order = np.argsort(scores[:, j], kind='stable')
        starts = np.r_[0, np.flatnonzero(np.diff(scores[order, j])) + 1]
        pos = np.add.reduceat(weights[:, order] * y[order, j], starts, axis=1)
        neg = np.add.reduceat(weights[:, order] * (1 - y[order, j]), starts, axis=1)
        p, n = pos.sum(axis=1), neg.sum(axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            auc = (pos * (np.cumsum(neg, axis=1) - 0.5 * neg)).sum(axis=1) / (p * n)
            rp, rn = pos[:, ::-1], neg[:, ::-1]
            cp, cn = np.cumsum(rp, axis=1), np.cumsum(rn, axis=1)
            precision = np.divide(cp, cp + cn, out=np.zeros_like(cp), where=(cp + cn) > 0)
            ap = (rp * precision).sum(axis=1) / p
        aucs.append(auc)
        aps.append(ap)
    return np.stack(aucs, axis=1), np.stack(aps, axis=1)


def cluster_bootstrap_weights(clusters, bootstrap=1000, seed=42):
    """Keep all studies of a sampled patient together; restart RNG per stratum."""
    if bootstrap < 1 or seed < 0:
        raise ValueError('Require --bootstrap >= 1 and --seed >= 0')
    ids, inverse = np.unique(np.asarray(clusters).astype(str), return_inverse=True)
    if not len(ids):
        raise ValueError('Cannot bootstrap an empty subgroup')
    rng = np.random.default_rng(seed)
    # Preserve the original draw shape/order, including the seed reset per group.
    draws = rng.integers(0, len(ids), size=(bootstrap, len(ids)))
    cluster_weights = np.stack([np.bincount(row, minlength=len(ids)) for row in draws])
    return cluster_weights[:, inverse].astype(float), len(ids)


def interval(values):
    values = np.asarray(values)
    valid = values[np.isfinite(values)]
    low, high = np.percentile(valid, [2.5, 97.5]) if len(valid) else [None, None]
    return dict(low=low, high=high, valid_replicates=len(valid), invalid_replicates=len(values) - len(valid))


def sane(value):
    if isinstance(value, dict):
        return {key: sane(item) for key, item in value.items()}
    if isinstance(value, list):
        return [sane(item) for item in value]
    if isinstance(value, np.generic):
        return sane(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def load_manifest(path):
    path = required_file(path, 'cached manifest CSV')
    frame = pd.read_csv(path, dtype={name: str for name in ('patient_id', 'study_id', 'image_id', 'age', 'sex')}, low_memory=False)
    required = {'dataset', 'split', 'patient_id', 'study_id', 'image_id', 'view', 'age', 'sex', *LABELS}
    if missing := required - set(frame):
        raise ValueError('Manifest lacks columns required for Table 5: ' + ', '.join(sorted(missing)))
    if (frame[['dataset', 'split', 'patient_id', 'study_id', 'image_id']].isna().any().any()
            or frame.duplicated(['dataset', 'image_id']).any() or not frame[LABELS].isin([0, 1]).all().all()):
        raise ValueError('Manifest has missing identities, duplicate images, or nonbinary target labels')
    frame.attrs['manifest_sha256'] = sha(path)
    return frame


def load_prediction_panel(frame, results_root, method, dataset):
    """Require exact hash, cohort order, image identity, and study alignment."""
    relative = Path('image_models/densenet121/fraction_1') if method == 'densenet121' else Path('vlm_continued')
    folder = Path(results_root) / relative
    result_path = required_file(folder / 'results.json', f'{method} frozen results JSON')
    completion = read(required_file(folder / 'completed.json', f'{method} evaluation completion marker'))
    if completion.get('complete') is not True and completion.get('status') not in ('complete', 'completed'):
        raise ValueError(f'{method} frozen evaluation is not marked complete')
    candidates = [record for record in read(result_path) if record.get('dataset') == dataset
                  and record.get('split') == 'test' and record.get('fraction') == 1]
    if len(candidates) != 1:
        raise ValueError(f'Expected exactly one {method} 100%-label {dataset}/test result')
    record = candidates[0]
    expected_method = 'densenet121' if method == 'densenet121' else 'linear_probe_1'
    if record.get('method') != expected_method:
        raise ValueError(f'Wrong model identity in {method} result record')
    filename = record.get('predictions_file', f'predictions_{dataset}_test.npz')
    local = Path(filename)
    if (local.is_absolute() or PureWindowsPath(filename).drive or '..' in local.parts
            or not (folder / local).resolve().is_relative_to(folder.resolve())):
        raise ValueError('Prediction filename must stay inside its frozen result directory')
    prediction = required_file(folder / local, f'{method} {dataset} saved prediction NPZ')
    expected_hash = record.get('predictions_sha256')
    if not isinstance(expected_hash, str) or re.fullmatch(r'[0-9a-f]{64}', expected_hash) is None:
        raise ValueError('Frozen result record lacks a valid predictions_sha256; regenerate frozen evaluation provenance')
    prediction_hash = sha(prediction)
    if prediction_hash != expected_hash:
        raise ValueError(f'Prediction SHA256 mismatch for {method} {dataset}')
    expected_indices = np.flatnonzero((frame.dataset.eq(dataset) & frame.split.eq('test')).to_numpy())
    if not len(expected_indices):
        raise ValueError(f'Manifest contains no {dataset}/test images')
    with np.load(prediction, allow_pickle=False) as data:
        if missing := {'row_index', 'image_id', 'manifest_sha256', 'logits'} - set(data.files):
            raise ValueError('Saved predictions lack linkage fields: ' + ', '.join(sorted(missing)))
        indices = data['row_index']
        if (not np.issubdtype(indices.dtype, np.integer) or indices.ndim != 1
                or not np.array_equal(indices, expected_indices)):
            raise ValueError(f'Prediction cohort row_index mismatch for {method} {dataset}')
        part = frame.iloc[indices].reset_index(drop=True)
        if not np.array_equal(data['image_id'].astype(str), part.image_id.to_numpy()):
            raise ValueError(f'Prediction image_id mismatch for {method} {dataset}')
        if data['manifest_sha256'].shape != () or str(data['manifest_sha256'].item()) != frame.attrs['manifest_sha256']:
            raise ValueError(f'Prediction manifest SHA256 mismatch for {method} {dataset}')
        logits = data['logits'].astype(float)
    if logits.shape != (len(part), len(LABELS)) or not np.isfinite(logits).all():
        raise ValueError(f'Nonfinite or malformed prediction logits for {method} {dataset}')
    aggregation = StudyAggregator(part)
    unit, score = aggregation.metadata, aggregation.aggregate(logits)
    if len(part) != record.get('images') or len(unit) != record.get('studies'):
        raise ValueError(f'Saved result image/study counts do not match {method} {dataset} predictions')
    if dataset == 'vindr' and ((unit.n_images != 1).any() or unit.study_id.duplicated().any()):
        raise ValueError('VinDr Table 5 requires one unique image per study/image cluster')
    # Fixed artifact roles and hashes avoid exporting input paths or identifiers.
    provenance = dict(method=method, dataset=dataset, prediction_role=f'{method}/{dataset}/test',
                      predictions_sha256=prediction_hash, results_sha256=sha(result_path))
    return unit, score, record, provenance


def independent_check(y, scores, weights, aucs, aps, point_auc, point_ap):
    """Verify points and up to ten repeated-row replicates against sklearn."""
    checks = 0
    for rep in [-1, *range(min(10, len(weights)))]:
        w = np.ones(len(y), dtype=int) if rep < 0 else weights[rep].astype(int)
        ix = np.repeat(np.arange(len(y)), w)
        for j in range(y.shape[1]):
            auc = roc_auc_score(y[ix, j], scores[ix, j]) if len(np.unique(y[ix, j])) == 2 else np.nan
            ap = average_precision_score(y[ix, j], scores[ix, j]) if y[ix, j].sum() else np.nan
            expected_auc = point_auc[0, j] if rep < 0 else aucs[rep, j]
            expected_ap = point_ap[0, j] if rep < 0 else aps[rep, j]
            if not (np.isclose(auc, expected_auc, rtol=0, atol=1e-12, equal_nan=True)
                    and np.isclose(ap, expected_ap, rtol=0, atol=1e-12, equal_nan=True)):
                raise ValueError('Weighted bootstrap disagrees with independent repeated-row sklearn metrics')
            checks += 2
    return checks


def analyze(manifest, results_root, bootstrap=1000, seed=42):
    if bootstrap < 1 or seed < 0:
        raise ValueError('Require --bootstrap >= 1 and --seed >= 0')
    frame = load_manifest(manifest)
    records, deltas, provenance, checks = [], [], [], 0
    for dataset in ['mimic', 'vindr']:
        loaded = {}
        for method in METHODS:
            unit, score, record, source = load_prediction_panel(frame, results_root, method, dataset)
            loaded[method] = (unit, score, record)
            provenance.append(source)
        unit = loaded['densenet121'][0]
        identity_columns = ['patient_id', 'study_id', *LABELS]
        if not unit[identity_columns].equals(loaded['continued_probe'][0][identity_columns]):
            raise ValueError('Models do not have identical study identities/labels for paired subgroup analysis')
        if dataset == 'mimic':
            groups = {'view=AP': unit.view.eq('AP').to_numpy(), 'view=PA': unit.view.eq('PA').to_numpy()}
            columns = list(range(5))
        else:
            if unit.Edema.sum() != 0:
                raise ValueError('The fixed Table 5 VinDr supplement assumes zero edema-positive test images')
            ages = age_in_years(unit)
            groups = {**{'sex=' + value: unit.sex.eq(value).to_numpy() for value in ['F', 'M', 'O']},
                      'age<60': (ages.notna() & ages.lt(60)).to_numpy(),
                      'age>=60': (ages.notna() & ages.ge(60)).to_numpy()}
            columns = [0, 1, 2, 4]
        for group, mask in groups.items():
            sub = unit.loc[mask].reset_index(drop=True)
            if not len(sub):
                raise ValueError(f'No usable rows for {dataset} {group}; provide the full manifest with projection/sex/year-valued age metadata')
            y = sub[LABELS].to_numpy(float)[:, columns]
            cluster = sub['patient_id' if dataset == 'mimic' else 'study_id'].astype(str).to_numpy()
            weights, cluster_count = cluster_bootstrap_weights(cluster, bootstrap, seed)
            samples, points = {}, {}
            for method, (_, all_score, reported) in loaded.items():
                scores = all_score[mask][:, columns]
                aucs, aps = weighted_metrics(y, scores, weights)
                pa, pp = weighted_metrics(y, scores, np.ones((1, len(y))))
                checks += independent_check(y, scores, weights, aucs, aps, pa, pp)
                # Strict arithmetic means preserve undefined labels/replicates.
                macro_auc, macro_ap = aucs.mean(axis=1), aps.mean(axis=1)
                point_auc, point_ap = float(pa.mean()), float(pp.mean())
                if group in reported.get('subgroups', {}):
                    key = 'macro_auroc' if dataset == 'mimic' else 'supplemental_macro4_auroc'
                    expected = reported['subgroups'][group][key]
                    if not np.isclose(point_auc, np.nan if expected is None else expected, rtol=0, atol=1e-10, equal_nan=True):
                        raise ValueError(f'Recomputed subgroup point estimate differs from saved {method} {dataset} {group}')
                per_label = [dict(label=LABELS[col], positives=int(y[:, j].sum()), n=len(y),
                    auroc=float(pa[0, j]), average_precision=float(pp[0, j]), auroc_ci95=interval(aucs[:, j]),
                    average_precision_ci95=interval(aps[:, j])) for j, col in enumerate(columns)]
                records.append(dict(method=method, fraction=1., dataset=dataset, subgroup=group,
                    studies_or_images=len(y), source_images=int(sub.n_images.sum()), bootstrap_clusters=cluster_count,
                    bootstrap_unit='patient' if dataset == 'mimic' else 'image', label_set=[LABELS[j] for j in columns],
                    positive_counts=y.sum(axis=0).astype(int).tolist(), macro_auroc=point_auc,
                    macro_auroc_ci95=interval(macro_auc), macro_average_precision=point_ap,
                    macro_average_precision_ci95=interval(macro_ap), per_label=per_label))
                samples[method], points[method] = (macro_auc, macro_ap), (point_auc, point_ap)
            for j, metric in enumerate(['macro_auroc', 'macro_average_precision']):
                deltas.append(dict(dataset=dataset, subgroup=group, metric=metric,
                    comparison='continued_probe minus densenet121',
                    point=points['continued_probe'][j] - points['densenet121'][j],
                    ci95=interval(samples['continued_probe'][j] - samples['densenet121'][j])))
            print(f'{dataset} {group}: n={len(y)}, clusters={cluster_count}', flush=True)
    limitations = [
        'Posthoc exploratory descriptive analysis of fixed 100%-label models; no refitting, model selection, or multiplicity adjustment.',
        f'Percentile intervals use {bootstrap} seeded cluster resamples (seed {seed}); MIMIC clusters patients within each projection subgroup and VinDr clusters images.',
        'Models share identical draws within each subgroup; saved model differences are paired. No paired comparison between subgroups is performed.',
        'MIMIC uses strict five-label macro AUROC/AP; VinDr uses fixed four labels excluding edema, with zero positive edema in the full test cohort.',
        'Strict macro metrics require every included label to be defined. Nonfinite replicates are excluded, and valid/invalid counts are disclosed.',
        'VinDr year-valued DICOM ages ending Y are used; missing/malformed/other-unit ages are excluded. Recorded sex F/M/O is retained literally; missing sex is excluded.',
        'AP-only and PA-only MIMIC studies can contain multiple images. Mixed AP/PA studies are excluded. One patient can contribute studies to both strata.',
        'Subgroup differences are unadjusted for case mix, label prevalence, projection, disease severity, and correlated demographics; they are not causal fairness effects.',
        'Intervals quantify evaluation-sample uncertainty conditional on one trained model, not variation across optimization seeds or data curation.',
    ]
    return sane(dict(analysis='Posthoc exploratory subgroup confidence intervals from frozen predictions',
        replicates=bootstrap, seed=seed, manifest_sha256=frame.attrs['manifest_sha256'], provenance=provenance,
        independent_sklearn_assertions=checks, rows=records, paired_model_deltas=deltas, limitations=limitations))


def write_outputs(payload, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'subgroup_ci.json').write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    flat = []
    for record in payload['rows']:
        flat.append({key: value for key, value in record.items() if not isinstance(value, (dict, list))}
            | dict(labels=';'.join(record['label_set']), positive_counts=';'.join(map(str, record['positive_counts'])),
                   **{metric + '_' + key: record[metric + '_ci95'][key]
                      for metric in ['macro_auroc', 'macro_average_precision']
                      for key in ['low', 'high', 'valid_replicates', 'invalid_replicates']}))
    pd.DataFrame(flat).to_csv(output_dir / 'subgroup_ci.csv', index=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'work/full_project/image_cache/cached_manifest.csv')
    parser.add_argument('--results-root', type=Path, default=ROOT / 'runs/full_results')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'runs/table5_subgroups')
    parser.add_argument('--bootstrap', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args(argv)
    try:
        payload = analyze(args.manifest, args.results_root, args.bootstrap, args.seed)
        write_outputs(payload, args.output_dir)
    except (ValueError, FileNotFoundError, KeyError) as error:
        parser.exit(2, f'Error: {error}\n')
    print(json.dumps(dict(rows=len(payload['rows']), paired_differences=len(payload['paired_model_deltas']),
                          independent_sklearn_assertions=payload['independent_sklearn_assertions'])))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
