"""Audit saved predictions and produce the full project comparison artifacts.

No model is fitted here. Conventional comparator selection uses MIMIC validation
only. Confidence intervals describe test-sampling uncertainty, not seed variance.
"""
import runtime
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

from vlm_data import LABELS

VISION = ['resnet50', 'densenet121', 'convnext_tiny', 'vit', 'swin_t']
FRACTIONS = [.01, .1, 1.]
PANELS = [('mimic', 'validate'), ('mimic', 'test'), ('chexpert', 'test'), ('vindr', 'test')]
FOUR = [0, 1, 2, 4]

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')

def metric_values(y, logits):
    # Recomputed directly from sklearn, independently of the runner's wrappers.
    auc = [float(roc_auc_score(y[:, j], logits[:, j])) if len(np.unique(y[:, j])) == 2 else None for j in range(5)]
    ap = [float(average_precision_score(y[:, j], logits[:, j])) if y[:, j].sum() else None for j in range(5)]
    def mean(values):
        return float(np.mean(values)) if all(v is not None for v in values) else None
    return {'macro_auroc': mean(auc), 'macro_auprc': mean(ap),
            'supplemental_macro4_auroc': mean([auc[j] for j in FOUR]),
            'supplemental_macro4_auprc': mean([ap[j] for j in FOUR]),
            'per_label': [{'label': label, 'auroc': auc[j], 'auprc': ap[j]} for j, label in enumerate(LABELS)]}

def equal(a, b):
    return a is None and b is None or a is not None and b is not None and bool(np.isclose(a, b, rtol=1e-6, atol=1e-7))

def family(record, parent):
    method = record['method']
    if parent in ('vlm_original', 'vlm_continued'):
        tag = 'continued' if parent == 'vlm_continued' else 'original'
        if method.startswith('linear_probe'):
            return tag + '_probe', float(record.get('fraction', method.rsplit('_', 1)[-1]))
        return tag + '_' + method, 0.
    return method, float(record['fraction'])

def prediction_path(folder, record):
    if record.get('predictions_file'):
        return folder / record['predictions_file']
    return folder / ('predictions_' + record['dataset'] + '_' + record['split'] + '.npz')

def load_and_audit(frame, root, bootstrap):
    records, predictions, checks, per_label, subgroups = [], {}, [], [], []
    files = [root / name / 'results.json' for name in ['vlm_original', 'vlm_continued']]
    files += sorted((root / 'image_models').glob('*/*/results.json'))
    if len(files) != 20:
        raise ValueError(f'Expected 20 result files (18 image fits and two VLM suites), found {len(files)}')
    for file in files:
        if not (file.parent / 'completed.json').is_file():
            raise ValueError(f'Missing frozen-evaluation completion marker: {file.parent}')
        for record in read(file):
            name, fraction = family(record, file.parent.name)
            dataset, split = record['dataset'], record['split']
            key = (name, fraction, dataset, split)
            if key in predictions:
                raise ValueError(f'Duplicate result: {key}')
            path = prediction_path(file.parent, record)
            if record.get('predictions_sha256') and sha(path) != record['predictions_sha256']:
                raise ValueError(f'Prediction SHA mismatch: {path}')
            with np.load(path, allow_pickle=False) as data:
                indices, logits = data['row_index'].astype(int), data['logits'].astype(float)
                expected_indices = np.flatnonzero((frame.dataset.eq(dataset) & frame.split.eq(split)).to_numpy())
                if not np.array_equal(indices, expected_indices):
                    raise ValueError(f'Prediction cohort index mismatch: {key}')
                part = frame.iloc[indices].reset_index(drop=True)
                if not np.array_equal(data['image_id'].astype(str), part.image_id.astype(str).to_numpy()):
                    raise ValueError(f'Prediction image-ID mismatch: {key}')
                if str(data['manifest_sha256'].item()) != frame.attrs['manifest_sha256']:
                    raise ValueError(f'Prediction manifest mismatch: {key}')
            if logits.shape != (len(part), 5) or not np.isfinite(logits).all():
                raise ValueError(f'Nonfinite or malformed predictions: {key}')
            # Independent pandas grouping checks the production aggregation.
            score_columns = ['_score_' + str(j) for j in range(5)]
            scored = part.copy(); scored[score_columns] = logits
            grouped = scored.groupby(['dataset', 'patient_id', 'study_id'], sort=False, dropna=False)
            if (grouped[LABELS].nunique(dropna=False).to_numpy() > 1).any():
                raise ValueError('Inconsistent study targets in audit')
            unit = grouped.first().reset_index()
            scores = grouped[score_columns].mean().to_numpy()
            y = unit[LABELS].to_numpy(dtype=float)
            actual = metric_values(y, scores)
            for metric in ['macro_auroc', 'macro_auprc', 'supplemental_macro4_auroc', 'supplemental_macro4_auprc']:
                if not equal(actual[metric], record[metric]):
                    raise ValueError(f'Recomputed {metric} disagrees: {key}')
                ci = record[metric + '_ci95']
                if actual[metric] is None and (ci['low'] is not None or ci['high'] is not None):
                    raise ValueError('Undefined metric has a nonempty CI')
            if record['bootstrap_replicates'] != bootstrap:
                raise ValueError(f'Unexpected bootstrap count: {key}')
            if record['images'] != len(part) or record['studies'] != len(unit):
                raise ValueError(f'Result cohort size mismatch: {key}')
            reported = {item['label']: item for item in record['per_label']}
            common = dict(method=name, fraction=fraction, dataset=dataset, split=split)
            for item in actual['per_label']:
                old = reported[item['label']]
                for metric in ['auroc', 'auprc']:
                    if not equal(item[metric], old[metric]):
                        raise ValueError(f'Per-label recomputation mismatch: {key} {item["label"]}')
                per_label.append({**common, **{k: v for k, v in old.items() if not isinstance(v, dict)},
                                  **{metric + '_' + bound: old[metric + '_ci95'][bound]
                                     for metric in ['auroc', 'auprc'] for bound in ['low', 'high', 'valid_replicates']}})
            for subgroup, values in record.get('subgroups', {}).items():
                if 'macro_auroc' in values:
                    subgroups.append({**common, 'subgroup': subgroup,
                                      **{k: v for k, v in values.items() if not isinstance(v, (dict, list))}})
            flat = {**common, 'images': len(part), 'studies': len(unit),
                    'selected_epoch': record.get('selected_epoch'), 'results_file': str(file)}
            for metric in ['macro_auroc', 'macro_auprc', 'supplemental_macro4_auroc', 'supplemental_macro4_auprc']:
                flat[metric] = record[metric]
                flat[metric + '_low'] = record[metric + '_ci95']['low']
                flat[metric + '_high'] = record[metric + '_ci95']['high']
            records.append(flat)
            predictions[key] = (unit, y, scores)
            checks.append({'method': name, 'fraction': fraction, 'dataset': dataset, 'split': split,
                           'status': 'passed', 'predictions_sha256': sha(path), 'source_results_sha256': sha(file)})
    expected = {(method, fraction, dataset, split) for method in VISION + ['vlm_lora', 'original_probe', 'continued_probe']
                for fraction in FRACTIONS for dataset, split in PANELS}
    expected |= {(tag + '_zero_shot_' + prompt, 0., dataset, split)
                 for tag in ['original', 'continued'] for prompt in ['primary', 'wording_sensitivity'] for dataset, split in PANELS}
    if set(predictions) != expected:
        raise ValueError(f'Experiment matrix incomplete; missing={expected-set(predictions)}, extra={set(predictions)-expected}')
    return pd.DataFrame(records), predictions, checks, pd.DataFrame(per_label), pd.DataFrame(subgroups)

def paired_comparisons(table, predictions, bootstraps):
    rows = []
    for fraction in FRACTIONS:
        selection = table[(table.fraction == fraction) & table.method.isin(VISION) & table.dataset.eq('mimic') & table.split.eq('validate')]
        baseline = selection.sort_values(['macro_auroc', 'method'], ascending=[False, True]).iloc[0].method
        for dataset in ['mimic', 'chexpert', 'vindr']:
            base_unit, y, base = predictions[(baseline, fraction, dataset, 'test')]
            cluster = base_unit['study_id' if dataset == 'vindr' else 'patient_id'].astype(str).to_numpy()
            _, inverse = np.unique(cluster, return_inverse=True)
            members = [np.flatnonzero(inverse == j) for j in range(inverse.max()+1)]
            for vlm in ['original_probe', 'vlm_lora', 'continued_probe']:
                unit, other_y, other = predictions[(vlm, fraction, dataset, 'test')]
                keys = ['dataset', 'patient_id', 'study_id']
                if not unit[keys].equals(base_unit[keys]) or not np.array_equal(y, other_y):
                    raise ValueError('Paired comparison does not have identical ordered studies')
                metrics = ['supplemental_macro4_auroc'] if dataset == 'vindr' else ['macro_auroc', 'supplemental_macro4_auroc']
                base_point, other_point = metric_values(y, base), metric_values(y, other)
                values = {metric: [] for metric in metrics}
                rng = np.random.default_rng(42)
                for _ in range(bootstraps):
                    indices = np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])
                    bm, om = metric_values(y[indices], base[indices]), metric_values(y[indices], other[indices])
                    for metric in metrics:
                        if bm[metric] is not None and om[metric] is not None:
                            values[metric].append(om[metric] - bm[metric])
                for metric in metrics:
                    interval = np.percentile(values[metric], [2.5, 97.5]) if values[metric] else [None, None]
                    rows.append({'fraction': fraction, 'dataset': dataset, 'baseline': baseline,
                                 'vlm': vlm, 'metric': metric, 'delta_vlm_minus_baseline': other_point[metric] - base_point[metric],
                                 'low': interval[0], 'high': interval[1], 'valid_replicates': len(values[metric]),
                                 'requested_replicates': bootstraps, 'selection': 'highest MIMIC validation five-label macro AUROC among five conventional models',
                                 'multiplicity': 'unadjusted exploratory intervals; one optimization seed'})
                print(f'Paired comparison {fraction:g} {dataset} {vlm} vs {baseline}', flush=True)
    return pd.DataFrame(rows)

def plot_results(table, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = dict(zip(VISION + ['vlm_lora', 'original_probe', 'continued_probe'], plt.get_cmap('tab10').colors))
    for metric in ['macro_auroc', 'macro_auprc', 'supplemental_macro4_auroc', 'supplemental_macro4_auprc']:
        fig, axes = plt.subplots(1, 3, figsize=(17, 5), sharey=True)
        for ax, dataset in zip(axes, ['mimic', 'chexpert', 'vindr']):
            panel = table[table.dataset.eq(dataset) & table.split.eq('test')]
            for method, group in panel[panel.fraction > 0].groupby('method'):
                group = group.sort_values('fraction')
                valid = group[metric].notna()
                if not valid.any(): continue
                group = group.loc[valid]
                ax.plot(100*group.fraction, group[metric], marker='o', label=method, color=colors[method])
                ax.fill_between(100*group.fraction.to_numpy(), group[metric+'_low'].to_numpy(), group[metric+'_high'].to_numpy(), alpha=.09, color=colors[method])
            for tag, style in [('original', '--'), ('continued', ':')]:
                zero = panel[panel.method.eq(tag+'_zero_shot_primary')]
                if len(zero) and pd.notna(zero.iloc[0][metric]):
                    ax.axhline(zero.iloc[0][metric], linestyle=style, color='black', label=tag+' zero-shot')
            if not panel[metric].notna().any():
                ax.text(.5, .5, 'Five-label macro undefined:\nno edema-positive test cases', transform=ax.transAxes, ha='center')
            ax.set_title(dataset + ' test'); ax.set_xscale('log'); ax.set_xticks([1,10,100], ['1','10','100'])
            ax.set_xlabel('% of official MIMIC training patients'); ax.grid(alpha=.2)
        axes[0].set_ylabel(metric.replace('_', ' ')); handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=5, fontsize=8)
        fig.suptitle('Full patient subsets; frozen test evaluation; shaded patient-bootstrap 95% CIs')
        fig.tight_layout(rect=(0,.12,1,.95)); fig.savefig(out/(metric+'_label_efficiency.png'), dpi=180); plt.close(fig)

def plot_training(root, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    histories, evidence = [], []
    for path in sorted((root/'image_models').glob('*/*/training_history.csv')):
        config = read(path.parent/'protocol.json'); history = pd.read_csv(path)
        histories.append((config['method'], float(config['arguments']['fraction']), history, config['selected_epoch']))
        evidence.append({'method': config['method'], 'fraction': float(config['arguments']['fraction']),
                         'selected_epoch': config['selected_epoch'], 'epochs_run': int(history.epoch.max()),
                         'epoch_limit': config['arguments']['epochs'], 'checkpoint_sha256': sha(path.parent/'best.pt')})
    for tag in ['original', 'continued']:
        folder = root/('vlm_'+tag); history = pd.read_csv(folder/'training_history.csv'); fits = read(folder/'fits.json')
        for fit in fits:
            fraction = float(fit['fraction']); part = history[history.fraction.eq(fraction)]
            histories.append((tag+'_probe', fraction, part, fit['selected_epoch']))
            evidence.append({'method': tag+'_probe', 'fraction': fraction, 'selected_epoch': fit['selected_epoch'],
                             'epochs_run': int(part.epoch.max()), 'epoch_limit': 100})
    if len(histories) != 24:
        raise ValueError(f'Expected 24 classifier training histories, found {len(histories)}')
    for method, fraction, history, chosen in histories:
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
        for ax, metric in zip(axes, ['training_loss','validation_loss','validation_macro_auroc']):
            if metric not in history or not np.isfinite(history[metric].to_numpy()).all():
                raise ValueError(f'Missing/nonfinite training evidence: {method} {metric}')
            ax.plot(history.epoch, history[metric]); ax.axvline(chosen, linestyle='--', color='gray')
            ax.set_title(metric.replace('_', ' ')); ax.set_xlabel('Epoch')
        fig.suptitle(f'{method} — {fraction*100:g}% — selected epoch {chosen}')
        fig.tight_layout(); fig.savefig(out/f'training_{method}_{fraction:g}.png', dpi=160); plt.close(fig)
    contrast = root/'contrastive_continuation'; history = pd.read_csv(contrast/'history.csv')
    complete = read(contrast/'completed.json')
    # Field names below are checked against the contrastive producer contract.
    candidates = [['train_loss','training_loss'], ['val_loss','validation_loss'], ['validation_macro_auroc','validation_zero_shot_macro_auroc','zero_shot_macro_auroc']]
    columns = [next((col for col in options if col in history), None) for options in candidates]
    if any(col is None for col in columns):
        raise ValueError('Contrastive history lacks required loss/AUROC evidence: '+str(history.columns.tolist()))
    fig, axes = plt.subplots(1,3,figsize=(13,3.8))
    for ax, col in zip(axes, columns):
        if not np.isfinite(history[col].to_numpy()).all(): raise ValueError('Nonfinite contrastive trajectory')
        ax.plot(history.epoch, history[col]); ax.axvline(complete['selected_epoch'], color='gray', linestyle='--'); ax.set_title(col); ax.set_xlabel('Epoch')
    fig.suptitle('Image/text LoRA continuation — selection by validation InfoNCE')
    fig.tight_layout(); fig.savefig(out/'training_contrastive_continuation.png', dpi=160); plt.close(fig)
    evidence.append({'method':'contrastive_continuation','fraction':None,'selected_epoch':complete['selected_epoch'],
                     'epochs_run':int(history.epoch.max()),'epoch_limit':3,'checkpoint_sha256':sha(contrast/'best.pt')})
    return evidence

def report(table, paired, evidence, root, out, bootstrap=1000):
    lines = ['FULL PROJECT EXPERIMENT REPORT', '',
             'Model matrix: ResNet50, DenseNet121, ConvNeXt-Tiny, ViT-B/16, Swin-T, BiomedCLIP visual LoRA, original/continued frozen probes at 1/10/100% official-training patients; original/continued zero-shot and wording sensitivity. 25 trained fits.',
             'All choices were frozen before this full-run external evaluation. Historical exploratory evaluations used these same external cohorts; this is not a pristine prospective external validation.',
             'Image/probe checkpoints maximize MIMIC validation study AUROC. The contrastive checkpoint minimizes validation InfoNCE; learned temperature and image/text adapters are restored for downstream inference.',
             'Shared RGB224 geometry and named five-label U-zero targets; official MIMIC patient splits; mean image-logit aggregation within studies. The report archive contains actual MIMIC reports. Training reports whose normalized text duplicates validation text are excluded from contrastive fitting.', '',
             'Metric interpretation: AUROC measures ranking discrimination. Average precision (reported as AUPRC) complements it under class imbalance and depends on disease prevalence. Precision/recall/F1/Brier use an uncalibrated logit-zero threshold and are descriptive.',
             'VinDr has zero edema-positive test examples. Five-label macro AUROC/AP is undefined, not silently averaged over four labels. The separate fixed-four supplement excludes edema in every dataset.',
             f'95% intervals use {bootstrap} resamples of patients where known, or VinDr images where patient IDs are unavailable. One training seed; intervals omit optimization variability. Principal delta intervals are paired, exploratory, and unadjusted for multiple comparisons.', '',
             'TEST RESULTS (five-label primary; fixed-four explicitly supplementary)',
             table[table.split.eq('test')][['method','fraction','dataset','macro_auroc','macro_auprc','supplemental_macro4_auroc']].to_string(index=False), '',
             'PRINCIPAL COMPARISONS: VLM minus conventional model selected only by MIMIC validation AUROC at the same fraction.']
    for _, row in paired.iterrows():
        low, high = row.low, row.high
        if row.valid_replicates == 0 or pd.isna(low) or pd.isna(high):
            lines.append(f'{row.dataset}, {row.fraction*100:g}%, {row.vlm} vs {row.baseline}, {row.metric}: interval unavailable; no valid bootstrap replicates.')
            continue
        interpretation = 'higher discrimination supported by this interval' if low > 0 else 'lower discrimination supported by this interval' if high < 0 else 'interval includes no difference'
        lines.append(f"{row.dataset}, {row.fraction*100:g}%, {row.vlm} vs {row.baseline}, {row.metric}: delta {row.delta_vlm_minus_baseline:+.4f} [{low:+.4f}, {high:+.4f}]; {interpretation}.")
    lines += ['', 'SENSITIVITY AND ERRORS',
              'Both prespecified positive/negative prompt wordings are included in metrics_summary.csv; neither was chosen using test labels. Available AP/PA/mixed-study strata are in subgroup_metrics.csv. Age/sex are reported only if present in source metadata; missing demographics are not inferred.',
              'Cross-hospital differences mix acquisition/view, population/prevalence and annotation changes. Lower external scores alone do not establish the causal source of shift.',
              'Gradient×input explanation sheets cover TP/FP/FN and external-site errors across model families. They show input sensitivity, not causal reasoning or validated lesion localization. Clinical plausibility requires inspecting the maps with appropriate expertise; no automated clinical plausibility claim is made.', '',
              'TRAINING EVIDENCE', pd.DataFrame(evidence).to_string(index=False),
              'A selected final epoch or exhausted budget does not establish convergence; inspect the saved loss/AUROC trajectories. All results are conditional on these fixed optimizer/epoch budgets, without architecture-specific tuning.', '',
              'VERIFICATION SCOPE',
              'The download supervisor checks the complete JPG object count and byte total, complete report SHA256/ZIP CRC, metadata hashes and a deterministic JPG hash sample. The RGB cache then decodes every retained frontal image/DICOM and binds row mapping/source manifest with checksums. This is not a claim that every raw lateral JPG was individually SHA256 checked.',
              'Saved prediction indices, IDs, manifest SHA, cohort sizes, five-label/four-label point metrics and all 112 result panels were independently checked before this report was marked complete.', '',
              'Sources: https://physionet.org/content/mimic-cxr-jpg/2.1.0/ ; https://physionet.org/content/mimic-cxr/2.1.0/ ; https://github.com/rajpurkarlab/BenchMD ; https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224 ; https://www.nature.com/articles/s41597-022-01498-w']
    (out/'EXPERIMENT_REPORT.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--results-root', required=True, type=Path)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--bootstrap', type=int, default=1000)
    args = parser.parse_args(); root=args.results_root; out=root/'analysis'; out.mkdir(parents=True, exist_ok=True)
    plan = read(args.plan)
    if plan['trainable_fits'] != 25: raise ValueError('Unexpected scientific plan')
    frame=pd.read_csv(args.manifest, dtype={'patient_id':str,'study_id':str,'image_id':str}).fillna('')
    frame.attrs['manifest_sha256']=sha(args.manifest)
    table, predictions, checks, labels, subgroups = load_and_audit(frame, root, args.bootstrap)
    table.to_csv(out/'metrics_summary.csv',index=False); labels.to_csv(out/'per_label_metrics_ci.csv',index=False); subgroups.to_csv(out/'subgroup_metrics.csv',index=False)
    save(out/'prediction_audit.json', {'status':'passed','panels':len(checks),'checks':checks})
    plot_results(table, out); evidence=plot_training(root,out)
    paired=paired_comparisons(table,predictions,args.bootstrap); paired.to_csv(out/'paired_principal_comparisons.csv',index=False)
    report(table,paired,evidence,root,out,args.bootstrap)
    save(out/'completed.json',{'status':'complete','result_panels':len(checks),'trained_fits':len(evidence),
         'manifest_sha256':sha(args.manifest),'plan_sha256':sha(args.plan),'report_sha256':sha(out/'EXPERIMENT_REPORT.txt')})
    print('Full results independently audited and report written: '+str(out),flush=True)

if __name__=='__main__':
    main()
