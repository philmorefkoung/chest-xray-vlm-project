"""Post-hoc gradient-times-input maps for frozen full-cohort classifiers.

Saved study-mean logits determine descriptive TP/FP/FN examples at logit zero.
The actual model then differentiates that study's mean logit with respect to
all its cached RGB224 images; one deterministic representative image is shown.
No parameter fitting, new downloads, or clinical plausibility claims occur.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path

import runtime
import numpy as np
import torch

from run_experiments import LABELS, PROMPTS, load_frame
from train_image_models import METHODS, restore_classifier, shared_transform, sha256, save_json
from explain_zeroshot import normalization_values

COHORTS = [('mimic', 'test'), ('chexpert', 'test'), ('vindr', 'test')]
OUTCOMES = ['TP', 'FP', 'FN']
SELECTION_VERSION = 'study-mean-zero-fixed-label-order-nearest-matching-image-v1'
MAX_CANDIDATES = 10


def binary_outcome(label, score):
    positive = float(score) >= 0.0
    return ('T' if positive == bool(label) else 'F') + ('P' if positive else 'N')


def select_study_candidates(panel_frame, logits, maximum=MAX_CANDIDATES):
    """Return bounded, deterministic candidates for each desired outcome.

    Class priority is the fixed assignment label order. Within each class,
    studies sort by patient/study identifiers. The representative image must
    share the study decision and be closest to its mean score (image-ID tie).
    """
    if logits.shape != (len(panel_frame), len(LABELS)) or not np.isfinite(logits).all():
        raise ValueError('Prediction rows/labels are misaligned or nonfinite')
    frame = panel_frame.reset_index(drop=True).copy()
    if '_row_index' not in frame or frame._row_index.duplicated().any():
        raise ValueError('Unique global manifest row indices are required')
    if not np.isin(frame[LABELS].to_numpy(), [0, 1]).all():
        raise ValueError('Explanation labels must be harmonized binary values')
    score_columns = [f'_score_{j}' for j in range(len(LABELS))]
    frame[score_columns] = logits
    keys = ['dataset', 'patient_id', 'study_id']
    grouped = frame.groupby(keys, sort=True)
    if grouped[LABELS].nunique().gt(1).any().any():
        raise ValueError('Reference labels disagree between images of the same study')
    means, labels = grouped[score_columns].mean(), grouped[LABELS].first()
    selected = {name: [] for name in OUTCOMES}
    for desired in OUTCOMES:
        for j, label in enumerate(LABELS):
            values, truth = means[score_columns[j]].to_numpy(), labels[label].to_numpy()
            prediction = values >= 0.0
            matching = ((truth == 1) & prediction if desired == 'TP' else
                        (truth == 0) & prediction if desired == 'FP' else (truth == 1) & ~prediction)
            for key in means.index[matching]:
                study = grouped.get_group(key).sort_values('image_id', kind='stable')
                study_logit = float(means.loc[key, score_columns[j]])
                same_decision = (study[score_columns[j]] >= 0) == (study_logit >= 0)
                representatives = study.loc[same_decision].copy()
                representatives['_distance'] = (representatives[score_columns[j]] - study_logit).abs()
                representative = representatives.sort_values(['_distance', 'image_id'], kind='stable').iloc[0]
                selected[desired].append({
                    'dataset': str(key[0]), 'split': str(study.iloc[0]['split']),
                    'patient_id': str(key[1]), 'study_id': str(key[2]),
                    'label': label, 'label_index': j, 'reference_label': int(labels.loc[key, label]),
                    'saved_study_outcome': desired, 'saved_study_logit': study_logit,
                    'representative_row_index': int(representative['_row_index']),
                    'representative_image_id': str(representative.image_id),
                    'saved_representative_logit': float(representative[score_columns[j]]),
                    'member_row_indices': study._row_index.astype(int).tolist(),
                    'member_image_ids': study.image_id.astype(str).tolist(),
                    'saved_member_logits': study[score_columns[j]].astype(float).tolist()})
                if len(selected[desired]) >= maximum:
                    break
            if len(selected[desired]) >= maximum:
                break
    return selected


def attribute_study(model, processed, label_index, representative_position):
    """Differentiate the selected class's mean study logit, retaining its 1/N factor."""
    image = processed.detach().to(dtype=torch.float32)
    image.requires_grad_(True)
    with torch.enable_grad(), torch.autocast(device_type=image.device.type, enabled=False):
        logits = model(image)
        if logits.ndim != 2 or logits.shape != (len(image), len(LABELS)):
            raise ValueError('Classifier must return image-by-five logits')
        score = logits[:, label_index].mean()
        gradient, = torch.autograd.grad(score, image, create_graph=False, retain_graph=False)
    if not torch.isfinite(logits).all() or not torch.isfinite(gradient).all():
        raise RuntimeError('Nonfinite explanation score or gradient')
    magnitude = (gradient[representative_position] * image[representative_position]).abs().sum(dim=0)
    return {'study_logit': float(score.detach().cpu()),
            'member_logits': logits[:, label_index].detach().cpu().float().numpy(),
            'magnitude': magnitude.detach().cpu().float().numpy(),
            'gradient_l2_norm': float(gradient[representative_position].norm().detach().cpu())}


class BinaryPromptClassifier(torch.nn.Module):
    def __init__(self, clip, differences, scale):
        super().__init__()
        self.clip = clip
        self.register_buffer('differences', torch.as_tensor(differences, dtype=torch.float32))
        self.scale = float(scale)

    def forward(self, images):
        return (self.clip.encode_image(images, normalize=True).float() @ self.differences.T) * self.scale


def load_predictions(fit, method, frame, manifest_hash, *, classifier=False, selected_epoch=None):
    results = json.loads((fit / 'results.json').read_text(encoding='utf-8'))
    if not isinstance(results, list):
        raise ValueError('Expected a list of completed metric panels in results.json')
    panels, sources = {}, []
    for dataset, split in COHORTS:
        matches = [row for row in results if row.get('dataset') == dataset and row.get('split') == split
                   and row.get('method') == method]
        if len(matches) != 1:
            raise ValueError(f'Missing or ambiguous saved result: {fit.name}/{method}/{dataset}/{split}')
        result = matches[0]
        name = f'predictions_{dataset}_{split}.npz' if classifier else f'predictions_{method}_{dataset}_{split}.npz'
        path = fit / name
        actual_hash = sha256(path)
        if actual_hash != result.get('predictions_sha256'):
            raise ValueError('Saved predictions checksum mismatch: ' + str(path))
        with np.load(path, allow_pickle=False) as saved:
            if str(saved['manifest_sha256'].item()) != manifest_hash:
                raise ValueError('Saved predictions reference a different manifest')
            indices = np.asarray(saved['row_index'])
            logits = np.asarray(saved['logits'], dtype=np.float32)
            image_ids = np.asarray(saved['image_id']).astype(str)
            if not np.issubdtype(indices.dtype, np.integer):
                raise ValueError('Prediction row indices must be integers')
            indices = indices.astype(np.int64)
            expected = np.flatnonzero((frame.dataset.eq(dataset) & frame.split.eq(split)).to_numpy())
            if not len(expected) or not np.array_equal(np.sort(indices), expected):
                raise ValueError('Saved prediction rows do not cover the complete specified test cohort')
            if not np.array_equal(frame.iloc[indices].image_id.astype(str).to_numpy(), image_ids):
                raise ValueError('Prediction image IDs differ from manifest row identities')
            if classifier and (int(saved['selected_epoch'].item()) != selected_epoch
                               or int(result['selected_epoch']) != selected_epoch):
                raise ValueError('Prediction checkpoint epoch differs from the selected model')
        if logits.shape != (len(indices), len(LABELS)) or not np.isfinite(logits).all():
            raise ValueError('Invalid saved image logits')
        panel = frame.iloc[indices].reset_index(drop=True).copy()
        panel['_row_index'] = indices
        panels[(dataset, split)] = (panel, logits)
        sources.append({'path': str(path.resolve()), 'sha256': actual_hash, 'images': len(indices)})
    return panels, sources


def render_contact_sheet(name, records, panels, unavailable, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 3, figsize=(15.5, 11.7), squeeze=False)
    lookup = {(row['dataset'], row['split'], row['saved_study_outcome']): (row, panel)
              for row, panel in zip(records, panels)}
    missing = {(row['dataset'], row['split'], row['outcome']): row['reason'] for row in unavailable}
    for r, (dataset, split) in enumerate(COHORTS):
        for c, outcome in enumerate(OUTCOMES):
            axis = axes[r, c]
            axis.axis('off')
            key = dataset, split, outcome
            if key not in lookup:
                axis.text(.5, .5, 'No displayed case\n' + missing.get(key, 'No eligible example'),
                          ha='center', va='center', wrap=True, fontsize=9)
                axis.set_title(f'{dataset} test — {outcome}', fontsize=10)
                continue
            record, panel = lookup[key]
            axis.imshow(panel)
            axis.set_title(f"{dataset} test — {outcome} — {record['label']}\n"
                           f"study logit {record['saved_study_logit']:.3f} saved / "
                           f"{record['recomputed_study_logit']:.3f} FP32\n"
                           f"reference {record['reference_label']}   study images {len(record['member_image_ids'])}",
                           fontsize=9)
            axis.text(.25, -.025, 'Cached RGB224 input', transform=axis.transAxes, ha='center', fontsize=8)
            axis.text(.76, -.025, '|gradient × input|', transform=axis.transAxes, ha='center', fontsize=8)
    fig.suptitle(name.replace('_', ' ') + ': frozen study-score sensitivity', fontsize=14)
    fig.text(.5, .016, 'Fixed uncalibrated threshold: logit 0. One image is shown from each study. '
             'Each map has its own color scale.\n'
             'Sensitivity maps do not establish causal importance, correct localization, or clinical plausibility.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=[0, .055, 1, .965])
    fig.savefig(path, dpi=170, facecolor='white')
    plt.close(fig)


def explain_one_model(name, model, transform, frame, predictions, output, provenance,
                      fingerprint, *, image_loader=None):
    """Injectable image loader/model allow an end-to-end synthetic-only check."""
    from image_cache import load_cached_image
    if image_loader is None:
        image_loader = load_cached_image
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    model = model.float().eval()
    model.requires_grad_(False)
    device = next(model.parameters(), torch.empty(0)).device
    mean, std = normalization_values(transform)
    records, displays, maps, unavailable, rejected = [], [], {}, [], []
    for dataset, split in COHORTS:
        panel_frame, logits = predictions[(dataset, split)]
        candidates = select_study_candidates(panel_frame, logits)
        for desired in OUTCOMES:
            accepted = False
            for candidate in candidates[desired]:
                indices = candidate['member_row_indices']
                representative = indices.index(candidate['representative_row_index'])
                images = [transform(image_loader(frame.iloc[index])) for index in indices]
                processed = torch.stack(images).to(device)
                result = attribute_study(model, processed, candidate['label_index'], representative)
                recomputed_outcome = binary_outcome(candidate['reference_label'], result['study_logit'])
                rep_logit = float(result['member_logits'][representative])
                upper = float(np.percentile(result['magnitude'], 99))
                if recomputed_outcome != desired or binary_outcome(candidate['reference_label'], rep_logit) != desired:
                    rejected.append({**candidate, 'reason': 'Saved and FP32 study/representative decisions differ',
                                     'recomputed_study_logit': result['study_logit'],
                                     'recomputed_representative_logit': rep_logit})
                    continue
                if upper <= 0.0 or result['gradient_l2_norm'] <= 0.0:
                    rejected.append({**candidate, 'reason': 'Zero attribution magnitude; no synthetic heatmap substituted'})
                    continue
                raw = processed[representative].detach().cpu().numpy().transpose(1, 2, 0)
                original = np.clip(raw * std[None, None, :] + mean[None, None, :], 0, 1)
                heat = np.clip(result['magnitude'] / upper, 0, 1)
                color = plt.get_cmap('inferno')(heat)[..., :3]
                alpha = .65 * heat[..., None]
                overlay = (1 - alpha) * original + alpha * color
                displays.append(np.concatenate([original, np.ones((original.shape[0], 4, 3)), overlay], axis=1))
                case_id = f'{dataset}_{desired}'
                maps[case_id] = result['magnitude']
                row = frame.iloc[candidate['representative_row_index']]
                record = {**candidate, 'case_id': case_id, 'model': name,
                          'representative_source_path': str(row.path),
                          'cache_path': str(row.get('cache_path', 'synthetic_fixture')),
                          'cache_index': int(row.get('cache_index', candidate['representative_row_index'])),
                          'view': str(row.get('view', '')), 'recomputed_study_logit': result['study_logit'],
                          'recomputed_representative_logit': rep_logit,
                          'recomputed_member_logits': result['member_logits'].astype(float).tolist(),
                          'max_member_logit_recomputation_difference': float(np.max(np.abs(
                              result['member_logits'] - np.asarray(candidate['saved_member_logits'])))),
                          'study_predicted_label': int(result['study_logit'] >= 0),
                          'cross_hospital_failure': dataset != 'mimic' and desired in {'FP', 'FN'},
                          'gradient_l2_norm': result['gradient_l2_norm'],
                          'attribution_99th_percentile': upper,
                          'normalization_mean': mean.astype(float).tolist(),
                          'normalization_std': std.astype(float).tolist()}
                records.append(record)
                accepted = True
                print(json.dumps({'model': name, 'case': case_id, 'label': candidate['label'],
                                  'study_images': len(indices), 'gradient_finite': True}), flush=True)
                break
            if not accepted:
                unavailable.append({'dataset': dataset, 'split': split, 'outcome': desired,
                                    'reason': ('No matching saved study-level case in the five labels' if not candidates[desired]
                                               else 'No nonzero, decision-consistent FP32 explanation among bounded candidates'),
                                    'candidates_checked': len(candidates[desired])})
    output.mkdir(parents=True, exist_ok=True)
    sheet, map_path, metadata_path = output / (name + '.png'), output / (name + '_maps.npz'), output / (name + '.json')
    render_contact_sheet(name, records, displays, unavailable, sheet)
    np.savez_compressed(map_path, **maps)
    metadata = {'schema_version': 1, 'status': 'complete', 'model': name, 'fingerprint': fingerprint,
                'provenance': provenance, 'cases': records, 'unavailable_cases': unavailable,
                'rejected_candidates': rejected, 'selection_version': SELECTION_VERSION,
                'fixed_class_priority': LABELS, 'maximum_candidates_per_outcome': MAX_CANDIDATES,
                'threshold': {'logit': 0.0, 'calibrated': False},
                'objective': 'Mean selected-class logit across every image in the saved study',
                'attribution': 'sum_RGB(abs(normalized_input * derivative(mean_study_logit)/derivative(input))) '
                               'for the representative image; retains the 1/N study averaging factor',
                'precision': 'FP32 model/input and gradients; evaluation mode; frozen parameters',
                'display': 'Undo native input normalization; independently scale each magnitude map by its '
                           '99th percentile and clip; inferno overlay alpha=0.65*scaled magnitude',
                'clinical_plausibility_assessed': False,
                'limitations': ['These post-hoc examples did not change models, thresholds or prompts.',
                                'Clinical plausibility requires independent manual review; none is asserted.',
                                'Gradient sensitivity is not causal evidence or validated lesion localization.',
                                'Independent display scales prevent absolute color comparisons across maps.',
                                'Reference labels differ in provenance and can be imperfect.',
                                'Saved inference can use BF16; FP32 recomputation differences are explicitly recorded.'],
                'contact_sheet': sheet.name, 'contact_sheet_sha256': sha256(sheet),
                'raw_maps': map_path.name, 'raw_maps_sha256': sha256(map_path)}
    save_json(metadata, metadata_path)
    return metadata


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--results-root', type=Path, required=True)
    parser.add_argument('--original-features', type=Path, required=True)
    parser.add_argument('--continued-features', type=Path, required=True)
    parser.add_argument('--contrastive-checkpoint', type=Path, required=True)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    # This stage consumes already-trained artifacts. Missing cached weights are
    # an explicit failure rather than permission for another model download.
    os.environ['HF_HUB_OFFLINE'] = '1'
    from image_cache import verify_cache_manifest
    from run_experiments import load_feature_cache
    frame = load_frame(args.manifest).reset_index(drop=True)
    verify_cache_manifest(frame)
    manifest_hash, script_hash = sha256(args.manifest), sha256(__file__)
    output = args.results_root / 'explanations'
    output.mkdir(parents=True, exist_ok=True)
    summaries = []
    specs = [(name, 'classifier', args.results_root / 'image_models' / name / 'fraction_1', None)
             for name in METHODS]
    specs += [('original_zero_shot', 'zero_shot', args.results_root / 'vlm_original', args.original_features),
              ('continued_zero_shot', 'zero_shot', args.results_root / 'vlm_continued', args.continued_features)]
    continued_hash = sha256(args.contrastive_checkpoint)
    for name, kind, fit, feature_path in specs:
        feature_data = None
        if kind == 'classifier':
            protocol = json.loads((fit / 'protocol.json').read_text(encoding='utf-8'))
            completed = json.loads((fit / 'completed.json').read_text(encoding='utf-8'))
            if (protocol['manifest_sha256'] != manifest_hash or protocol['arguments']['fraction'] != 1.0
                    or protocol['method'] != name):
                raise ValueError('Explanation requires the matching 100%-fraction fit: ' + name)
            if not protocol['cached_images'] or protocol['cohort']['is_partial_or_unverified']:
                raise ValueError('Explanation requires a completed full-cohort cached-image fit')
            checkpoint_hash = sha256(fit / 'best.pt')
            if completed['checkpoint_sha256'] != checkpoint_hash or completed['protocol_sha256'] != protocol['protocol_sha256']:
                raise ValueError('Selected classifier completion receipt mismatch')
            if completed.get('status') != 'completed' or completed['results_sha256'] != sha256(fit / 'results.json'):
                raise ValueError('Classifier evaluation is incomplete or its results changed')
            panels, sources = load_predictions(fit, name, frame, manifest_hash, classifier=True,
                                               selected_epoch=protocol['selected_epoch'])
            provenance = {'kind': kind, 'fit_directory': str(fit.resolve()),
                          'checkpoint_sha256': checkpoint_hash, 'selected_epoch': protocol['selected_epoch'],
                          'checkpoint_selection': protocol['checkpoint_selection'], 'model': protocol['model'],
                          'protocol_sha256': protocol['protocol_sha256'], 'prediction_sources': sources}
        else:
            feature_data, metadata = load_feature_cache(feature_path, args.manifest)
            protocol = json.loads((fit / 'protocol.json').read_text(encoding='utf-8'))
            completed = json.loads((fit / 'completed.json').read_text(encoding='utf-8'))
            if (protocol['manifest_sha256'] != manifest_hash
                    or protocol['feature_cache_fingerprint'] != metadata['fingerprint']
                    or not protocol['scope_guard']['complete']):
                raise ValueError('Zero-shot predictions do not belong to the matching full-cohort feature cache')
            if (not completed.get('complete') or completed['protocol_fingerprint'] != protocol['fingerprint']
                    or completed['files']['results.json'] != sha256(fit / 'results.json')):
                raise ValueError('Zero-shot evaluation is incomplete or its results changed')
            expected_checkpoint = continued_hash if name.startswith('continued') else None
            if metadata.get('checkpoint_sha256') != expected_checkpoint:
                raise ValueError('Feature cache continued-pretraining checkpoint mismatch')
            if metadata['prompts']['primary'] != [list(part) for part in PROMPTS['primary']]:
                raise ValueError('Primary prompt text differs from the frozen feature cache')
            panels, sources = load_predictions(fit, 'zero_shot_primary', frame, manifest_hash)
            provenance = {'kind': kind, 'feature_directory': str(feature_path.resolve()),
                          'feature_metadata_sha256': sha256(feature_path / 'metadata.json'),
                          'checkpoint_sha256': expected_checkpoint, 'model': metadata['model_provenance'],
                          'protocol_fingerprint': protocol['fingerprint'],
                          'prompts': metadata['prompts']['primary'], 'logit_scale': metadata['logit_scale'],
                          'prediction_sources': sources}
        provenance.update(manifest_sha256=manifest_hash, script_sha256=script_hash)
        current_fingerprint = fingerprint({'provenance': provenance, 'selection': SELECTION_VERSION})
        saved_path = output / (name + '.json')
        saved = json.loads(saved_path.read_text(encoding='utf-8')) if saved_path.is_file() else None
        reusable = (saved is not None and saved.get('fingerprint') == current_fingerprint
                    and (output / saved['contact_sheet']).is_file() and (output / saved['raw_maps']).is_file()
                    and sha256(output / saved['contact_sheet']) == saved['contact_sheet_sha256']
                    and sha256(output / saved['raw_maps']) == saved['raw_maps_sha256'])
        if reusable:
            report = saved
        else:
            if kind == 'classifier':
                model, transform, _ = restore_classifier(fit, args.device)
            else:
                checkpoint = str(args.contrastive_checkpoint) if name.startswith('continued') else None
                clip, native, _ = runtime.load_biomedclip(device=args.device, checkpoint=checkpoint)
                mean, std = normalization_values(native)
                transform = shared_transform(mean, std, cached=True)
                vectors = np.asarray(feature_data['primary'], dtype=np.float32)
                if vectors.shape != (2 * len(LABELS), 512):
                    raise ValueError('Unexpected primary prompt feature shape')
                model = BinaryPromptClassifier(clip, vectors[:5] - vectors[5:], metadata['logit_scale']).to(args.device)
            report = explain_one_model(name, model, transform, frame, panels, output, provenance, current_fingerprint)
            del model
            if kind == 'zero_shot':
                del clip
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        summaries.append({'model': name, 'cases': len(report['cases']),
                          'cross_hospital_failure_cases': sum(row['cross_hospital_failure'] for row in report['cases']),
                          'unavailable_cases': len(report['unavailable_cases']),
                          'metadata_file': saved_path.name, 'metadata_sha256': sha256(saved_path),
                          'contact_sheet': report['contact_sheet'], 'raw_maps': report['raw_maps'],
                          'fingerprint': current_fingerprint})
        save_json({'status': 'in_progress', 'manifest_sha256': manifest_hash, 'models': summaries}, output / 'index.json')
    completed = {'status': 'complete', 'completed_utc': datetime.now(timezone.utc).isoformat(),
                 'manifest_sha256': manifest_hash, 'models': summaries, 'model_count': len(summaries),
                 'total_cases': sum(row['cases'] for row in summaries),
                 'cross_hospital_failure_cases': sum(row['cross_hospital_failure_cases'] for row in summaries),
                 'clinical_plausibility_assessed': False,
                 'test_examples_used_only_after_frozen_model_selection': True}
    save_json(completed, output / 'index.json')
    save_json(completed, output / 'completed.json')
    print(f"Completed {completed['total_cases']} gradient maps for {len(summaries)} frozen models", flush=True)


if __name__ == '__main__':
    main()
