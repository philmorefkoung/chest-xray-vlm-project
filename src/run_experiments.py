"""Staged medical-VLM feature extraction, frozen probes and final evaluation.

Full experiments require an official-metadata audit. Incomplete cohorts require
--allow-partial and are labeled pilots. Extraction resumes at the feature-row
level; --defer-external selects heads without computing test predictions.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import runtime
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from vlm_data import LABELS, CXRDataset, require_complete_cohort, training_patient_subset
from vlm_metrics import StudyAggregator, aggregate_study_logits, multilabel_metrics, age_in_years
from vlm_training import LinearProbe, masked_bce_with_logits

PROMPTS = {
    'primary': ([f'A chest x-ray showing {s.lower()}.' for s in LABELS],
                [f'A chest x-ray without {s.lower()}.' for s in LABELS]),
    'wording_sensitivity': ([f'There is {s.lower()} on this chest radiograph.' for s in LABELS],
                            [f'There is no {s.lower()} on this chest radiograph.' for s in LABELS]),
}
FRACTIONS = [.01, .1, 1.]
FOUR_LABELS = [name for name in LABELS if name != 'Edema']


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def object_digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def atomic_csv(frame, path):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def load_frame(path):
    frame = pd.read_csv(path, dtype={'patient_id': str, 'study_id': str, 'image_id': str}).fillna('')
    frame['split'] = frame['split'].replace({'validation': 'validate', 'val': 'validate'})
    for column in LABELS:
        frame[column] = pd.to_numeric(frame[column], errors='raise')
    return frame.reset_index(drop=True)


class Images(Dataset):
    def __init__(self, frame, transform):
        self.dataset = CXRDataset(frame, transform)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, _, _ = self.dataset[index]
        return index, image


def _cache_directory(path):
    path = Path(path)
    return path if path.suffix.lower() != '.npz' else Path(str(path) + '.resume')


def stable_transform_config(transform):
    """Canonical transform identity, excluding process-specific function addresses."""
    if hasattr(transform, '__qualname__'):
        return {'callable': transform.__module__ + '.' + transform.__qualname__}
    config = {'type': type(transform).__module__ + '.' + type(transform).__qualname__}
    if hasattr(transform, 'transforms'):
        config['transforms'] = [stable_transform_config(value) for value in transform.transforms]
    for key in ['size', 'interpolation', 'max_size', 'antialias', 'mean', 'std', 'inplace']:
        if hasattr(transform, key):
            value = getattr(transform, key)
            if hasattr(value, 'name'):
                value = value.name
            if isinstance(value, (tuple, list)):
                value = list(value)
            if not isinstance(value, (str, int, float, bool, list, type(None))):
                raise TypeError(f'Unsupported transform parameter: {key}')
            config[key] = value
    return config


def load_feature_cache(path, manifest=None, verify_integrity=True):
    """Read mmap caches or immutable legacy pilot NPZ files."""
    path = Path(path)
    if path.is_file() and path.suffix.lower() == '.npz':
        meta = json.loads(Path(str(path) + '.json').read_text(encoding='utf-8'))
        with np.load(path) as archive:
            data = {key: archive[key] for key in archive.files}
        meta.setdefault('checkpoint_sha256', None)
        meta.setdefault('fingerprint', object_digest({'manifest': meta['manifest_sha256'], 'legacy_npz_sha256': digest(path)}))
    else:
        root = _cache_directory(path)
        meta = json.loads((root / 'metadata.json').read_text(encoding='utf-8'))
        done = np.load(root / 'done.npy', mmap_mode='r')
        if (not meta.get('complete') or not (root / 'completed.json').is_file()
                or done.shape != (meta['image_count'],) or done.dtype != np.bool_ or not bool(done.all())):
            raise ValueError('Feature extraction is incomplete; resume extract first')
        completion = json.loads((root / 'completed.json').read_text())
        if (completion.get('fingerprint') != meta['fingerprint']
                or completion.get('features_sha256') != meta['features_sha256']):
            raise ValueError('Feature completion marker identity mismatch')
        features = np.load(root / 'features.npy', mmap_mode='r')
        if list(features.shape) != [meta['image_count'], meta['feature_dim']] or features.dtype != np.float32:
            raise ValueError('Feature cache shape/dtype mismatch')
        if verify_integrity and digest(root / 'features.npy') != meta['features_sha256']:
            raise ValueError('Feature cache checksum mismatch')
        if digest(root / 'prompts.npz') != meta['prompts_sha256']:
            raise ValueError('Prompt cache checksum mismatch')
        with np.load(root / 'prompts.npz') as prompts:
            data = {'features': features, 'logit_scale': meta['logit_scale'],
                    **{key: prompts[key] for key in prompts.files}}
    if manifest is not None and meta['manifest_sha256'] != digest(manifest):
        raise ValueError('Feature cache manifest checksum mismatch')
    if meta.get('model') != runtime.MODEL_ID or len(data['features']) != meta['image_count']:
        raise ValueError('Feature cache model/row identity mismatch')
    if meta.get('prompts') != json.loads(json.dumps(PROMPTS)):
        raise ValueError('Cached prompt text differs from the prespecified protocol')
    for name in PROMPTS:
        if data[name].shape != (10, data['features'].shape[1]) or not np.isfinite(data[name]).all():
            raise ValueError('Cached prompt embedding shape/value mismatch')
    if not np.isfinite(float(data['logit_scale'])) or float(data['logit_scale']) <= 0:
        raise ValueError('Invalid cached logit scale')
    return data, meta


def extract(args):
    frame = load_frame(args.manifest)
    scope = require_complete_cohort(frame, args.audit, args.allow_partial)
    device = torch.device(args.device)
    model, preprocess, tokenizer = runtime.load_biomedclip(device=str(device), checkpoint=args.checkpoint)
    model.eval().requires_grad_(False)
    provenance = getattr(model, 'loader_provenance', {})
    identity = {'manifest_sha256': digest(args.manifest), 'model': runtime.MODEL_ID,
                'checkpoint_sha256': digest(args.checkpoint) if args.checkpoint else None,
                'model_provenance': provenance, 'image_count': len(frame),
                'prompts': json.loads(json.dumps(PROMPTS)), 'preprocessing_config': stable_transform_config(preprocess),
                'torch': torch.__version__,
                'precision': 'bfloat16 encoder / float32 saved' if device.type == 'cuda' else 'float32',
                'scope': scope}
    if not provenance:
        raise ValueError('Runtime must provide pinned model file hashes in model.loader_provenance')
    fingerprint = object_digest(identity)
    root = _cache_directory(args.cache)
    root.mkdir(parents=True, exist_ok=True)
    metadata_path = root / 'metadata.json'
    if metadata_path.exists():
        meta = json.loads(metadata_path.read_text())
        if meta.get('fingerprint') != fingerprint:
            raise ValueError('Existing feature cache belongs to a different manifest/model/checkpoint/protocol')
    else:
        if any(root.iterdir()):
            raise ValueError('Nonempty feature directory lacks valid metadata')
        meta = {**identity, 'fingerprint': fingerprint, 'preprocessing': str(preprocess), 'complete': False}
        save_json(meta, metadata_path)
    if (root / 'done.npy').exists():
        done = np.load(root / 'done.npy', mmap_mode='r+')
        if done.shape != (len(frame),) or done.dtype != np.bool_:
            raise ValueError('Feature completion bitmap shape/dtype mismatch')
    else:
        done = np.lib.format.open_memmap(root / 'done.npy', mode='w+', dtype=np.bool_, shape=(len(frame),))
        done[:] = False
        done.flush()
    features = np.load(root / 'features.npy', mmap_mode='r+') if (root / 'features.npy').exists() else None
    if features is None and done.any():
        raise ValueError('Completed rows exist but feature storage is missing')
    if features is not None and (features.shape[0] != len(frame) or features.dtype != np.float32):
        raise ValueError('Resumable feature array shape/dtype mismatch')
    if meta.get('complete') and bool(done.all()):
        verified, _ = load_feature_cache(root, args.manifest)
        if Path(args.cache).suffix.lower() == '.npz' and not Path(args.cache).exists():
            np.savez_compressed(args.cache, **verified)
            save_json(meta, str(args.cache) + '.json')
        print(f'Reusing verified complete feature cache: {root}', flush=True)
        return
    pending = np.flatnonzero(~np.asarray(done))
    started = time.monotonic()
    loader = DataLoader(Subset(Images(frame, preprocess), pending.tolist()), batch_size=args.batch_size,
                        num_workers=args.workers, pin_memory=device.type == 'cuda',
                        persistent_workers=args.workers > 0)
    with torch.inference_mode():
        prompt_vectors = {}
        for name, (positive, negative) in PROMPTS.items():
            tokens = tokenizer(positive + negative, context_length=256).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                value = model.encode_text(tokens, normalize=True)
            prompt_vectors[name] = value.float().cpu().numpy()
        if any(not np.isfinite(value).all() for value in prompt_vectors.values()):
            raise ValueError('Nonfinite prompt features')
        for step, (indices, images) in enumerate(loader):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                value = model.encode_image(images.to(device, non_blocking=True), normalize=True)
            value = value.float().cpu().numpy()
            if not np.isfinite(value).all():
                raise RuntimeError('Nonfinite image features')
            if features is None:
                features = np.lib.format.open_memmap(root / 'features.npy', mode='w+', dtype=np.float32,
                                                     shape=(len(frame), value.shape[1]))
                meta['feature_dim'] = value.shape[1]
                save_json(meta, metadata_path)
            if value.shape[1] != features.shape[1]:
                raise ValueError('Encoder dimension changed during extraction')
            features[indices.numpy()] = value
            features.flush()
            done[indices.numpy()] = True
            done.flush()
            if step % 20 == 0:
                print(f"features {int(done.sum())}/{len(frame)} elapsed={time.monotonic()-started:.1f}s", flush=True)
    if features is None or not bool(done.all()):
        raise RuntimeError('Extraction did not produce every manifest row')
    for start in range(0, len(frame), 32768):
        if not np.isfinite(features[start:start + 32768]).all():
            raise RuntimeError('Nonfinite completed features')
    temporary = root / 'prompts.tmp.npz'
    np.savez_compressed(temporary, **prompt_vectors)
    temporary.replace(root / 'prompts.npz')
    meta.update(complete=True, feature_dim=features.shape[1], logit_scale=float(model.logit_scale.exp().detach().cpu()),
                features_sha256=digest(root / 'features.npy'), prompts_sha256=digest(root / 'prompts.npz'),
                last_resume_rows=len(pending), last_resume_seconds=time.monotonic() - started)
    save_json(meta, metadata_path)
    save_json({'complete': True, 'fingerprint': fingerprint, 'features_sha256': meta['features_sha256']},
              root / 'completed.json')
    if Path(args.cache).suffix.lower() == '.npz':
        np.savez_compressed(args.cache, features=np.asarray(features), logit_scale=meta['logit_scale'], **prompt_vectors)
        save_json(meta, str(args.cache) + '.json')
    print(f'Feature cache complete: {root}', flush=True)


def metrics(y, score, include_threshold=True):
    detailed = multilabel_metrics(y, score, threshold_metrics=include_threshold)
    rows = []
    for label in LABELS:
        row = dict(detailed['per_label'][label])
        row.update(label=label, n=len(y), auprc=row.pop('average_precision'))
        rows.append(row)
    four = [LABELS.index(name) for name in FOUR_LABELS]
    a4, p4 = [rows[i]['auroc'] for i in four], [rows[i]['auprc'] for i in four]
    result = {'macro_auroc': detailed['macro_auroc'], 'macro_auprc': detailed['macro_average_precision'],
              'supplemental_macro4_auroc': float(np.mean(a4)) if all(v is not None for v in a4) else None,
              'supplemental_macro4_auprc': float(np.mean(p4)) if all(v is not None for v in p4) else None,
              'per_label': rows}
    if include_threshold:
        result['threshold'] = detailed['threshold']
        for name in ['precision', 'recall', 'specificity', 'f1', 'brier']:
            result['macro_' + name] = detailed['macro_' + name]
    return result


def study_predictions(frame, logits):
    return aggregate_study_logits(frame, logits)


def evaluate(frame, logits, bootstraps, seed):
    unit, score = study_predictions(frame, logits)
    if not len(unit):
        raise ValueError('Cannot evaluate an empty cohort')
    y = unit[LABELS].to_numpy(dtype=float)
    result = metrics(y, score)
    result.update(images=len(frame), studies=len(unit))
    clusters = unit['patient_id'].astype(str).to_numpy()
    ids, inverse = np.unique(clusters, return_inverse=True)
    order = np.argsort(inverse, kind='stable')
    members = np.split(order, np.cumsum(np.bincount(inverse))[:-1])
    rng, samples = np.random.default_rng(seed), []
    for _ in range(bootstraps):
        index = np.concatenate([members[i] for i in rng.integers(0, len(ids), len(ids))])
        samples.append(metrics(y[index], score[index], include_threshold=False))

    def interval(values):
        defined = [x for x in values if x is not None]
        return {'low': float(np.quantile(defined, .025)) if defined else None,
                'high': float(np.quantile(defined, .975)) if defined else None,
                'valid_replicates': len(defined), 'invalid_replicates': bootstraps - len(defined)}
    for metric in ['macro_auroc', 'macro_auprc', 'supplemental_macro4_auroc', 'supplemental_macro4_auprc']:
        result[metric + '_ci95'] = interval([sample[metric] for sample in samples])
    for j, row in enumerate(result['per_label']):
        for metric in ['auroc', 'auprc']:
            row[metric + '_ci95'] = interval([sample['per_label'][j][metric] for sample in samples])
    result.update(bootstrap_unit='image (patient identity unavailable)' if unit.dataset.iloc[0] == 'vindr' else 'patient',
                  bootstrap_replicates=bootstraps, bootstrap_seed=seed, bootstrap_clusters=len(ids), subgroups={})
    columns = [name for name in ['view', 'sex'] if name in unit]
    if 'age' in unit:
        ages = age_in_years(unit)
        unit['age_group'] = pd.cut(ages, [-np.inf, 40, 60, 80, np.inf], right=False,
                                   labels=['under40', '40to59', '60to79', '80plus'])
        columns.append('age_group')
    for column in columns:
        for value, group in unit.groupby(column, observed=True, dropna=True):
            if str(value) and len(group) >= 10:
                index = group.index.to_numpy()
                result['subgroups'][f'{column}={value}'] = metrics(y[index], score[index])
    return result


def _checkpoint_is_valid(out, method, fingerprint):
    marker_path = out / (method + '.trained.json')
    if not marker_path.exists():
        return False
    marker = json.loads(marker_path.read_text())
    if not marker.get('complete') or marker.get('fingerprint') != fingerprint:
        raise ValueError(f'{method} completion marker belongs to a different protocol')
    for name, checksum in marker['files'].items():
        if not (out / name).is_file() or digest(out / name) != checksum:
            raise ValueError(f'{method} artifact checksum mismatch: {name}')
    return True


def probe(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    frame = load_frame(args.manifest)
    scope = require_complete_cohort(frame, args.audit, args.allow_partial)
    data, cache_meta = load_feature_cache(args.cache, args.manifest)
    if args.checkpoint and cache_meta.get('checkpoint_sha256') != digest(args.checkpoint):
        raise ValueError('Continued checkpoint differs from feature cache')
    if args.output is None:
        raise ValueError('--output is required for probe training')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    train = (frame.dataset.eq('mimic') & frame.split.eq('train')).to_numpy()
    val = (frame.dataset.eq('mimic') & frame.split.eq('validate')).to_numpy()
    if not train.any() or not val.any():
        raise ValueError('Need separate official training and validation cohorts')
    train_indices, val_indices = np.flatnonzero(train), np.flatnonzero(val)
    train_frame, val_frame = frame.loc[train].reset_index(drop=True), frame.loc[val].reset_index(drop=True)
    grouping = StudyAggregator(val_frame)
    device = torch.device(args.device)
    x_train = torch.tensor(np.asarray(data['features'][train_indices]), dtype=torch.float32, device=device)
    x_val = torch.tensor(np.asarray(data['features'][val_indices]), dtype=torch.float32, device=device)
    y_train = torch.tensor(train_frame[LABELS].to_numpy(dtype=np.float32), device=device)
    y_val = torch.tensor(val_frame[LABELS].to_numpy(dtype=np.float32), device=device)
    cfg = {'status': 'FULL COHORT' if scope['complete'] else 'PARTIAL PILOT', 'scope_guard': scope,
           'fraction_denominator': 'all official eligible MIMIC training patients' if scope['complete'] else 'available MIMIC official-training patients',
           'available_training_patients': int(train_frame.patient_id.nunique()), 'available_training_images': len(train_frame),
           'missing_internal_test': not bool((frame.dataset.eq('mimic') & frame.split.eq('test')).any()),
           'model': runtime.MODEL_ID, 'representation': 'continued_pretraining' if cache_meta.get('checkpoint_sha256') else 'original_pretraining',
           'seed': args.seed, 'subset_seed': args.subset_seed, 'fractions': FRACTIONS, 'epochs': args.epochs, 'learning_rate': args.lr,
           'weight_decay': args.weight_decay, 'batch_size': args.probe_batch_size, 'patience': args.patience,
           'checkpoint_selection': 'maximum MIMIC validation study-level five-label macro AUROC; earlier checkpoint on exact ties',
           'uncertainty_policy': 'BenchMD U-zero; exclude entire missing label rows',
           'supplemental_macro4_labels': FOUR_LABELS,
           'supplemental_macro4_reason': 'Fixed four findings excluding edema, which has zero official VinDr test positives; never replaces five-label primary.',
           'manifest_sha256': digest(args.manifest), 'feature_cache_fingerprint': cache_meta['fingerprint'],
           'feature_cache_provenance': cache_meta, 'prompts': json.loads(json.dumps(PROMPTS)),
           'run_code_sha256': digest(__file__), 'training_code_sha256': digest(Path(__file__).with_name('vlm_training.py'))}
    fingerprint = object_digest(cfg)
    cfg['fingerprint'] = fingerprint
    if (out / 'protocol.json').exists():
        if json.loads((out / 'protocol.json').read_text()).get('fingerprint') != fingerprint:
            raise ValueError('Output contains a different/legacy protocol; use a new directory to preserve prior work')
    elif any(out.iterdir()):
        raise ValueError('Output is nonempty without a matching protocol')
    save_json(cfg, out / 'protocol.json')
    fitinfo, histories = [], []
    for fraction in FRACTIONS:
        method = f'linear_probe_{fraction:g}'
        if _checkpoint_is_valid(out, method, fingerprint):
            fitinfo.append(json.loads((out / (method + '.fit.json')).read_text()))
            histories.append(pd.read_csv(out / (method + '.history.csv')))
            print(f'Reusing verified fit: {method}', flush=True)
            continue
        global_indices, chosen = training_patient_subset(frame, fraction, args.subset_seed)
        local_indices = np.searchsorted(train_indices, global_indices)
        if not np.array_equal(train_indices[local_indices], global_indices):
            raise AssertionError('Training subset indexing mismatch')
        torch.manual_seed(args.seed)
        rng = np.random.default_rng(args.seed)
        model = LinearProbe(x_train.shape[1]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        best, best_epoch, stale, best_state = -float('inf'), 0, 0, None
        records, started = [], time.monotonic()
        for epoch in range(1, args.epochs + 1):
            model.train()
            order = torch.as_tensor(rng.permutation(local_indices), device=device)
            loss_sum = 0.
            for batch in order.split(args.probe_batch_size):
                optimizer.zero_grad(set_to_none=True)
                loss = masked_bce_with_logits(model(x_train[batch]), y_train[batch])
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.detach()) * len(batch)
            model.eval()
            with torch.inference_mode():
                val_logits = model(x_val)
                val_loss = float(masked_bce_with_logits(val_logits, y_val))
                raw = val_logits.cpu().numpy()
            score = metrics(grouping.metadata[LABELS].to_numpy(), grouping.aggregate(raw), include_threshold=False)['macro_auroc']
            records.append({'method': 'linear_probe', 'fraction': fraction, 'epoch': epoch,
                            'training_loss': loss_sum / len(local_indices), 'validation_loss': val_loss,
                            'validation_macro_auroc': score})
            if score is not None and score > best:
                best, best_epoch, stale = score, epoch, 0
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            else:
                stale += 1
            if epoch == 1 or epoch % 10 == 0:
                print(f'probe fraction={fraction} epoch={epoch} validation_AUROC={score} train_loss={loss_sum / len(local_indices):.4f}', flush=True)
            if stale >= args.patience:
                break
        if best_state is None:
            raise RuntimeError('No valid five-label validation checkpoint')
        fit = {'method': method, 'fraction': fraction, 'training_patients': len(chosen),
               'training_images': len(global_indices),
               'training_label_positives': frame.iloc[global_indices][LABELS].sum().astype(int).to_dict(),
               'selected_epoch': best_epoch, 'validation_macro_auroc': best, 'epochs_run': epoch,
               'selected_at_epoch_cap': best_epoch == args.epochs, 'elapsed_seconds': time.monotonic() - started}
        checkpoint = {'state_dict': best_state, 'model': runtime.MODEL_ID, 'feature_dim': x_train.shape[1],
                      'selected_epoch': best_epoch, 'fraction': fraction, 'patients': chosen.tolist(),
                      'subset_seed': args.subset_seed, 'training_seed': args.seed, 'manifest_sha256': cfg['manifest_sha256'],
                      'feature_cache_fingerprint': cache_meta['fingerprint'], 'protocol_fingerprint': fingerprint}
        temporary = out / (method + '.pt.tmp')
        torch.save(checkpoint, temporary)
        temporary.replace(out / (method + '.pt'))
        atomic_csv(pd.DataFrame(records), out / (method + '.history.csv'))
        save_json(fit, out / (method + '.fit.json'))
        files = [method + suffix for suffix in ['.pt', '.history.csv', '.fit.json']]
        save_json({'complete': True, 'fingerprint': fingerprint, 'files': {name: digest(out / name) for name in files}},
                  out / (method + '.trained.json'))
        fitinfo.append(fit)
        histories.append(pd.DataFrame(records))
    history = pd.concat(histories, ignore_index=True)
    atomic_csv(history, out / 'training_history.csv')
    save_json(fitinfo, out / 'fits.json')
    save_json({'complete': True, 'fingerprint': fingerprint,
               'stage': 'trained_and_selected_on_mimic_validation_only', 'external_metrics_computed': False,
               'checkpoints': {fit['method']: digest(out / (fit['method'] + '.pt')) for fit in fitinfo}}, out / 'trained.json')
    plots(out, history, None, full=scope['complete'])
    print('trained.json written; no test predictions used during training.', flush=True)
    if not args.defer_external:
        final_evaluate(args)


def final_evaluate(args):
    if args.output is None:
        raise ValueError('--output is required for evaluation')
    out = Path(args.output)
    cfg = json.loads((out / 'protocol.json').read_text())
    marker = json.loads((out / 'trained.json').read_text())
    if not marker.get('complete') or marker.get('fingerprint') != cfg['fingerprint']:
        raise ValueError('All probes must be selected before evaluation')
    frame = load_frame(args.manifest)
    scope = require_complete_cohort(frame, args.audit, args.allow_partial)
    if digest(args.manifest) != cfg['manifest_sha256']:
        raise ValueError('Evaluation manifest differs from training')
    data, cache_meta = load_feature_cache(args.cache, args.manifest)
    if cache_meta['fingerprint'] != cfg['feature_cache_fingerprint']:
        raise ValueError('Evaluation feature cache differs from training')
    if args.checkpoint and cache_meta.get('checkpoint_sha256') != digest(args.checkpoint):
        raise ValueError('Evaluation checkpoint differs from feature cache')
    fractions = cfg['fractions']
    expected_methods = {f'linear_probe_{fraction:g}' for fraction in fractions}
    if set(marker['checkpoints']) != expected_methods:
        raise ValueError('Training completion marker lacks required fractions')
    for method, checksum in marker['checkpoints'].items():
        if digest(out / (method + '.pt')) != checksum or not _checkpoint_is_valid(out, method, cfg['fingerprint']):
            raise ValueError(f'Selected checkpoint integrity failed: {method}')
    bootstraps = args.bootstrap if args.bootstrap is not None else (1000 if scope['complete'] else 200)
    bootstrap_seed = args.bootstrap_seed if getattr(args, 'bootstrap_seed', None) is not None else cfg['seed']
    evaluation_id = {'protocol_fingerprint': cfg['fingerprint'], 'bootstrap_replicates': bootstraps,
                     'bootstrap_seed': bootstrap_seed, 'evaluation_code_sha256': digest(__file__)}
    evaluation_fingerprint = object_digest(evaluation_id)
    if (out / 'completed.json').exists():
        complete = json.loads((out / 'completed.json').read_text())
        if complete.get('fingerprint') == evaluation_fingerprint and all(
                (out / name).exists() and digest(out / name) == checksum for name, checksum in complete['files'].items()):
            print('Reusing verified evaluation outputs', flush=True)
            return
        raise ValueError('Existing final evaluation differs or failed integrity; preserve it and use a fresh destination')
    save_json({**evaluation_id, 'started_at_utc': datetime.now(timezone.utc).isoformat(),
               'all_probe_checkpoints_selected': True}, out / 'evaluation_protocol.json')
    predictions = {}
    for name in PROMPTS:
        texts = data[name]
        predictions['zero_shot_' + name] = np.empty((len(frame), 5), dtype=np.float32)
        for start in range(0, len(frame), 32768):
            predictions['zero_shot_' + name][start:start + 32768] = (
                np.asarray(data['features'][start:start + 32768]) @ (texts[:5] - texts[5:]).T) * float(data['logit_scale'])
    device = torch.device(args.device)
    for fraction in fractions:
        method = f'linear_probe_{fraction:g}'
        checkpoint = torch.load(out / (method + '.pt'), map_location='cpu', weights_only=True)
        model = LinearProbe(data['features'].shape[1]).to(device)
        model.load_state_dict(checkpoint['state_dict'])
        model.eval()
        predictions[method] = np.empty((len(frame), 5), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, len(frame), 32768):
                features = torch.tensor(np.asarray(data['features'][start:start + 32768]), device=device, dtype=torch.float32)
                predictions[method][start:start + 32768] = model(features).cpu().numpy()
    if any(not np.isfinite(value).all() for value in predictions.values()):
        raise RuntimeError('Nonfinite predictions')
    results, table, per_label = [], [], []
    for method, logits in predictions.items():
        for dataset, split in [('mimic', 'validate'), ('mimic', 'test'), ('chexpert', 'test'), ('vindr', 'test')]:
            mask = (frame.dataset.eq(dataset) & frame.split.eq(split)).to_numpy()
            if not mask.any():
                continue
            print(f'evaluating {method} {dataset}/{split}', flush=True)
            selected = frame.loc[mask]
            prediction_file = f'predictions_{method}_{dataset}_{split}.npz'
            temporary = out / (prediction_file + '.tmp.npz')
            np.savez_compressed(temporary, logits=logits[mask], row_index=np.flatnonzero(mask),
                                image_id=selected.image_id.astype(str).to_numpy(dtype=str),
                                patient_id=selected.patient_id.astype(str).to_numpy(dtype=str),
                                study_id=selected.study_id.astype(str).to_numpy(dtype=str),
                                manifest_sha256=np.asarray(cfg['manifest_sha256']))
            temporary.replace(out / prediction_file)
            result = evaluate(selected.reset_index(drop=True), logits[mask], bootstraps, bootstrap_seed)
            result.update(method=method, dataset=dataset, split=split,
                          fraction=float(method.removeprefix('linear_probe_')) if method.startswith('linear_probe_') else 0.,
                          representation=cfg['representation'], predictions_file=prediction_file,
                          predictions_sha256=digest(out / prediction_file),
                          role='checkpoint-selection validation' if dataset == 'mimic' and split == 'validate' else 'held-out test')
            results.append(result)
            columns = ['method', 'fraction', 'representation', 'dataset', 'split', 'images', 'studies', 'macro_auroc', 'macro_auprc',
                       'supplemental_macro4_auroc', 'supplemental_macro4_auprc', 'macro_brier', 'macro_f1']
            table.append({key: result[key] for key in columns})
            per_label.extend({'method': method, 'dataset': dataset, 'split': split, **row} for row in result['per_label'])
            save_json(results, out / 'results.json')
    atomic_csv(pd.DataFrame(table), out / 'summary.csv')
    atomic_csv(pd.DataFrame(per_label), out / 'per_label_results.csv')
    temporary = out / 'image_logits.tmp.npz'
    np.savez_compressed(temporary, **predictions)
    temporary.replace(out / 'image_logits.npz')
    plots(out, pd.read_csv(out / 'training_history.csv'), pd.DataFrame(table), full=scope['complete'])
    files = ['results.json', 'summary.csv', 'per_label_results.csv', 'image_logits.npz', 'evaluation_protocol.json']
    files.extend(result['predictions_file'] for result in results)
    save_json({'complete': True, 'fingerprint': evaluation_fingerprint, 'protocol_fingerprint': cfg['fingerprint'],
               'files': {name: digest(out / name) for name in files}}, out / 'completed.json')
    print(pd.DataFrame(table).to_string(index=False), flush=True)


def plots(out, history, table=None, full=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for fraction, group in history.groupby('fraction'):
        for axis, metric in zip(axes, ['training_loss', 'validation_loss', 'validation_macro_auroc']):
            axis.plot(group.epoch, group[metric], label=f'{fraction * 100:g}% training patients')
            axis.set_title(metric.replace('_', ' '))
            axis.set_xlabel('Epoch')
    axes[0].legend(fontsize=8)
    fig.suptitle('Frozen BiomedCLIP probe training evidence' + ('' if full else ' - PARTIAL PILOT'))
    fig.tight_layout()
    fig.savefig(out / 'training_curves.png', dpi=180)
    plt.close(fig)
    if table is None:
        return
    for metric, filename, ylabel in [
            ('macro_auroc', 'label_efficiency.png' if full else 'pilot_label_efficiency.png', 'Macro AUROC (5 findings)'),
            ('supplemental_macro4_auroc', 'supplemental_four_label_efficiency.png', 'Supplemental macro AUROC (4 fixed findings)')]:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
        for axis, dataset in zip(axes, ['mimic', 'chexpert', 'vindr']):
            split = 'test' if full or dataset != 'mimic' else 'validate'
            subset = table.loc[table.dataset.eq(dataset) & table.split.eq(split)]
            line = subset.loc[subset.method.str.startswith('linear_probe')].copy()
            line['fraction'] = line.method.str.replace('linear_probe_', '').astype(float) * 100
            line = line.sort_values('fraction')
            axis.plot(line.fraction, line[metric], marker='o', label='BiomedCLIP linear probe')
            zero = subset.loc[subset.method.eq('zero_shot_primary')]
            if len(zero) and pd.notna(zero.iloc[0][metric]):
                axis.axhline(zero.iloc[0][metric], ls='--', color='gray', label='BiomedCLIP zero-shot')
            if len(subset) and subset[metric].isna().all():
                axis.text(.5, .5, 'Five-label macro AUROC undefined:\nno edema-positive test cases',
                          transform=axis.transAxes, ha='center', va='center', fontsize=9)
            axis.set_xscale('log')
            axis.set_xlim(.7, 140)
            axis.set_xticks([1, 10, 100], [1, 10, 100])
            axis.set_xlabel('% of official training patients' if full else '% of AVAILABLE training patients')
            axis.set_title(dataset + (' validation (not test)' if split == 'validate' else ' test'))
            axis.grid(alpha=.2)
        axes[0].set_ylabel(ylabel)
        axes[0].legend(fontsize=8)
        fig.suptitle('Frozen BiomedCLIP label efficiency' + ('' if full else ' - PARTIAL PILOT'))
        fig.tight_layout()
        fig.savefig(out / filename, dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['extract', 'probe', 'evaluate', 'pilot'])
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--output')
    parser.add_argument('--audit')
    parser.add_argument('--allow-partial', action='store_true')
    parser.add_argument('--checkpoint', help='Optional continued-pretraining checkpoint for these embeddings')
    parser.add_argument('--defer-external', action='store_true', help='Stop after selection, before test predictions')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--probe-batch-size', type=int, default=256)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--lr', type=float, default=.003)
    parser.add_argument('--weight-decay', type=float, default=.01)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--subset-seed', type=int, default=42)
    parser.add_argument('--bootstrap', type=int, default=None, help='Defaults: full=1000, explicit pilot=200')
    parser.add_argument('--bootstrap-seed', type=int, default=None, help='Defaults to the training protocol seed')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if args.command == 'pilot' and not args.allow_partial:
        parser.error('pilot requires --allow-partial and a separate output directory')
    if min(args.batch_size, args.probe_batch_size, args.epochs, args.patience) < 1 or args.workers < 0:
        parser.error('Batch sizes, epochs and patience must be positive; workers must be nonnegative')
    if args.bootstrap is not None and args.bootstrap < 0:
        parser.error('bootstrap must be nonnegative')
    {'extract': extract, 'probe': probe, 'pilot': probe, 'evaluate': final_evaluate}[args.command](args)


if __name__ == '__main__':
    main()
