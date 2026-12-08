"""Train supervised image baselines or BiomedCLIP visual LoRA on MIMIC.

No model is downloaded or fitted by --help. Normal execution may download
pretrained weights into the task-local cache configured by runtime.py.
Incomplete or unverified cohorts require --allow-partial and are reported as
pilots. Fractions always select nested training-patient prefixes with seed 42
by default; validation and test patients never enter optimization.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import time
from datetime import datetime, timezone
from contextlib import nullcontext
from pathlib import Path

import runtime

METHODS = ['resnet50', 'densenet121', 'convnext_tiny', 'vit', 'swin_t', 'vlm_lora']
GEOMETRY = 'shortest-edge-resize224-bicubic-antialias-centercrop224-rgb-v1'


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, separators=(',', ':'),
                                     ensure_ascii=False).encode('utf-8')).hexdigest()


def save_json(value, path):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def check_cohort(frame, audit_path, allow_partial, labels):
    """Check patient separation and compare the manifest to the official audit."""
    import numpy as np
    required = {'dataset', 'split', 'patient_id', 'study_id', 'image_id', 'path', *labels}
    if not required <= set(frame):
        raise ValueError(f'Manifest lacks columns: {sorted(required - set(frame))}')
    if frame.empty or frame.duplicated(['dataset', 'image_id']).any():
        raise ValueError('Manifest is empty or repeats dataset/image identifiers')
    if (frame[list(required)].astype(str).eq('')).any().any():
        raise ValueError('Manifest has missing identifiers, paths, splits or labels')
    if not np.isin(frame[labels].to_numpy(), [0, 1]).all():
        raise ValueError('Labels must already be harmonized finite binary values')
    mimic = frame.loc[frame.dataset.eq('mimic')]
    if not set(mimic.split) <= {'train', 'validate', 'test'}:
        raise ValueError('Unexpected MIMIC split names')
    groups = {s: set(mimic.loc[mimic.split.eq(s), 'patient_id'])
              for s in ('train', 'validate', 'test')}
    for a, b in [('train', 'validate'), ('train', 'test'), ('validate', 'test')]:
        if groups[a] & groups[b]:
            raise ValueError(f'MIMIC patient overlap: {a}/{b}')
    if not groups['train'] or not groups['validate']:
        raise ValueError('Separate nonempty MIMIC train and validation cohorts are required')
    # Vectorized over the full cohort: avoid a Python loop over >210k studies.
    consistency = frame.groupby(['dataset', 'patient_id', 'study_id'], sort=False)[labels + ['split']].nunique()
    if consistency.gt(1).any().any():
        raise ValueError('A study has inconsistent labels or crosses splits')
    actual = {s: {'images': int(len(g)), 'patients': int(g.patient_id.nunique()),
                  'studies': int(g.study_id.nunique())}
              for s, g in mimic.groupby('split')}
    issues, expected, audit_digest = [], None, None
    if not groups['test']:
        issues.append('No official MIMIC test images in the manifest')
    if audit_path is None:
        issues.append('Official cohort completeness is unverified: no --audit supplied')
    else:
        audit_path = Path(audit_path)
        audit_digest = sha256(audit_path)
        details = json.loads(audit_path.read_text(encoding='utf-8'))['datasets']['mimic']
        expected = details['official_eligible_frontal']['by_split']
        for split in ('train', 'validate', 'test'):
            if split not in expected:
                raise ValueError(f'Audit lacks official eligible {split} counts')
            observed = actual.get(split, {'images': 0, 'patients': 0, 'studies': 0})
            for measure in ('images', 'patients', 'studies'):
                if observed[measure] != int(expected[split][measure]):
                    issues.append(f'{split} {measure}: {observed[measure]} present, '
                                  f'{expected[split][measure]} officially eligible')
    if issues and not allow_partial:
        raise ValueError('Incomplete/unverified cohort. Restore the data or explicitly '
                         'use --allow-partial for a pilot:\n' + '\n'.join(issues))
    from vlm_data import require_complete_cohort
    shared_guard = require_complete_cohort(frame, audit_path, allow_partial)
    issues = list(dict.fromkeys(issues + shared_guard['limitations']))
    return {'is_partial_or_unverified': bool(issues), 'issues': issues, 'shared_guard': shared_guard,
            'observed_mimic': actual, 'official_eligible_mimic': expected,
            'audit_sha256': audit_digest,
            'fraction_denominator': ('available MIMIC training patients (PILOT)' if issues
                                     else 'all officially eligible MIMIC training patients')}


def transform_metadata(transform):
    """Record native resize/crop/interpolation/normalization without guessing."""
    nodes = []
    for node in getattr(transform, 'transforms', [transform]):
        entry = {'type': type(node).__name__, 'representation': str(node)}
        for attribute in ('mean', 'std', 'size', 'crop_size', 'resize_size',
                          'interpolation', 'antialias'):
            if hasattr(node, attribute):
                value = getattr(node, attribute)
                if isinstance(value, tuple):
                    value = list(value)
                if not isinstance(value, (str, int, float, bool, list, type(None))):
                    value = str(value)
                entry[attribute] = value
        nodes.append(entry)
    return {'output_size': [224, 224], 'training_augmentation': 'none',
            'same_transform_for_train_validation_test': True, 'operations': nodes,
            'geometry': GEOMETRY,
            'comparison_note': 'All methods share deterministic shortest-edge Resize224 '
            'bicubic plus CenterCrop224 geometry and no augmentation. Cached uint8 '
            'images already have this geometry and receive only tensor conversion and '
            'native backbone normalization. Geometry can differ from ImageNet weight '
            'recipes; pretraining data and architectures still differ.'}


def shared_transform(mean, std, *, cached=False):
    from torchvision import transforms as T
    operations = [] if cached else [T.Resize(224, interpolation=T.InterpolationMode.BICUBIC,
                                           antialias=True), T.CenterCrop(224)]
    return T.Compose(operations + [T.ToTensor(), T.Normalize(mean, std)])


def merge_visual_adapters(visual):
    """Fold prior contrastive LoRA into the backbone before fresh task adapters."""
    import torch
    from vlm_training import LoRALinear
    selected = [(name, module) for name, module in visual.named_modules() if isinstance(module, LoRALinear)]
    with torch.no_grad():
        for name, module in selected:
            module.base.weight.add_((module.lora_B @ module.lora_A) * module.scaling)
            parent_name, _, child_name = name.rpartition('.')
            parent = visual.get_submodule(parent_name) if parent_name else visual
            setattr(parent, child_name, module.base)
    return [name for name, _ in selected]


def build_model(method, device, *, cached=False, vlm_checkpoint=None, pretrained=True):
    import torch
    import torchvision.models as models
    from vlm_training import VLMClassifier, inject_lora
    recipes = {
        'resnet50': (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2, 'fc'),
        'densenet121': (models.densenet121, models.DenseNet121_Weights.IMAGENET1K_V1, 'classifier'),
        'convnext_tiny': (models.convnext_tiny, models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1, 'classifier.2'),
        'vit': (models.vit_b_16, models.ViT_B_16_Weights.IMAGENET1K_V1, 'heads.head'),
        'swin_t': (models.swin_t, models.Swin_T_Weights.IMAGENET1K_V1, 'head'),
    }
    if method in recipes:
        if vlm_checkpoint:
            raise ValueError('--vlm-checkpoint applies only to vlm_lora')
        constructor, weights, head_path = recipes[method]
        model = constructor(weights=weights if pretrained else None)
        old_head = model.get_submodule(head_path)
        new_head = torch.nn.Linear(old_head.in_features, 5)
        parent_path, _, head_name = head_path.rpartition('.')
        parent = model.get_submodule(parent_path) if parent_path else model
        setattr(parent, head_name, new_head)
        native = weights.transforms()
        checkpoint_path = Path(torch.hub.get_dir()) / 'checkpoints' / weights.url.rsplit('/', 1)[-1]
        info = {'backbone': 'torchvision.' + constructor.__name__, 'weights': str(weights),
                'weights_url': weights.url, 'weights_path': str(checkpoint_path),
                'weights_sha256': sha256(checkpoint_path) if pretrained else None, 'classifier_path': head_path,
                'adaptation': 'full backbone and new five-label head',
                'normalization_mean': list(native.mean), 'normalization_std': list(native.std),
                'native_weight_transform': str(native)}
        return model.to(device), shared_transform(native.mean, native.std, cached=cached), info
    if method != 'vlm_lora':
        raise ValueError(f'Unknown method: {method}')
    clip, native_transform, _ = runtime.load_biomedclip(device=device, checkpoint=vlm_checkpoint)
    provenance = getattr(clip, 'loader_provenance', {})
    visual = clip.visual
    merged = merge_visual_adapters(visual)
    targets = inject_lora(visual, rank=8, alpha=16, dropout=0.0)
    model = VLMClassifier(visual, 512, normalize=True).to(device)
    normalization = [t for t in native_transform.transforms if hasattr(t, 'mean') and hasattr(t, 'std')]
    if len(normalization) != 1:
        raise ValueError('Cannot identify the pinned BiomedCLIP normalization')
    mean, std = normalization[0].mean, normalization[0].std
    del clip  # The text tower is not retained or optimized for this image classifier.
    return model, shared_transform(mean, std, cached=cached), {
        'backbone': runtime.MODEL_ID, 'adaptation': 'visual-attention LoRA and new head',
        'feature_dimension': 512, 'feature_normalization': 'L2',
        'lora_rank': 8, 'lora_alpha': 16, 'lora_dropout': 0.0,
        'lora_targets': targets, 'text_encoder_optimized': False,
        'normalization_mean': list(mean), 'normalization_std': list(std),
        'merged_pretraining_adapter_names': merged, 'loader_provenance': provenance}


def seed_worker(_):
    import numpy as np
    import torch
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)


def make_loader(frame, transform, args, device, *, shuffle=False):
    import torch
    from vlm_data import CXRDataset
    dataset = CXRDataset(frame, transform)
    # Separate sampler and worker RNGs keep shuffling stable when workers are
    # recreated on resume; all image preprocessing itself is deterministic.
    generator = torch.Generator().manual_seed(args.seed + 10000)
    sampler = (torch.utils.data.RandomSampler(dataset, generator=torch.Generator().manual_seed(args.seed))
               if shuffle else None)
    return torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, sampler=sampler, shuffle=False,
        num_workers=args.workers, pin_memory=device.type == 'cuda',
        worker_init_fn=seed_worker, generator=generator, drop_last=False,
        persistent_workers=args.workers > 0)


def autocast_context(device, use_bfloat16):
    import torch
    return (torch.autocast(device_type='cuda', dtype=torch.bfloat16)
            if use_bfloat16 else nullcontext())


def predict(model, loader, device, use_bfloat16):
    import numpy as np
    import torch
    from vlm_training import masked_bce_with_logits
    model.eval()
    outputs, loss_sum, count = [], 0.0, 0
    with torch.inference_mode():
        for images, labels, _ in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with autocast_context(device, use_bfloat16):
                logits = model(images)
                loss = masked_bce_with_logits(logits, labels)
            if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                raise RuntimeError('Nonfinite evaluation predictions or loss')
            outputs.append(logits.float().cpu().numpy())
            loss_sum += float(loss) * len(images)
            count += len(images)
    if not count:
        raise ValueError('Cannot predict an empty cohort')
    return np.concatenate(outputs), loss_sum / count


def atomic_torch_save(value, path):
    import torch
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def capture_rng_state(train_loader=None, validation_loader=None):
    import numpy as np
    import torch
    legacy = np.random.get_state()
    state = {'python': random.getstate(), 'numpy': [legacy[0], legacy[1].tolist(),
             int(legacy[2]), int(legacy[3]), float(legacy[4])], 'torch': torch.get_rng_state(),
             'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
    if train_loader is not None:
        state['train_sampler'] = train_loader.sampler.generator.get_state()
        state['train_workers'] = train_loader.generator.get_state()
    if validation_loader is not None:
        state['validation_workers'] = validation_loader.generator.get_state()
    return state


def restore_rng_state(state, train_loader=None, validation_loader=None):
    import numpy as np
    import torch
    random.setstate(state['python'])
    name, keys, position, has_gauss, gaussian = state['numpy']
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, has_gauss, gaussian))
    torch.set_rng_state(state['torch'])
    if state['cuda'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])
    if train_loader is not None:
        train_loader.sampler.generator.set_state(state['train_sampler'])
        train_loader.generator.set_state(state['train_workers'])
    if validation_loader is not None:
        validation_loader.generator.set_state(state['validation_workers'])


def check_resume_contract(previous, current):
    changed = [key for key in sorted(set(previous) | set(current)) if previous.get(key) != current.get(key)]
    if changed:
        raise ValueError('Resume scientific protocol mismatch: ' + ', '.join(changed))


def cache_mode(frame):
    present = {'cache_path', 'cache_index'} & set(frame)
    if present and len(present) != 2:
        raise ValueError('Both cache_path and cache_index are required')
    if present:
        from image_cache import verify_cache_manifest
        verify_cache_manifest(frame)
    return bool(present)


def aggregate_studies(frame, logits, labels):
    grouped = frame.groupby(['dataset', 'patient_id', 'study_id'], sort=False)
    scores = frame[['dataset', 'patient_id', 'study_id']].copy()
    columns = [f'_score_{i}' for i in range(len(labels))]
    scores[columns] = logits
    means = scores.groupby(['dataset', 'patient_id', 'study_id'], sort=False)[columns].mean()
    return grouped[labels].first().to_numpy(dtype=float), means.to_numpy()


def write_history(history, out):
    if history:
        with (Path(out) / 'training_history.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)


def best_payload(state, config):
    return {'schema_version': 2, 'state_dict': state, 'selected_epoch': config['selected_epoch'],
            'validation_macro_auroc': config['best_validation_macro_auroc'],
            'method': config['method'], 'model': config['model'], 'labels': config['labels'],
            'fraction': config['arguments']['fraction'], 'seed': config['seed'],
            'selection': config['selection'], 'manifest_sha256': config['manifest_sha256'],
            'protocol_sha256': config['protocol_sha256'],
            'is_partial_or_unverified': config['cohort']['is_partial_or_unverified']}


def restore_classifier(output_dir, device='cuda'):
    """Restore a full classifier and its raw/cached-image transform from a fit."""
    import torch
    out = Path(output_dir)
    protocol = json.loads((out / 'protocol.json').read_text(encoding='utf-8'))
    checkpoint = torch.load(out / 'best.pt', map_location='cpu', weights_only=True)
    if checkpoint.get('protocol_sha256') != protocol['protocol_sha256']:
        raise ValueError('Classifier checkpoint/protocol mismatch')
    expected = protocol.get('checkpoint_sha256')
    if expected and sha256(out / 'best.pt') != expected:
        raise ValueError('Classifier checkpoint SHA256 mismatch')
    # All base and adapter weights are in best.pt. ImageNet construction is
    # download-free. BiomedCLIP uses its cached pinned architecture/base loader
    # before the complete saved visual state replaces those initial weights.
    model, transform, _ = build_model(protocol['method'], torch.device(device),
                                      cached=protocol['cached_images'], pretrained=False)
    model.load_state_dict(checkpoint['state_dict'])
    model.requires_grad_(False)
    model.eval()
    return model, transform, protocol


def evaluate_frozen(model, transform, frame, args, config, *, validation_only=False):
    import numpy as np
    import pandas as pd
    import torch
    from run_experiments import evaluate
    out = Path(args.output)
    device = next(model.parameters()).device
    bfloat16 = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    model.requires_grad_(False)
    model.eval()
    results, skipped = [], []
    panels = [('mimic', 'validate')] if validation_only else [
        ('mimic', 'validate'), ('mimic', 'test'), ('chexpert', 'test'), ('vindr', 'test')]
    for dataset, split in panels:
        mask = frame.dataset.eq(dataset) & frame.split.eq(split)
        indices = np.flatnonzero(mask.to_numpy())
        part = frame.loc[mask].reset_index(drop=True)
        if part.empty:
            skipped.append({'dataset': dataset, 'split': split, 'reason': 'No images in manifest'})
            continue
        logits, loss = predict(model, make_loader(part, transform, args, device), device, bfloat16)
        result = evaluate(part, logits, args.bootstrap, args.seed)
        result.update(dataset=dataset, split=split, method=config['method'],
                      fraction=config['arguments']['fraction'], image_bce=loss,
                      selected_epoch=config['selected_epoch'],
                      evaluation_role='checkpoint_selection_validation' if split == 'validate' else 'frozen_test')
        prediction_path = out / f'predictions_{dataset}_{split}.npz'
        np.savez_compressed(prediction_path, logits=logits.astype(np.float32), row_index=indices,
                            image_id=part.image_id.astype(str).to_numpy(dtype=str),
                            manifest_sha256=np.asarray(config['manifest_sha256']),
                            selected_epoch=np.asarray(config['selected_epoch']))
        result['predictions_sha256'] = sha256(prediction_path)
        results.append(result)
        save_json(results, out / 'results.json')
    save_json({'skipped': skipped, 'external_evaluation_deferred': validation_only}, out / 'evaluation_scope.json')
    pd.DataFrame([{key: row[key] for key in ['method', 'fraction', 'dataset', 'split',
                   'images', 'studies', 'macro_auroc', 'macro_auprc']} for row in results]).to_csv(out / 'summary.csv', index=False)
    config['status'] = ('trained_pending_external' if validation_only else
                        'completed_partial_pilot' if config['cohort']['is_partial_or_unverified'] else 'completed')
    config['evaluation_batch_size'] = args.batch_size
    save_json(config, out / 'protocol.json')
    if not validation_only:
        save_json({'status': config['status'], 'completed_utc': datetime.now(timezone.utc).isoformat(),
                   'protocol_sha256': config['protocol_sha256'], 'checkpoint_sha256': config['checkpoint_sha256'],
                   'results_sha256': sha256(out / 'results.json')}, out / 'completed.json')
    return results


def evaluate_only(args):
    import torch
    from run_experiments import load_frame
    out = Path(args.output)
    config = json.loads((out / 'protocol.json').read_text(encoding='utf-8'))
    trained = json.loads((out / 'trained.json').read_text(encoding='utf-8'))
    if trained['protocol_sha256'] != config['protocol_sha256']:
        raise ValueError('Training completion marker/protocol mismatch')
    for name in ['method', 'fraction']:
        provided = getattr(args, name)
        expected = config['arguments'][name]
        if provided is not None and provided != expected:
            raise ValueError('Evaluation ' + name + ' differs from fitted model')
        setattr(args, name, expected)
    args.manifest = args.manifest or config['arguments']['manifest']
    if sha256(args.manifest) != config['manifest_sha256']:
        raise ValueError('Evaluation manifest differs from fitted model')
    args.seed = config['seed']
    frame = load_frame(args.manifest)
    if cache_mode(frame) != config['cached_images']:
        raise ValueError('Evaluation cache mode differs from fitted model')
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model, transform, config = restore_classifier(out, device)
    evaluate_frozen(model, transform, frame, args, config)
    print('Completed frozen evaluation: ' + str(out), flush=True)


def run(args):
    import numpy as np
    import pandas as pd
    import torch
    import torchvision
    from run_experiments import LABELS, load_frame, metrics
    from vlm_data import training_patient_subset
    from vlm_training import masked_bce_with_logits, trainable_parameter_counts
    if args.epochs < 1 or args.patience < 1 or args.batch_size < 1 or args.workers < 0:
        raise ValueError('Require positive epochs/patience/batch-size and nonnegative workers')
    if args.lr <= 0 or args.weight_decay < 0 or args.bootstrap < 0:
        raise ValueError('Require positive learning rate and nonnegative decay/bootstrap')
    frame = load_frame(args.manifest)
    audit_path = args.audit
    if audit_path is None:
        candidate = Path(args.manifest).resolve().parent / 'data_audit.json'
        audit_path = str(candidate) if candidate.is_file() else None
    completeness = check_cohort(frame, audit_path, args.allow_partial, LABELS)
    cached = cache_mode(frame)
    out = Path(args.output)
    previous = None
    if args.resume:
        previous = json.loads((out / 'protocol.json').read_text(encoding='utf-8'))
        if previous.get('schema_version') != 2 or 'resume_contract' not in previous:
            raise ValueError('Directory is not a compatible resumable image fit; existing pilot outputs are preserved')
    elif out.exists() and any(out.iterdir()):
        raise ValueError('Output directory must be empty; --resume only accepts this trainer\'s matching run')
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    bfloat16 = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    train_indices, chosen = training_patient_subset(frame, args.fraction, args.subset_seed)
    chosen = chosen.tolist()
    train = frame.iloc[train_indices].reset_index(drop=True)
    validation = frame.loc[frame.dataset.eq('mimic') & frame.split.eq('validate')].reset_index(drop=True)
    available_ids = sorted(frame.loc[frame.dataset.eq('mimic') & frame.split.eq('train'), 'patient_id'].unique())
    selection = {'subset_seed': args.subset_seed, 'fraction': args.fraction,
                 'rule': 'prefix of rng.permutation(sorted(training patient IDs)); ceil, minimum one',
                 'available_training_patients': len(available_ids), 'selected_patients': chosen,
                 'selected_patient_ids_sha256': json_hash(chosen),
                 'sorted_available_patient_ids_sha256': json_hash(available_ids),
                 'selected_training_images': len(train),
                 'selected_image_ids_sha256': json_hash(sorted(train.image_id.astype(str))),
                 'positive_training_images': {label: int(train[label].sum()) for label in LABELS}}
    versions = {'torch': str(torch.__version__), 'torchvision': str(torchvision.__version__),
                'numpy': str(np.__version__), 'pandas': str(pd.__version__)}
    contract = {'schema_version': 2, 'method': args.method, 'fraction': args.fraction,
                'seed': args.seed, 'subset_seed': args.subset_seed, 'epochs': args.epochs,
                'patience': args.patience, 'lr': args.lr, 'weight_decay': args.weight_decay,
                'gradient_clip_norm': 1.0, 'manifest_sha256': sha256(args.manifest),
                'audit_sha256': completeness['audit_sha256'], 'labels': LABELS,
                'selection_sha256': selection['selected_patient_ids_sha256'],
                'selected_images_sha256': selection['selected_image_ids_sha256'],
                'geometry': GEOMETRY, 'cached_images': cached,
                'vlm_checkpoint_sha256': sha256(args.vlm_checkpoint) if args.vlm_checkpoint else None,
                'partial_or_unverified': completeness['is_partial_or_unverified'],
                'precision': 'bfloat16_forward_float32_loss' if bfloat16 else 'float32',
                'versions': versions}
    if previous:
        check_resume_contract(previous['resume_contract'], contract)
        if previous.get('status', '').startswith('completed') and (out / 'completed.json').is_file():
            print('Matching fit already complete; nothing overwritten: ' + str(out), flush=True)
            return
    config = {'schema_version': 2, 'method': args.method, 'labels': LABELS,
              'arguments': vars(args).copy(), 'status': 'configured', 'cohort': completeness,
              'selection': selection, 'cached_images': cached,
              'manifest_sha256': contract['manifest_sha256'], 'seed': args.seed, 'device': str(device),
              'precision': contract['precision'], 'optimizer': {'name': 'AdamW', 'lr': args.lr,
              'weight_decay': args.weight_decay}, 'loss': 'unweighted image-level five-label BCE',
              'checkpoint_selection': 'Maximum validation study-level five-label macro AUROC; '
              'undefined macro does not select; strictly better wins, earlier checkpoint on ties',
              'uncertainty_policy': 'BenchMD U-zero; entire missing source label rows excluded',
              'early_stopping_patience': args.patience, 'versions': versions,
              'resume_contract': contract, 'protocol_sha256': json_hash(contract),
              'resume_note': 'last.pt is committed after each full epoch. Interrupted epochs replay '
              'from the last commit with model/optimizer/RNG/shuffle states. Batch-size changes '
              'are explicit operational deviations and can change the optimization trajectory.',
              'operational_deviations': list(previous.get('operational_deviations', [])) if previous else [],
              'resume_count': int(previous.get('resume_count', 0)) + 1 if previous else 0,
              'code_sha256': {name: sha256(Path(__file__).parent / name) for name in
                             ['train_image_models.py', 'runtime.py', 'vlm_data.py',
                              'vlm_training.py', 'run_experiments.py']}}
    if previous:
        for key in ['batch_size', 'workers']:
            old, new = previous['arguments'][key], getattr(args, key)
            if old != new:
                config['operational_deviations'].append({'parameter': key, 'previous': old, 'new': new,
                                                       'reason': 'explicit resume invocation'})
    else:
        save_json(selection, out / 'patient_selection.json')
        save_json(config, out / 'protocol.json')
    model, transform, info = build_model(args.method, device, cached=cached, vlm_checkpoint=args.vlm_checkpoint)
    config.update(model=info, preprocessing=transform_metadata(transform),
                  parameters=trainable_parameter_counts(model),
                  trainable_parameter_names=[name for name, parameter in model.named_parameters() if parameter.requires_grad])
    train_loader = make_loader(train, transform, args, device, shuffle=True)
    val_loader = make_loader(validation, transform, args, device)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)
    best, best_epoch, stale, epoch, history, elapsed = -math.inf, 0, 0, 0, [], 0.0
    last_path = out / 'last.pt'
    if args.resume and last_path.is_file():
        saved = torch.load(last_path, map_location='cpu', weights_only=True)
        if saved.get('protocol_sha256') != config['protocol_sha256']:
            raise ValueError('last.pt protocol fingerprint mismatch')
        model.load_state_dict(saved['state_dict'])
        optimizer.load_state_dict(saved['optimizer_state'])
        epoch, best_epoch, stale = saved['epoch'], saved['best_epoch'], saved['stale_epochs']
        best = saved['best_validation_macro_auroc'] if best_epoch else -math.inf
        history, elapsed = saved['history'], saved['elapsed_seconds']
        restore_rng_state(saved['rng_state'], train_loader, val_loader)
        config.update(selected_epoch=best_epoch, best_validation_macro_auroc=best if best_epoch else None)
        if best_epoch:
            best_saved = torch.load(out / 'best.pt', map_location='cpu', weights_only=True) if (out / 'best.pt').is_file() else None
            valid_best = (best_saved is not None and best_saved.get('protocol_sha256') == config['protocol_sha256']
                          and best_saved.get('selected_epoch') == best_epoch)
            if not valid_best:
                if best_epoch != epoch:
                    raise ValueError('Selected best.pt is missing or inconsistent with committed last.pt')
                atomic_torch_save(best_payload(saved['state_dict'], config), out / 'best.pt')
            del best_saved
        del saved
        write_history(history, out)
    elif args.resume and previous.get('status') != 'configured':
        raise ValueError('Committed last.pt is missing; refusing to overwrite an existing run')
    started = time.monotonic()

    def commit_last():
        state = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
        atomic_torch_save({'schema_version': 2, 'protocol_sha256': config['protocol_sha256'],
                          'state_dict': state, 'optimizer_state': optimizer.state_dict(),
                          'epoch': epoch, 'best_epoch': best_epoch,
                          'best_validation_macro_auroc': best if best_epoch else None,
                          'stale_epochs': stale, 'history': history,
                          'elapsed_seconds': elapsed + time.monotonic() - started,
                          'rng_state': capture_rng_state(train_loader, val_loader)}, last_path)
        return state

    if not last_path.exists():
        commit_last()  # Epoch zero makes an interrupted first epoch resumable.
    config['status'] = 'training_partial_pilot' if completeness['is_partial_or_unverified'] else 'training'
    save_json(config, out / 'protocol.json')
    while epoch < args.epochs and stale < args.patience:
        epoch += 1
        model.train()
        train_loss, seen = 0.0, 0
        for images, labels, _ in train_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, bfloat16):
                loss = masked_bce_with_logits(model(images), labels)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()
            train_loss += float(loss.detach()) * len(images)
            seen += len(images)
        val_logits, val_loss = predict(model, val_loader, device, bfloat16)
        labels, scores = aggregate_studies(validation, val_logits, LABELS)
        auc = metrics(labels, scores)['macro_auroc']
        row = {'epoch': epoch, 'batch_size': args.batch_size, 'training_images_seen': seen,
               'training_loss': train_loss / seen, 'validation_loss': val_loss,
               'validation_macro_auroc': auc, 'elapsed_seconds': elapsed + time.monotonic() - started}
        history.append(row)
        improved = auc is not None and auc > best
        if improved:
            best, best_epoch, stale = auc, epoch, 0
        else:
            stale += 1
        config.update(selected_epoch=best_epoch, best_validation_macro_auroc=best if best_epoch else None)
        # Commit last first. If interrupted before best is saved, last contains
        # the just-selected state and resume can reconstruct best without loss.
        state = commit_last()
        if improved:
            atomic_torch_save(best_payload(state, config), out / 'best.pt')
        del state
        write_history(history, out)
        print(json.dumps(row, allow_nan=False), flush=True)
    if best_epoch == 0:
        raise RuntimeError('No defined five-label validation macro AUROC; test evaluation not performed')
    checkpoint = torch.load(out / 'best.pt', map_location='cpu', weights_only=True)
    if checkpoint.get('protocol_sha256') != config['protocol_sha256']:
        raise ValueError('Best checkpoint fingerprint mismatch')
    model.load_state_dict(checkpoint['state_dict'])
    del checkpoint
    config.update(status='trained_pending_external', selected_epoch=best_epoch, epochs_run=epoch,
                  best_validation_macro_auroc=best,
                  elapsed_seconds=elapsed + time.monotonic() - started,
                  checkpoint_sha256=sha256(out / 'best.pt'))
    save_json(config, out / 'protocol.json')
    save_json({'status': 'trained', 'protocol_sha256': config['protocol_sha256'],
               'checkpoint_sha256': config['checkpoint_sha256'], 'selected_epoch': best_epoch,
               'epochs_run': epoch, 'created_utc': datetime.now(timezone.utc).isoformat()}, out / 'trained.json')
    evaluate_frozen(model, transform, frame, args, config, validation_only=args.defer_external)
    print('Finished ' + config['status'] + ': ' + str(out), flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=METHODS)
    parser.add_argument('--fraction', type=float, choices=[.01, .1, 1.])
    parser.add_argument('--manifest')
    parser.add_argument('--output', required=True, help='Empty directory for this one method/fraction/seed fit')
    parser.add_argument('--audit', help='vlm_data.py data_audit.json; default is beside manifest if present')
    parser.add_argument('--allow-partial', action='store_true',
                        help='Explicitly label incomplete/unverified MIMIC cohorts as pilots')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--patience', type=int, default=7)
    parser.add_argument('--seed', type=int, default=42, help='Optimization and evaluation seed')
    parser.add_argument('--subset-seed', type=int, default=42, help='Common nested patient-selection seed')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight-decay', type=float, default=.01)
    parser.add_argument('--bootstrap', type=int, default=200)
    parser.add_argument('--device', help='Default: cuda if available, otherwise cpu')
    parser.add_argument('--resume', action='store_true', help='Resume a matching last.pt at an epoch boundary')
    parser.add_argument('--defer-external', action='store_true', help='Train/select using validation; leave all test evaluation for later')
    parser.add_argument('--evaluate-only', action='store_true', help='Evaluate a trained best.pt; method/fraction/manifest can be inferred')
    parser.add_argument('--vlm-checkpoint', help='Optional continued-pretraining checkpoint for downstream visual LoRA')
    args = parser.parse_args()
    if args.evaluate_only:
        evaluate_only(args)
    else:
        if args.method is None or args.fraction is None or args.manifest is None:
            parser.error('training requires --method, --fraction and --manifest')
        run(args)


if __name__ == '__main__':
    main()
