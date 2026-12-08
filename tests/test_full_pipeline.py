"""Synthetic CPU-only validation of staging, resumption and completeness gates.

These fixtures are not research observations and never touch real datasets.
"""
import argparse
import gc
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import run_experiments as runner
from vlm_data import LABELS, cohort_counts, require_complete_cohort, training_patient_subset
from vlm_metrics import StudyAggregator, multilabel_metrics


class SyntheticTransform:
    def __call__(self, image):
        return torch.tensor(np.asarray(image).transpose(2, 0, 1).copy(), dtype=torch.float32) / 255.


class SyntheticEncoder(torch.nn.Module):
    def __init__(self, fail_after=None):
        super().__init__()
        self.logit_scale = torch.nn.Parameter(torch.tensor(0.))
        self.loader_provenance = {'synthetic_test_model': True, 'weights_sha256': 'synthetic-only'}
        self.fail_after, self.calls, self.rows_seen = fail_after, 0, 0

    def encode_image(self, images, normalize=True):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise RuntimeError('Intentional synthetic interruption')
        self.rows_seen += len(images)
        values = torch.cat([images.mean((2, 3)), images.std((2, 3))], dim=1)
        return torch.nn.functional.normalize(values, dim=-1)

    def encode_text(self, tokens, normalize=True):
        return torch.nn.functional.normalize(tokens.float(), dim=-1)


def synthetic_frame(root):
    rows = []
    for dataset, split, count in [('mimic', 'train', 20), ('mimic', 'validate', 10),
                                   ('mimic', 'test', 10), ('chexpert', 'test', 8), ('vindr', 'test', 8)]:
        for i in range(count):
            identity = f'{dataset}_{split}_{i:03}'
            row = {'dataset': dataset, 'image_id': identity, 'patient_id': identity,
                   'study_id': identity, 'split': split, 'path': str(root / (identity + '.png')), 'view': 'PA'}
            for j, label in enumerate(LABELS):
                row[label] = 0 if dataset == 'vindr' and label == 'Edema' else (i + j) % 2
            rows.append(row)
    return pd.DataFrame(rows)


def write_audit(frame, path):
    audit = {'datasets': {}}
    for dataset, key in [('mimic', 'official_eligible_frontal'), ('chexpert', 'official_frontal'), ('vindr', 'official_test')]:
        audit['datasets'][dataset] = {key: cohort_counts(frame.loc[frame.dataset.eq(dataset)])}
    path.write_text(json.dumps(audit))


def args_for(root):
    return argparse.Namespace(manifest=root / 'manifest.csv', cache=root / 'features', output=root / 'probe',
                              audit=root / 'audit.json', allow_partial=False, checkpoint=None, device='cpu',
                              workers=0, batch_size=2, threads=1, seed=9, subset_seed=42,
                              epochs=2, patience=2, lr=.01, weight_decay=.01, probe_batch_size=8,
                              defer_external=True, bootstrap=3, bootstrap_seed=None)


class FullPipelineTests(unittest.TestCase):
    def test_guard_rejects_missing_test_and_changed_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frame = synthetic_frame(root)
            audit = root / 'audit.json'
            write_audit(frame, audit)
            self.assertTrue(require_complete_cohort(frame, audit)['complete'])
            incomplete = frame.loc[~(frame.dataset.eq('mimic') & frame.split.eq('test'))]
            with self.assertRaises(ValueError):
                require_complete_cohort(incomplete, audit)
            self.assertFalse(require_complete_cohort(incomplete, audit, True)['complete'])
            changed = frame.copy()
            changed.loc[0, 'Edema'] = 1 - changed.loc[0, 'Edema']
            with self.assertRaises(ValueError):
                require_complete_cohort(changed, audit)

    def test_patient_subset_is_nested_and_stable_under_row_reordering(self):
        frame = synthetic_frame(Path('.'))
        subsets = [set(training_patient_subset(frame, fraction, 42)[1]) for fraction in [.01, .1, 1.]]
        self.assertTrue(subsets[0] <= subsets[1] <= subsets[2])
        reordered = frame.sample(frac=1, random_state=13).reset_index(drop=True)
        for fraction in [.01, .1, 1.]:
            self.assertEqual(training_patient_subset(frame, fraction, 42)[1].tolist(),
                             training_patient_subset(reordered, fraction, 42)[1].tolist())

    def test_vectorized_study_aggregation_and_fixed_threshold_metrics(self):
        frame = synthetic_frame(Path('.')).iloc[:4].copy()
        frame.loc[2, ['patient_id', 'study_id']] = frame.loc[0, ['patient_id', 'study_id']].values
        frame.loc[2, LABELS] = frame.loc[0, LABELS].values
        frame.loc[2, 'view'] = 'AP'
        scores = np.arange(20).reshape(4, 5).astype(float)
        groups = StudyAggregator(frame)
        np.testing.assert_allclose(groups.aggregate(scores)[0], (scores[0] + scores[2]) / 2)
        self.assertEqual(groups.metadata.iloc[0]['view'], 'mixed')
        y = np.array([[0] * 5, [1] * 5])
        result = multilabel_metrics(y, np.array([[-2.] * 5, [2.] * 5]), threshold_metrics=True)
        self.assertEqual(result['macro_f1'], 1.)
        self.assertAlmostEqual(result['macro_brier'], (1 / (1 + np.exp(2))) ** 2)

    def test_stable_transform_identity_ignores_callable_memory_addresses(self):
        from torchvision import transforms
        def image_function(image):
            return image
        a = transforms.Compose([transforms.Resize(224), image_function, transforms.ToTensor(),
                                transforms.Normalize([.5] * 3, [.2] * 3)])
        b = transforms.Compose([transforms.Resize(224), image_function, transforms.ToTensor(),
                                transforms.Normalize([.5] * 3, [.2] * 3)])
        self.assertEqual(runner.stable_transform_config(a), runner.stable_transform_config(b))
        self.assertNotIn('0x', json.dumps(runner.stable_transform_config(a)))

    def test_feature_extraction_resumes_only_missing_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frame = synthetic_frame(root).iloc[:6].copy()
            for i, row in frame.iterrows():
                Image.fromarray(np.full((8, 8, 3), 20 + i * 20, dtype=np.uint8)).save(row.path)
            args = args_for(root)
            args.allow_partial, args.audit = True, None
            frame.to_csv(args.manifest, index=False)
            first = SyntheticEncoder(fail_after=1)
            tokenizer = lambda text, context_length=256: torch.arange(len(text) * 6).reshape(len(text), 6) + 1
            with patch.object(runner.runtime, 'load_biomedclip', return_value=(first, SyntheticTransform(), tokenizer)):
                with self.assertRaisesRegex(RuntimeError, 'Intentional'):
                    runner.extract(args)
            self.assertEqual(int(np.load(args.cache / 'done.npy').sum()), 2)
            second = SyntheticEncoder()
            with patch.object(runner.runtime, 'load_biomedclip', return_value=(second, SyntheticTransform(), tokenizer)):
                runner.extract(args)
            self.assertEqual(second.rows_seen, 4)
            before = (args.cache / 'metadata.json').read_bytes()
            third = SyntheticEncoder()
            with patch.object(runner.runtime, 'load_biomedclip', return_value=(third, SyntheticTransform(), tokenizer)):
                runner.extract(args)
            self.assertEqual(third.rows_seen, 0)
            self.assertEqual(before, (args.cache / 'metadata.json').read_bytes())
            data, meta = runner.load_feature_cache(args.cache, args.manifest)
            self.assertTrue(meta['complete'])
            self.assertEqual(data['features'].shape, (6, 6))
            data['features']._mmap.close()
            del data
            gc.collect()

    def test_probe_defers_predictions_then_evaluates_verified_checkpoints(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = args_for(root)
            frame = synthetic_frame(root)
            frame.to_csv(args.manifest, index=False)
            write_audit(frame, args.audit)
            args.cache = root / 'synthetic_features.npz'
            rng = np.random.default_rng(11)
            features = rng.normal(size=(len(frame), 6)).astype(np.float32)
            prompt = rng.normal(size=(10, 6)).astype(np.float32)
            np.savez_compressed(args.cache, features=features, primary=prompt, wording_sensitivity=prompt + .1, logit_scale=1.)
            runner.save_json({'synthetic_test_fixture': True, 'manifest_sha256': runner.digest(args.manifest),
                              'model': runner.runtime.MODEL_ID, 'image_count': len(frame),
                              'prompts': runner.PROMPTS}, str(args.cache) + '.json')
            with patch.object(runner, 'plots'):
                runner.probe(args)
            self.assertTrue((args.output / 'trained.json').exists())
            self.assertFalse((args.output / 'results.json').exists())
            self.assertFalse((args.output / 'image_logits.npz').exists())
            before = [runner.digest(args.output / f'linear_probe_{f:g}.pt') for f in runner.FRACTIONS]
            with patch.object(runner, 'plots'):
                runner.probe(args)
                runner.final_evaluate(args)
            after = [runner.digest(args.output / f'linear_probe_{f:g}.pt') for f in runner.FRACTIONS]
            self.assertEqual(before, after)
            results = json.loads((args.output / 'results.json').read_text())
            self.assertEqual(len(results), 20)
            for result in results:
                predfile = args.output / result['predictions_file']
                self.assertEqual(runner.digest(predfile), result['predictions_sha256'])
                with np.load(predfile) as prediction:
                    self.assertEqual(prediction['logits'].shape, (result['images'], 5))
                    self.assertEqual(prediction['manifest_sha256'].item(), runner.digest(args.manifest))
                self.assertEqual(result['bootstrap_seed'], args.seed)
                if result['dataset'] == 'vindr':
                    self.assertIsNone(result['macro_auroc'])
                    self.assertIsNotNone(result['supplemental_macro4_auroc'])
            self.assertTrue(json.loads((args.output / 'completed.json').read_text())['complete'])
            with patch.object(runner, 'plots'):
                runner.final_evaluate(args)
            checkpoint = args.output / 'linear_probe_1.pt'
            checkpoint.write_bytes(checkpoint.read_bytes() + b'corruption')
            with self.assertRaises(ValueError):
                runner.final_evaluate(args)


if __name__ == '__main__':
    unittest.main()
