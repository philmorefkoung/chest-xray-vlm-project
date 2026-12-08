"""Synthetic-only model factory and restart checks; no clinical data is used.

Run --pretrained-smoke explicitly to load the five real ImageNet checkpoints
and check a two-image CUDA forward/backward pass for each architecture.
"""
import argparse
import gc
import json
from pathlib import Path
import sys
import time
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import runtime
import train_image_models as trainer


class TransformChecks(unittest.TestCase):
    def test_cached_and_uncached_pixels_match(self):
        import numpy as np
        import torch
        from PIL import Image
        from torchvision import transforms as T
        image = Image.fromarray(np.random.default_rng(12).integers(0, 256, (311, 427, 3), dtype=np.uint8))
        geometry = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC, antialias=True),
                              T.CenterCrop(224)])
        uncached = trainer.shared_transform([.485, .456, .406], [.229, .224, .225])(image)
        cached = trainer.shared_transform([.485, .456, .406], [.229, .224, .225], cached=True)(geometry(image))
        self.assertEqual(tuple(cached.shape), (3, 224, 224))
        self.assertTrue(torch.equal(uncached, cached))

    def test_resume_rejects_changed_scientific_recipe(self):
        previous = {'method': 'vit', 'fraction': .1, 'seed': 42, 'manifest_sha256': 'a'}
        for key, value in [('method', 'swin_t'), ('fraction', 1.), ('seed', 1), ('manifest_sha256', 'b')]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                trainer.check_resume_contract(previous, dict(previous, **{key: value}))

    def test_merging_pretraining_adapters_preserves_visual_function(self):
        import torch
        from vlm_training import LoRALinear
        torch.manual_seed(13)
        visual = torch.nn.Module()
        visual.attn = torch.nn.Module()
        visual.attn.qkv = LoRALinear(torch.nn.Linear(4, 3), rank=2, alpha=4)
        with torch.no_grad():
            visual.attn.qkv.lora_B.normal_()
        inputs = torch.randn(7, 4)
        expected = visual.attn.qkv(inputs).detach()
        self.assertEqual(trainer.merge_visual_adapters(visual), ['attn.qkv'])
        self.assertIsInstance(visual.attn.qkv, torch.nn.Linear)
        self.assertTrue(torch.allclose(expected, visual.attn.qkv(inputs), atol=1e-6, rtol=1e-6))

    def test_atomic_epoch_resume_matches_uninterrupted_optimization(self):
        import numpy as np
        import pandas as pd
        import torch
        from PIL import Image
        from run_experiments import LABELS
        work = runtime.ROOT / 'work'
        work.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='synthetic-resume-', dir=work) as directory:
            root = Path(directory).resolve()
            self.assertIn(work.resolve(), root.parents)
            rows = []
            rng = np.random.default_rng(123)
            for split, number in [('train', 8), ('validate', 4), ('test', 4)]:
                for index in range(number):
                    name = f'{split}_{index}'
                    image = root / (name + '.png')
                    Image.fromarray(rng.integers(0, 256, (16, 19, 3), dtype=np.uint8)).save(image)
                    rows.append(dict(dataset='mimic', split=split, image_id=name, study_id=name,
                                     patient_id=name, path=str(image), view='AP',
                                     **{label: index % 2 for label in LABELS}))
            manifest = root / 'manifest.csv'
            pd.DataFrame(rows).to_csv(manifest, index=False)

            def factory(method, device, **kwargs):
                model = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
                                            torch.nn.Dropout(.3), torch.nn.Linear(3, 5)).to(device)
                return model, trainer.shared_transform([.5] * 3, [.5] * 3), {
                    'backbone': 'synthetic_toy', 'weights': 'none', 'classifier_path': '3'}

            def arguments(out, resume=False):
                return argparse.Namespace(method='resnet50', fraction=1., manifest=str(manifest),
                    output=str(out), audit=None, allow_partial=True, epochs=3, patience=7,
                    seed=42, subset_seed=42, batch_size=4, workers=0, lr=.01, weight_decay=.01,
                    bootstrap=0, device='cpu', resume=resume, defer_external=True,
                    evaluate_only=False, vlm_checkpoint=None)

            whole, restarted = root / 'whole', root / 'restarted'
            real_save = trainer.atomic_torch_save

            def interrupted_save(value, path):
                real_save(value, path)
                if Path(path).name == 'last.pt' and value.get('epoch') == 1:
                    raise RuntimeError('simulated interruption after last commit, before best commit')

            with patch.object(trainer, 'build_model', factory):
                trainer.run(arguments(whole))
                with patch.object(trainer, 'atomic_torch_save', interrupted_save):
                    with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                        trainer.run(arguments(restarted))
                self.assertFalse((restarted / 'best.pt').exists())
                trainer.run(arguments(restarted, resume=True))
                left = torch.load(whole / 'last.pt', weights_only=True)
                right = torch.load(restarted / 'last.pt', weights_only=True)
                self.assertEqual(left['epoch'], 3)
                self.assertEqual(left['best_epoch'], right['best_epoch'])
                for key in left['state_dict']:
                    self.assertTrue(torch.equal(left['state_dict'][key], right['state_dict'][key]), key)
                for a, b in zip(left['history'], right['history']):
                    self.assertEqual(a['training_loss'], b['training_loss'])
                    self.assertEqual(a['validation_macro_auroc'], b['validation_macro_auroc'])
                self.assertTrue((restarted / 'trained.json').is_file())
                self.assertFalse((restarted / 'completed.json').exists())
                results = json.loads((restarted / 'results.json').read_text())
                self.assertEqual([(r['dataset'], r['split']) for r in results], [('mimic', 'validate')])
                trainer.evaluate_only(arguments(restarted))
                self.assertTrue((restarted / 'completed.json').is_file())
                with np.load(restarted / 'predictions_mimic_test.npz', allow_pickle=False) as predictions:
                    self.assertEqual(predictions['logits'].shape, (4, 5))
                    self.assertTrue(np.array_equal(predictions['row_index'], [12, 13, 14, 15]))


def pretrained_smoke(destination):
    import torch
    from vlm_training import masked_bce_with_logits, trainable_parameter_counts
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the authorized pretrained GPU smoke')
    results = []
    for method in ['resnet50', 'densenet121', 'convnext_tiny', 'vit', 'swin_t']:
        torch.manual_seed(42)
        started = time.monotonic()
        model, transform, provenance = trainer.build_model(method, torch.device('cuda'))
        model.train()
        images = torch.randn(2, 3, 224, 224, device='cuda')
        labels = torch.tensor([[0., 1., 0., 1., 0.], [1., 0., 1., 0., 1.]], device='cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(images)
            loss = masked_bce_with_logits(logits, labels)
        assert tuple(logits.shape) == (2, 5) and torch.isfinite(logits).all() and torch.isfinite(loss)
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.requires_grad]
        assert all(g is not None and torch.isfinite(g).all() for g in gradients)
        classifier = model.get_submodule(provenance['classifier_path'])
        assert classifier.weight.grad.abs().sum() > 0
        torch.cuda.synchronize()
        row = {'method': method, 'status': 'passed', 'batch_size': 2,
               'logits_shape': list(logits.shape), 'loss': float(loss.detach()),
               'all_trainable_gradients_finite': True, 'classifier_gradient_nonzero': True,
               'parameters': trainable_parameter_counts(model), 'pretrained_provenance': provenance,
               'preprocessing': trainer.transform_metadata(transform),
               'seconds': time.monotonic() - started}
        results.append(row)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps({'scope': 'synthetic GPU checks; no dataset fitting',
                                            'torch': str(torch.__version__),
                                            'gpu': torch.cuda.get_device_name(0), 'results': results}, indent=2))
        print(json.dumps({'method': method, 'status': 'passed', 'seconds': row['seconds']}), flush=True)
        del model, images, labels, logits, loss, gradients, classifier
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pretrained-smoke', action='store_true')
    parser.add_argument('--output', type=Path, default=runtime.ROOT / 'work' / 'model_factory_smoke.json')
    args, remaining = parser.parse_known_args()
    if args.pretrained_smoke:
        pretrained_smoke(args.output)
    else:
        unittest.main(argv=[sys.argv[0]] + remaining)
