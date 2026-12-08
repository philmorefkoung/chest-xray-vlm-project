"""CPU unit tests for the project-authored optimization components."""
from pathlib import Path
import sys
import unittest

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vlm_training import (SymmetricInfoNCE, LoRALinear, inject_lora,
                          masked_bce_with_logits, LinearProbe, VLMClassifier)


class TrainingComponentsTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)

    def test_contrastive_symmetry_scale_gradients_and_alignment(self):
        image = torch.randn(8, 12, requires_grad=True)
        text = torch.randn(8, 12, requires_grad=True)
        criterion = SymmetricInfoNCE()
        loss = criterion(image, text)
        self.assertTrue(torch.allclose(loss, criterion(text, image)))
        loss.backward()
        for gradient in (image.grad, text.grad, criterion.logit_scale.grad):
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(float(gradient.abs().sum()), 0)
        orthogonal = torch.eye(8)
        self.assertLess(float(criterion(orthogonal, orthogonal).detach()),
                        float(criterion(orthogonal, orthogonal.roll(1, 0)).detach()))

    def test_float32_loss_inside_autocast_and_scale_bounds(self):
        criterion = SymmetricInfoNCE()
        with torch.no_grad():
            criterion.logit_scale.fill_(1000)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = criterion(torch.randn(4, 7), torch.randn(4, 7))
        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss))
        criterion.clamp_logit_scale_()
        self.assertAlmostEqual(float(criterion.temperature.detach()), 0.01, places=6)
        with self.assertRaises(ValueError):
            criterion(torch.randn(1, 7), torch.randn(1, 7))

    def test_lora_initial_noop_then_update_with_frozen_base(self):
        base = nn.Linear(7, 5)
        x = torch.randn(9, 7)
        expected = base(x).detach().clone()
        original = {k: v.clone() for k, v in base.state_dict().items()}
        layer = LoRALinear(base, rank=3, alpha=6)
        self.assertTrue(torch.equal(layer(x), expected))
        optimizer = torch.optim.SGD([p for p in layer.parameters() if p.requires_grad], lr=0.1)
        for _ in range(3):
            optimizer.zero_grad()
            layer(x).square().mean().backward()
            optimizer.step()
        self.assertFalse(torch.equal(layer(x), expected))
        for name, parameter in base.named_parameters():
            self.assertFalse(parameter.requires_grad)
            self.assertIsNone(parameter.grad)
            self.assertTrue(torch.equal(parameter, original[name]))
        self.assertGreater(float(layer.lora_A.grad.abs().sum()), 0)
        self.assertGreater(float(layer.lora_B.grad.abs().sum()), 0)

    def test_injection_targets_attention_and_freezes_other_parameters(self):
        class Attention(nn.Module):
            def __init__(self):
                super().__init__()
                self.qkv = nn.Linear(6, 18)
                self.proj = nn.Linear(6, 6)
        class ToyEncoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.attn = Attention()
                self.mlp = nn.Linear(6, 6)
        encoder = ToyEncoder()
        names = inject_lora(encoder, rank=2, alpha=4)
        self.assertEqual(names, ["attn.qkv", "attn.proj"])
        self.assertTrue(all("lora_" in name for name, p in encoder.named_parameters() if p.requires_grad))
        with self.assertRaises(ValueError):
            inject_lora(encoder)
        unmatched = nn.Sequential(nn.Linear(3, 3))
        with self.assertRaises(ValueError):
            inject_lora(unmatched)
        self.assertTrue(all(p.requires_grad for p in unmatched.parameters()))

    def test_masked_bce_ignores_unknown_cells_and_validates_labels(self):
        logits = torch.tensor([[0.3, -2.0], [0.1, 3.0]], requires_grad=True)
        labels = torch.tensor([[1.0, float("nan")], [0.0, -1.0]])
        mask = torch.tensor([[True, False], [True, False]])
        loss = masked_bce_with_logits(logits, labels, mask)
        expected = F.binary_cross_entropy_with_logits(logits[:, 0], labels[:, 0])
        self.assertTrue(torch.allclose(loss, expected))
        loss.backward()
        self.assertTrue(torch.equal(logits.grad[:, 1], torch.zeros(2)))
        with self.assertRaises(ValueError):
            masked_bce_with_logits(logits, labels)
        with self.assertRaises(ValueError):
            masked_bce_with_logits(logits, labels, torch.zeros_like(mask))

    def test_linear_probe_detaches_features(self):
        features = torch.randn(3, 7, requires_grad=True)
        probe = LinearProbe(7)
        probe(features).sum().backward()
        self.assertIsNone(features.grad)
        self.assertIsNotNone(probe.head.weight.grad)

    def test_frozen_encoder_preserves_batchnorm_statistics(self):
        encoder = nn.Sequential(nn.Linear(7, 7), nn.BatchNorm1d(7), nn.Dropout(0.5))
        classifier = VLMClassifier(encoder, 7, freeze_encoder=True)
        classifier.train()
        original_mean = encoder[1].running_mean.clone()
        classifier(torch.randn(6, 7)).sum().backward()
        self.assertFalse(encoder.training)
        self.assertTrue(classifier.head.training)
        self.assertTrue(torch.equal(original_mean, encoder[1].running_mean))
        self.assertTrue(all(p.grad is None for p in encoder.parameters()))
        self.assertIsNotNone(classifier.head.weight.grad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
