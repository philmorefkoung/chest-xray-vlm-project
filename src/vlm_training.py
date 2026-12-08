"""Project-authored contrastive, PEFT, and multilabel training components.

This module needs only PyTorch. It does not download models or data. Callers
must keep official patient splits separate and construct image/report batches
without repeated studies or duplicate reports: the diagonal contrastive loss
below treats every off-diagonal pair as a negative.
"""
from __future__ import annotations

import math
import re
from typing import Iterable

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class SymmetricInfoNCE(nn.Module):
    """Image-to-text and text-to-image cross-entropy with learned temperature.

    ``logit_scale`` is log(1 / temperature) and must be included in the
    optimizer. For image vectors I and text vectors T, both row-normalized,
    S = exp(logit_scale) * I @ T.T and the objective is
    (CE(S, arange(N)) + CE(S.T, arange(N))) / 2.

    The similarity matrix and loss are computed in float32 even inside AMP.
    Scale is bounded to [1e-3, 100] to prevent runaway inverse temperature.
    Call ``clamp_logit_scale_()`` after optimizer steps to keep the underlying
    parameter in this interval, rather than relying only on the forward clamp.
    """

    def __init__(self, temperature: float = 0.07,
                 min_scale: float = 1e-3, max_scale: float = 100.0):
        super().__init__()
        if not (math.isfinite(min_scale) and math.isfinite(max_scale)
                and 0 < min_scale < max_scale):
            raise ValueError("Require finite 0 < min_scale < max_scale")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be positive and finite")
        initial_scale = 1.0 / temperature
        if not min_scale <= initial_scale <= max_scale:
            raise ValueError("Initial inverse temperature is outside scale bounds")
        self.min_log_scale = math.log(min_scale)
        self.max_log_scale = math.log(max_scale)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(initial_scale), dtype=torch.float32))

    @property
    def temperature(self) -> Tensor:
        return self.logit_scale.clamp(self.min_log_scale, self.max_log_scale).neg().exp()

    @torch.no_grad()
    def clamp_logit_scale_(self) -> "SymmetricInfoNCE":
        self.logit_scale.clamp_(self.min_log_scale, self.max_log_scale)
        return self

    def forward(self, image_features: Tensor, text_features: Tensor) -> Tensor:
        if image_features.ndim != 2 or text_features.ndim != 2:
            raise ValueError("Image and text features must both have shape [batch, embedding]")
        if image_features.shape != text_features.shape or image_features.shape[0] < 2:
            raise ValueError("Require matching feature shapes and at least two image/report pairs")
        if image_features.device != text_features.device or self.logit_scale.device != image_features.device:
            raise ValueError("Features and contrastive objective must be on the same device")
        if not image_features.is_floating_point() or not text_features.is_floating_point():
            raise TypeError("Features must be floating point tensors")
        with torch.autocast(device_type=image_features.device.type, enabled=False):
            image = F.normalize(image_features.float(), dim=-1)
            text = F.normalize(text_features.float(), dim=-1)
            scale = self.logit_scale.float().clamp(self.min_log_scale, self.max_log_scale).exp()
            logits = scale * (image @ text.T)
            targets = torch.arange(len(image), device=image.device)
            image_loss = F.cross_entropy(logits, targets)
            text_loss = F.cross_entropy(logits.T, targets)
            loss = 0.5 * (image_loss + text_loss)
        return loss


class LoRALinear(nn.Module):
    """A frozen pretrained linear layer plus an independently trainable update.

    output = base(x) + (alpha / rank) * B(A(dropout(x))).
    B starts at zero, so inserting this module initially preserves the model
    exactly. The original linear module and its bias are retained and frozen.
    """

    def __init__(self, base: nn.Linear, rank: int = 8,
                 alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError("LoRALinear requires an nn.Linear base")
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
            raise ValueError("rank must be a positive integer")
        if not math.isfinite(alpha) or alpha <= 0 or not 0 <= dropout < 1:
            raise ValueError("Require positive finite alpha and dropout in [0, 1)")
        self.base = base
        self.base.requires_grad_(False)
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / rank
        self.dropout = nn.Dropout(dropout)
        kwargs = {"device": base.weight.device, "dtype": base.weight.dtype}
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, **kwargs))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, **kwargs))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    def forward(self, inputs: Tensor) -> Tensor:
        update = F.linear(F.linear(self.dropout(inputs), self.lora_A), self.lora_B)
        return self.base(inputs) + update * self.scaling


_VISION_ATTENTION = re.compile(r"(?:^|\.)attn\.(?:qkv|proj)$")
_BERT_ATTENTION = re.compile(r"(?:^|\.)attention\.(?:self\.(?:query|key|value)|output\.dense)$")


def inject_lora(model: nn.Module, rank: int = 8, alpha: float = 16.0,
                dropout: float = 0.0, *, include_text: bool = False,
                target_names: Iterable[str] | None = None) -> list[str]:
    """Freeze an encoder and replace attention linear layers with LoRA modules.

    Defaults target timm ViT ``blocks.N.attn.qkv`` and ``attn.proj`` layers.
    ``include_text=True`` additionally targets Hugging Face BERT attention.
    For a different encoder, pass exact ``named_modules()`` paths via
    ``target_names``. The selected paths are returned for the run manifest.
    A no-match or repeated injection raises before modifying the model.

    Call this on the encoder before creating a new classification head. For
    contrastive PEFT on both encoders, call it on the entire CLIP model with
    include_text=True, or inject visual and text encoders separately.
    """
    if any(isinstance(module, LoRALinear) for module in model.modules()):
        raise ValueError("LoRA is already present; do not inject the same model twice")
    available = dict(model.named_modules())
    if target_names is not None:
        selected = list(dict.fromkeys(target_names))
        if any(name not in available or not isinstance(available[name], nn.Linear) for name in selected):
            raise ValueError("Every explicit target must name an existing nn.Linear layer")
    else:
        selected = [name for name, module in available.items()
                    if isinstance(module, nn.Linear)
                    and (_VISION_ATTENTION.search(name)
                         or (include_text and _BERT_ATTENTION.search(name)))]
    if not selected or "" in selected:
        raise ValueError("No attention linear layers matched; inspect named_modules or give target_names")
    # Construct all replacements before mutation, so invalid hyperparameters
    # cannot leave a partially rewritten encoder.
    replacements = {name: LoRALinear(available[name], rank, alpha, dropout) for name in selected}
    model.requires_grad_(False)
    for name, replacement in replacements.items():
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child_name, replacement)
        replacement.lora_A.requires_grad_(True)
        replacement.lora_B.requires_grad_(True)
    return selected


def masked_bce_with_logits(logits: Tensor, labels: Tensor,
                           observed: Tensor | None = None,
                           pos_weight: Tensor | None = None) -> Tensor:
    """Average BCE over observed label cells, with explicit missingness handling.

    Uncertainty policy belongs in the data adapter. Labels supplied at observed
    cells must already be finite binary values. Unknown cells may contain NaN
    or -1 only when their observed mask is False.
    """
    if logits.ndim != 2 or logits.shape != labels.shape:
        raise ValueError("Logits and labels must have the same [batch, labels] shape")
    if observed is None:
        observed = torch.ones_like(labels, dtype=torch.bool)
    if observed.dtype != torch.bool or observed.shape != labels.shape:
        raise ValueError("observed must be a boolean tensor matching labels")
    if labels.device != logits.device or observed.device != logits.device:
        raise ValueError("Logits, labels, and observed mask must share a device")
    if not bool(observed.any()):
        raise ValueError("Batch contains no observed labels")
    if bool((observed & (~torch.isfinite(labels) | ((labels != 0) & (labels != 1)))).any()):
        raise ValueError("Observed labels must be finite and binary")
    safe_labels = torch.where(observed, labels, torch.zeros_like(labels)).float()
    losses = F.binary_cross_entropy_with_logits(logits.float(), safe_labels,
                                               reduction="none", pos_weight=pos_weight)
    return losses.masked_select(observed).mean()


class LinearProbe(nn.Module):
    """Multilabel linear head that detaches precomputed encoder features."""

    def __init__(self, feature_dim: int, num_labels: int = 5, normalize: bool = False):
        super().__init__()
        self.normalize = normalize
        self.head = nn.Linear(feature_dim, num_labels)

    def forward(self, features: Tensor) -> Tensor:
        features = features.detach()
        if self.normalize:
            features = F.normalize(features, dim=-1)
        return self.head(features)


class VLMClassifier(nn.Module):
    """Image encoder plus a new multilabel head for frozen, full, or PEFT fits.

    An OpenCLIP model can be supplied directly (its ``encode_image`` is used),
    or a visual tower whose forward returns [batch, feature_dim]. Inject LoRA
    first and leave freeze_encoder=False to train adapters through this wrapper.
    freeze_encoder=True freezes all encoder parameters and keeps its stochastic
    and running-statistic layers in evaluation mode during classifier training.
    """

    def __init__(self, encoder: nn.Module, feature_dim: int, num_labels: int = 5,
                 *, freeze_encoder: bool = False, normalize: bool = False):
        super().__init__()
        self.encoder = encoder
        self.freeze_encoder = freeze_encoder
        self.normalize = normalize
        if freeze_encoder:
            self.encoder.requires_grad_(False)
            self.encoder.eval()
        self.head = nn.Linear(feature_dim, num_labels)

    def train(self, mode: bool = True) -> "VLMClassifier":
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def forward(self, images: Tensor) -> Tensor:
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_encoder):
            if hasattr(self.encoder, "encode_image"):
                features = self.encoder.encode_image(images)
            else:
                features = self.encoder(images)
        if not isinstance(features, Tensor) or features.ndim != 2:
            raise ValueError("Image encoder must return a [batch, feature_dim] tensor")
        if self.normalize:
            features = F.normalize(features, dim=-1)
        return self.head(features)


def trainable_parameter_counts(model: nn.Module) -> dict[str, int]:
    """Record actual adapter/head capacity in experiment metadata."""
    return {"trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "total": sum(p.numel() for p in model.parameters())}
