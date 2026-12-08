"""Auditable gradient-times-input explanations of BiomedCLIP binary prompt scores.

Examples are image-level descriptive cases at the fixed, uncalibrated zero-logit
threshold, not the study-level decisions used for primary evaluation. Only
MIMIC validation and external test examples are selected. Model choices are not
changed based on these examples.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import runtime
import numpy as np
import pandas as pd
import torch

from run_experiments import LABELS, PROMPTS, digest, load_frame
from vlm_data import load_rgb


TARGET_PRIORITY = ["Atelectasis", "Cardiomegaly"]
OUTCOMES = ["TP", "FP", "FN"]
COHORTS = [("mimic", "validate"), ("chexpert", "test"), ("vindr", "test")]


def outcome(label, score):
    predicted = float(score) >= 0.0
    return ("T" if predicted == bool(label) else "F") + ("P" if predicted else "N")


def select_candidates(frame, scores):
    """One deterministic TP/FP/FN per dataset; disease priority then image ID."""
    if scores.shape != (len(frame), len(LABELS)):
        raise ValueError("Cached scores are not aligned with the manifest")
    selected, unavailable = [], []
    for dataset, split in COHORTS:
        cohort = frame.loc[frame.dataset.eq(dataset) & frame.split.eq(split)].copy()
        order_columns = [c for c in ["image_id", "path"] if c in cohort]
        cohort = cohort.sort_values(order_columns, kind="stable")
        for desired in OUTCOMES:
            candidates = []
            for label in TARGET_PRIORITY:
                j = LABELS.index(label)
                for index, row in cohort.iterrows():
                    if outcome(row[label], scores[index, j]) == desired:
                        candidates.append({"row_index": int(index), "label": label,
                                           "label_index": j, "desired_outcome": desired,
                                           "dataset": dataset, "split": split})
            if candidates:
                selected.append(candidates)
            else:
                unavailable.append({"dataset": dataset, "split": split, "outcome": desired,
                                    "reason": "No matching example for either prespecified target."})
    return selected, unavailable


def normalization_values(preprocess):
    transforms = getattr(preprocess, "transforms", [preprocess])
    normalization = [t for t in transforms if hasattr(t, "mean") and hasattr(t, "std")]
    if len(normalization) != 1:
        raise ValueError("Need exactly one explicit normalization transform to display the processed input")
    mean = np.asarray(normalization[0].mean, dtype=np.float32).reshape(-1)
    std = np.asarray(normalization[0].std, dtype=np.float32).reshape(-1)
    if mean.size == 1:
        mean = np.repeat(mean, 3)
    if std.size == 1:
        std = np.repeat(std, 3)
    if mean.size != 3 or std.size != 3:
        raise ValueError("Expected three-channel image normalization")
    return mean, std


def attribution(model, processed, text_difference, scale):
    """S = scale * normalized_image_embedding @ (positive_text - negative_text).

    Differentiate S with respect to the normalized, processed image tensor.
    The map is sum_channels(abs(input * dS/dinput)), with no learned surrogate.
    """
    image = processed.unsqueeze(0).to(device=text_difference.device, dtype=torch.float32).detach()
    image.requires_grad_(True)
    with torch.enable_grad(), torch.autocast(device_type=image.device.type, enabled=False):
        features = model.encode_image(image, normalize=True)
        score = (features.float() @ text_difference.float()) * scale
        gradient, = torch.autograd.grad(score.sum(), image, create_graph=False, retain_graph=False)
    if not torch.isfinite(score).all() or not torch.isfinite(gradient).all():
        raise RuntimeError("Nonfinite attribution score or gradient")
    magnitude = (gradient * image).abs().sum(dim=1)[0].detach().cpu().numpy()
    return float(score.detach().cpu().item()), magnitude, float(gradient.norm().detach().cpu().item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    frame = load_frame(args.manifest).reset_index(drop=True)
    metadata = json.loads(Path(str(args.cache) + ".json").read_text(encoding="utf-8"))
    if metadata["manifest_sha256"] != digest(args.manifest):
        raise ValueError("Feature cache and manifest digest disagree")
    if metadata.get("model") != runtime.MODEL_ID:
        raise ValueError("Feature cache was produced by a different model")
    if metadata.get("prompts", {}).get("primary") != [list(part) for part in PROMPTS["primary"]]:
        raise ValueError("Current primary prompt text differs from the cached prompt text")
    cache = np.load(args.cache)
    if len(cache["features"]) != len(frame):
        raise ValueError("Feature row count differs from manifest")
    if "primary" not in cache or np.asarray(cache["primary"]).shape[0] != 2 * len(LABELS):
        raise ValueError("Cache must contain positive and negative primary prompt embeddings")
    text = np.asarray(cache["primary"], dtype=np.float32)
    scale = float(np.asarray(cache["logit_scale"]).item())
    scores = np.asarray(cache["features"], dtype=np.float32) @ (text[:5] - text[5:]).T * scale
    if not np.isfinite(scores).all() or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Cached scores/logit scale are invalid")
    candidate_groups, unavailable = select_candidates(frame, scores)
    if not candidate_groups:
        raise ValueError("No prespecified explanation cases are available")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess, _ = runtime.load_biomedclip(device=device)
    model = model.float().eval()
    model.requires_grad_(False)
    mean, std = normalization_values(preprocess)
    differences = torch.as_tensor(text[:5] - text[5:], dtype=torch.float32, device=device)
    panels, records, maps = [], [], {}
    skipped_precision_changes = []

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for candidates in candidate_groups:
        accepted = False
        # Usually the first candidate is accepted. A near-zero BF16 score can
        # change sign when recomputed in float32; such a row is skipped explicitly.
        for candidate in candidates:
            index, j = candidate["row_index"], candidate["label_index"]
            row = frame.iloc[index]
            processed = preprocess(load_rgb(row.path))
            score, magnitude, grad_norm = attribution(model, processed, differences[j], scale)
            actual_outcome = outcome(row[candidate["label"]], score)
            if actual_outcome != candidate["desired_outcome"]:
                skipped_precision_changes.append({"row_index": index, "label": candidate["label"],
                                                  "cached_score": float(scores[index, j]), "recomputed_score": score})
                continue
            raw = processed.detach().cpu().numpy().transpose(1, 2, 0)
            original = np.clip(raw * std[None, None, :] + mean[None, None, :], 0., 1.)
            upper = float(np.percentile(magnitude, 99))
            if upper <= 0:
                raise RuntimeError("Zero attribution magnitude; refusing to display a fabricated heatmap")
            heat = np.clip(magnitude / upper, 0., 1.)
            color = plt.get_cmap("inferno")(heat)[..., :3]
            alpha = 0.65 * heat[..., None]
            overlay = (1. - alpha) * original + alpha * color
            separator = np.ones((original.shape[0], 4, 3), dtype=np.float32)
            panels.append(np.concatenate([original, separator, overlay], axis=1))
            case_id = f"case_{len(records) + 1:02d}"
            maps[case_id] = magnitude
            probability = float(1. / (1. + np.exp(-np.clip(score, -80., 80.))))
            record = {**candidate, "case_id": case_id,
                      "image_id": str(row.get("image_id", "")), "path": str(row.path),
                      "patient_id": str(row.patient_id), "study_id": str(row.study_id), "view": str(row.get("view", "")),
                      "reference_label": int(row[candidate["label"]]), "predicted_label": int(score >= 0.),
                      "cached_logit": float(scores[index, j]), "recomputed_logit": score,
                      "uncalibrated_sigmoid_score": probability, "observed_outcome": actual_outcome,
                      "gradient_l2_norm": grad_norm, "attribution_99th_percentile": upper,
                      "positive_prompt": PROMPTS["primary"][0][j], "negative_prompt": PROMPTS["primary"][1][j]}
            records.append(record)
            print(json.dumps({"case": case_id, "dataset": row.dataset, "outcome": actual_outcome,
                              "target": candidate["label"], "finite_gradient": True}), flush=True)
            accepted = True
            break
        if not accepted:
            unavailable.append({"dataset": candidates[0]["dataset"], "split": candidates[0]["split"],
                                "outcome": candidates[0]["desired_outcome"],
                                "reason": "All cache-selected candidates changed outcome under float32 recomputation."})

    if not records:
        raise RuntimeError("No finite, outcome-consistent explanations were produced")
    args.output.mkdir(parents=True, exist_ok=True)
    cols = min(3, len(records))
    rows = (len(records) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5.1 * cols, 3.8 * rows), squeeze=False)
    for axis in axes.ravel():
        axis.axis("off")
    for axis, record, panel in zip(axes.ravel(), records, panels):
        axis.imshow(panel)
        site = "MIMIC validation" if record["dataset"] == "mimic" else record["dataset"].capitalize() + " test"
        axis.set_title(f"{site} — {record['observed_outcome']} — {record['label']}\n"
                       f"reference={record['reference_label']}  predicted={record['predicted_label']}  logit={record['recomputed_logit']:.2f}", fontsize=9)
        axis.text(0.25, -0.025, "Processed input", transform=axis.transAxes, ha="center", fontsize=8)
        axis.text(0.76, -0.025, "Gradient × input", transform=axis.transAxes, ha="center", fontsize=8)
    fig.suptitle("BiomedCLIP zero-shot: descriptive image-level saliency", fontsize=14)
    fig.text(.5, .012, "Fixed uncalibrated logit threshold: 0. Maps use independent per-image scales; colors are not comparable across cases.\n"
             "Saliency shows sensitivity of the prompt score, not validated localization or clinical plausibility.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=[0, .055, 1, .96])
    fig.savefig(args.output / "zero_shot_saliency.png", dpi=180, facecolor="white")
    plt.close(fig)
    np.savez_compressed(args.output / "zero_shot_saliency_maps.npz", **maps)
    report = {
        "model": runtime.MODEL_ID, "manifest_sha256": digest(args.manifest),
        "cache_metadata": metadata, "attribution_precision": "float32 with frozen parameters and model.eval()",
        "selection": "For each dataset, one TP, FP and FN. Prioritize Atelectasis, then Cardiomegaly; choose first qualifying image in image_id/path order. No random or visual cherry-picking.",
        "threshold": {"binary_logit": 0.0, "sigmoid": 0.5, "calibrated": False,
                      "note": "Fixed for descriptive examples; not optimized with external labels. This is not a clinically validated operating point."},
        "unit": "individual frontal image; primary experiment metrics instead aggregate mean logits within studies",
        "objective": "exp(logit_scale) * normalize(image_embedding) dot (normalized_positive_text - normalized_negative_text)",
        "attribution": "sum over RGB channels of abs(processed_normalized_input * derivative of the binary prompt logit with respect to that input)",
        "display": "Undo encoder mean/std normalization for the processed input. Divide each raw saliency map by its 99th percentile, clip to [0,1], and overlay inferno colors with alpha 0.65*saliency.",
        "text_embeddings": "Fixed cached primary prompt vectors from feature extraction; image score and gradient recomputed in float32.",
        "limitations": ["Gradient sensitivity is not causal evidence or clinical localization validation.",
                        "No clinical plausibility judgment is asserted.",
                        "Reference labels differ in provenance between datasets and can be imperfect.",
                        "Independent map normalization prevents comparing absolute importance across cases.",
                        "The fixed zero-logit threshold is uncalibrated; examples are descriptive.",
                        "MIMIC examples come from validation because no local internal test images were available."],
        "cases": records, "unavailable_cases": unavailable,
        "skipped_cached_vs_recomputed_outcome_changes": skipped_precision_changes,
    }
    (args.output / "zero_shot_saliency.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved {len(records)} gradient explanations in {args.output}", flush=True)


if __name__ == "__main__":
    main()
