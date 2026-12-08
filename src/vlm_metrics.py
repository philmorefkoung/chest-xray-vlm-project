"""Multilabel discrimination, clustered bootstrap and metadata subgroup helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from vlm_data import LABELS


def multilabel_metrics(y_true, scores, labels=LABELS, threshold_metrics=False):
    """Return strict macro metrics; undefined labels are never silently dropped."""
    y, scores = np.asarray(y_true), np.asarray(scores)
    if y.shape != scores.shape or y.ndim != 2 or y.shape[1] != len(labels):
        raise ValueError("Expected matching N-by-label arrays")
    if not np.isfinite(scores).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Metrics require finite scores and binary labels")
    result = {"n": len(y), "per_label": {}}
    aucs, aps = [], []
    for i, label in enumerate(labels):
        positives, negatives = int(y[:, i].sum()), int(len(y) - y[:, i].sum())
        auroc = float(roc_auc_score(y[:, i], scores[:, i])) if positives and negatives else None
        ap = float(average_precision_score(y[:, i], scores[:, i])) if positives else None
        result["per_label"][label] = {"auroc": auroc, "average_precision": ap,
                                        "positives": positives, "negatives": negatives,
                                        "prevalence": positives / len(y) if len(y) else None}
        if threshold_metrics:
            prediction = scores[:, i] >= 0.
            target = y[:, i].astype(bool)
            tp = int((prediction & target).sum())
            fp = int((prediction & ~target).sum())
            fn = int((~prediction & target).sum())
            tn = int((~prediction & ~target).sum())
            probability = 1. / (1. + np.exp(-np.clip(scores[:, i], -80., 80.)))
            result["per_label"][label].update({
                "precision": tp / (tp + fp) if tp + fp else None,
                "recall": tp / (tp + fn) if tp + fn else None,
                "specificity": tn / (tn + fp) if tn + fp else None,
                "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
                "brier": float(np.mean((probability - y[:, i]) ** 2)) if len(y) else None,
                "tp": tp, "fp": fp, "fn": fn, "tn": tn})
        aucs.append(auroc)
        aps.append(ap)
    result["macro_auroc"] = float(np.mean(aucs)) if all(v is not None for v in aucs) else None
    result["macro_average_precision"] = float(np.mean(aps)) if all(v is not None for v in aps) else None
    result["auroc_defined_labels"] = sum(v is not None for v in aucs)
    result["average_precision_defined_labels"] = sum(v is not None for v in aps)
    if threshold_metrics:
        result["threshold"] = {"logit": 0., "sigmoid": 0.5, "calibrated": False}
        for metric in ["precision", "recall", "specificity", "f1", "brier"]:
            values = [result["per_label"][label][metric] for label in labels]
            result["macro_" + metric] = float(np.mean(values)) if all(v is not None for v in values) else None
    return result


class StudyAggregator:
    """Precompute group structure once; aggregate scores without per-study loops."""

    def __init__(self, frame):
        self.n_images = len(frame)
        data = frame.reset_index(drop=True).copy()
        keys = [c for c in ["dataset", "patient_id", "study_id"] if c in data]
        if "study_id" not in keys:
            raise ValueError("study_id is required")
        if not len(data):
            self.codes = np.empty(0, dtype=np.int64)
            self.counts = np.empty(0, dtype=np.int64)
            self.metadata = data.assign(n_images=pd.Series(dtype=int))
            return
        self.codes = pd.factorize(pd.MultiIndex.from_frame(data[keys]), sort=False)[0]
        self.counts = np.bincount(self.codes)
        groups = data.groupby(self.codes, sort=True, dropna=False)
        if (groups[LABELS].nunique(dropna=False).to_numpy() > 1).any():
            raise ValueError("Images in a study have inconsistent labels")
        first_indices = np.unique(self.codes, return_index=True)[1]
        self.metadata = data.iloc[first_indices].reset_index(drop=True).copy()
        self.metadata["n_images"] = self.counts
        for column in ["view", "sex", "age"]:
            if column in data:
                mixed = groups[column].nunique(dropna=False).to_numpy() > 1
                self.metadata[column] = self.metadata[column].astype(object)
                self.metadata.loc[mixed, column] = "mixed"

    def aggregate(self, logits, reduction="mean"):
        values = np.asarray(logits)
        if values.shape != (self.n_images, len(LABELS)):
            raise ValueError("Logits do not align with manifest")
        if reduction not in {"mean", "max"}:
            raise ValueError("reduction must be mean or max")
        if reduction == "mean":
            result = np.zeros((len(self.counts), len(LABELS)), dtype=np.float64)
            np.add.at(result, self.codes, values)
            result /= self.counts[:, None]
        else:
            result = np.full((len(self.counts), len(LABELS)), -np.inf, dtype=np.float64)
            np.maximum.at(result, self.codes, values)
        return result


def aggregate_study_logits(frame, logits, reduction="mean"):
    """Return first-appearance study metadata and mean/max logits, preserving alignment."""
    grouping = StudyAggregator(frame)
    return grouping.metadata, grouping.aggregate(logits, reduction)


def bootstrap_metrics(y_true, scores, clusters=None, n_bootstrap=1000, seed=2026, labels=LABELS):
    """Percentile 95% CIs, resampling whole patients (or image clusters if absent)."""
    y, scores = np.asarray(y_true), np.asarray(scores)
    point = multilabel_metrics(y, scores, labels)
    if clusters is None:
        clusters = np.arange(len(y)).astype(str)
    clusters = np.asarray(clusters).astype(str)
    if len(clusters) != len(y):
        raise ValueError("Cluster IDs do not align with predictions")
    unique, inv = np.unique(clusters, return_inverse=True)
    if not len(unique):
        raise ValueError("Cannot bootstrap an empty cohort")
    members = [np.flatnonzero(inv == i) for i in range(len(unique))]
    rng = np.random.default_rng(seed)
    storage = {"macro_auroc": [], "macro_average_precision": []}
    for label in labels:
        storage[label + ":auroc"] = []
        storage[label + ":average_precision"] = []
    for _ in range(n_bootstrap):
        selected = rng.integers(0, len(unique), len(unique))
        indices = np.concatenate([members[j] for j in selected])
        metrics = multilabel_metrics(y[indices], scores[indices], labels)
        for key in ["macro_auroc", "macro_average_precision"]:
            if metrics[key] is not None:
                storage[key].append(metrics[key])
        for label in labels:
            for metric in ["auroc", "average_precision"]:
                value = metrics["per_label"][label][metric]
                if value is not None:
                    storage[label + ":" + metric].append(value)
    intervals = {}
    for key, values in storage.items():
        bounds = np.percentile(values, [2.5, 97.5]).tolist() if values else [None, None]
        intervals[key] = {"low": bounds[0], "high": bounds[1], "valid_replicates": len(values),
                          "invalid_replicates": n_bootstrap - len(values)}
    point["bootstrap"] = {"replicates": n_bootstrap, "seed": seed, "clusters": len(unique),
                           "method": "cluster percentile 95%", "intervals": intervals}
    return point


def age_in_years(frame):
    """Parse documented year-valued ages; VinDr DICOM ages must explicitly end Y."""
    raw = frame.age.fillna("").astype(str)
    ages = pd.to_numeric(raw.str.replace(r"^([0-9]+)Y$", r"\1", regex=True), errors="coerce")
    if "dataset" in frame:
        ages.loc[frame.dataset.eq("vindr") & ~raw.str.fullmatch(r"[0-9]+Y")] = np.nan
    return ages


def subgroup_metrics(frame, scores, minimum_n=10):
    """Descriptive subgroup scores, retaining single-class/low-n limitations."""
    frame = frame.reset_index(drop=True).copy()
    scores = np.asarray(scores)
    if len(frame) != len(scores):
        raise ValueError("Scores do not align with manifest")
    columns = [c for c in ["view", "sex"] if c in frame and frame[c].notna().any()]
    if "age" in frame:
        # DICOM ages such as 045Y are accepted. Other units are not assumed to be years.
        ages = age_in_years(frame)
        frame["age_group"] = pd.cut(ages, [-np.inf, 40, 60, 80, np.inf], right=False,
                                     labels=["under40", "40to59", "60to79", "80plus"])
        if frame.age_group.notna().any():
            columns.append("age_group")
    result = {}
    for column in columns:
        groups = {}
        for value, group in frame.groupby(column, observed=True, dropna=False):
            entry = multilabel_metrics(group[LABELS].to_numpy(), scores[group.index.to_numpy()])
            entry["small_subgroup"] = len(group) < minimum_n
            groups[str(value)] = entry
        result[column] = groups
    return result
