"""BenchMD-derived five-finding harmonization used by the dataset adapters.

Adapted from rajpurkarlab/BenchMD, commit
2d1fe92290c65b685ad524b2f3c42306c704e212,
src/datasets/chest_xray/chexpert.py: CHEXPERT_LABELS,
CheXpert.CHEXPERT_LABELS_IDX, and build_index's missing-value/U-zero handling.
Copyright (c) 2021 Alex Tamkin. MIT License; see
../third_party/benchmd/LICENSE (repository path: third_party/benchmd/LICENSE).
The verbatim source snapshot is third_party/benchmd/upstream/chexpert.py.

Changes: select the five source columns by name (with explicit dataset aliases),
validate their allowed values, preserve pandas row/index order and policy counts,
and return an int8 DataFrame. Only the five named input columns are required.
Upstream image loaders, split handling, transforms and filesystem operations are
not imported. The project adapters retain their existing audited implementations.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

UPSTREAM_REPOSITORY = 'https://github.com/rajpurkarlab/BenchMD'
UPSTREAM_COMMIT = '2d1fe92290c65b685ad524b2f3c42306c704e212'
UPSTREAM_SOURCE = 'src/datasets/chest_xray/chexpert.py'

# Copied from the pinned upstream module; indices describe its 14-label schema.
CHEXPERT_LABELS = {
    'No Finding': 0,
    'Enlarged Cardiomediastinum': 1,
    'Cardiomegaly': 2,
    'Lung Opacity': 3,
    'Lung Lesion': 4,
    'Edema': 5,
    'Consolidation': 6,
    'Pneumonia': 7,
    'Atelectasis': 8,
    'Pneumothorax': 9,
    'Pleural Effusion': 10,
    'Pleural Other': 11,
    'Fracture': 12,
    'Support Devices': 13,
}

# Copied from upstream CheXpert.CHEXPERT_LABELS_IDX, retaining its target order.
CHEXPERT_LABELS_IDX = np.array(
    [
        CHEXPERT_LABELS['Atelectasis'],
        CHEXPERT_LABELS['Cardiomegaly'],
        CHEXPERT_LABELS['Consolidation'],
        CHEXPERT_LABELS['Edema'],
        CHEXPERT_LABELS['Pleural Effusion'],
    ],
    dtype=np.int32,
)
_NAMES_BY_INDEX = {index: name for name, index in CHEXPERT_LABELS.items()}
LABELS = [_NAMES_BY_INDEX[int(index)] for index in CHEXPERT_LABELS_IDX]


def harmonize_labels(frame, mapping=None):
    """Apply the adapted BenchMD projection and U-zero rule to named columns.

    Dataset-level code, rather than this function, excludes entirely missing
    source label rows. Missing entries in an existing row and uncertain (-1)
    entries become zero. Other observed values are rejected, preserving the
    adapters' contract.
    """
    mapping = mapping or {name: name for name in LABELS}
    missing = [mapping[name] for name in LABELS if mapping[name] not in frame]
    if missing:
        raise ValueError(f"Required label columns absent: {missing}")
    # Map only required named inputs into upstream canonical positions. The
    # other nine scratch positions are never read from the source or returned.
    canonical = np.zeros((len(frame), len(CHEXPERT_LABELS)), dtype=np.float64)
    policy_counts = {}
    for name in LABELS:
        values = pd.to_numeric(frame[mapping[name]], errors="raise")
        invalid = values.notna() & ~values.isin([-1, 0, 1])
        if invalid.any():
            raise ValueError(f"Unexpected values in {name}: {int(invalid.sum())} entries")
        policy_counts[name] = {"uncertain_to_zero": int(values.eq(-1).sum()),
                               "unmentioned_to_zero": int(values.isna().sum())}
        # Equivalent to upstream genfromtxt(..., filling_values=0).
        canonical[:, CHEXPERT_LABELS[name]] = values.fillna(0).to_numpy(dtype=np.float64)
    # Upstream U-zero operation, then its five-target positional projection.
    labels = np.maximum(canonical, 0)[:, CHEXPERT_LABELS_IDX].astype(np.int8)
    return pd.DataFrame(labels, index=frame.index, columns=LABELS), policy_counts
