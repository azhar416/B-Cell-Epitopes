"""SMOTE, applied to training rows only.

The whole correctness of oversampling in this study rests on one rule: the
resampling sees the training rows of a fold and nothing else. This module
cannot enforce where it is called from, so it returns the row count it added
and the caller is expected to report it; `Ensemble/train.py` prints that figure
for every fold so that a run which resampled the wrong rows is visible in its
own log rather than only in its results.

Two properties worth stating because they are easy to assume wrongly:

* Synthetic rows are interpolated between minority neighbours that may belong
  to different proteins, so a synthetic peptide belongs to no protein. That
  does not leak across the protein-grouped split -- the validation proteins are
  already out of the training fold -- but it belongs in Methods.
* Interpolation in a wide sparse space, such as 400 dipeptide counts, produces
  points that correspond to no real sequence. SMOTE is not wrong there, but it
  is not doing what its picture suggests, and a member built that way should be
  expected to be weak rather than assumed to be helped.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE


def smote_resample(
    features: pd.DataFrame,
    labels,
    *,
    enabled: bool = True,
    random_state: int = 42,
    k_neighbors: int = 5,
) -> tuple[pd.DataFrame, np.ndarray, int]:
    """Return (features, labels, rows_added) for the rows passed in.

    With enabled=False the inputs come back unchanged and rows_added is 0, so a
    caller can keep one code path for both settings instead of branching around
    the call and risking the two paths drifting.
    """
    if not isinstance(features, pd.DataFrame):
        raise TypeError("features must be a pandas DataFrame.")
    label_array = np.asarray(labels).reshape(-1)
    if len(features) != label_array.size:
        raise ValueError("features and labels must hold the same number of rows.")
    if label_array.size == 0:
        raise ValueError("Cannot resample an empty training set.")
    if k_neighbors < 1:
        raise ValueError("k_neighbors must be positive.")

    if not enabled:
        return features.copy(), label_array, 0

    if not np.isin(label_array, (0, 1)).all():
        raise ValueError("labels must be binary 0/1.")
    counts = np.bincount(label_array.astype(int), minlength=2)
    if counts.min() == 0:
        raise ValueError(
            "Cannot apply SMOTE: the training rows contain a single class."
        )
    if counts.min() <= k_neighbors:
        raise ValueError(
            "k_neighbors must be smaller than the minority-class count "
            f"({counts.min()}); SMOTE needs that many neighbours to "
            "interpolate between."
        )
    if features.isna().to_numpy().any():
        raise ValueError(
            "SMOTE cannot interpolate across missing values; the feature "
            "matrix has NaNs."
        )

    before = label_array.size
    resampled_features, resampled_labels = SMOTE(
        random_state=random_state,
        k_neighbors=k_neighbors,
    ).fit_resample(features, label_array)
    resampled_features = pd.DataFrame(
        resampled_features, columns=features.columns
    ).astype(features.dtypes.to_dict(), errors="ignore")
    resampled_labels = np.asarray(resampled_labels).reshape(-1)
    return resampled_features, resampled_labels, int(resampled_labels.size - before)


def describe_resampling(before_labels, after_labels, added: int) -> str:
    """One line a run log can carry, so the fold's resampling is on record."""
    before = np.asarray(before_labels).reshape(-1).astype(int)
    after = np.asarray(after_labels).reshape(-1).astype(int)
    if added == 0:
        return (
            f"SMOTE off: {before.size:,} training rows, "
            f"{before.mean():.4f} prevalence"
        )
    return (
        f"SMOTE on: {before.size:,} -> {after.size:,} training rows "
        f"(+{added:,} synthetic), prevalence {before.mean():.4f} -> "
        f"{after.mean():.4f}; the held-out fold is untouched"
    )
