"""Metrics, and the one convention for reporting them.

`METRICS` lives here rather than in the table module, because the name a metric
carries in the manuscript and the function that computes it should not be able
to drift apart.

Two metrics need no threshold -- ROC-AUC and PR-AUC -- and five do. That
distinction is not cosmetic. Measured on the real B-cell data with XGBoost on
PROP + LEN, out of fold, the class-imbalance correction a run uses decides
where a fixed threshold falls:

    correction                mean probability   recall    ROC-AUC
    none                                0.2924   0.2349     0.6180
    class_weight="balanced"             0.4358   0.4842     0.6136
    SMOTE                               0.4417   0.4995     0.6103

Recall more than doubles across corrections while the ranking barely moves. So
two runs corrected differently may be compared on the first two metrics and
must not be compared on the other five. `THRESHOLD_FREE` and
`THRESHOLD_DEPENDENT` exist so a caller can enforce that rather than remember
it, and `Ensemble.summary_table` refuses a table that mixes corrections.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

#: The seven metrics the manuscript's tables carry, in the manuscript's order.
METRICS = (
    ("roc_auc", "ROC AUC"),
    ("pr_auc", "PR AUC"),
    ("accuracy", "Accuracy"),
    ("recall", "Recall"),
    ("precision", "Precision"),
    ("f1", "F1 Score"),
    ("mcc", "MCC"),
)
METRIC_KEYS = tuple(key for key, _ in METRICS)
METRIC_LABELS = dict(METRICS)

#: Computed from the ranking alone, so comparable across thresholds and across
#: SMOTE settings. These are what selection uses.
THRESHOLD_FREE = ("roc_auc", "pr_auc")
#: Computed from hard predictions, so they move when the threshold or the
#: training prevalence moves.
THRESHOLD_DEPENDENT = ("accuracy", "recall", "precision", "f1", "mcc")


def calculate_metrics(
    labels,
    probabilities,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    """Every metric for one set of scores, at one threshold.

    The confusion counts are returned alongside, because a degenerate result --
    everything predicted positive, so recall is 1.0 and precision equals the
    prevalence -- is invisible in the metrics alone and obvious in the counts.
    """
    labels = np.asarray(labels).reshape(-1).astype(int)
    probabilities = np.asarray(probabilities, dtype=float).reshape(-1)
    if labels.size != probabilities.size:
        raise ValueError("labels and probabilities must have the same length.")
    if labels.size == 0:
        raise ValueError("Cannot score an empty set.")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("labels must be binary 0/1.")
    if np.isnan(probabilities).any():
        raise ValueError("probabilities contain NaN; some rows were never scored.")
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1.")

    predictions = (probabilities >= threshold).astype(int)
    true_negative, false_positive, false_negative, true_positive = confusion_matrix(
        labels, predictions, labels=[0, 1]
    ).ravel()

    single_class = np.unique(labels).size == 1
    return {
        # Undefined with one class present; reported as NaN rather than raising
        # so that a per-protein loop can carry on and say which proteins were
        # unusable instead of stopping at the first one.
        "roc_auc": float("nan") if single_class else float(
            roc_auc_score(labels, probabilities)
        ),
        "pr_auc": float("nan") if single_class else float(
            average_precision_score(labels, probabilities)
        ),
        "accuracy": float(accuracy_score(labels, predictions)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "specificity": float(true_negative / (true_negative + false_positive))
        if true_negative + false_positive
        else 0.0,
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "mcc": float(matthews_corrcoef(labels, predictions)),
        "tn": int(true_negative),
        "fp": int(false_positive),
        "fn": int(false_negative),
        "tp": int(true_positive),
        "positives": int(labels.sum()),
        "n": int(labels.size),
        "predicted_positive_rate": float(predictions.mean()),
        "threshold": float(threshold),
    }


def is_degenerate(scored: dict[str, float | int]) -> bool:
    """True when every row was pushed to one class, making the metrics empty.

    Seven rows of the earlier study's external table looked like results and
    were this: recall 1.0, precision equal to the prevalence, MCC 0.
    """
    return scored["tp"] + scored["fp"] == scored["n"] or scored["tp"] + scored["fp"] == 0


def mean_and_std(values) -> tuple[float, float]:
    """Mean and population standard deviation, the study's one convention.

    ddof=0 throughout. Mixing ddof=0 and ddof=1 across tables changes the
    standard error and therefore which side of the one-standard-error rule a
    configuration falls on, so the convention is fixed in one place.
    """
    array = np.asarray(list(values), dtype=float)
    if array.size == 0:
        return float("nan"), float("nan")
    return float(np.nanmean(array)), float(np.nanstd(array, ddof=0))


def standard_error(values) -> float:
    """std / sqrt(n), the spread the one-standard-error rule compares against."""
    array = np.asarray(list(values), dtype=float)
    usable = array[~np.isnan(array)]
    if usable.size == 0:
        return float("nan")
    return float(np.std(usable, ddof=0) / np.sqrt(usable.size))


def format_mean_std(values, digits: int = 4) -> str:
    """'0.1234 +/- 0.0056', the manuscript's cell format."""
    mean, deviation = mean_and_std(values)
    if np.isnan(mean):
        return "n/a"
    return f"{mean:.{digits}f} +/- {deviation:.{digits}f}"


def per_fold_metrics(labels, probabilities, folds, threshold: float = 0.5):
    """One metric dict per fold, scored on that fold's held-out rows only.

    This is the quantity the manuscript's internal tables average: a model, or
    an average of models, scored on peptides and proteins it never trained on.
    """
    labels = np.asarray(labels).reshape(-1).astype(int)
    probabilities = np.asarray(probabilities, dtype=float).reshape(-1)
    return [
        calculate_metrics(labels[test_index], probabilities[test_index], threshold)
        for _, test_index in folds
    ]


def summarise_folds(
    labels,
    probabilities,
    folds,
    threshold: float = 0.5,
) -> dict[str, float]:
    """mean, std and SE of every metric across the folds."""
    per_fold = per_fold_metrics(labels, probabilities, folds, threshold)
    summary: dict[str, float] = {}
    for key in METRIC_KEYS:
        values = [fold[key] for fold in per_fold]
        mean, deviation = mean_and_std(values)
        summary[f"mean_{key}"] = mean
        summary[f"std_{key}"] = deviation
        summary[f"se_{key}"] = standard_error(values)
    return summary


def per_group_auc(labels, probabilities, index_of, minimum: int = 2):
    """ROC-AUC inside each group, for the groups where it is defined.

    Returns (scores, usable_group_names). The deployment task is ranking
    peptides inside one protein, so this is the figure that matters most, and a
    feature that is constant within a protein scores exactly 0.5 here however
    well it does pooled.
    """
    labels = np.asarray(labels).reshape(-1).astype(int)
    probabilities = np.asarray(probabilities, dtype=float).reshape(-1)
    scores, names = [], []
    for name, index in index_of.items():
        if len(index) < minimum:
            continue
        group_labels = labels[index]
        if group_labels.min() == group_labels.max():
            continue
        scores.append(float(roc_auc_score(group_labels, probabilities[index])))
        names.append(name)
    return np.asarray(scores, dtype=float), tuple(names)
