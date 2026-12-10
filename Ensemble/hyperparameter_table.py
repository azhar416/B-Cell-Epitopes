"""Collect the selected hyperparameters of every run into one table.

Each run writes an `internal_report.json` carrying the candidate the search
chose, the configuration that candidate resolves to, and every candidate it
was chosen over. Those files arrive from separate Kaggle notebooks and are
never read together, so this module reads all of them and writes a single
table the manuscript can cite.

Run from the `Ensemble` directory:

    python hyperparameter_table.py

It writes `artifacts/hyperparameters.csv`, one row per run.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
DESTINATION = ARTIFACTS / "hyperparameters.csv"

#: The configuration fields that actually define each estimator. Anything not
#: listed here is either shared across every model (folds, seed, threshold) or
#: has no effect on the model that was fitted, and would only pad the table.
MODEL_FIELDS: dict[str, tuple[str, ...]] = {
    "random_forest": (
        "RANDOM_FOREST_TREES", "TREE_MAX_DEPTH", "TREE_MIN_SAMPLES_LEAF",
        "TREE_MIN_SAMPLES_SPLIT", "TREE_MAX_FEATURES",
    ),
    "extra_trees": (
        "RANDOM_FOREST_TREES", "TREE_MAX_DEPTH", "TREE_MIN_SAMPLES_LEAF",
        "TREE_MIN_SAMPLES_SPLIT", "TREE_MAX_FEATURES",
    ),
    "xgboost": (
        "XGBOOST_ESTIMATORS", "XGBOOST_MAX_DEPTH", "XGBOOST_LEARNING_RATE",
        "XGBOOST_SUBSAMPLE", "XGBOOST_COLSAMPLE_BYTREE",
        "XGBOOST_SCALE_POS_WEIGHT",
    ),
    "hist_gradient_boosting": (
        "HGB_ITERATIONS", "HGB_LEARNING_RATE", "HGB_MAX_LEAF_NODES",
        "HGB_MIN_SAMPLES_LEAF", "HGB_L2_REGULARIZATION",
    ),
    "mlp": (
        "MLP_HIDDEN_LAYER_SIZES", "MLP_ALPHA", "MLP_LEARNING_RATE_INIT",
        "MLP_MAX_ITER",
    ),
    "knn": ("KNN_NEIGHBORS", "KNN_WEIGHTS", "KNN_P"),
    "logistic_regression": (
        "LOGISTIC_REGRESSION_C", "LOGISTIC_REGRESSION_MAX_ITER",
    ),
    "svm": ("SVM_C", "SVM_KERNEL", "SVM_GAMMA", "SVM_DEGREE"),
    "stacked_ensemble": (
        "STACK_META_ESTIMATORS", "STACK_META_MAX_DEPTH",
        "STACK_META_LEARNING_RATE", "STACK_CV_FOLDS",
    ),
}

#: Short names, so the table reads as hyperparameters rather than as config
#: constants. Only the prefix is dropped; nothing is renamed.
SHORT = {
    "RANDOM_FOREST_TREES": "n_estimators",
    "TREE_MAX_DEPTH": "max_depth",
    "TREE_MIN_SAMPLES_LEAF": "min_samples_leaf",
    "TREE_MIN_SAMPLES_SPLIT": "min_samples_split",
    "TREE_MAX_FEATURES": "max_features",
    "XGBOOST_ESTIMATORS": "n_estimators",
    "XGBOOST_MAX_DEPTH": "max_depth",
    "XGBOOST_LEARNING_RATE": "learning_rate",
    "XGBOOST_SUBSAMPLE": "subsample",
    "XGBOOST_COLSAMPLE_BYTREE": "colsample_bytree",
    "XGBOOST_SCALE_POS_WEIGHT": "scale_pos_weight",
    "HGB_ITERATIONS": "max_iter",
    "HGB_LEARNING_RATE": "learning_rate",
    "HGB_MAX_LEAF_NODES": "max_leaf_nodes",
    "HGB_MIN_SAMPLES_LEAF": "min_samples_leaf",
    "HGB_L2_REGULARIZATION": "l2_regularization",
    "MLP_HIDDEN_LAYER_SIZES": "hidden_layer_sizes",
    "MLP_ALPHA": "alpha",
    "MLP_LEARNING_RATE_INIT": "learning_rate_init",
    "MLP_MAX_ITER": "max_iter",
    "KNN_NEIGHBORS": "n_neighbors",
    "KNN_WEIGHTS": "weights",
    "KNN_P": "p",
    "LOGISTIC_REGRESSION_C": "C",
    "LOGISTIC_REGRESSION_MAX_ITER": "max_iter",
    "SVM_C": "C",
    "SVM_KERNEL": "kernel",
    "SVM_GAMMA": "gamma",
    "SVM_DEGREE": "degree",
    "STACK_META_ESTIMATORS": "meta_n_estimators",
    "STACK_META_MAX_DEPTH": "meta_max_depth",
    "STACK_META_LEARNING_RATE": "meta_learning_rate",
    "STACK_CV_FOLDS": "stack_cv_folds",
}


#: Fields the estimator reads only under another field's value. Listing one
#: here keeps it out of a row where it changed nothing: libsvm ignores
#: `degree` unless the kernel is polynomial, so printing it beside an RBF
#: kernel would describe a setting that had no part in the fit.
APPLIES_WHEN: dict[str, tuple[str, frozenset]] = {
    "SVM_DEGREE": ("SVM_KERNEL", frozenset({"poly"})),
}


def _settings(report: dict) -> tuple[str, str]:
    """The resolved hyperparameters, and which of them the search changed.

    Returned as two strings rather than as columns, because the models do not
    share a parameter list and a wide table would be mostly empty.
    """
    model = report["model_type"]
    config = report["config"]
    override = report.get("selected_override") or {}
    resolved, searched = [], []
    for field in MODEL_FIELDS.get(model, ()):
        if field not in config:
            continue
        condition = APPLIES_WHEN.get(field)
        if condition is not None:
            other, values = condition
            if config.get(other) not in values:
                continue
        name = SHORT.get(field, field)
        resolved.append(f"{name}={config[field]}")
        if field in override:
            searched.append(name)
    return "; ".join(resolved), "; ".join(searched)


#: Where a run's report can sit, and what that location means. A published
#: set whose paper states its hyperparameters is run a second time at those
#: settings; that run lands in its own directory because it carries the same
#: `run_id` as the shared-grid run, and the two must stay distinguishable
#: here as well.
SOURCES = {
    "artifacts": "shared grid",
    "artifacts_published_hyperparameters": "published hyperparameters",
}


def build(artifacts: Path = ARTIFACTS) -> pd.DataFrame:
    reports = []
    for folder, provenance in SOURCES.items():
        for path in sorted(artifacts.glob(f"*/{folder}/*/*/internal_report.json")):
            reports.append((path, provenance))
    if not reports:
        raise FileNotFoundError(
            f"no internal_report.json under {artifacts}. Each comparison runs "
            "in its own Kaggle notebook; download each notebook's output and "
            "place it under artifacts/<arm>/ before running this."
        )
    rows = []
    for path, provenance in reports:
        report = json.loads(path.read_text(encoding="utf-8"))
        selection = report["selection"]
        resolved, searched = _settings(report)
        rows.append({
            "arm": path.parts[len(artifacts.parts)],
            "provenance": provenance,
            "feature_set": report["feature_set"],
            "feature_set_label": report["feature_set_label"],
            "model_type": report["model_type"],
            "run_id": report["run_id"],
            "feature_groups": " + ".join(report["groups"]),
            "columns": report["columns"],
            "selected_candidate": selection["chosen"],
            # Not uniform across the study: a classifier with no grid, or one
            # kept out of the search for cost, is scored on its defaults
            # alone. That is a fairness fact about the comparison, so it
            # belongs in the table rather than in a footnote.
            "candidates_evaluated": len(selection["comparison"]),
            "changed_from_default": searched or "none",
            "hyperparameters": resolved,
            "mean_roc_auc": report["internal"]["mean_roc_auc"],
            "std_roc_auc": report["internal"]["std_roc_auc"],
            "se_roc_auc": report["internal"]["se_roc_auc"],
            "selection_rule": selection["rule"],
            "selection_metric": selection["metric"],
            "fold_signature": report["fold_signature"],
            "rows_fitted": report["rows"],
        })
    frame = pd.DataFrame(rows)
    return frame.sort_values(
        ["feature_set", "provenance", "mean_roc_auc"],
        ascending=[True, True, False],
    ).reset_index(drop=True)


def main() -> None:
    frame = build()
    frame.to_csv(DESTINATION, index=False)
    print(f"wrote {DESTINATION}")
    print(f"  {len(frame)} run(s) over {frame['feature_set'].nunique()} "
          f"feature set(s)")
    for (feature_set, provenance), group in frame.groupby(
        ["feature_set", "provenance"]
    ):
        print(f"    {feature_set:<18} {provenance:<26} {len(group):>3} run(s), "
              f"{group['model_type'].nunique()} classifier(s)")
    signatures = sorted(set(frame["fold_signature"]))
    print(f"  fold signature(s): {signatures}")
    if len(signatures) > 1:
        print("  WARNING: the arms did not share one fold assignment.")


if __name__ == "__main__":
    main()
