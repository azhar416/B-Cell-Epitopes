"""Estimator construction, hyperparameter overrides, and imbalance resolution.

`build_model` takes the configuration object rather than twenty keyword
arguments. The earlier package threaded every hyperparameter through by hand at
each call site, which meant a new hyperparameter had to be added in five places
and a forgotten one silently fell back to a library default. Here the only
input is a `CFG`, so a run is fitted with the configuration it was validated
with or not at all.

Every model is wrapped in a `Pipeline` whose classifier step is always named
`"classifier"`, including the tree models that need no preprocessing. That
uniformity is what lets downstream code reach `named_steps["classifier"]` for
feature importances without first asking what kind of model it has.
"""

from __future__ import annotations

import copy
from dataclasses import fields, replace

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from Ensemble.CFG import (
    CFG,
    MODEL_TYPES,
    MODELS_WITHOUT_CLASS_WEIGHT,
    reference_hyperparameters,
)

#: Models fitted on distances or gradients, which need the columns on a common
#: scale. Peptide length is a small integer and a composition fraction lives in
#: [0, 1]; without scaling the former dominates both of these. For k-nearest
#: neighbours it decides the result outright: unscaled, the distance between
#: two peptides is almost entirely the difference in their lengths.
SCALED_MODELS = ("logistic_regression", "mlp", "knn", "svm")


def apply_overrides(config: CFG, override: dict[str, object] | None) -> CFG:
    """A copy of the configuration with these fields replaced.

    Used by the tuning loop, which needs one configuration per candidate and
    must not mutate the baseline it started from.
    """
    if not override:
        return copy.deepcopy(config)
    known = {field.name for field in fields(CFG)}
    unknown = sorted(set(override) - known)
    if unknown:
        raise ValueError(
            f"override names fields that do not exist on CFG: {unknown}"
        )
    updated = replace(copy.deepcopy(config), **override)
    updated.validate()
    return updated


def tuning_candidates(config: CFG, tune: bool = True) -> list[dict[str, object] | None]:
    """The candidate list for this model, with the configured default first.

    Candidate zero is `None`, meaning the configuration as given. A search can
    therefore never return something worse than the baseline, and a run with
    tune=False is the same code path with a one-item list rather than a
    different branch.
    """
    if not tune:
        return [None]
    candidates: list[dict[str, object] | None] = [None]
    candidates += list(config.TUNING_CANDIDATES.get(config.MODEL_TYPE.lower(), []))
    # The published configuration, when this pairing has one, goes last: the
    # shared grid stays exactly as it is for every feature set, and the paper
    # being reproduced gains a candidate instead of trading one away. It is
    # skipped when it coincides with something already on the list, so the
    # count reflects what was actually distinct.
    published = reference_hyperparameters(config.FEATURE_SET, config.MODEL_TYPE)
    if published is not None and published not in candidates:
        candidates.append(published)
    return candidates


def resolve_scale_pos_weight(config: CFG, fit_labels) -> float:
    """XGBoost's equivalent of class_weight='balanced', resolved per fit.

    Computed from the labels actually being fitted, which is what makes SMOTE
    and this setting safe to leave both configured: after SMOTE the training
    labels are balanced, so this returns ~1.0 and the correction is not applied
    a second time.
    """
    configured = config.XGBOOST_SCALE_POS_WEIGHT
    if not isinstance(configured, str):
        return float(configured)
    if config.CLASS_WEIGHT is None and not config.USE_SMOTE:
        # The run opts out of imbalance correction entirely; honour that.
        return 1.0
    if fit_labels is None:
        raise ValueError(
            "XGBOOST_SCALE_POS_WEIGHT='balanced' needs the labels being fitted."
        )
    labels = np.asarray(fit_labels).reshape(-1).astype(int)
    positives = int((labels == 1).sum())
    negatives = int((labels == 0).sum())
    if positives == 0 or negatives == 0:
        raise ValueError(
            "Cannot balance XGBoost: the fitted labels contain a single class."
        )
    return negatives / positives


def build_model(config: CFG, fit_labels=None) -> Pipeline:
    """The estimator this configuration describes, ready to fit.

    `fit_labels` is required only for XGBoost with a 'balanced' scale, because
    that value depends on the rows about to be fitted rather than on the
    configuration alone.
    """
    config.validate()
    model_type = config.MODEL_TYPE.lower()
    if model_type not in MODEL_TYPES:
        raise ValueError(f"MODEL_TYPE must be one of {MODEL_TYPES}.")

    if model_type == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=config.RANDOM_FOREST_TREES,
            max_depth=config.TREE_MAX_DEPTH,
            min_samples_leaf=config.TREE_MIN_SAMPLES_LEAF,
            min_samples_split=config.TREE_MIN_SAMPLES_SPLIT,
            max_features=config.TREE_MAX_FEATURES,
            class_weight=config.CLASS_WEIGHT,
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        )
    elif model_type == "extra_trees":
        classifier = ExtraTreesClassifier(
            n_estimators=config.RANDOM_FOREST_TREES,
            max_depth=config.TREE_MAX_DEPTH,
            min_samples_leaf=config.TREE_MIN_SAMPLES_LEAF,
            min_samples_split=config.TREE_MIN_SAMPLES_SPLIT,
            max_features=config.TREE_MAX_FEATURES,
            class_weight=config.CLASS_WEIGHT,
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        )
    elif model_type == "logistic_regression":
        classifier = LogisticRegression(
            C=config.LOGISTIC_REGRESSION_C,
            max_iter=config.LOGISTIC_REGRESSION_MAX_ITER,
            class_weight=config.CLASS_WEIGHT,
            random_state=config.RANDOM_STATE,
        )
    elif model_type == "mlp":
        # No class_weight parameter: see MODELS_WITHOUT_CLASS_WEIGHT in CFG for
        # what that means for a run corrected by weighting rather than by SMOTE.
        classifier = MLPClassifier(
            hidden_layer_sizes=tuple(config.MLP_HIDDEN_LAYER_SIZES),
            alpha=config.MLP_ALPHA,
            learning_rate_init=config.MLP_LEARNING_RATE_INIT,
            max_iter=config.MLP_MAX_ITER,
            early_stopping=config.MLP_EARLY_STOPPING,
            random_state=config.RANDOM_STATE,
        )
    elif model_type == "knn":
        # No class_weight and no random_state: the fit is deterministic given
        # the rows, and the imbalance correction has to come from SMOTE. See
        # MODELS_WITHOUT_CLASS_WEIGHT in CFG.
        classifier = KNeighborsClassifier(
            n_neighbors=config.KNN_NEIGHBORS,
            weights=config.KNN_WEIGHTS,
            p=config.KNN_P,
            n_jobs=-1,
        )
    elif model_type == "stacked_ensemble":
        # Jain et al. 2021, Algorithm 2: gradient boosting and random forest at
        # level 0, an XGBoost meta-learner at level 1. See STACK_CV_FOLDS in
        # CFG for why the meta-learner is trained on three-fold out-of-fold
        # predictions rather than their single 70/30 holdout.
        from xgboost import XGBClassifier

        classifier = StackingClassifier(
            estimators=[
                (
                    "gradient_boosting",
                    GradientBoostingClassifier(
                        n_estimators=config.STACK_BOOSTING_STAGES,
                        random_state=config.RANDOM_STATE,
                    ),
                ),
                (
                    "random_forest",
                    RandomForestClassifier(
                        n_estimators=config.STACK_FOREST_TREES,
                        max_features=config.STACK_FOREST_MAX_FEATURES,
                        class_weight=config.CLASS_WEIGHT,
                        random_state=config.RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ],
            final_estimator=XGBClassifier(
                n_estimators=config.STACK_META_ESTIMATORS,
                max_depth=config.STACK_META_MAX_DEPTH,
                learning_rate=config.STACK_META_LEARNING_RATE,
                scale_pos_weight=resolve_scale_pos_weight(config, fit_labels),
                random_state=config.RANDOM_STATE,
                eval_metric="logloss",
                tree_method="hist",
                n_jobs=-1,
            ),
            cv=StratifiedKFold(
                n_splits=config.STACK_CV_FOLDS,
                shuffle=True,
                random_state=config.RANDOM_STATE,
            ),
            n_jobs=None,
        )
    elif model_type == "svm":
        # probability=True is required because every metric in this study is
        # computed from predict_proba. It fits an internal Platt calibration by
        # five-fold cross-validation, which is most of why this estimator is
        # expensive enough to be kept out of the sweep -- see DEFAULT_ROSTER.
        classifier = SVC(
            C=config.SVM_C,
            kernel=config.SVM_KERNEL,
            gamma=config.SVM_GAMMA,
            degree=config.SVM_DEGREE,
            class_weight=config.CLASS_WEIGHT,
            probability=True,
            random_state=config.RANDOM_STATE,
        )
    elif model_type == "hist_gradient_boosting":
        classifier = HistGradientBoostingClassifier(
            max_iter=config.HGB_ITERATIONS,
            learning_rate=config.HGB_LEARNING_RATE,
            max_leaf_nodes=config.HGB_MAX_LEAF_NODES,
            min_samples_leaf=config.HGB_MIN_SAMPLES_LEAF,
            l2_regularization=config.HGB_L2_REGULARIZATION,
            class_weight=config.CLASS_WEIGHT,
            random_state=config.RANDOM_STATE,
        )
    else:  # xgboost
        from xgboost import XGBClassifier

        classifier = XGBClassifier(
            n_estimators=config.XGBOOST_ESTIMATORS,
            max_depth=config.XGBOOST_MAX_DEPTH,
            learning_rate=config.XGBOOST_LEARNING_RATE,
            subsample=config.XGBOOST_SUBSAMPLE,
            colsample_bytree=config.XGBOOST_COLSAMPLE_BYTREE,
            scale_pos_weight=resolve_scale_pos_weight(config, fit_labels),
            random_state=config.RANDOM_STATE,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1,
        )

    steps = []
    if model_type in SCALED_MODELS:
        steps.append(("scaler", StandardScaler()))
    steps.append(("classifier", classifier))
    return Pipeline(steps)


def model_weights(fitted: Pipeline, columns) -> np.ndarray | None:
    """Per-column importance, or None when the model exposes none.

    Random forests, extra trees and XGBoost give `feature_importances_`;
    logistic regression gives one coefficient per column, whose absolute value
    is used. The MLP, k-nearest neighbours and histogram boosting expose
    neither in a form that means per-column importance, so they return None
    rather than something that would be read as one.
    """
    classifier = fitted.named_steps["classifier"]
    raw = getattr(classifier, "feature_importances_", None)
    if raw is None:
        coefficients = getattr(classifier, "coef_", None)
        if coefficients is None:
            return None
        raw = np.abs(np.asarray(coefficients, dtype=float)).reshape(-1)
    weights = np.asarray(raw, dtype=float).reshape(-1)
    if weights.size != len(columns):
        raise RuntimeError(
            f"the model reports {weights.size} weights for {len(columns)} "
            "columns; the matrix and the fit disagree."
        )
    return weights
