"""Configuration for every run in the Ensemble study.

One dataclass carries the whole specification of a run, and `validate` refuses
a configuration that cannot mean what it says. Two choices here differ from the
earlier `ML` package and are deliberate:

* **Feature groups are a tuple, not nine booleans.** `GROUPS = ("prop", "len")`
  says exactly which groups are on. The old nine `USE_*_FEATURES` flags plus
  three legacy blocks made it possible for a group to leak into a run whose
  name did not mention it, which is a class of bug this removes outright.
* **The comparison feature sets are renumbered.** FS-4 is now BLMPred's ProtT5
  representation, which the earlier package called `perbandingan_5`. Liu et
  al. 2024 is not part of this study, so no feature set carries its profile and
  no guard refers to it.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

#: Libraries whose version can change a result. scikit-learn decides the fold
#: assignment and every estimator; numpy and pandas decide row order and the
#: floating-point reductions feeding into it. A comparison assembled from runs
#: made under different versions is not a comparison, and with one notebook per
#: feature set that risk is higher than it was with a single sweep, so the
#: version is recorded per run and checked before any table is merged.
VERSIONED_LIBRARIES = ("numpy", "pandas", "scikit-learn", "xgboost")

#: The environment this study is defined in: the Kaggle image the first runs
#: were made on. Declared rather than inferred, because Kaggle refreshes its
#: image periodically and without a fixed reference a later session could hand
#: out different folds and silently invalidate everything already measured.
CANONICAL_ENVIRONMENT = {
    "python_version": "3.13.18",
    "numpy_version": "2.1.3",
    "pandas_version": "2.3.3",
    "sklearn_version": "1.6.1",
    "xgboost_version": "3.4.1",
}

#: Estimators that take no `class_weight`. A run with CLASS_WEIGHT set and
#: SMOTE off leaves these two facing the raw imbalance while the other five are
#: corrected, which makes that configuration an unfair comparison rather than a
#: wrong one. The study uses SMOTE, which corrects every model identically, so
#: the asymmetry never arises -- but it is named here rather than buried in a
#: comment so that it cannot be rediscovered the hard way.
MODELS_WITHOUT_CLASS_WEIGHT = ("mlp", "knn")

#: Every feature group the proposed arm can switch on, with its column count on
#: this data. The order is canonical: it fixes the column order of every
#: combination, and therefore every run identifier built from one.
GROUP_WIDTHS = {
    "aac": 20,        # amino-acid composition of the peptide
    "dpc": 400,       # dipeptide composition of the peptide
    "prop": 4,        # the four published propensity scales
    "flank": 42,      # composition of the flanking residues, both sides
    "len": 1,         # peptide length
    "protglobal": 4,  # four descriptors of the parent protein
    "protlen": 1,     # parent protein length
    "pos": 2,         # start and end position within the protein
    "protid": 1,      # the parent protein's identity, encoded
}
ALL_GROUPS = tuple(GROUP_WIDTHS)

#: Groups computed from the peptide itself or from the residues immediately
#: flanking it. Each is usable on a protein never seen in training, which is
#: what the external evaluation requires.
PEPTIDE_LEVEL_GROUPS = ("aac", "dpc", "prop", "flank", "len")

#: Groups that are constant inside a protein, so they cannot rank peptides
#: within one. They are kept available and measured rather than forbidden, but
#: anything built from them has to be read with that in mind.
PROTEIN_LEVEL_GROUPS = ("protglobal", "protlen", "protid")

#: The published feature sets this study compares against, plus the proposed
#: arm. `perbandingan_4` is BLMPred's ProtT5 representation.
FEATURE_SETS = (
    "perbandingan_1",
    "perbandingan_1b",
    "perbandingan_2",
    "perbandingan_3",
    "perbandingan_4",
    "proposed",
)

#: How each feature set is named in the manuscript, and which notebook owns it.
FEATURE_SET_LABELS = {
    "perbandingan_1": "FS-1 (Cihan et al. 2022, as published for B-cell)",
    "perbandingan_1b": "FS-1b (Cihan et al. 2022, peptide-level only)",
    "perbandingan_2": "FS-2 (Jain et al. 2021)",
    "perbandingan_3": "FS-3 (Gurcan et al. 2025)",
    "perbandingan_4": "FS-4 (BLMPred 2026, ProtT5)",
    "proposed": "Proposed",
}
FEATURE_SET_NOTEBOOKS = {
    "perbandingan_1": "FS1.ipynb",
    "perbandingan_1b": "FS1.ipynb",
    "perbandingan_2": "FS2.ipynb",
    "perbandingan_3": "FS3.ipynb",
    "perbandingan_4": "FS4.ipynb",
    "proposed": "kaggle.ipynb",
}

#: The feature set whose columns are precomputed and read from disk rather than
#: derived from the CSV.
EMBEDDING_FEATURE_SETS = ("perbandingan_4",)

#: The classifier each published feature set was evaluated with in its own
#: paper, which is what an architecture comparison needs: reproducing a feature
#: set and then sweeping our own classifiers over it compares feature sets, not
#: methods.
#:
#: `None` means the paper has not been read for this yet, and every accessor
#: refuses rather than falling back to a default -- attributing a classifier to
#: a published method on a guess would misreport someone else's work.
#:
#: Two complications to record when filling this in. Cihan and Ozger 2022 is
#: itself a classifier comparison (random forest, SVM, logistic regression,
#: bagged decision trees, k-nearest neighbours and a single decision tree), so
#: its reference configuration is whichever of those the paper reports as its
#: best, not "the" classifier. And a paper may have used an estimator this
#: study does not carry -- a single decision tree, bagging, or an SVM -- in
#: which case it has to be added to MODEL_TYPES before its row can be built.
REFERENCE_MODELS: dict[str, str | None] = {
    # Cihan & Ozger 2022, Computational Biology and Chemistry 98:107688.
    # Six classifiers are compared (RF, SVM, logistic regression, bagging with
    # decision tree, kNN, decision tree) and RF wins on every metric: Table 9
    # gives 0.956 AUC / 0.953 PRC on SMOTE B-cell, and the abstract states
    # "the most successful predictions were obtained with the random forest
    # (RF) method".
    #
    # Their protocol differs from this study's in one way that matters more
    # than the classifier. Section 3.1: the B-cell set is expanded by SMOTE to
    # 20,942 rows and only THEN "divided into 80% training and 20% testing".
    # Oversampling before the split puts synthetic points built from training
    # rows into the test set, and the split is not grouped by protein either,
    # so peptides of one protein appear on both sides. Their 0.956 and this
    # study's figures are not measuring the same thing.
    "perbandingan_1": "random_forest",
    # Same paper. FS-1b is its SARS-CoV engineering -- Section 2.1 drops
    # protein length and the four descriptors there because "all peptides in
    # the SARS-CoV dataset were identified from the same protein sequence" --
    # applied to both datasets. RF is its best classifier there too (Table 4).
    "perbandingan_1b": "random_forest",
    # Jain et al. 2021, Results in Physics 21:103813. The proposed method is
    # not a single classifier: Algorithm 2 stacks gradient boosting and random
    # forest at level 0 under an XGBoost meta-learner. Table 2 gives that stack
    # 0.919 AUC on the B-cell set against 0.909 for random forest alone, and
    # the abstract quotes 0.919 as the study's result. (Their Conclusion swaps
    # the two figures, attributing 0.919 to random forest and 0.908 to the
    # ensemble; Table 2 and the abstract agree against it, so the table is
    # taken as authoritative.)
    #
    # Their protocol is a plain random 80/20 split -- Algorithm 2 line 2,
    # SplitData(x, y, test_size=0.2) -- with no protein grouping and no
    # resampling. The nine features after their feature-importance step are
    # exactly FS-2 as reconstructed here.
    "perbandingan_2": "stacked_ensemble",
    # Gurcan 2025, PeerJ Computer Science 11:e2970. Ten ensemble classifiers
    # are compared across nine resampling schemes; ExtraTrees has both the
    # highest mean ROC-AUC over all schemes (Table 7, 0.9412) and the single
    # best score (0.9899 with SMOTE-ENN), and the abstract names that pairing
    # as the study's result.
    #
    # Two departures from this study, both in the direction of a higher
    # number. The resampled data is split, not the raw data -- the Methods
    # call train_test_split with stratify=y_resampled -- so synthetic rows
    # built from training peptides land in the test set. And the split is not
    # grouped by protein while `parent_protein_id` is one of the nine features
    # RFE selected, so the model is handed the protein's identity and then
    # tested on peptides of proteins it has already seen. Their baseline with
    # no resampling at all is already 0.8572.
    "perbandingan_3": "extra_trees",
    # Das & Frishman 2026, Computational and Structural Biotechnology Journal
    # 31:94-100. Section 2.5 tests fourteen estimators and Section 3.4 states
    # "we selected SVM for further analyses"; the selection metric there is
    # MCC, not ROC-AUC, and the imbalance is handled by downsampling negatives
    # to 1:1 rather than by SMOTE. Both differences belong in the Discussion.
    "perbandingan_4": "svm",
}

#: The hyperparameters a published set's own paper reports, offered to the
#: search as one extra candidate beside the eight every classifier gets.
#:
#: `REFERENCE_MODELS` above pins each comparison to the classifier its paper
#: used, but says nothing about how that classifier was configured, so until
#: now a published method was reproduced only down to its estimator. The
#: shared grid is deliberately identical for every feature set -- that is what
#: makes the comparison about features rather than about tuning effort -- so a
#: paper's own values are NOT folded into it. They are appended for that one
#: feature set and that one classifier, which leaves the shared grid intact
#: and gives the published method a ninth candidate rather than a different
#: eight.
#:
#: Entries carry their source, because a value with no citation is a guess.
#: A set with no entry simply has no published values to add; absence here
#: means "not stated in the paper", never "same as ours".
REFERENCE_HYPERPARAMETERS: dict[str, dict[str, object]] = {
    # Gurcan 2025, PeerJ Computer Science 11:e2970, Table 2, section
    # "Application of ensemble classifiers with hyperparameter optimization".
    # The row is headed as the best-performing values from GridSearchCV
    # scored on ROC-AUC under 5-fold cross-validation, so these are tuned
    # values and not that paper's defaults. Its grid ranges are not printed.
    #
    # Reported: n_estimators=200, max_features='sqrt', criterion='gini',
    # max_depth=None, bootstrap=False, min_samples_split=2,
    # min_samples_leaf=1, max_leaf_nodes=None, min_impurity_decrease=0.0,
    # random_state=42.
    #
    # Only the tree count differs from candidate zero here. `build_model`
    # leaves criterion and bootstrap at the scikit-learn defaults, which are
    # 'gini' and False, and RANDOM_STATE is already 42, so the other eight
    # values are reproduced exactly without an override. The shared grid
    # offers 300 and 600 trees and so never reaches 200.
    "perbandingan_3": {
        "model_type": "extra_trees",
        "override": {"RANDOM_FOREST_TREES": 200},
        "source": "Gurcan 2025, PeerJ CS 11:e2970, Table 2",
    },
}


def reference_hyperparameters(
    feature_set: str, model_type: str
) -> dict[str, object] | None:
    """The published override for this pairing, or None if there is none.

    Returns something only when the feature set has a recorded entry AND the
    classifier being run is the one that paper used. Running a published
    configuration under a different estimator would attribute to the paper a
    model it never reported.
    """
    entry = REFERENCE_HYPERPARAMETERS.get(feature_set)
    if entry is None:
        return None
    if str(entry["model_type"]).lower() != model_type.lower():
        return None
    return dict(entry["override"])


def reference_model(feature_set: str) -> str:
    """The classifier a published set is compared with, as published."""
    if feature_set not in REFERENCE_MODELS:
        raise ValueError(
            f"{feature_set!r} has no reference classifier entry; known sets "
            f"are {sorted(REFERENCE_MODELS)}."
        )
    model_type = REFERENCE_MODELS[feature_set]
    if model_type is None:
        raise ValueError(
            f"REFERENCE_MODELS[{feature_set!r}] is unset, so the as-published "
            "row for this set cannot be built. Fill it in from the paper; do "
            "not substitute a default, because that would attribute a "
            "classifier the paper did not use."
        )
    if model_type not in MODEL_TYPES:
        raise ValueError(
            f"REFERENCE_MODELS[{feature_set!r}] is {model_type!r}, which is "
            f"not in MODEL_TYPES {MODEL_TYPES}. Add the estimator to "
            "Ensemble.model before asking for this row."
        )
    return model_type


def reference_models_ready() -> tuple[str, ...]:
    """The feature sets whose reference classifier is known and available."""
    ready = []
    for feature_set in REFERENCE_MODELS:
        try:
            reference_model(feature_set)
        except ValueError:
            continue
        ready.append(feature_set)
    return tuple(ready)


#: Every estimator this study can build. Not every one of them is swept --
#: see DEFAULT_ROSTER.
MODEL_TYPES = (
    "random_forest",
    "logistic_regression",
    "extra_trees",
    "xgboost",
    "mlp",
    "knn",
    "hist_gradient_boosting",
    "svm",
    "stacked_ensemble",
)

#: The estimators the sweep and the ensemble library actually run.
#:
#: The SVM is excluded on measured cost, not on preference. With
#: probability=True a single SVC fit grows as about n^2.3 and, at ~20,900
#: post-SMOTE rows, takes roughly 0.9 minutes on 11 columns, 5 minutes on 72
#: and 44 minutes on the 1024-column ProtT5 matrix. Those are benchmark
#: figures and they ran conservative: the recorded FS-4 run's five folds took
#: 5,205 s in all, about 17 minutes a fold. Either way, sweeping sixteen
#: combinations on 1024 columns is a day or more of fitting, and one untuned
#: run on FS-4 is about an hour and a half. So it stays available as a
#: reference configuration -- BLMPred is an SVM, and an architecture
#: comparison needs the real thing -- while the sweep keeps the seven
#: estimators that finish.
#: Neither the SVM nor the stacked ensemble is swept. The SVM is excluded on
#: cost; the stack is excluded because it is one paper's specific architecture
#: rather than a general-purpose classifier, and sweeping it over sixteen
#: combinations would report it as something its authors never proposed.
DEFAULT_ROSTER = tuple(
    model for model in MODEL_TYPES
    if model not in ("svm", "stacked_ensemble")
)

DATASET_NAMES = ("bcell", "sars")


def _tuning_candidates() -> dict[str, list[dict[str, object]]]:
    """Seven alternatives per classifier, searched on top of the defaults.

    Candidate zero is always the configured default, added by the caller, so a
    search can never return something worse than the baseline it started from.
    """
    return {
        "logistic_regression": [
            {"LOGISTIC_REGRESSION_C": 0.01},
            {"LOGISTIC_REGRESSION_C": 0.1},
            {"LOGISTIC_REGRESSION_C": 10.0},
            {"LOGISTIC_REGRESSION_C": 100.0},
            {"LOGISTIC_REGRESSION_MAX_ITER": 5000},
            {"LOGISTIC_REGRESSION_C": 0.1, "LOGISTIC_REGRESSION_MAX_ITER": 5000},
            {"LOGISTIC_REGRESSION_C": 10.0, "LOGISTIC_REGRESSION_MAX_ITER": 5000},
        ],
        "random_forest": [
            {"TREE_MAX_DEPTH": 8},
            {"TREE_MAX_DEPTH": 16},
            {"TREE_MIN_SAMPLES_LEAF": 4},
            {"TREE_MIN_SAMPLES_LEAF": 8},
            {"TREE_MAX_FEATURES": "log2"},
            {"RANDOM_FOREST_TREES": 600},
            {"RANDOM_FOREST_TREES": 600, "TREE_MAX_DEPTH": 16},
        ],
        "extra_trees": [
            {"TREE_MAX_DEPTH": 8},
            {"TREE_MAX_DEPTH": 16},
            {"TREE_MIN_SAMPLES_LEAF": 4},
            {"TREE_MIN_SAMPLES_LEAF": 8},
            {"TREE_MAX_FEATURES": "log2"},
            {"RANDOM_FOREST_TREES": 600},
            {"RANDOM_FOREST_TREES": 600, "TREE_MAX_DEPTH": 16},
        ],
        "xgboost": [
            {"XGBOOST_MAX_DEPTH": 3},
            {"XGBOOST_MAX_DEPTH": 8},
            {"XGBOOST_LEARNING_RATE": 0.03},
            {"XGBOOST_LEARNING_RATE": 0.2},
            {"XGBOOST_ESTIMATORS": 600},
            {"XGBOOST_SUBSAMPLE": 0.7, "XGBOOST_COLSAMPLE_BYTREE": 0.7},
            {"XGBOOST_ESTIMATORS": 600, "XGBOOST_LEARNING_RATE": 0.03},
        ],
        "mlp": [
            {"MLP_HIDDEN_LAYER_SIZES": (64,)},
            {"MLP_HIDDEN_LAYER_SIZES": (256,)},
            {"MLP_HIDDEN_LAYER_SIZES": (128, 64)},
            {"MLP_ALPHA": 0.0001},
            {"MLP_ALPHA": 0.01},
            {"MLP_LEARNING_RATE_INIT": 0.0003},
            {"MLP_LEARNING_RATE_INIT": 0.003},
        ],
        # k is the whole model here. The neighbourhood has to be large enough
        # that a synthetic SMOTE point does not define its own class, which is
        # why the candidates reach 51 rather than stopping at the textbook 5.
        "knn": [
            {"KNN_NEIGHBORS": 5},
            {"KNN_NEIGHBORS": 31},
            {"KNN_NEIGHBORS": 51},
            {"KNN_WEIGHTS": "distance"},
            {"KNN_NEIGHBORS": 31, "KNN_WEIGHTS": "distance"},
            {"KNN_P": 1},
            {"KNN_NEIGHBORS": 31, "KNN_P": 1},
        ],
        # FS4.ipynb runs the FS-4 reference row untuned: `run_both` writes
        # nothing until the last candidate finishes, and eight candidates on
        # 1024 columns is 11-12 hours, longer than one Kaggle session. The
        # search is not skipped, though -- FS4_svm_search.ipynb runs the same
        # eight as eight separate resumable runs and merges them under this
        # study's selection rule, so the as-published row can carry the full
        # search like every other row.
        #
        # Candidates 5 and 7 were a linear kernel (C=1 and C=0.1). On FS-4's
        # 1024 standardised columns libsvm's linear kernel was measured at
        # about 18x (C=1) and 2x (C=0.1) the time of the default on the same
        # rows, which puts candidate 5 at roughly a day of compute, past any
        # Kaggle session. They are now the polynomial kernel at degree 2 and
        # at scikit-learn's default degree 3, which on the same rows cost
        # about what the default RBF costs, so the grid still varies the
        # kernel's shape rather than only its penalty. The simpler degree
        # takes the lower index, so a tie resolves towards it.
        #
        # Note that "auto" is also 1/n_features and StandardScaler leaves the
        # variance at 1, so after scaling gamma="auto" resolves to the same
        # value as gamma="scale": candidates 4 and 6 fit the same models as 0
        # and 2 on scaled features. They are kept because runs are already
        # recorded at those settings, and because the grid is shared with
        # feature sets that are not 1024 columns wide.
        "svm": [
            {"SVM_C": 0.1},
            {"SVM_C": 10.0},
            {"SVM_C": 100.0},
            {"SVM_GAMMA": "auto"},
            {"SVM_KERNEL": "poly", "SVM_DEGREE": 2},
            {"SVM_C": 10.0, "SVM_GAMMA": "auto"},
            {"SVM_KERNEL": "poly"},
        ],
        "hist_gradient_boosting": [
            {"HGB_MAX_LEAF_NODES": 15},
            {"HGB_MAX_LEAF_NODES": 63},
            {"HGB_LEARNING_RATE": 0.03},
            {"HGB_LEARNING_RATE": 0.2},
            {"HGB_MIN_SAMPLES_LEAF": 50},
            {"HGB_L2_REGULARIZATION": 1.0},
            {"HGB_LEARNING_RATE": 0.03, "HGB_ITERATIONS": 600},
        ],
    }


@dataclass
class CFG:
    """Everything one run needs, in one object that can be validated."""

    # ---- what is being run -------------------------------------------------
    DATASET_NAME: str = "bcell"
    MODEL_TYPE: str = "xgboost"
    FEATURE_SET: str = "proposed"
    #: Which proposed groups are on. Ignored unless FEATURE_SET == "proposed",
    #: because every other set has its columns fixed by its paper.
    GROUPS: tuple[str, ...] = ("prop", "len")

    # ---- data --------------------------------------------------------------
    DATA_DIR: Path = PROJECT_ROOT / "dataset"
    ASSET_DIR: Path = PROJECT_ROOT / "Ensemble" / "assets"
    OUTPUT_DIR: Path = PROJECT_ROOT / "Ensemble" / "artifacts"
    MAX_PEPTIDE_LENGTH: int = 20
    FLANK_WINDOW: int = 3

    # ---- cross-validation --------------------------------------------------
    N_SPLITS: int = 5
    RANDOM_STATE: int = 42

    # ---- class imbalance ---------------------------------------------------
    #: Exactly one correction may be active. SMOTE resamples the training rows;
    #: CLASS_WEIGHT reweights the loss. Doing both corrects twice.
    USE_SMOTE: bool = False
    SMOTE_K_NEIGHBORS: int = 5
    CLASS_WEIGHT: str | None = "balanced"
    #: "balanced" mirrors CLASS_WEIGHT for XGBoost, resolved per fit from the
    #: labels actually fitted, so a SMOTE-balanced training fold lands at ~1.0.
    XGBOOST_SCALE_POS_WEIGHT: float | str = "balanced"

    # ---- hyperparameters ---------------------------------------------------
    RANDOM_FOREST_TREES: int = 300
    TREE_MAX_DEPTH: int | None = None
    TREE_MIN_SAMPLES_LEAF: int = 1
    TREE_MIN_SAMPLES_SPLIT: int = 2
    TREE_MAX_FEATURES: str | int | float | None = "sqrt"
    LOGISTIC_REGRESSION_C: float = 1.0
    LOGISTIC_REGRESSION_MAX_ITER: int = 2000
    XGBOOST_ESTIMATORS: int = 300
    XGBOOST_MAX_DEPTH: int = 6
    XGBOOST_LEARNING_RATE: float = 0.1
    XGBOOST_SUBSAMPLE: float = 1.0
    XGBOOST_COLSAMPLE_BYTREE: float = 1.0
    MLP_HIDDEN_LAYER_SIZES: tuple[int, ...] = (128,)
    MLP_ALPHA: float = 0.001
    MLP_LEARNING_RATE_INIT: float = 0.001
    MLP_MAX_ITER: int = 500
    MLP_EARLY_STOPPING: bool = True
    #: k is deliberately larger than the textbook 5. SMOTE adds synthetic
    #: minority points by interpolating between neighbours, so a small
    #: neighbourhood can be made almost entirely of synthetic rows.
    KNN_NEIGHBORS: int = 15
    KNN_WEIGHTS: str = "uniform"
    KNN_P: int = 2
    HGB_ITERATIONS: int = 300
    HGB_LEARNING_RATE: float = 0.1
    HGB_MAX_LEAF_NODES: int = 31
    HGB_MIN_SAMPLES_LEAF: int = 20
    HGB_L2_REGULARIZATION: float = 0.0
    #: The level-0 and level-1 settings Jain et al. 2021 specify in their
    #: Material section: random forest n_estimators=100 max_features=5,
    #: gradient boosting n_estimators=100, and an XGBoost meta-learner with
    #: n_estimators=1000, max_depth=4, learning_rate=0.005.
    STACK_FOREST_TREES: int = 100
    STACK_FOREST_MAX_FEATURES: int | str = 5
    STACK_BOOSTING_STAGES: int = 100
    STACK_META_ESTIMATORS: int = 1000
    STACK_META_MAX_DEPTH: int = 4
    STACK_META_LEARNING_RATE: float = 0.005
    #: Their Algorithm 2 builds the meta-learner's training set from a single
    #: 70/30 holdout of the training rows. scikit-learn's StackingClassifier
    #: requires its `cv` to be a partition, so three-fold stacking is used
    #: instead: the same one-third held out per fold, but every training row
    #: contributes to the meta-learner instead of only 30% of them. That is
    #: the stronger design, which is the safe direction for a comparator --
    #: it cannot be said that the published method was handicapped here.
    STACK_CV_FOLDS: int = 3
    SVM_C: float = 1.0
    SVM_KERNEL: str = "rbf"
    SVM_GAMMA: str | float = "scale"
    #: Only read when SVM_KERNEL is "poly"; libsvm ignores it otherwise. The
    #: default is scikit-learn's own, so a report written before this field
    #: existed was produced at this value.
    SVM_DEGREE: int = 3

    TUNING_CANDIDATES: dict[str, list[dict[str, object]]] = field(
        default_factory=_tuning_candidates
    )

    # ---- reporting ---------------------------------------------------------
    PREDICTION_THRESHOLD: float = 0.5
    #: The metric the one-standard-error rule selects on. It needs no
    #: threshold, which is what keeps it comparable across SMOTE settings.
    SELECTION_METRIC: str = "roc_auc"

    def validate(self) -> None:
        """Raise if this configuration cannot mean what it says."""
        if self.DATASET_NAME.lower() not in DATASET_NAMES:
            raise ValueError(
                f"DATASET_NAME must be one of {DATASET_NAMES}; "
                "input_covid.csv carries no labels."
            )
        if self.MODEL_TYPE.lower() not in MODEL_TYPES:
            raise ValueError(f"MODEL_TYPE must be one of {MODEL_TYPES}.")
        if self.FEATURE_SET not in FEATURE_SETS:
            raise ValueError(f"FEATURE_SET must be one of {FEATURE_SETS}.")

        if self.FEATURE_SET == "proposed":
            if not self.GROUPS:
                raise ValueError(
                    "FEATURE_SET='proposed' needs at least one group in GROUPS."
                )
            unknown = [g for g in self.GROUPS if g not in GROUP_WIDTHS]
            if unknown:
                raise ValueError(
                    f"GROUPS names unknown feature groups {unknown}; "
                    f"known groups are {ALL_GROUPS}."
                )
            if len(set(self.GROUPS)) != len(self.GROUPS):
                raise ValueError("GROUPS repeats a group.")

        if self.MAX_PEPTIDE_LENGTH < 1:
            raise ValueError("MAX_PEPTIDE_LENGTH must be positive.")
        if self.FLANK_WINDOW < 1:
            raise ValueError("FLANK_WINDOW must be positive.")
        if self.N_SPLITS < 2:
            raise ValueError("N_SPLITS must be at least 2.")

        if self.CLASS_WEIGHT not in {None, "balanced", "balanced_subsample"}:
            raise ValueError(
                "CLASS_WEIGHT must be 'balanced', 'balanced_subsample', or None."
            )
        if self.STACK_CV_FOLDS < 2:
            raise ValueError("STACK_CV_FOLDS must be at least 2.")
        if self.STACK_FOREST_TREES < 1 or self.STACK_BOOSTING_STAGES < 1:
            raise ValueError("the stack's level-0 sizes must be positive.")
        if self.SVM_C <= 0:
            raise ValueError("SVM_C must be positive.")
        if self.SVM_DEGREE < 1:
            raise ValueError("SVM_DEGREE must be at least 1.")
        if self.SVM_KERNEL not in {"rbf", "linear", "poly", "sigmoid"}:
            raise ValueError(
                "SVM_KERNEL must be 'rbf', 'linear', 'poly' or 'sigmoid'."
            )
        if isinstance(self.SVM_GAMMA, str):
            if self.SVM_GAMMA not in {"scale", "auto"}:
                raise ValueError("SVM_GAMMA must be 'scale', 'auto' or a number.")
        elif self.SVM_GAMMA <= 0:
            raise ValueError("SVM_GAMMA must be positive.")
        if self.KNN_NEIGHBORS < 1:
            raise ValueError("KNN_NEIGHBORS must be positive.")
        if self.KNN_WEIGHTS not in {"uniform", "distance"}:
            raise ValueError("KNN_WEIGHTS must be 'uniform' or 'distance'.")
        if self.KNN_P not in {1, 2}:
            raise ValueError("KNN_P must be 1 (Manhattan) or 2 (Euclidean).")
        if self.CLASS_WEIGHT == "balanced_subsample" and self.MODEL_TYPE.lower() not in {
            "random_forest",
            "extra_trees",
        }:
            raise ValueError(
                "CLASS_WEIGHT='balanced_subsample' is only supported by the "
                "forest models."
            )
        if self.USE_SMOTE and self.CLASS_WEIGHT is not None:
            raise ValueError(
                "USE_SMOTE and CLASS_WEIGHT cannot both be active: that "
                "corrects the imbalance twice. Set CLASS_WEIGHT=None when "
                "SMOTE is on."
            )
        if self.SMOTE_K_NEIGHBORS < 1:
            raise ValueError("SMOTE_K_NEIGHBORS must be positive.")
        if isinstance(self.XGBOOST_SCALE_POS_WEIGHT, str):
            if self.XGBOOST_SCALE_POS_WEIGHT != "balanced":
                raise ValueError(
                    "XGBOOST_SCALE_POS_WEIGHT must be a number or 'balanced'."
                )
        elif self.XGBOOST_SCALE_POS_WEIGHT <= 0:
            raise ValueError("XGBOOST_SCALE_POS_WEIGHT must be positive.")

        if not 0 < self.PREDICTION_THRESHOLD < 1:
            raise ValueError("PREDICTION_THRESHOLD must be between 0 and 1.")
        if not isinstance(self.TUNING_CANDIDATES, dict):
            raise ValueError("TUNING_CANDIDATES must be a mapping.")

    # ---- derived -----------------------------------------------------------
    @property
    def active_groups(self) -> tuple[str, ...]:
        """The proposed groups in canonical order, empty for a paper set."""
        if self.FEATURE_SET != "proposed":
            return ()
        return tuple(group for group in ALL_GROUPS if group in set(self.GROUPS))

    @property
    def expected_width(self) -> int | None:
        """Column count of the proposed combination, or None for a paper set."""
        if self.FEATURE_SET != "proposed":
            return None
        return sum(GROUP_WIDTHS[group] for group in self.active_groups)

    @property
    def run_id(self) -> str:
        """A stable name for this run, used for its artifact directory."""
        if self.FEATURE_SET == "proposed":
            tail = "-".join(self.active_groups)
        else:
            tail = self.FEATURE_SET
        return f"{self.MODEL_TYPE}__{tail}"


def environment_record() -> dict[str, str]:
    """The installed version of everything that can change a result."""
    import platform

    record = {"python_version": platform.python_version()}
    for name in VERSIONED_LIBRARIES:
        key = f"{'sklearn' if name == 'scikit-learn' else name}_version"
        try:
            module = importlib.import_module(
                "sklearn" if name == "scikit-learn" else name
            )
        except ImportError:
            record[key] = "absent"
            continue
        record[key] = getattr(module, "__version__", "unknown")
    return record


def environment_differences(
    record: dict[str, str] | None = None,
) -> dict[str, tuple[str, str]]:
    """Each library whose version differs from canonical, as (expected, actual)."""
    record = environment_record() if record is None else record
    return {
        name: (expected, record.get(name, "absent"))
        for name, expected in CANONICAL_ENVIRONMENT.items()
        if record.get(name) != expected
    }


def report_environment(record: dict[str, str] | None = None) -> bool:
    """Print this environment against canonical. True when it matches.

    Every notebook calls this, not just one, because the comparisons now live
    in separate notebooks that may be run days apart on different images.
    """
    record = environment_record() if record is None else record
    differences = environment_differences(record)
    if not differences:
        print("  environment matches the study's canonical image.")
        return True
    print("  WARNING: this is NOT the study's canonical image. scikit-learn")
    print("  decides the fold split and pandas the row order feeding it, so")
    print("  results from here must not be merged with results from it.")
    print(f"  {'library':<20}{'canonical':<14}{'here':<14}")
    for name, (expected, actual) in differences.items():
        print(f"  {name:<20}{expected:<14}{actual:<14}")
    return False
