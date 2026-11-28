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

MODEL_TYPES = (
    "random_forest",
    "logistic_regression",
    "extra_trees",
    "xgboost",
    "mlp",
    "knn",
    "hist_gradient_boosting",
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
