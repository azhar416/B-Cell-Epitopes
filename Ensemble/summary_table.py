"""Gather the separate notebooks' runs into the manuscript's tables.

Each comparison now runs in its own notebook, so the tables are assembled from
several directories rather than produced by one sweep. That buys independence
and costs a guarantee: nothing in the file layout stops four runs made on four
different Kaggle images, with four different fold assignments, from being
printed as one comparison.

`check_comparable` is where that guarantee is reinstated. Runs are merged only
when they agree on the fold signature and on the library versions; otherwise
the mismatch is named and the merge is refused. A table is not worth more than
the weakest assumption behind it, and this is the weakest one.

A second rule is enforced on the way out, and it is about the **imbalance
correction** rather than about SMOTE specifically. Measured on the real B-cell
data with XGBoost on PROP + LEN, out of fold:

    correction                mean probability   recall    ROC-AUC
    none                                0.2924   0.2349     0.6180
    class_weight="balanced"             0.4358   0.4842     0.6136
    SMOTE                               0.4417   0.4995     0.6103

Whichever correction a run uses decides where a fixed threshold falls, so the
five threshold-dependent metrics of two runs corrected differently are not the
same quantity -- recall moves from 0.23 to 0.50 on an essentially unchanged
ranking. SMOTE and class weighting happen to land near each other; both land
far from no correction, which is why the check keys on the correction as a
whole and not on `use_smote` alone. ROC-AUC and PR-AUC barely move, which is
why they are the selection metrics and the only ones a mixed table may carry.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from Ensemble.CFG import (
    REFERENCE_MODELS,
    reference_model,
    reference_models_ready,
    CANONICAL_ENVIRONMENT,
    FEATURE_SET_LABELS,
    FEATURE_SETS,
    MODEL_TYPES,
)
from Ensemble.evaluation import (
    METRIC_KEYS,
    METRIC_LABELS,
    THRESHOLD_DEPENDENT,
    THRESHOLD_FREE,
    standard_error,
)

MODEL_LABELS = {
    "random_forest": "RF",
    "logistic_regression": "LR",
    "extra_trees": "ET",
    "xgboost": "XGBOOST",
    "mlp": "MLP",
    "knn": "KNN",
    "hist_gradient_boosting": "HGB",
    "svm": "SVM",
    "stacked_ensemble": "STACK",
}

#: Feature sets in the order the manuscript lists them.
FEATURE_SET_ORDER = tuple(
    name for name in ("perbandingan_1", "perbandingan_1b", "perbandingan_2",
                      "perbandingan_3", "perbandingan_4", "proposed")
    if name in FEATURE_SETS
)


def _correction_label(use_smote: bool, class_weight) -> str:
    """How a run corrected the class imbalance, as one comparable label.

    This is the thing that has to match before hard-prediction metrics may be
    pooled. Two runs that corrected differently place a fixed threshold
    differently, however similar their rankings are.
    """
    if use_smote:
        return "smote"
    if class_weight is None:
        return "none"
    return f"class_weight:{class_weight}"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_runs(artifact_root: str | Path, verbose: bool = True) -> pd.DataFrame:
    """Every run under `artifact_root`, one row each.

    Walks `<feature_set>/<run_id>/` looking for `internal_report.json`, and
    attaches the external numbers when `external_report.json` sits beside it. A
    run without an internal report is not a run: the external leg alone carries
    no selection and no folds, so it is skipped and reported.
    """
    root = Path(artifact_root)
    if not root.is_dir():
        raise FileNotFoundError(f"artifact directory not found: {root}")

    rows, skipped = [], []
    for internal_path in sorted(root.glob("*/*/internal_report.json")):
        directory = internal_path.parent
        internal = json.loads(internal_path.read_text(encoding="utf-8"))
        row: dict[str, object] = {
            "feature_set": internal["feature_set"],
            "feature_set_label": internal.get(
                "feature_set_label",
                FEATURE_SET_LABELS.get(internal["feature_set"], internal["feature_set"]),
            ),
            "model_type": internal["model_type"],
            "run_id": internal["run_id"],
            "groups": " + ".join(internal.get("groups", [])),
            "columns": internal["columns"],
            "rows": internal["rows"],
            "fold_signature": internal["fold_signature"],
            "split_strategy": internal["split_strategy"],
            "use_smote": bool(internal["config"]["USE_SMOTE"]),
            "class_weight": internal["config"]["CLASS_WEIGHT"],
            "correction": _correction_label(
                bool(internal["config"]["USE_SMOTE"]),
                internal["config"]["CLASS_WEIGHT"],
            ),
            "threshold": internal["config"]["PREDICTION_THRESHOLD"],
            "selection_metric": internal["selection"]["metric"],
            "selected": internal["selection"]["chosen"],
            "selected_mean": internal["selection"]["chosen_mean"],
            "best_mean_candidate": internal["selection"]["best_mean_candidate"],
            "one_se_cutoff": internal["selection"]["one_se_cutoff"],
            "environment_matches_canonical": bool(
                internal.get("environment_matches_canonical", False)
            ),
            "directory": str(directory),
        }
        for key, value in internal["environment"].items():
            row[f"env_{key}"] = value
        for key in METRIC_KEYS:
            row[f"internal_mean_{key}"] = internal["internal"][f"mean_{key}"]
            row[f"internal_std_{key}"] = internal["internal"][f"std_{key}"]
            row[f"internal_cell_{key}"] = internal["internal"][f"cell_{key}"]
        per_protein = internal["internal"].get("per_protein", {})
        row["internal_per_protein_roc_auc"] = per_protein.get("mean_roc_auc", np.nan)
        row["internal_proteins_scored"] = per_protein.get("proteins_scored", 0)
        row["internal_degenerate_folds"] = internal["internal"].get(
            "degenerate_folds", 0
        )

        external_path = directory / "external_report.json"
        row["has_external"] = external_path.is_file()
        if row["has_external"]:
            external = json.loads(external_path.read_text(encoding="utf-8"))
            for key in METRIC_KEYS:
                row[f"external_{key}"] = external["metrics"][key]
            row["external_rows"] = external["external_rows"]
            row["external_se_roc_auc"] = external["roc_auc_standard_error"]
            row["external_degenerate"] = external["degenerate"]
            row["internal_to_external_delta"] = external["internal_to_external_delta"]
            row["constant_external_columns"] = len(
                external.get("constant_external_columns", [])
            )
        rows.append(row)

    for orphan in sorted(root.glob("*/*/external_report.json")):
        if not (orphan.parent / "internal_report.json").is_file():
            skipped.append(str(orphan.parent))

    if not rows:
        raise FileNotFoundError(f"no internal_report.json found under {root}")

    frame = pd.DataFrame(rows)
    frame["feature_set_rank"] = [
        FEATURE_SET_ORDER.index(name) if name in FEATURE_SET_ORDER else len(FEATURE_SET_ORDER)
        for name in frame["feature_set"]
    ]
    frame["model_rank"] = [
        MODEL_TYPES.index(name) if name in MODEL_TYPES else len(MODEL_TYPES)
        for name in frame["model_type"]
    ]
    frame = frame.sort_values(
        ["feature_set_rank", "model_rank", "run_id"]
    ).reset_index(drop=True)

    if verbose:
        print(f"  loaded {len(frame)} run(s) from {root}")
        print(f"  {frame['feature_set'].nunique()} feature set(s), "
              f"{frame['model_type'].nunique()} classifier(s), "
              f"{int(frame['has_external'].sum())} with an external leg")
        if skipped:
            print(f"  skipped {len(skipped)} directory with an external report "
                  "but no internal one:")
            for name in skipped:
                print(f"    {name}")
    return frame


# ---------------------------------------------------------------------------
# Comparability
# ---------------------------------------------------------------------------
def check_comparable(runs: pd.DataFrame, strict: bool = True) -> dict:
    """Verify these runs may sit in one table. Raises under `strict`.

    Three things have to hold. The folds must be the same split, or the
    per-fold means are not measuring the same thing. The library versions must
    agree, because scikit-learn decides the split and pandas the row order
    feeding it. And the imbalance correction must be the same, or the five
    threshold-dependent metrics are on different scales.
    """
    problems: list[str] = []

    signatures = sorted(runs["fold_signature"].unique())
    if len(signatures) > 1:
        detail = {
            signature: sorted(
                runs.loc[runs["fold_signature"] == signature, "run_id"]
            )[:4]
            for signature in signatures
        }
        problems.append(
            f"{len(signatures)} different fold signatures: {detail}. These runs "
            "were cross-validated on different splits, so their per-fold means "
            "are not comparable."
        )

    environment_columns = [c for c in runs.columns if c.startswith("env_")]
    for column in environment_columns:
        versions = sorted(str(v) for v in runs[column].dropna().unique())
        if len(versions) > 1:
            problems.append(
                f"{column[4:]} differs across runs: {versions}. The library "
                "that decides the split must be the same for all of them."
            )

    corrections = sorted(runs["correction"].unique())
    thresholds = sorted(runs["threshold"].unique())
    mixed_correction = len(corrections) > 1
    if len(thresholds) > 1:
        problems.append(
            f"different thresholds in one table: {thresholds}."
        )

    off_canonical = runs.loc[~runs["environment_matches_canonical"], "run_id"]
    report = {
        "runs": len(runs),
        "fold_signatures": signatures,
        "corrections": corrections,
        "mixed_correction": mixed_correction,
        "thresholds": thresholds,
        "off_canonical_runs": sorted(off_canonical),
        "problems": problems,
        "comparable": not problems,
    }
    if problems and strict:
        raise ValueError(
            "these runs cannot be merged into one table:\n  - "
            + "\n  - ".join(problems)
        )
    return report


def report_comparability(runs: pd.DataFrame) -> dict:
    """Print the comparability check without raising, and return it."""
    report = check_comparable(runs, strict=False)
    print(f"  fold signature: {', '.join(report['fold_signatures'])}"
          + ("  <- NOT a single split" if len(report["fold_signatures"]) > 1 else ""))
    if report["off_canonical_runs"]:
        print(f"  {len(report['off_canonical_runs'])} run(s) were not made on the "
              "canonical image; they are marked in the table.")
    if report["mixed_correction"]:
        print(f"  this set mixes imbalance corrections: "
              f"{', '.join(report['corrections'])}.")
        print("  Only ROC AUC and PR AUC may be compared across them. The")
        print("  correction decides where a fixed threshold falls -- measured on")
        print("  this data, recall moves from 0.23 to 0.50 on an essentially")
        print("  unchanged ranking -- so the five threshold metrics are not the")
        print("  same quantity.")
    for problem in report["problems"]:
        print(f"  PROBLEM: {problem}")
    if report["comparable"]:
        print("  comparable: one split, one environment, one threshold.")
    return report


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def _metric_keys(runs: pd.DataFrame, metrics) -> tuple[str, ...]:
    if metrics is not None:
        unknown = [key for key in metrics if key not in METRIC_KEYS]
        if unknown:
            raise ValueError(f"unknown metrics {unknown}; known: {METRIC_KEYS}")
        return tuple(metrics)
    corrections = sorted(runs["correction"].unique())
    if len(corrections) > 1:
        raise ValueError(
            f"this set mixes imbalance corrections ({corrections}), so the "
            "five threshold-dependent metrics are not the same quantity: the "
            "correction decides where a fixed threshold falls. Pass "
            f"metrics={THRESHOLD_FREE} to compare the two metrics that are "
            "unaffected, or split the runs by correction."
        )
    return METRIC_KEYS


def internal_table(
    runs: pd.DataFrame,
    metrics=None,
    strict: bool = True,
) -> pd.DataFrame:
    """The internal table: one row per run, mean +/- SD over the folds."""
    check_comparable(runs, strict=strict)
    keys = _metric_keys(runs, metrics)
    rows = []
    for _, run in runs.iterrows():
        row = {
            "Feature Set": run["feature_set_label"],
            "Combination": run["groups"] or "-",
            "Model": MODEL_LABELS.get(run["model_type"], run["model_type"]),
            "Columns": run["columns"],
        }
        for key in keys:
            row[METRIC_LABELS[key]] = run[f"internal_cell_{key}"]
        row["Per-protein ROC"] = f"{run['internal_per_protein_roc_auc']:.4f}"
        if run["internal_degenerate_folds"]:
            row["Note"] = f"{int(run['internal_degenerate_folds'])} degenerate fold(s)"
        elif not run["environment_matches_canonical"]:
            row["Note"] = "off-canonical image"
        else:
            row["Note"] = ""
        rows.append(row)
    return pd.DataFrame(rows)


def external_table(
    runs: pd.DataFrame,
    metrics=None,
    strict: bool = True,
) -> pd.DataFrame:
    """The external table: one row per run that has an external leg.

    Cells are single values, not `mean +/- SD`. The internal table averages
    five held-out folds because five disjoint held-out sets exist; the external
    set is one set of 467 peptides scored once by one model trained on every
    development row. The spread that belongs with that number is the
    Hanley-McNeil standard error, which the table carries in its
    `standard_error` attribute rather than in the cells.
    """
    present = runs.loc[runs["has_external"]].copy()
    if present.empty:
        raise ValueError("none of these runs has an external leg.")
    check_comparable(present, strict=strict)
    keys = _metric_keys(present, metrics)
    rows = []
    for _, run in present.iterrows():
        row = {
            "Feature Set": run["feature_set_label"],
            "Combination": run["groups"] or "-",
            "Model": MODEL_LABELS.get(run["model_type"], run["model_type"]),
            "Columns": run["columns"],
        }
        for key in keys:
            row[METRIC_LABELS[key]] = f"{run[f'external_{key}']:.4f}"
        row["Internal ROC"] = f"{run['internal_mean_roc_auc']:.4f}"
        row["Delta"] = f"{run['internal_to_external_delta']:+.4f}"
        notes = []
        if run.get("external_degenerate"):
            notes.append("degenerate at this threshold")
        if run.get("constant_external_columns"):
            notes.append(
                f"{int(run['constant_external_columns'])} column(s) constant here"
            )
        row["Note"] = "; ".join(notes)
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.attrs["standard_error"] = float(present["external_se_roc_auc"].mean())
    frame.attrs["cells"] = "one model on all development rows, scored once"
    return frame


def select_best_per_feature_set(
    runs: pd.DataFrame,
    metric: str = "roc_auc",
    by=("feature_set",),
) -> pd.DataFrame:
    """The classifier each feature set is reported with: the highest mean.

    The same rule `Ensemble.train.select_highest_mean` applies to
    hyperparameters, applied across classifiers here. An exact tie on the mean
    goes to the run with fewer columns, and failing that to the earlier
    classifier in the canonical order.

    This is a maximum over the fold-means inside each group, each carrying a
    standard error around 0.01-0.05 on this data, so the selected value sits
    above the true value of whichever run won. What keeps that from distorting
    a comparison is that every group pays an identical-sized maximum -- which
    is exactly why `by` matters.

    `by` is the grouping the maximum is taken within, and it decides how large
    the search being reported is:

    * `("feature_set",)` -- the default, and the right choice for the four
      comparison notebooks: five classifiers per feature set, so every feature
      set pays a maximum over five.
    * `("feature_set", "groups")` -- the right choice for the proposed arm's
      combination sweep, where one `feature_set` value covers every
      combination. Grouping by feature set alone there would take a maximum
      over every combination times every classifier at once, a far larger
      search quoted as though it were the same one.

    The one-standard-error arithmetic is still computed and returned --
    `one_se_cutoff`, `tied_within_one_se`, `one_se_would_have_chosen` --
    because it costs nothing here and lets Methods state what parsimony would
    have selected instead.
    """
    by = tuple(by)
    missing = [column for column in by if column not in runs.columns]
    if missing:
        raise ValueError(f"cannot group by {missing}; runs carry {list(runs.columns)}")
    chosen = []
    for key, group in runs.groupby(list(by), sort=False):
        means = group[f"internal_mean_{metric}"]
        ranked = group.assign(_mean=means).sort_values(
            ["_mean", "columns", "model_rank"], ascending=[False, True, True]
        )
        pick = ranked.iloc[0]
        # SE of the selected run's own folds, recovered from its stored std.
        pick_se = float(pick[f"internal_std_{metric}"]) / np.sqrt(5)
        cutoff = float(pick[f"internal_mean_{metric}"]) - pick_se
        tied = group.loc[means >= cutoff]
        parsimonious = tied.sort_values(
            ["columns", "model_rank"], ascending=[True, True]
        ).iloc[0]
        entry = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        chosen.append(
            {
                **entry,
                "feature_set_label": pick["feature_set_label"],
                "model_type": pick["model_type"],
                "run_id": pick["run_id"],
                "columns": pick["columns"],
                f"mean_{metric}": pick[f"internal_mean_{metric}"],
                "classifiers_compared": int(len(group)),
                "one_se_cutoff": cutoff,
                "tied_within_one_se": int(len(tied)),
                "one_se_would_have_chosen": parsimonious["model_type"],
                "one_se_agrees": bool(parsimonious["run_id"] == pick["run_id"]),
            }
        )
    return pd.DataFrame(chosen)


def reference_table(
    runs: pd.DataFrame,
    metrics=None,
    strict: bool = True,
    leg: str = "internal",
) -> pd.DataFrame:
    """Each published set with the classifier its own paper used.

    This is the architecture comparison: feature set and classifier together,
    as published, against the proposed arm. It is a different question from the
    one `internal_table` answers, and the two should be reported side by side.

    Why both. Sweeping seven classifiers over someone else's feature set and
    reporting the best gives that set a search it never had, which flatters it;
    pinning it to one classifier removes a search the proposed arm still
    enjoys, which flatters us. Neither table is the honest one on its own. On
    this data the difference is large: FS-1 scores 0.6646 under XGBoost and
    0.6330 under random forest, and XGBoost is not among the six classifiers
    its paper compared.

    No new runs are needed as long as every reference classifier is in
    MODEL_TYPES, because the row already exists in the sweep.
    """
    if leg not in ("internal", "external"):
        raise ValueError("leg must be 'internal' or 'external'.")
    check_comparable(runs, strict=strict)
    keys = _metric_keys(runs, metrics)

    # Only the sets this caller actually holds runs for: a per-comparison
    # notebook passes its own runs, and a set it never ran is not its problem.
    present = set(runs["feature_set"])
    ready = [name for name in reference_models_ready() if name in present]
    unset = [
        name for name in REFERENCE_MODELS
        if name in present and REFERENCE_MODELS[name] is None
    ]
    if not ready:
        raise ValueError(
            "no reference classifier is known for the sets in these runs "
            f"({sorted(present)}), so this table cannot be built. Fill "
            f"REFERENCE_MODELS in Ensemble.CFG for {unset or sorted(present)}."
        )
    missing = unset

    rows = []
    for feature_set in ready:
        model_type = reference_model(feature_set)
        match = runs.loc[
            (runs["feature_set"] == feature_set)
            & (runs["model_type"] == model_type)
        ]
        if match.empty:
            raise ValueError(
                f"{feature_set} has no run with its reference classifier "
                f"{model_type!r}. Run that pair before building this table."
            )
        run = match.iloc[0]
        row = {
            "Feature Set": run["feature_set_label"],
            "Model (as published)": MODEL_LABELS.get(model_type, model_type),
            "Columns": run["columns"],
        }
        for key in keys:
            if leg == "internal":
                row[METRIC_LABELS[key]] = run[f"internal_cell_{key}"]
            else:
                row[METRIC_LABELS[key]] = f"{run[f'external_{key}']:.4f}"
        if leg == "internal":
            row["Per-protein ROC"] = f"{run['internal_per_protein_roc_auc']:.4f}"
            best = runs.loc[runs["feature_set"] == feature_set]
            best_mean = float(best["internal_mean_roc_auc"].max())
            row["Best of our roster"] = f"{best_mean:.4f}"
            row["Cost of pinning"] = (
                f"{run['internal_mean_roc_auc'] - best_mean:+.4f}"
            )
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.attrs["unset_reference_models"] = missing
    frame.attrs["leg"] = leg
    return frame


def headline_table(
    runs: pd.DataFrame,
    ensembles: pd.DataFrame | None = None,
    metric: str = "roc_auc",
    strict: bool = True,
) -> pd.DataFrame:
    """The manuscript's main comparison, on one protocol.

    Three kinds of row, measured on the same folds, with the same imbalance
    correction and the same threshold:

    * each published method **as published** -- its own feature set and its own
      paper's classifier, with nothing chosen here;
    * the proposed arm's best single model;
    * the proposed disjoint-feature ensemble.

    What the table is careful about is that these rows did not cost the same
    to find. A published row is one configuration, fixed by its paper before
    this study began: no search at all. The proposed single model is the
    maximum over every combination times every classifier. The ensemble is the
    maximum over the declared partitions times the voting rules. A maximum
    over more noisy estimates sits higher, so the `Searched` column states how
    many configurations stand behind each row and no row can be read without
    it.

    `ensembles` is the frame `Ensemble.ensemble.select_ensembles` produced,
    read back from `ensemble_internal.csv`. Omitting it leaves the ensemble
    rows out rather than failing, because the single-model comparison stands
    on its own.
    """
    check_comparable(runs, strict=strict)
    column = f"internal_mean_{metric}"
    cell = f"internal_cell_{metric}"
    if column not in runs.columns:
        raise ValueError(f"runs carry no {column}; is {metric!r} a real metric?")

    rows = []

    # ---- the published methods, as published ----------------------------
    for feature_set in reference_models_ready():
        model_type = reference_model(feature_set)
        match = runs.loc[
            (runs["feature_set"] == feature_set)
            & (runs["model_type"] == model_type)
        ]
        if match.empty:
            continue
        run = match.iloc[0]
        rows.append({
            "Method": run["feature_set_label"],
            "Kind": "published",
            "Configuration": MODEL_LABELS.get(model_type, model_type),
            "Columns": int(run["columns"]),
            "Internal ROC AUC": run[cell],
            "Per-protein ROC": f"{run['internal_per_protein_roc_auc']:.4f}",
            "External ROC AUC": (
                f"{run[f'external_{metric}']:.4f}"
                if run.get("has_external") else "-"
            ),
            "Searched": 1,
            "_sort": float(run[column]),
        })

    # ---- the proposed arm's best single model ---------------------------
    proposed = runs.loc[runs["feature_set"] == "proposed"]
    if not proposed.empty:
        best = proposed.loc[proposed[column].idxmax()]
        rows.append({
            "Method": "Proposed, single model",
            "Kind": "proposed",
            "Configuration": (
                f"{best['groups']} / "
                f"{MODEL_LABELS.get(best['model_type'], best['model_type'])}"
            ),
            "Columns": int(best["columns"]),
            "Internal ROC AUC": best[cell],
            "Per-protein ROC": f"{best['internal_per_protein_roc_auc']:.4f}",
            "External ROC AUC": (
                f"{best[f'external_{metric}']:.4f}"
                if best.get("has_external") else "-"
            ),
            "Searched": int(len(proposed)),
            "_sort": float(best[column]),
        })

    # ---- the proposed disjoint ensemble ---------------------------------
    if ensembles is not None and not ensembles.empty:
        # `passes_all_three` is the current column; files written before the
        # rename carry `admitted`. Neither is required.
        verdict_column = next(
            (name for name in ("passes_all_three", "admitted")
             if name in ensembles.columns),
            None,
        )
        passing = (
            ensembles.loc[ensembles[verdict_column].astype(bool)]
            if verdict_column else ensembles.iloc[0:0]
        )
        pick = (passing if not passing.empty else ensembles)
        best = pick.loc[pick[f"mean_{metric}"].idxmax()]
        rows.append({
            "Method": "Proposed, disjoint ensemble",
            "Kind": "proposed",
            "Configuration": (
                f"{best['partition']}: {best['members']} / {best['voting']}"
            ),
            "Columns": int(best["columns"]),
            "Internal ROC AUC": best[f"cell_{metric}"],
            "Per-protein ROC": f"{best['per_protein_mean']:.4f}",
            "External ROC AUC": "-",
            "Searched": int(len(ensembles)),
            "_sort": float(best[f"mean_{metric}"]),
        })
        if passing.empty:
            rows[-1]["Method"] += " (did not pass all three checks)"

    if not rows:
        raise ValueError("nothing to compare: no reference row and no proposed run.")
    frame = pd.DataFrame(rows).sort_values("_sort", ascending=False)
    frame = frame.drop(columns=["_sort"]).reset_index(drop=True)
    frame.attrs["unset_reference_models"] = [
        name for name, model in REFERENCE_MODELS.items() if model is None
    ]
    frame.attrs["missing_reference_rows"] = [
        name for name in reference_models_ready()
        if runs.loc[
            (runs["feature_set"] == name)
            & (runs["model_type"] == reference_model(name))
        ].empty
    ]
    return frame


def render(frame: pd.DataFrame, separator: str = "\t") -> str:
    """The table as text, for pasting into the manuscript."""
    columns = list(frame.columns)
    lines = [separator.join(columns)]
    for _, row in frame.iterrows():
        lines.append(separator.join(str(row[column]) for column in columns))
    return "\n".join(lines) + "\n"


def write_tables(
    runs: pd.DataFrame,
    destination: str | Path,
    metrics=None,
    strict: bool = True,
) -> list[Path]:
    """Write the internal table, the external table and the selection."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    written = []

    internal = internal_table(runs, metrics=metrics, strict=strict)
    path = destination / "internal_table.tsv"
    path.write_text(render(internal), encoding="utf-8")
    written.append(path)

    if runs["has_external"].any():
        external = external_table(runs, metrics=metrics, strict=strict)
        path = destination / "external_table.tsv"
        path.write_text(render(external), encoding="utf-8")
        written.append(path)

    ensembles = None
    candidate = destination.parent / "proposed" / "ensemble_internal.csv"
    for path in (destination / "ensemble_internal.csv", candidate):
        if path.is_file():
            ensembles = pd.read_csv(path)
            break
    try:
        headline = headline_table(runs, ensembles, strict=strict)
    except ValueError as problem:
        print(f"  no headline table: {problem}")
    else:
        path = destination / "headline_table.tsv"
        path.write_text(render(headline), encoding="utf-8")
        written.append(path)

    selection = select_best_per_feature_set(runs)
    path = destination / "selected_per_feature_set.csv"
    selection.to_csv(path, index=False)
    written.append(path)

    path = destination / "comparability.json"
    path.write_text(
        json.dumps(check_comparable(runs, strict=False), indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    written.append(path)
    return written
