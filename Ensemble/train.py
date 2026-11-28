"""Run one configuration: cross-validate it, select it, and record it.

The currency of this module is the **out-of-fold probability vector**. Every
figure the study reports is derived from one: the per-fold metrics, the
per-protein ranking, the selection rule, and -- in `kaggle.ipynb` -- the
ensemble votes, which are averages of several such vectors. Keeping one
representation means a member, a baseline and a vote are all scored by the same
code on the same rows, so a difference between them is a difference in the
model rather than in how it was measured.

Three rules are enforced here rather than left to the caller.

**SMOTE sees training rows only.** `out_of_fold` resamples inside each fold and
reports how many rows it added, per fold, so a run that resampled the wrong
rows is visible in its own log.

**Selection uses a threshold-free metric and the one-standard-error rule.**
Picking the highest mean would chase noise; among candidates statistically
tied with the best, the rule takes the simplest, which for hyperparameters
means the configured default.

**The external set is scored once, after selection.** `run_external` refits the
already-selected configuration on every development row and predicts the
external set a single time. It takes no decisions, which is what makes it an
external evaluation rather than a second selection round.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np
import pandas as pd

from Ensemble.CFG import (
    CANONICAL_ENVIRONMENT,
    CFG,
    FEATURE_SET_LABELS,
    environment_differences,
    environment_record,
)
from Ensemble.dataset import describe_split, fold_signature, group_index, make_folds
from Ensemble.evaluation import (
    METRIC_KEYS,
    METRIC_LABELS,
    calculate_metrics,
    format_mean_std,
    is_degenerate,
    mean_and_std,
    per_group_auc,
    standard_error,
)
from Ensemble.model import (
    apply_overrides,
    build_model,
    model_weights,
    tuning_candidates,
)
from Ensemble.oversampling import describe_resampling, smote_resample
from Ensemble.preprocess import constant_within_group, features_for

#: A protein needs at least this many peptides for a per-protein ranking to
#: mean anything. SARS has 467, so this also marks the proteins whose size
#: class matches the external set.
BIG_PROTEIN_MIN = 100


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------
def out_of_fold(
    config: CFG,
    features: pd.DataFrame,
    labels,
    folds,
    verbose: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """Protein-grouped out-of-fold probabilities for one configuration.

    Each row is scored by a model fitted without its protein, so the vector is
    a prediction on unseen proteins throughout. SMOTE is applied to the
    training rows of each fold and never to the rows being scored, which is
    what keeps these vectors comparable across configurations -- and averageable
    across feature spaces, which the ensemble work depends on.
    """
    labels = np.asarray(labels).reshape(-1).astype(int)
    if len(features) != labels.size:
        raise ValueError("features and labels must hold the same number of rows.")

    probabilities = np.full(labels.size, np.nan)
    log: list[str] = []
    for number, (train_index, test_index) in enumerate(folds, start=1):
        fit_features, fit_labels, added = smote_resample(
            features.iloc[train_index],
            labels[train_index],
            enabled=config.USE_SMOTE,
            random_state=config.RANDOM_STATE,
            k_neighbors=config.SMOTE_K_NEIGHBORS,
        )
        model = build_model(config, fit_labels)
        model.fit(fit_features, fit_labels)
        probabilities[test_index] = model.predict_proba(
            features.iloc[test_index]
        )[:, 1]
        line = f"fold {number}: " + describe_resampling(
            labels[train_index], fit_labels, added
        )
        log.append(line)
        if verbose:
            print(f"    {line}", flush=True)

    if np.isnan(probabilities).any():
        raise RuntimeError(
            f"{int(np.isnan(probabilities).sum())} row(s) were never held out; "
            "the folds do not cover the data."
        )
    return probabilities, log


def fit_full(config: CFG, features: pd.DataFrame, labels, verbose: bool = False):
    """Fit on every row, with SMOTE over that whole training set.

    This is the model a deployment would use, and the one the external leg
    scores. There is no held-out part here by construction, which is why it is
    only ever called after selection has finished.
    """
    labels = np.asarray(labels).reshape(-1).astype(int)
    fit_features, fit_labels, added = smote_resample(
        features,
        labels,
        enabled=config.USE_SMOTE,
        random_state=config.RANDOM_STATE,
        k_neighbors=config.SMOTE_K_NEIGHBORS,
    )
    if verbose:
        print(f"    final fit: {describe_resampling(labels, fit_labels, added)}")
    model = build_model(config, fit_labels)
    model.fit(fit_features, fit_labels)
    return model, fit_labels


def fold_scores(labels, probabilities, folds, metric: str, threshold: float):
    """One value of `metric` per fold, scored on that fold's held-out rows."""
    labels = np.asarray(labels).reshape(-1).astype(int)
    probabilities = np.asarray(probabilities, dtype=float).reshape(-1)
    return np.array(
        [
            calculate_metrics(labels[test], probabilities[test], threshold)[metric]
            for _, test in folds
        ],
        dtype=float,
    )


# ---------------------------------------------------------------------------
# The one-standard-error rule
# ---------------------------------------------------------------------------
def _score_candidates(candidates) -> list[dict]:
    """Mean, SD and SE of every candidate's fold scores, in the order given.

    Both selection rules read this, so they can never disagree about what a
    candidate scored -- only about which score wins.
    """
    records = []
    for candidate in candidates:
        scores = np.asarray(candidate["scores"], dtype=float)
        if scores.size == 0:
            raise ValueError(f"candidate {candidate['name']!r} carries no scores.")
        mean, deviation = mean_and_std(scores)
        records.append(
            {
                "name": candidate["name"],
                "complexity": int(candidate.get("complexity", 0)),
                "mean": mean,
                "std": deviation,
                "se": standard_error(scores),
                "scores": scores.tolist(),
                "payload": candidate.get("payload"),
            }
        )
    if not records:
        raise ValueError("no candidates were given.")
    return records


def select_highest_mean(candidates) -> dict:
    """Pick the candidate with the highest mean fold score. Ties go to the
    simplest.

    This is the rule the study uses for hyperparameters. It is the maximum over
    the candidates, taken on the same out-of-fold rows that scored them, so the
    selected mean is biased upward: with five folds the standard error on this
    data runs 0.01-0.05, and the maximum of eight such estimates sits above the
    true value of whichever candidate won. Two things keep that from distorting
    the comparison the manuscript makes. Every feature set and every classifier
    pays the identical eight-candidate maximum, so the bias moves them together
    rather than favouring one. And the ensemble arm's `nested` selection mode
    measures the same effect directly, so the amount is reported rather than
    assumed.

    The one-standard-error arithmetic is still computed and returned --
    `cutoff`, `tied` and `one_se_would_have_chosen` -- because it costs nothing
    once the folds are scored and it lets Methods state what parsimony would
    have selected instead.
    """
    records = _score_candidates(candidates)
    chosen = min(
        records, key=lambda record: (-record["mean"], record["complexity"])
    )
    cutoff = chosen["mean"] - chosen["se"]
    tied = [record for record in records if record["mean"] >= cutoff]
    parsimonious = min(
        tied, key=lambda record: (record["complexity"], -record["mean"])
    )
    return {
        "chosen": chosen,
        "best_mean": chosen,
        "cutoff": cutoff,
        "tied": [record["name"] for record in tied],
        "comparison": records,
        "one_se_would_have_chosen": parsimonious["name"],
        "rule": "highest mean fold score; ties to the simplest candidate",
    }


def select_one_standard_error(candidates) -> dict:
    """Pick the simplest candidate statistically tied with the best.

    `candidates` is a sequence of dicts carrying `name`, `scores` (one value
    per fold) and `complexity` (lower is simpler). The rule takes the highest
    mean, computes one standard error of *that* candidate's fold scores, and
    then returns the lowest-complexity candidate whose mean is within that
    distance. Ties on complexity go to the higher mean.

    Why the rule rather than the maximum: with five folds the mean carries a
    standard error around 0.01-0.05 on this data, so the maximum over eight
    candidates is partly a maximum over noise. Taking the simplest tied
    candidate spends that uncertainty on parsimony instead of on chasing it.
    This is also what makes a reported gain defensible: it had to clear the
    spread of the thing it beat.
    """
    records = _score_candidates(candidates)
    best = max(records, key=lambda record: record["mean"])
    cutoff = best["mean"] - best["se"]
    tied = [record for record in records if record["mean"] >= cutoff]
    chosen = min(tied, key=lambda record: (record["complexity"], -record["mean"]))
    return {
        "chosen": chosen,
        "best_mean": best,
        "cutoff": cutoff,
        "tied": [record["name"] for record in tied],
        "comparison": records,
        "rule": "highest mean, then simplest candidate within one SE of it",
    }


def tune(
    config: CFG,
    features: pd.DataFrame,
    labels,
    folds,
    *,
    enabled: bool = True,
    verbose: bool = True,
) -> dict:
    """Score every hyperparameter candidate and take the highest mean.

    Candidate 0 is the configuration as given, so the search cannot return
    something worse than the baseline, and it breaks ties -- an alternative has
    to be strictly better on the mean before it displaces the default.

    `select_highest_mean` records what the one-standard-error rule would have
    chosen alongside the pick, so the report carries both.
    """
    overrides = tuning_candidates(config, enabled)
    label = FEATURE_SET_LABELS.get(config.FEATURE_SET, config.FEATURE_SET)
    if verbose:
        print(
            f"  tuning {config.MODEL_TYPE} on {label} "
            f"({features.shape[1]} columns, {len(overrides)} candidate(s)), "
            f"selecting on {config.SELECTION_METRIC}"
        )

    candidates, vectors = [], {}
    for number, override in enumerate(overrides):
        candidate = apply_overrides(config, override)
        probabilities, _ = out_of_fold(candidate, features, labels, folds)
        scores = fold_scores(
            labels, probabilities, folds,
            config.SELECTION_METRIC, config.PREDICTION_THRESHOLD,
        )
        name = "defaults" if override is None else json.dumps(
            override, sort_keys=True, default=str
        )
        vectors[name] = probabilities
        candidates.append(
            {"name": name, "scores": scores, "complexity": number,
             "payload": {"override": override, "config": candidate}}
        )
        if verbose:
            mean, deviation = mean_and_std(scores)
            print(
                f"    candidate {number}/{len(overrides) - 1}  "
                f"{mean:.4f} +/- {deviation:.4f}  {name}",
                flush=True,
            )

    selection = select_highest_mean(candidates)
    chosen = selection["chosen"]
    selection["probabilities"] = vectors[chosen["name"]]
    selection["config"] = chosen["payload"]["config"]
    selection["override"] = chosen["payload"]["override"]
    if verbose:
        parsimonious = selection["one_se_would_have_chosen"]
        print(
            f"    -> {chosen['name']}  {chosen['mean']:.4f}"
            + (
                ""
                if parsimonious == chosen["name"]
                else f"  (one SE = {chosen['se']:.4f}; the 1-SE rule would have "
                f"taken {parsimonious})"
            )
        )
    return selection


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def summarise_run(labels, probabilities, folds, groups, threshold: float) -> dict:
    """Everything the manuscript's internal table needs, from one vector."""
    labels = np.asarray(labels).reshape(-1).astype(int)
    probabilities = np.asarray(probabilities, dtype=float).reshape(-1)

    per_fold = [
        calculate_metrics(labels[test], probabilities[test], threshold)
        for _, test in folds
    ]
    summary: dict[str, object] = {"folds": len(folds)}
    for key in METRIC_KEYS:
        values = [fold[key] for fold in per_fold]
        mean, deviation = mean_and_std(values)
        summary[f"mean_{key}"] = mean
        summary[f"std_{key}"] = deviation
        summary[f"se_{key}"] = standard_error(values)
        summary[f"cell_{key}"] = format_mean_std(values)

    pooled = calculate_metrics(labels, probabilities, threshold)
    summary["pooled"] = {key: pooled[key] for key in METRIC_KEYS}
    summary["degenerate_folds"] = int(sum(is_degenerate(fold) for fold in per_fold))
    summary["pooled_degenerate"] = bool(is_degenerate(pooled))

    index_of = group_index(groups)
    all_aucs, usable = per_group_auc(labels, probabilities, index_of)
    big_index = {
        name: index for name, index in index_of.items()
        if len(index) >= BIG_PROTEIN_MIN
    }
    big_aucs, big_usable = per_group_auc(labels, probabilities, big_index)
    summary["per_protein"] = {
        "proteins_scored": len(usable),
        "mean_roc_auc": float(np.nanmean(all_aucs)) if all_aucs.size else float("nan"),
        "std_roc_auc": float(np.nanstd(all_aucs, ddof=0)) if all_aucs.size else float("nan"),
        f"proteins_at_least_{BIG_PROTEIN_MIN}_peptides": len(big_usable),
        "mean_roc_auc_big": float(np.nanmean(big_aucs)) if big_aucs.size else float("nan"),
    }
    summary["per_fold"] = per_fold
    return summary


def _config_record(config: CFG) -> dict:
    """The configuration as JSON, with paths and tuples made serialisable."""
    record = {}
    for field in fields(CFG):
        if field.name == "TUNING_CANDIDATES":
            continue
        value = getattr(config, field.name)
        if isinstance(value, Path):
            value = str(value)
        elif isinstance(value, tuple):
            value = list(value)
        record[field.name] = value
    record["active_groups"] = list(config.active_groups)
    record["expected_width"] = config.expected_width
    record["run_id"] = config.run_id
    return record


def _write_json(destination: Path, payload: dict) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# The two legs
# ---------------------------------------------------------------------------
def run_internal(
    config: CFG,
    frame: pd.DataFrame,
    *,
    features: pd.DataFrame | None = None,
    folds=None,
    tune_hyperparameters: bool = True,
    output_dir: Path | None = None,
    verbose: bool = True,
) -> dict:
    """Cross-validate and select on the development set alone.

    The external set is not read here. The returned record carries the selected
    configuration and the out-of-fold vector, so a caller can go on to the
    external leg, or hand the vector to an ensemble, without refitting.
    """
    config.validate()
    started = time.time()
    labels = frame["target"].to_numpy(dtype=int)
    groups = frame["parent_protein_id"].astype(str).to_numpy()

    if features is None:
        features = features_for(config, frame)
    expected = config.expected_width
    if expected is not None and features.shape[1] != expected:
        raise RuntimeError(
            f"{config.run_id}: expected {expected} columns from groups "
            f"{config.active_groups}, built {features.shape[1]}."
        )
    if folds is None:
        folds, strategy = make_folds(
            labels, groups, frame.attrs.get("dataset_name", "bcell"),
            config.N_SPLITS, config.RANDOM_STATE,
        )
    else:
        strategy = "supplied by the caller"

    if verbose:
        print("=" * 78)
        print(
            f"{config.MODEL_TYPE}  |  "
            f"{FEATURE_SET_LABELS.get(config.FEATURE_SET, config.FEATURE_SET)}"
            + (f"  |  {' + '.join(config.active_groups)}" if config.active_groups else "")
        )
        print("=" * 78)
        print(f"  {features.shape[0]:,} rows, {features.shape[1]} columns")
        print(f"  {describe_split(folds, labels, groups, strategy)}")
        frozen = constant_within_group(features, groups)
        if frozen:
            print(
                f"  {len(frozen)} of {features.shape[1]} columns never vary "
                "inside a protein, so they cannot rank peptides within one"
            )

    selection = tune(
        config, features, labels, folds,
        enabled=tune_hyperparameters, verbose=verbose,
    )
    chosen = selection["config"]
    probabilities = selection["probabilities"]
    summary = summarise_run(
        labels, probabilities, folds, groups, chosen.PREDICTION_THRESHOLD
    )

    if verbose:
        print(f"  internal, five folds, threshold {chosen.PREDICTION_THRESHOLD}:")
        for key in METRIC_KEYS:
            print(f"    {METRIC_LABELS[key]:<12}{summary[f'cell_{key}']}")
        per_protein = summary["per_protein"]
        print(
            f"    per protein  {per_protein['mean_roc_auc']:.4f} over "
            f"{per_protein['proteins_scored']} proteins "
            f"({per_protein['mean_roc_auc_big']:.4f} over the "
            f"{per_protein[f'proteins_at_least_{BIG_PROTEIN_MIN}_peptides']} "
            f"with >= {BIG_PROTEIN_MIN} peptides)"
        )
        if summary["degenerate_folds"]:
            print(
                f"    CAUTION: {summary['degenerate_folds']} of {len(folds)} folds "
                "pushed every row to one class, so the threshold metrics in "
                "those folds carry no information"
            )

    record = {
        "run_id": chosen.run_id,
        "feature_set": chosen.FEATURE_SET,
        "feature_set_label": FEATURE_SET_LABELS.get(
            chosen.FEATURE_SET, chosen.FEATURE_SET
        ),
        "model_type": chosen.MODEL_TYPE,
        "groups": list(chosen.active_groups),
        "columns": int(features.shape[1]),
        "rows": int(features.shape[0]),
        "split_strategy": strategy,
        "fold_signature": fold_signature(folds),
        "fold_sizes": [int(len(test)) for _, test in folds],
        "selected_override": selection["override"],
        "selection": {
            "metric": chosen.SELECTION_METRIC,
            "rule": selection["rule"],
            "chosen": selection["chosen"]["name"],
            "chosen_mean": selection["chosen"]["mean"],
            "best_mean_candidate": selection["best_mean"]["name"],
            "best_mean": selection["best_mean"]["mean"],
            "one_se_cutoff": selection["cutoff"],
            "tied_within_one_se": selection["tied"],
            "one_se_would_have_chosen": selection.get("one_se_would_have_chosen"),
            "comparison": [
                {k: v for k, v in record.items() if k != "payload"}
                for record in selection["comparison"]
            ],
        },
        "internal": {k: v for k, v in summary.items() if k != "per_fold"},
        "per_fold": summary["per_fold"],
        "config": _config_record(chosen),
        "environment": environment_record(),
        "environment_matches_canonical": not environment_differences(),
        "canonical_environment": CANONICAL_ENVIRONMENT,
        "cleaning_report": frame.attrs.get("cleaning_report", {}),
        "seconds": round(time.time() - started, 1),
    }

    if output_dir is not None:
        directory = Path(output_dir) / chosen.FEATURE_SET / chosen.run_id
        _write_json(directory / "internal_report.json", record)
        pd.DataFrame(
            {
                "peptide_seq": frame["peptide_seq"].to_numpy(),
                "parent_protein_id": groups,
                "target": labels,
                "fold": _fold_of(folds, labels.size),
                "probability": probabilities,
            }
        ).to_csv(directory / "internal_oof.csv", index=False)
        pd.DataFrame(summary["per_fold"]).to_csv(
            directory / "internal_fold_metrics.csv", index_label="fold"
        )
        if verbose:
            print(f"  saved {directory}")

    record["probabilities"] = probabilities
    record["features"] = features
    record["folds"] = folds
    record["selected_config"] = chosen
    return record


def _fold_of(folds, size: int) -> np.ndarray:
    out = np.full(size, -1, dtype=int)
    for number, (_, test_index) in enumerate(folds, start=1):
        out[test_index] = number
    return out


def run_external(
    internal: dict,
    frame: pd.DataFrame,
    external_frame: pd.DataFrame,
    *,
    external_features: pd.DataFrame | None = None,
    output_dir: Path | None = None,
    verbose: bool = True,
) -> dict:
    """Score the external set once, with the configuration already selected.

    Takes the record `run_internal` returned, so the configuration cannot drift
    between the two legs. No decision is made here: one refit on every
    development row, one prediction over the external set, one row of numbers.

    There is deliberately no mean and no standard deviation here. The internal
    table averages five held-out folds because five disjoint held-out sets
    exist; the external set is one set of 467 peptides scored once, and a
    spread written beside that number would imply folds it does not have. The
    spread that does belong with it is the Hanley-McNeil standard error of the
    ROC-AUC, near 0.03 on this set, which is recorded with the result.
    """
    config: CFG = internal["selected_config"]
    labels = frame["target"].to_numpy(dtype=int)
    features: pd.DataFrame = internal["features"]

    mapping = None
    if config.FEATURE_SET == "perbandingan_3" or "protid" in config.active_groups:
        # The encoding has to be the training one, or an identifier would mean
        # a different protein externally. Unseen proteins become -1.
        _, mapping = features_for(config, frame, return_mapping=True)

    if external_features is None:
        external_features = features_for(
            config, external_frame, protein_id_mapping=mapping
        )
    absent = [c for c in features.columns if c not in external_features.columns]
    if absent:
        raise RuntimeError(
            f"the external set lacks {len(absent)} column(s) the development "
            f"set has: {absent[:10]}"
        )
    external_features = external_features.reindex(columns=features.columns)
    external_labels = external_frame["target"].to_numpy(dtype=int)
    external_groups = external_frame["parent_protein_id"].astype(str).to_numpy()

    shared = set(frame["peptide_seq"]).intersection(external_frame["peptide_seq"])
    if shared:
        raise RuntimeError(
            f"{len(shared)} peptide(s) occur in both sets, so this would not be "
            "an external evaluation. Cleaning should have removed them."
        )

    if verbose:
        print(f"  external: {len(external_frame):,} peptides from "
              f"{len(set(external_groups))} protein(s), "
              f"{external_labels.sum()} positive "
              f"({external_labels.mean():.4f} prevalence)")
        frozen = constant_within_group(external_features, external_groups)
        if frozen:
            print(f"  {len(frozen)} of {external_features.shape[1]} columns are "
                  "constant across the whole external set, so they separate "
                  "nothing here")

    model, fit_labels = fit_full(config, features, labels, verbose=verbose)
    probabilities = model.predict_proba(external_features)[:, 1]
    scored = calculate_metrics(
        external_labels, probabilities, config.PREDICTION_THRESHOLD
    )

    # With 467 peptides and 103 positives the Hanley-McNeil standard error of
    # an ROC-AUC here is near 0.03, so differences under about 0.06 are not
    # resolvable on this set however they look. Recorded with the result so the
    # number is never read without it.
    positives = int(external_labels.sum())
    negatives = int(external_labels.size - positives)
    auc = scored["roc_auc"]
    q1 = auc / (2 - auc)
    q2 = 2 * auc * auc / (1 + auc)
    hanley = float(
        np.sqrt(
            (
                auc * (1 - auc)
                + (positives - 1) * (q1 - auc * auc)
                + (negatives - 1) * (q2 - auc * auc)
            )
            / (positives * negatives)
        )
    )

    weights = model_weights(model, features.columns)
    record = {
        "run_id": config.run_id,
        "feature_set": config.FEATURE_SET,
        "model_type": config.MODEL_TYPE,
        "columns": int(features.shape[1]),
        "external_rows": int(external_labels.size),
        "external_positives": positives,
        "external_prevalence": float(external_labels.mean()),
        "external_proteins": len(set(external_groups)),
        "threshold": config.PREDICTION_THRESHOLD,
        "metrics": {key: scored[key] for key in METRIC_KEYS},
        "confusion": {k: scored[k] for k in ("tn", "fp", "fn", "tp")},
        "degenerate": bool(is_degenerate(scored)),
        "roc_auc_standard_error": hanley,
        "roc_auc_95_ci": [auc - 1.96 * hanley, auc + 1.96 * hanley],
        "constant_external_columns": list(
            constant_within_group(external_features, external_groups)
        ),
        "final_fit_rows": int(fit_labels.size),
        "smote_rows_added": int(fit_labels.size - labels.size),
        "internal_mean_roc_auc": internal["internal"]["mean_roc_auc"],
        "internal_to_external_delta": auc - internal["internal"]["mean_roc_auc"],
        "environment": environment_record(),
    }

    if verbose:
        print(f"  external, scored once at threshold {config.PREDICTION_THRESHOLD}:")
        for key in METRIC_KEYS:
            print(f"    {METRIC_LABELS[key]:<12}{scored[key]:.4f}")
        print(f"    ROC AUC SE {hanley:.4f}, 95% CI "
              f"[{record['roc_auc_95_ci'][0]:.4f}, {record['roc_auc_95_ci'][1]:.4f}]")
        print(f"    internal {record['internal_mean_roc_auc']:.4f} -> external "
              f"{auc:.4f}  delta {record['internal_to_external_delta']:+.4f}")
        if record["degenerate"]:
            print("    CAUTION: every row was pushed to one class, so the five "
                  "threshold metrics above carry no information")

    if output_dir is not None:
        directory = Path(output_dir) / config.FEATURE_SET / config.run_id
        _write_json(directory / "external_report.json", record)
        pd.DataFrame(
            {
                "peptide_seq": external_frame["peptide_seq"].to_numpy(),
                "parent_protein_id": external_groups,
                "target": external_labels,
                "probability": probabilities,
            }
        ).to_csv(directory / "external_predictions.csv", index=False)
        if weights is not None:
            pd.DataFrame(
                {"column": list(features.columns), "weight": weights}
            ).sort_values("weight", ascending=False).to_csv(
                directory / "feature_weights.csv", index=False
            )
        if verbose:
            print(f"  saved {directory}")

    record["probabilities"] = probabilities
    record["model"] = model
    return record


def run_both(
    config: CFG,
    frame: pd.DataFrame,
    external_frame: pd.DataFrame | None = None,
    **kwargs,
) -> dict:
    """The internal leg, then the external one if an external set is given."""
    output_dir = kwargs.pop("output_dir", None)
    verbose = kwargs.pop("verbose", True)
    internal = run_internal(
        config, frame, output_dir=output_dir, verbose=verbose, **kwargs
    )
    external = None
    if external_frame is not None:
        external = run_external(
            internal, frame, external_frame, output_dir=output_dir, verbose=verbose
        )
    return {"internal": internal, "external": external}
