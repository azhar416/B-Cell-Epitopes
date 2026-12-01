"""Selecting and scoring the disjoint-feature ensembles.

The library is the idea this module rests on. Fit every
(space, classifier, hyperparameter candidate) once, keep its out-of-fold
probability vector, and every later question -- which classifier each member
uses, which partition wins, soft votes or rank votes, pooled selection or
nested -- becomes arithmetic over vectors that are already on disk. The cost of
the study is set by the number of distinct spaces, not by the number of
ensembles considered.

That only works because every vector was produced on the same folds, so the
vectors line up row by row. `load_library` refuses a library whose fold
signature does not match, because averaging vectors from different splits
produces a number that looks fine and means nothing.

Three selection modes are implemented. **The study uses `pooled`**, and the
other two remain available because they cost nothing to keep -- the library is
already on disk, so switching mode is arithmetic -- and they answer a question
a reviewer may ask.

* `pooled` -- classifier and candidate ranked on all folds, which is the
  study's mode. The choice it makes is the best one available: all the data is
  used to make it, for the same reason the external leg refits on every
  development row. Its *score*, though, is a maximum over 5 classifiers times
  8 candidates taken on the same out-of-fold rows that ranked them, and a
  maximum over noisy estimates sits above the truth even when every candidate
  is equally good. What stands between that and reporting noise is the three-part
  check in `select_ensembles`, not the selection mode.
* `fixed` -- one classifier held constant, its candidate still ranked on all
  folds. Pooled selection over 8 options instead of 40, so it isolates the
  price of the larger search.
* `nested` -- for each outer fold, ranked using only the other folds, then
  read on the held-out fold. It isolates the price of the selection method at
  a fixed search size, and `pooled - nested` is that price. Note that this is
  leave-one-fold-out selection over a shared library, not full nested
  cross-validation: the held-out fold's rows still helped train the models
  whose scores on other folds drive the ranking.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import rankdata

from Ensemble.CFG import GROUP_WIDTHS
from Ensemble.evaluation import (
    METRIC_KEYS,
    calculate_metrics,
    format_mean_std,
    is_degenerate,
    mean_and_std,
    per_group_auc,
    standard_error,
)
from Ensemble.partitions import (
    PARTITION_REASONS,
    partition_members,
    required_spaces,
    resolve_space,
    space_groups,
    union_groups,
)
from Ensemble.train import fold_scores
from Ensemble.evaluation import per_fold_metrics

SELECTION_MODES = ("fixed", "pooled", "nested")
VOTING_RULES = ("soft", "rank")


# ---------------------------------------------------------------------------
# Storing and loading the library
# ---------------------------------------------------------------------------
def item_key(space: str, model_type: str, candidate: int) -> str:
    """A filename-safe identity for one library item."""
    safe = space.replace(":", "_").replace("+", "-")
    return f"{safe}__{model_type}__{int(candidate):02d}"


def item_paths(directory, space: str, model_type: str, candidate: int):
    """Where one item's record and vector live."""
    directory = Path(directory)
    key = item_key(space, model_type, candidate)
    return directory / "items" / f"{key}.json", directory / "vectors" / f"{key}.npy"


def save_library_item(directory, record: dict, probabilities) -> tuple[Path, Path]:
    """Write one item. The vector is float32: 14,323 rows, 480 items, 27 MB."""
    item_path, vector_path = item_paths(
        directory, record["space"], record["model_type"], record["candidate"]
    )
    item_path.parent.mkdir(parents=True, exist_ok=True)
    vector_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(vector_path, np.asarray(probabilities, dtype=np.float32))
    item_path.write_text(
        json.dumps(record, indent=1, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return item_path, vector_path


class VectorStore:
    """Lazy, cached access to the stored vectors."""

    def __init__(self, directory, expected_rows: int | None = None):
        self.directory = Path(directory)
        self.expected_rows = expected_rows
        self._cache: dict[str, np.ndarray] = {}

    def __call__(self, record) -> np.ndarray:
        key = item_key(
            record["space"], record["model_type"], record["candidate"]
        )
        if key not in self._cache:
            path = self.directory / "vectors" / f"{key}.npy"
            if not path.is_file():
                raise FileNotFoundError(
                    f"{path} is missing although its record exists; the "
                    "library is incomplete."
                )
            vector = np.load(path).astype(float)
            if self.expected_rows is not None and vector.size != self.expected_rows:
                raise RuntimeError(
                    f"{path} holds {vector.size} rows but the data has "
                    f"{self.expected_rows}. This vector was built on a "
                    "different dataset."
                )
            self._cache[key] = vector
        return self._cache[key]


def load_library(
    directory,
    *,
    expected_signature: str | None = None,
    expected_spaces=None,
    expected_rows: int | None = None,
) -> tuple[pd.DataFrame, VectorStore]:
    """Read the library, refusing one that cannot be used as it stands.

    Two refusals matter. A fold signature that differs means the vectors were
    produced on a different split, so they do not line up row by row and must
    not be averaged. A missing space means some partition has no member or no
    union baseline, and a partition without its baseline cannot be judged at
    all.
    """
    directory = Path(directory)
    paths = sorted((directory / "items").glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"no library items under {directory / 'items'}")
    items = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    library = pd.DataFrame(items)

    if expected_signature is not None:
        signatures = sorted(set(library["fold_signature"]))
        if signatures != [expected_signature]:
            raise RuntimeError(
                f"the library carries fold signature(s) {signatures} but the "
                f"current folds are {expected_signature}. The vectors do not "
                "line up row by row, so they must not be averaged."
            )
    if expected_spaces is not None:
        missing = sorted(set(expected_spaces) - set(library["space"]))
        if missing:
            raise RuntimeError(
                f"the library is missing {len(missing)} space(s): {missing}. "
                "Every partition needs its members and its union baseline."
            )
    return library, VectorStore(directory, expected_rows)


def library_is_complete(directory, expected_spaces=None) -> bool:
    """True when the library can be selected from, without raising."""
    try:
        load_library(directory, expected_spaces=expected_spaces)
    except (FileNotFoundError, RuntimeError):
        return False
    return True


# ---------------------------------------------------------------------------
# Choosing a classifier for one space
# ---------------------------------------------------------------------------
def pick(library: pd.DataFrame, space: str, mode: str, *,
         fixed_model: str, exclude_fold: int | None = None) -> pd.Series:
    """The library row a selection mode would use for this space.

    Selection is on the highest mean fold score, the rule the study uses at
    every level. `exclude_fold` is what makes the nested mode admissible: the
    row is chosen without ever reading the fold it will be read on.
    """
    if mode not in SELECTION_MODES:
        raise ValueError(f"unknown selection mode {mode!r}; use {SELECTION_MODES}.")
    candidates = library.loc[library["space"] == space]
    if candidates.empty:
        raise ValueError(f"the library holds no items for space {space!r}.")
    if mode == "fixed":
        candidates = candidates.loc[candidates["model_type"] == fixed_model]
        if candidates.empty:
            raise ValueError(
                f"{fixed_model!r} is not in the library, so the fixed mode "
                "cannot run."
            )
    scores = np.vstack(candidates["fold_scores"].to_numpy())
    if exclude_fold is None:
        means = scores.mean(axis=1)
    else:
        if not 0 <= exclude_fold < scores.shape[1]:
            raise ValueError(
                f"exclude_fold={exclude_fold} is outside the "
                f"{scores.shape[1]} fold(s) recorded."
            )
        keep = [k for k in range(scores.shape[1]) if k != exclude_fold]
        means = scores[:, keep].mean(axis=1)
    return candidates.iloc[int(np.argmax(means))]


def member_vector(library, vectors, space, mode, folds, n_rows, *, fixed_model):
    """One member's out-of-fold vector, and the row(s) that produced it.

    In `nested` mode the vector is assembled fold by fold from five different
    choices, so there is no single model behind it -- which is the honest
    consequence of selecting without looking at the fold being scored.
    """
    if mode != "nested":
        row = pick(library, space, mode, fixed_model=fixed_model)
        return vectors(row), [row] * len(folds)
    assembled = np.full(n_rows, np.nan)
    chosen = []
    for number, (_, test_index) in enumerate(folds):
        row = pick(
            library, space, mode, fixed_model=fixed_model, exclude_fold=number
        )
        assembled[test_index] = vectors(row)[test_index]
        chosen.append(row)
    if np.isnan(assembled).any():
        raise RuntimeError(
            f"{int(np.isnan(assembled).sum())} row(s) were never assigned; the "
            "folds do not cover the data."
        )
    return assembled, chosen


def combine(vectors, rule: str) -> np.ndarray:
    """Combine members' probability vectors into one score per row.

    `soft` averages the probabilities, which is sensitive to a member whose
    probabilities are badly calibrated. `rank` averages within-set ranks, which
    discards calibration and keeps only the ordering -- and the ordering is
    what the deployment task needs.
    """
    stacked = np.vstack([np.asarray(vector, dtype=float) for vector in vectors])
    if stacked.shape[0] < 2:
        raise ValueError("an ensemble needs at least two members.")
    if rule == "soft":
        return stacked.mean(axis=0)
    if rule == "rank":
        ranked = np.vstack([rankdata(vector) for vector in stacked])
        return ranked.mean(axis=0) / (stacked.shape[1] + 1)
    raise ValueError(f"unknown voting rule {rule!r}; use {VOTING_RULES}.")


# ---------------------------------------------------------------------------
# Selection across the declared partitions
# ---------------------------------------------------------------------------
def select_ensembles(
    library: pd.DataFrame,
    vectors: VectorStore,
    labels,
    folds,
    index_of: dict,
    usable_proteins,
    *,
    partitions,
    modes=SELECTION_MODES,
    rules=VOTING_RULES,
    fixed_model: str = "xgboost",
    threshold: float = 0.5,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Every partition, mode and voting rule, with the three checks applied.

    A partition counts only when all three hold:

    1. it clears the best member's mean by one standard error of that member's
       own fold scores, so a gain the size of the noise does not count;
    2. it beats one model fitted on the union of the members' columns, so the
       gain is attributable to splitting the columns rather than to having
       more of them;
    3. it wins a paired test over per-protein ROC-AUC, so it survives on the
       task a deployment actually performs -- ranking peptides inside one
       protein -- and not only pooled across proteins.

    Any one of the three alone can be passed by something uninteresting, which
    is why all three are required and all three are reported. The conjunction
    is `passes_all_three`; the three are kept beside it so a near miss stays
    visible instead of collapsing into one False.
    """
    labels = np.asarray(labels).reshape(-1).astype(int)
    protein_index = {
        protein: index_of[protein] for protein in usable_proteins
    }

    def per_protein(vector):
        return per_group_auc(labels, vector, protein_index)

    rows = []
    for partition in partitions:
        members = partition_members(partition)
        union = resolve_space(union_groups(partition))
        for mode in modes:
            member_vectors, member_choices = {}, {}
            for member in members:
                member_vectors[member], member_choices[member] = member_vector(
                    library, vectors, member, mode, folds, labels.size,
                    fixed_model=fixed_model,
                )
            member_scores = {
                member: fold_scores(labels, vector, folds, "roc_auc", threshold)
                for member, vector in member_vectors.items()
            }
            best_member = max(
                member_scores, key=lambda name: member_scores[name].mean()
            )
            best_mean = float(member_scores[best_member].mean())
            best_se = float(standard_error(member_scores[best_member]))

            union_vector, _ = member_vector(
                library, vectors, union, mode, folds, labels.size,
                fixed_model=fixed_model,
            )
            union_mean = float(
                fold_scores(labels, union_vector, folds, "roc_auc", threshold).mean()
            )
            member_protein, _ = per_protein(member_vectors[best_member])

            for rule in rules:
                scored_vector = combine(list(member_vectors.values()), rule)
                scores = fold_scores(
                    labels, scored_vector, folds, "roc_auc", threshold
                )
                mean, deviation = mean_and_std(scores)
                ensemble_protein, names = per_protein(scored_vector)
                paired = stats.ttest_rel(
                    ensemble_protein, member_protein, nan_policy="omit"
                )
                delta = float(np.nanmean(ensemble_protein - member_protein))

                beats_member = bool(mean > best_mean + best_se)
                beats_union = bool(mean > union_mean)
                wins_proteins = bool(paired.pvalue < alpha and delta > 0)
                # Every metric the manuscript reports, not only the one
                # selection ranks on. The ensemble's external leg already
                # carries all seven, and a table that has them on one side and
                # not the other cannot be read across.
                per_fold = per_fold_metrics(
                    labels, scored_vector, folds, threshold
                )
                all_metrics = {}
                for key in METRIC_KEYS:
                    values = [entry[key] for entry in per_fold]
                    metric_mean, metric_sd = mean_and_std(values)
                    all_metrics[f"mean_{key}"] = metric_mean
                    all_metrics[f"std_{key}"] = metric_sd
                    all_metrics[f"cell_{key}"] = format_mean_std(values)

                rows.append({
                    "partition": partition,
                    "members": " + ".join(members),
                    "mode": mode,
                    "voting": rule,
                    **all_metrics,
                    "columns": sum(
                        GROUP_WIDTHS[group] for group in union_groups(partition)
                    ),
                    "mean_roc_auc": float(mean),
                    "std_roc_auc": float(deviation),
                    "cell_roc_auc": format_mean_std(scores),
                    "best_member": best_member,
                    "best_member_mean": best_mean,
                    "best_member_se": best_se,
                    "union_space": union,
                    "union_mean": union_mean,
                    "per_protein_mean": float(np.nanmean(ensemble_protein)),
                    "per_protein_delta": delta,
                    "per_protein_p": float(paired.pvalue),
                    "proteins_compared": len(names),
                    "beats_best_member_by_one_se": beats_member,
                    "beats_the_union_baseline": beats_union,
                    "wins_the_per_protein_test": wins_proteins,
                    "passes_all_three": bool(
                        beats_member and beats_union and wins_proteins
                    ),
                    "classifiers": json.dumps({
                        member: sorted(
                            {row["model_type"] for row in member_choices[member]}
                        )
                        for member in members
                    }),
                    "reason": PARTITION_REASONS.get(partition, ""),
                })
    return pd.DataFrame(rows)


def across_classifiers(
    library: pd.DataFrame,
    vectors: VectorStore,
    labels,
    folds,
    index_of: dict,
    usable_proteins,
    *,
    partitions,
    classifiers,
    rules=VOTING_RULES,
    threshold: float = 0.5,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """The whole partition comparison, repeated once per classifier.

    `select_ensembles` in its pooled mode gives one answer per partition: the
    best classifier for each member, chosen from the library. That answers
    "can this split be made to work", which is not the question that decides
    whether the method is worth using. For that the classifier has to be held
    fixed and the comparison repeated, so that "the ensemble beat its best
    member" can be counted across classifiers instead of observed once.

    Every row is the same three checks applied with one classifier
    for every member, so a partition that only wins under one classifier is
    visible as exactly that. No model is fitted: the library already holds
    every (space, classifier, candidate) vector, so this is arithmetic.
    """
    frames = []
    for model_type in classifiers:
        available = set(
            library.loc[library["model_type"] == model_type, "space"]
        )
        missing = set(required_spaces()) - available
        if missing:
            raise ValueError(
                f"the library has no {model_type!r} vectors for "
                f"{sorted(missing)}, so it cannot be held fixed."
            )
        frame = select_ensembles(
            library, vectors, labels, folds, index_of, usable_proteins,
            partitions=partitions, modes=("fixed",), rules=rules,
            fixed_model=model_type, threshold=threshold, alpha=alpha,
        )
        frame.insert(0, "classifier", model_type)
        frames.append(frame)
    if not frames:
        raise ValueError("no classifier was given to hold fixed.")
    return pd.concat(frames, ignore_index=True)


def consistency(across: pd.DataFrame, metric: str = "roc_auc") -> pd.DataFrame:
    """How often each partition helps, counted over the classifiers.

    One row per (partition, voting rule) with the number of classifiers in
    which the ensemble cleared its best member by one standard error, beat the
    union baseline, won the per-protein test, and passed all three. A method
    worth using wins in most of them; a method that wins in one is a result
    about that classifier, not about the method.
    """
    column = f"mean_{metric}"
    if column not in across.columns:
        raise ValueError(f"these rows carry no {column}.")
    rows = []
    for (partition, rule), group in across.groupby(["partition", "voting"]):
        gain = group[column] - group["best_member_mean"]
        rows.append({
            "partition": partition,
            "members": group["members"].iloc[0],
            "voting": rule,
            "classifiers": len(group),
            "beats best member": int(group["beats_best_member_by_one_se"].sum()),
            "beats union": int(group["beats_the_union_baseline"].sum()),
            "wins per-protein": int(group["wins_the_per_protein_test"].sum()),
            "passes all three": int(group["passes_all_three"].sum()),
            "median gain": round(float(gain.median()), 4),
            "best gain": round(float(gain.max()), 4),
            "worst gain": round(float(gain.min()), 4),
            "gain positive in": int((gain > 0).sum()),
        })
    table = pd.DataFrame(rows)
    return table.sort_values(
        ["passes all three", "gain positive in", "median gain"], ascending=False
    ).reset_index(drop=True)


def optimism(selected: pd.DataFrame) -> pd.DataFrame:
    """pooled minus nested, per partition and voting rule.

    The quantity a study that selects on the same rows it reports should have
    to state, and almost never does.
    """
    pivot = selected.pivot_table(
        index=["partition", "voting"], columns="mode", values="mean_roc_auc"
    )
    if {"pooled", "nested"} <= set(pivot.columns):
        pivot["pooled - nested"] = pivot["pooled"] - pivot["nested"]
    return pivot


# ---------------------------------------------------------------------------
# The external leg
# ---------------------------------------------------------------------------
def external_configuration(
    library, vectors, space, mode, folds, n_rows, *,
    fixed_model: str = "xgboost", config_for=None,
):
    """One configuration per member for the external refit, and the fold vote.

    Under `pooled` the five folds all carry the same choice, so the vote is
    unanimous and this is simply that choice. Under `nested` the folds chose
    separately and the majority is taken; the vote is returned either way,
    because a split vote says "the best classifier for this space" is barely
    defined on this much data, which belongs in the write-up rather than being
    hidden behind the majority.
    """
    if config_for is None:
        raise ValueError("config_for is required; it builds the member's CFG.")
    _, chosen = member_vector(
        library, vectors, space, mode, folds, n_rows, fixed_model=fixed_model
    )
    counts = pd.Series([row["model_type"] for row in chosen]).value_counts()
    winner = str(counts.index[0])
    among = [row for row in chosen if row["model_type"] == winner]
    row = max(among, key=lambda entry: float(np.mean(entry["fold_scores"])))
    return config_for(space, winner, row["override"]), {
        str(name): int(count) for name, count in counts.items()
    }


def hanley_mcneil(auc: float, positives: int, negatives: int) -> float:
    """Standard error of an ROC-AUC on one set of this size.

    On the external set -- 467 peptides, 103 positives -- this is near 0.03,
    so a 95% interval spans about +/- 0.06 and smaller differences are not
    resolvable there however they look. Reported with every external number so
    the number is never read without it.
    """
    if positives <= 0 or negatives <= 0:
        return float("nan")
    q1 = auc / (2 - auc)
    q2 = 2 * auc * auc / (1 + auc)
    return float(np.sqrt(
        (
            auc * (1 - auc)
            + (positives - 1) * (q1 - auc * auc)
            + (negatives - 1) * (q2 - auc * auc)
        ) / (positives * negatives)
    ))


def score_ensemble_external(
    library,
    vectors,
    partition: str,
    mode: str,
    rule: str,
    folds,
    labels,
    external_labels,
    *,
    fixed_model: str = "xgboost",
    config_for,
    fit_member,
    threshold: float = 0.5,
) -> dict:
    """Refit each member on every development row and score the external set once.

    The same protocol the single-model runs use: one model per member, one
    combined prediction, one row of numbers. No mean and no standard deviation,
    because there are no folds on the external side to average over.

    `fit_member(config, space)` is supplied by the caller and must return the
    member's probability vector over the external rows; keeping the fitting
    outside this function is what lets it be tested without fitting anything.
    """
    labels = np.asarray(labels).reshape(-1).astype(int)
    external_labels = np.asarray(external_labels).reshape(-1).astype(int)
    members = partition_members(partition)
    predictions, votes, configs = [], {}, {}
    for member in members:
        config, votes[member] = external_configuration(
            library, vectors, member, mode, folds, labels.size,
            fixed_model=fixed_model, config_for=config_for,
        )
        configs[member] = config
        predictions.append(np.asarray(fit_member(config, member), dtype=float))
    combined = combine(predictions, rule)
    scored = calculate_metrics(external_labels, combined, threshold)

    record = {
        "partition": partition,
        "members": " + ".join(members),
        "mode": mode,
        "voting": rule,
        "columns": sum(GROUP_WIDTHS[group] for group in union_groups(partition)),
    }
    for key in METRIC_KEYS:
        record[f"external_{key}"] = scored[key]
    positives = int(external_labels.sum())
    record["external_roc_auc_se"] = hanley_mcneil(
        scored["roc_auc"], positives, int(external_labels.size - positives)
    )
    record["degenerate"] = bool(is_degenerate(scored))
    record["classifier_votes"] = json.dumps(votes, default=str)
    record["member_models"] = json.dumps(
        {member: config.MODEL_TYPE for member, config in configs.items()}
    )
    record["probabilities"] = combined
    return record


def expected_spaces() -> tuple[str, ...]:
    """Every space the declared partitions need fitted."""
    return tuple(required_spaces())


def member_groups(space: str) -> tuple[str, ...]:
    """A space's feature groups, re-exported so a notebook needs one import."""
    return space_groups(space)
