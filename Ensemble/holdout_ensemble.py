"""The disjoint-feature ensemble under the leaky protocol.

`ensemble.py` asks whether splitting the columns between members beats one
model on the same columns, and answers it on this study's protein-grouped
folds. This module asks the identical question on the single ungrouped 80/20
split that Cihan & Ozger 2022 and Gurcan 2025 use, so the two answers can be
set beside each other.

That pairing is the point. A protocol is only shown to matter if something
changes when you change it, and the most persuasive thing to change is the
study's own method, because the authors have every incentive for it to win.
If the partitions pass here and fail on grouped folds, the finding belongs to
the protocol and not to the method.

What has to differ, and why
---------------------------
One split yields one number per configuration, so there are no fold scores.
Two of the three checks are unaffected -- the union baseline is still a model
fitted on the union's columns, and per-protein ROC-AUC is still computed over
the test rows grouped by protein. The first check is not: on grouped folds it
asks whether the ensemble clears its best member by one standard error *of
that member's five fold scores*, and here there are no five.

The substitute is the Hanley-McNeil standard error of the member's ROC-AUC on
the test split, which is the analytic uncertainty of one AUC estimated from a
set of this size and class balance. It is the same quantity this study already
reports beside every external number, for the same reason: a single-shot
evaluation still has a sampling error, and a difference smaller than it is not
resolvable however it looks.

The two are not interchangeable and the output never pretends they are. The
column is `best_member_hm_se`, not `best_member_se`, and it measures a
different thing: fold spread includes the variation from refitting on
different training rows, while Hanley-McNeil holds the model fixed and varies
only the evaluation sample. Hanley-McNeil is therefore the smaller of the two
in general, which makes this check the *easier* one to pass. That direction is
deliberate: if a partition still fails here, the failure is not an artefact of
a harsher test.

A second asymmetry is worth stating because it also runs one way. Runs in this
arm are untuned -- `run_holdout` fits once, with no candidate search, because
a single split has no held-out scores to rank candidates by. The grouped arm
tunes over eight candidates. So the leaky arm is handicapped, and any
inflation it still shows is understated rather than exaggerated.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from Ensemble.CFG import DEFAULT_ROSTER, GROUP_WIDTHS
from Ensemble.ensemble import VOTING_RULES, combine, hanley_mcneil
from Ensemble.evaluation import (
    METRIC_KEYS,
    calculate_metrics,
    is_degenerate,
    per_group_auc,
)
from Ensemble.holdout import run_holdout
from Ensemble.partitions import (
    PARTITION_REASONS,
    PARTITIONS,
    partition_members,
    required_spaces,
    resolve_space,
    union_groups,
)

#: Written next to each fitted space so a resumed notebook refits nothing.
VECTOR_FILE = "holdout_vectors.npz"
LIBRARY_FILE = "holdout_library.csv"


# ---------------------------------------------------------------------------
# Fitting each space once
# ---------------------------------------------------------------------------
def _slot(space: str, model_type: str) -> str:
    return f"{space}::{model_type}"


def _filename(slot: str) -> str:
    """A cache filename that is legal on every platform this runs on.

    Space names carry ``:`` and ``+`` -- ``U:aac+prop+len`` is a union
    baseline -- and ``:`` is not a filename character on Windows, where it
    denotes a drive. Left raw, `np.savez` silently writes relative to a
    phantom drive instead of into the cache. Sanitising alone would collide
    (``AAC+FLANK`` and ``AAC:FLANK`` both become ``AAC_FLANK``), so a short
    digest of the exact slot is appended and the readable part is only a
    label.
    """
    safe = "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in slot
    )
    digest = hashlib.sha1(slot.encode("utf-8")).hexdigest()[:8]
    return f"{safe[:60]}_{digest}"


def build_vectors(
    config_for,
    frame,
    external_frame=None,
    *,
    split,
    spaces=None,
    roster=DEFAULT_ROSTER,
    test_size: float = 0.2,
    smote_before_split: bool = False,
    cache_dir=None,
    verbose: bool = True,
    budget_left=None,
) -> tuple[pd.DataFrame, dict, dict]:
    """Fit every (space x classifier) once on the training split.

    `config_for(groups, model_type)` returns the CFG for one fit; the caller
    owns it so this module does not duplicate the notebook's settings. Returns
    `(library, test_vectors, external_vectors)` where the two dicts are keyed
    by `"<space>::<model>"` and hold the probability of the positive class.

    Cost is the number of *distinct* spaces, not partitions: P3 and E1 share a
    union, P1 and P2 share a member, and each is fitted once.
    """
    registry = required_spaces()
    if spaces is None:
        needed = dict(registry)
    else:
        unknown = [name for name in spaces if name not in registry]
        if unknown:
            raise KeyError(
                f"no such space(s): {unknown}. The partitions need "
                f"{sorted(registry)}."
            )
        needed = {name: registry[name] for name in spaces}

    cache = Path(cache_dir) if cache_dir is not None else None
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)

    records, test_vectors, external_vectors = [], {}, {}
    worklist = [
        (space, model_type)
        for space in needed
        for model_type in roster
    ]
    if verbose:
        print(f"{len(needed)} space(s) x {len(roster)} classifier(s) = "
              f"{len(worklist)} fit(s)")

    started, done, stopped = time.time(), 0, False
    for space, model_type in worklist:
        slot = _slot(space, model_type)
        stored = None if cache is None else cache / f"{_filename(slot)}.npz"
        if stored is not None and stored.is_file():
            loaded = np.load(stored, allow_pickle=False)
            test_vectors[slot] = loaded["test"]
            if "external" in loaded:
                external_vectors[slot] = loaded["external"]
            records.append(json.loads(
                (stored.with_suffix(".json")).read_text(encoding="utf-8")
            ))
            continue
        if budget_left is not None and budget_left() <= 0:
            stopped = True
            break

        config = config_for(needed[space], model_type)
        if verbose:
            print(f"  [{done + 1}] {space} / {model_type}", flush=True)
        record = run_holdout(
            config, frame, external_frame,
            split=split, test_size=test_size,
            smote_before_split=smote_before_split,
            output_dir=None, verbose=False,
        )
        test_vectors[slot] = np.asarray(record["probabilities"], dtype=float)
        payload = {"test": test_vectors[slot]}
        if "external_probabilities" in record:
            external_vectors[slot] = np.asarray(
                record["external_probabilities"], dtype=float
            )
            payload["external"] = external_vectors[slot]

        summary = {
            "space": space,
            "groups": ", ".join(needed[space]),
            "model_type": model_type,
            "columns": int(sum(GROUP_WIDTHS[g] for g in needed[space])),
            "split_signature": record["split_signature"],
            "tuned": False,
            **{f"internal_{k}": record["internal"][k] for k in METRIC_KEYS},
        }
        if "external" in record:
            summary.update(
                {f"external_{k}": record["external"][k] for k in METRIC_KEYS}
            )
        records.append(summary)

        if stored is not None:
            np.savez_compressed(stored, **payload)
            stored.with_suffix(".json").write_text(
                json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
            )
        done += 1

    library = pd.DataFrame(records)
    if verbose:
        elapsed = (time.time() - started) / 60.0
        print(f"  {done} fitted, {len(records)} in the library "
              f"({elapsed:.1f} min)")
        if stopped:
            print(f"  STOPPED on budget with {len(worklist) - len(records)} "
                  "left; run again to resume from the cache.")
    return library, test_vectors, external_vectors


def library_is_complete(library: pd.DataFrame, roster=DEFAULT_ROSTER) -> bool:
    """True when every space the partitions need was fitted on every model."""
    if library.empty:
        return False
    have = set(zip(library["space"], library["model_type"]))
    return all(
        (space, model_type) in have
        for space in required_spaces()
        for model_type in roster
    )


# ---------------------------------------------------------------------------
# The three checks, on one split
# ---------------------------------------------------------------------------
def _protein_index(groups, test_index) -> dict:
    """Row positions *within the test vector* for each protein in it."""
    groups = np.asarray(groups).astype(str)
    test_index = np.asarray(test_index)
    index_of: dict[str, list[int]] = {}
    for position, row in enumerate(test_index):
        index_of.setdefault(groups[row], []).append(position)
    return {name: np.asarray(rows) for name, rows in index_of.items()}


def select_ensembles(
    library: pd.DataFrame,
    vectors: dict,
    labels,
    protein_index: dict,
    *,
    partitions=PARTITIONS,
    rules=VOTING_RULES,
    fixed_model: str = "xgboost",
    threshold: float = 0.5,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Every partition and voting rule on the held-out 20%, three checks each.

    The checks read exactly as they do on grouped folds, with the first one's
    yardstick swapped as the module docstring explains:

    1. the ensemble clears its best member by more than the Hanley-McNeil
       standard error of that member's AUC on this test set;
    2. it beats one model fitted on the union of the members' columns;
    3. it wins a paired test over per-protein ROC-AUC.

    A partition counts only when all three hold. `passes_all_three` is that
    conjunction, and the three are reported individually beside it so a near
    miss is visible rather than collapsed into a False.
    """
    labels = np.asarray(labels).reshape(-1).astype(int)
    positives = int(labels.sum())
    negatives = int(labels.size - positives)

    def roc(vector) -> float:
        return float(calculate_metrics(labels, vector, threshold)["roc_auc"])

    def per_protein(vector):
        return per_group_auc(labels, vector, protein_index)

    available = set(zip(library["space"], library["model_type"]))
    rows = []
    for partition in partitions:
        members = partition_members(partition)
        union = resolve_space(union_groups(partition))
        if any((name, fixed_model) not in available
               for name in (*members, union)):
            continue

        member_vectors = {
            name: vectors[_slot(name, fixed_model)] for name in members
        }
        member_scores = {name: roc(v) for name, v in member_vectors.items()}
        best_member = max(member_scores, key=member_scores.get)
        best_mean = member_scores[best_member]
        best_se = hanley_mcneil(best_mean, positives, negatives)

        union_mean = roc(vectors[_slot(union, fixed_model)])
        member_protein, _ = per_protein(member_vectors[best_member])

        for rule in rules:
            scored_vector = combine(list(member_vectors.values()), rule)
            scored = calculate_metrics(labels, scored_vector, threshold)
            ensemble_protein, names = per_protein(scored_vector)
            paired = stats.ttest_rel(
                ensemble_protein, member_protein, nan_policy="omit"
            )
            delta = float(np.nanmean(ensemble_protein - member_protein))
            mean = float(scored["roc_auc"])

            beats_member = bool(mean > best_mean + best_se)
            beats_union = bool(mean > union_mean)
            wins_proteins = bool(paired.pvalue < alpha and delta > 0)

            # One split, so every metric is one number. `std_` is NaN and
            # `cell_` carries no "+/-": the readers downstream split on that
            # marker, and inventing a spread here would be a lie they would
            # happily parse.
            all_metrics = {}
            for key in METRIC_KEYS:
                all_metrics[f"mean_{key}"] = float(scored[key])
                all_metrics[f"std_{key}"] = float("nan")
                all_metrics[f"cell_{key}"] = f"{scored[key]:.4f}"

            rows.append({
                "partition": partition,
                "members": " + ".join(members),
                "mode": "holdout",
                "voting": rule,
                **all_metrics,
                "columns": sum(
                    GROUP_WIDTHS[group] for group in union_groups(partition)
                ),
                "classifier": fixed_model,
                "best_member": best_member,
                "best_member_mean": best_mean,
                # Deliberately not `best_member_se`: a different quantity,
                # and the grouped arm's column name must not be reused for it.
                "best_member_hm_se": best_se,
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
                "degenerate": bool(is_degenerate(scored)),
                "reason": PARTITION_REASONS.get(partition, ""),
            })
    return pd.DataFrame(rows)


def across_classifiers(
    library: pd.DataFrame,
    vectors: dict,
    labels,
    protein_index: dict,
    *,
    roster=DEFAULT_ROSTER,
    **kwargs,
) -> pd.DataFrame:
    """The whole comparison once per classifier, so one lucky model cannot
    carry the conclusion. Mirrors `ensemble.across_classifiers`."""
    kwargs.pop("fixed_model", None)
    frames = []
    for model_type in roster:
        part = select_ensembles(
            library, vectors, labels, protein_index,
            fixed_model=model_type, **kwargs,
        )
        if not part.empty:
            frames.append(part)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def consistency(across: pd.DataFrame, metric: str = "roc_auc") -> pd.DataFrame:
    """How often each partition passes each check across the classifiers.

    Separate from `ensemble.consistency` only because that one reads
    `best_member_se`; everything else is the same counting.
    """
    if across.empty:
        return pd.DataFrame()
    rows = []
    for (partition, rule), group in across.groupby(
        ["partition", "voting"], sort=False
    ):
        gains = group[f"mean_{metric}"] - group["best_member_mean"]
        rows.append({
            "partition": partition,
            "members": group["members"].iloc[0],
            "voting": rule,
            "classifiers": len(group),
            "gain positive": int((gains > 0).sum()),
            "median gain": float(gains.median()),
            "median member HM SE": float(group["best_member_hm_se"].median()),
            "beats member": int(group["beats_best_member_by_one_se"].sum()),
            "beats union": int(group["beats_the_union_baseline"].sum()),
            "wins per-protein": int(group["wins_the_per_protein_test"].sum()),
            "passes all three": int(group["passes_all_three"].sum()),
        })
    return pd.DataFrame(rows).sort_values(
        ["passes all three", "median gain"], ascending=False
    ).reset_index(drop=True)


# ---------------------------------------------------------------------------
# The external leg
# ---------------------------------------------------------------------------
def score_external(
    library: pd.DataFrame,
    external_vectors: dict,
    external_labels,
    *,
    partitions=PARTITIONS,
    rules=VOTING_RULES,
    fixed_model: str = "xgboost",
    threshold: float = 0.5,
) -> pd.DataFrame:
    """SARS, scored once per partition and rule. One prediction, no spread.

    Same rule as everywhere else in this study: the external set is scored a
    single time by a single fitted model, so a mean +/- sd over it would be
    describing nothing. The Hanley-McNeil interval is reported instead.
    """
    external_labels = np.asarray(external_labels).reshape(-1).astype(int)
    positives = int(external_labels.sum())
    negatives = int(external_labels.size - positives)
    available = set(zip(library["space"], library["model_type"]))

    rows = []
    for partition in partitions:
        members = partition_members(partition)
        if any((name, fixed_model) not in available for name in members):
            continue
        if any(_slot(name, fixed_model) not in external_vectors
               for name in members):
            continue
        member_vectors = [
            external_vectors[_slot(name, fixed_model)] for name in members
        ]
        for rule in rules:
            scored_vector = combine(member_vectors, rule)
            scored = calculate_metrics(
                external_labels, scored_vector, threshold
            )
            se = hanley_mcneil(float(scored["roc_auc"]), positives, negatives)
            rows.append({
                "partition": partition,
                "members": " + ".join(members),
                "voting": rule,
                "classifier": fixed_model,
                "columns": sum(
                    GROUP_WIDTHS[group] for group in union_groups(partition)
                ),
                **{f"external_{key}": float(scored[key])
                   for key in METRIC_KEYS},
                "external_rows": int(external_labels.size),
                "hanley_mcneil_se": se,
                "ci95_half_width": 1.96 * se,
                "degenerate": bool(is_degenerate(scored)),
            })
    return pd.DataFrame(rows)
