"""The published protocol: one stratified 80/20 split, no protein grouping.

This module exists to measure what the literature's numbers are measuring. The
three papers this study reproduces all evaluate on a single random split of the
peptides, so peptides of one protein sit on both sides of it; Cihan & Ozger
2022 and Gurcan 2025 additionally oversample before splitting, which puts
synthetic rows built from training peptides into the test set.

Nothing here is a result of this study. It is a controlled replication of
someone else's protocol, run on the same cleaned data, the same feature sets
and the same classifiers as the grouped-CV arm, so that the difference between
the two can be attributed to the protocol and nothing else.

Why it cannot reuse `Ensemble.train`. `out_of_fold` refuses a split that does
not cover the data -- 80% of the rows are never held out here -- and that
refusal is correct and stays. A single split also has no fold scores, so the
one-standard-error machinery and the hyperparameter search have nothing to
rank; runs here are fitted at their configured defaults, which is also what
these papers mostly do.

What the results look like is therefore different in shape, and deliberately
so: one value per metric, no `mean +/- SD`, because there is one test set.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from Ensemble.CFG import (
    CANONICAL_ENVIRONMENT,
    CFG,
    FEATURE_SET_LABELS,
    environment_differences,
    environment_record,
)
from Ensemble.evaluation import METRIC_KEYS, METRIC_LABELS, calculate_metrics, is_degenerate
from Ensemble.model import build_model, model_weights
from Ensemble.oversampling import describe_resampling, smote_resample
from Ensemble.preprocess import constant_within_group, features_for

#: The file one holdout run writes.
HOLDOUT_FILE = "holdout_report.json"


def stratified_split(
    labels,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """One stratified random split of the rows, ignoring the protein entirely.

    This is `train_test_split(..., stratify=y)`, which is what all three
    reproduced papers call. Stratification keeps the class balance on both
    sides; nothing keeps a protein on one side.
    """
    labels = np.asarray(labels).reshape(-1).astype(int)
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    train_index, test_index = train_test_split(
        np.arange(labels.size),
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )
    return np.sort(train_index), np.sort(test_index)


def split_signature(train_index, test_index) -> str:
    """A short, stable identity for one split.

    The same role `fold_signature` plays for the grouped arm: every run in a
    comparison must carry the same value, or they were not scored on the same
    test set. It is deliberately a different quantity, so a holdout run and a
    cross-validated run can never be mistaken for each other.
    """
    digest = hashlib.sha256()
    for name, index in (("train", train_index), ("test", test_index)):
        digest.update(name.encode())
        digest.update(np.asarray(index, dtype=np.int64).tobytes())
    return digest.hexdigest()[:16]


def describe_leakage(groups, train_index, test_index) -> dict:
    """How much of the test set shares a protein with the training set.

    This is the quantity that explains the gap between the two protocols, so
    it is measured and stored rather than described. On the grouped arm every
    number here is zero by construction.
    """
    groups = np.asarray(groups).astype(str)
    train_proteins = set(groups[train_index])
    test_proteins = set(groups[test_index])
    shared = train_proteins & test_proteins
    leaked_rows = int(np.isin(groups[test_index], list(shared)).sum())
    return {
        "test_proteins": len(test_proteins),
        "test_proteins_also_in_training": len(shared),
        "test_rows": int(test_index.size),
        "test_rows_whose_protein_is_in_training": leaked_rows,
        "leaked_row_fraction": (
            float(leaked_rows / test_index.size) if test_index.size else 0.0
        ),
    }


def _write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return path


def run_holdout(
    config: CFG,
    frame: pd.DataFrame,
    external_frame: pd.DataFrame | None = None,
    *,
    features: pd.DataFrame | None = None,
    external_features: pd.DataFrame | None = None,
    split: tuple | None = None,
    test_size: float = 0.2,
    smote_before_split: bool = False,
    output_dir: str | Path | None = None,
    verbose: bool = True,
) -> dict:
    """Fit once on the training split, score the held-out 20%, score SARS once.

    `smote_before_split` reproduces the second departure Cihan & Ozger 2022 and
    Gurcan 2025 make: the minority class is oversampled over the whole dataset
    and only then split, so synthetic rows interpolated from training peptides
    land in the test set. Left False, the resampling is honest and the only
    departure from this study's protocol is the ungrouped single split -- which
    is what makes the comparison between the two arms attributable.
    """
    config.validate()
    started = time.time()
    labels = frame["target"].to_numpy(dtype=int)
    groups = frame["parent_protein_id"].astype(str).to_numpy()
    if features is None:
        features = features_for(config, frame)

    resampled_before = 0
    if smote_before_split:
        features, labels, resampled_before = smote_resample(
            features, labels,
            enabled=config.USE_SMOTE,
            random_state=config.RANDOM_STATE,
            k_neighbors=config.SMOTE_K_NEIGHBORS,
        )
        features = features.reset_index(drop=True)
        # Synthetic rows belong to no protein, so the leakage description
        # below can no longer be computed against the original groups.
        groups = np.concatenate(
            [groups, np.array(["<synthetic>"] * resampled_before)]
        )

    if split is None:
        split = stratified_split(labels, test_size, config.RANDOM_STATE)
    train_index, test_index = split
    signature = split_signature(train_index, test_index)
    leakage = describe_leakage(groups, train_index, test_index)

    if smote_before_split:
        fit_features = features.iloc[train_index]
        fit_labels = labels[train_index]
        added = 0
    else:
        fit_features, fit_labels, added = smote_resample(
            features.iloc[train_index],
            labels[train_index],
            enabled=config.USE_SMOTE,
            random_state=config.RANDOM_STATE,
            k_neighbors=config.SMOTE_K_NEIGHBORS,
        )

    model = build_model(config, fit_labels)
    model.fit(fit_features, fit_labels)
    probabilities = model.predict_proba(features.iloc[test_index])[:, 1]
    scored = calculate_metrics(
        labels[test_index], probabilities, config.PREDICTION_THRESHOLD
    )

    label = FEATURE_SET_LABELS.get(config.FEATURE_SET, config.FEATURE_SET)
    if verbose:
        print(f"  {label} / {config.MODEL_TYPE}  "
              f"({features.shape[1]} columns, split {signature})")
        if smote_before_split:
            print(f"    SMOTE before the split: {resampled_before:,} synthetic "
                  "rows, some of which are now in the test set")
        else:
            print("    " + describe_resampling(
                labels[train_index], fit_labels, added
            ))
        print(f"    {leakage['test_proteins_also_in_training']} of "
              f"{leakage['test_proteins']} test proteins are also in training "
              f"({leakage['leaked_row_fraction']:.1%} of test rows)")
        for key in METRIC_KEYS:
            print(f"    {METRIC_LABELS[key]:<12}{scored[key]:.4f}")

    record = {
        "protocol": "stratified holdout, ungrouped",
        "run_id": config.run_id,
        "feature_set": config.FEATURE_SET,
        "feature_set_label": label,
        "model_type": config.MODEL_TYPE,
        "groups": ", ".join(config.active_groups),
        "columns": int(features.shape[1]),
        "rows": int(features.shape[0]),
        "test_size": float(test_size),
        "split_signature": signature,
        "smote_before_split": bool(smote_before_split),
        "synthetic_rows_before_split": int(resampled_before),
        "leakage": leakage,
        "tuned": False,
        "threshold": config.PREDICTION_THRESHOLD,
        "internal": {key: scored[key] for key in METRIC_KEYS},
        "internal_confusion": {k: scored[k] for k in ("tn", "fp", "fn", "tp")},
        "internal_degenerate": bool(is_degenerate(scored)),
        "environment": environment_record(),
        "environment_matches_canonical": not environment_differences(),
        "canonical_environment": CANONICAL_ENVIRONMENT,
        "seconds": round(time.time() - started, 1),
    }

    if external_frame is not None:
        mapping = None
        if config.FEATURE_SET == "perbandingan_3" or "protid" in config.active_groups:
            _, mapping = features_for(config, frame, return_mapping=True)
        if external_features is None:
            external_features = features_for(
                config, external_frame, protein_id_mapping=mapping
            )
        external_features = external_features.reindex(columns=features.columns)
        external_labels = external_frame["target"].to_numpy(dtype=int)
        external_groups = external_frame["parent_protein_id"].astype(str).to_numpy()
        shared = set(frame["peptide_seq"]).intersection(
            external_frame["peptide_seq"]
        )
        if shared:
            raise RuntimeError(
                f"{len(shared)} peptide(s) occur in both sets, so this would "
                "not be an external evaluation."
            )
        external_probabilities = model.predict_proba(external_features)[:, 1]
        external_scored = calculate_metrics(
            external_labels, external_probabilities, config.PREDICTION_THRESHOLD
        )
        record["external"] = {key: external_scored[key] for key in METRIC_KEYS}
        record["external_confusion"] = {
            k: external_scored[k] for k in ("tn", "fp", "fn", "tp")
        }
        record["external_degenerate"] = bool(is_degenerate(external_scored))
        record["external_rows"] = int(external_labels.size)
        record["constant_external_columns"] = list(
            constant_within_group(external_features, external_groups)
        )
        if verbose:
            print(f"    external ROC {external_scored['roc_auc']:.4f}")

    if output_dir is not None:
        directory = Path(output_dir) / config.FEATURE_SET / config.run_id
        _write_json(directory / HOLDOUT_FILE, record)
        weights = model_weights(model, features.columns)
        if weights is not None:
            pd.DataFrame(
                {"column": list(features.columns), "weight": weights}
            ).sort_values("weight", ascending=False).to_csv(
                directory / "feature_weights.csv", index=False
            )
        if verbose:
            print(f"    saved {directory}")

    # Attached after the json above is written, never before: `_write_json`
    # serialises with `default=str`, so an array reaching it would be stringified
    # into the report instead of raising. The vectors are for the caller only --
    # `holdout_ensemble` combines them -- and are saved as .npy if at all.
    record["model"] = model
    record["probabilities"] = probabilities
    if external_frame is not None:
        record["external_probabilities"] = external_probabilities
    return record


# ---------------------------------------------------------------------------
# Reading the arm back
# ---------------------------------------------------------------------------
def load_holdout_runs(root, verbose: bool = True) -> pd.DataFrame:
    """Every holdout run under `root`, refusing a set split more than one way."""
    root = Path(root)
    paths = sorted(root.glob(f"*/*/{HOLDOUT_FILE}"))
    if not paths:
        raise FileNotFoundError(f"no {HOLDOUT_FILE} found under {root}")
    rows = []
    for path in paths:
        record = json.loads(path.read_text(encoding="utf-8"))
        row = {
            "feature_set": record["feature_set"],
            "feature_set_label": record["feature_set_label"],
            "model_type": record["model_type"],
            "groups": record["groups"],
            "run_id": record["run_id"],
            "columns": record["columns"],
            "split_signature": record["split_signature"],
            "smote_before_split": record["smote_before_split"],
            "threshold": record["threshold"],
            "leaked_row_fraction": record["leakage"]["leaked_row_fraction"],
            "internal_degenerate": record["internal_degenerate"],
            "has_external": "external" in record,
        }
        for key in METRIC_KEYS:
            row[f"internal_{key}"] = record["internal"][key]
            if "external" in record:
                row[f"external_{key}"] = record["external"][key]
        row["external_degenerate"] = record.get("external_degenerate", False)
        rows.append(row)

    frame = pd.DataFrame(rows)
    signatures = sorted(set(frame["split_signature"]))
    if len(signatures) > 1:
        raise ValueError(
            f"these runs carry {len(signatures)} different split signatures "
            f"{signatures}; they were not scored on the same test set."
        )
    if frame["smote_before_split"].nunique() > 1:
        raise ValueError(
            "some runs oversampled before the split and some after; those are "
            "two different protocols and must not share a table."
        )
    if verbose:
        print(f"  {len(frame)} holdout run(s), split {signatures[0]}, "
              f"{frame['leaked_row_fraction'].iloc[0]:.1%} of test rows share "
              "a protein with training")
    return frame


def compare_protocols(
    grouped: pd.DataFrame,
    holdout: pd.DataFrame,
    metric: str = "roc_auc",
    leg: str = "internal",
) -> pd.DataFrame:
    """The same configurations under both protocols, side by side.

    This is the arm's whole purpose: one row per (feature set, classifier) that
    both arms ran, with the grouped cross-validated figure, the ungrouped
    single-split figure, and the difference between them. Nothing else about
    the two runs differs, so the difference is the protocol.
    """
    if leg not in ("internal", "external"):
        raise ValueError("leg must be 'internal' or 'external'.")
    left_column = (
        f"internal_mean_{metric}" if leg == "internal" else f"external_{metric}"
    )
    right_column = f"{leg}_{metric}"
    if left_column not in grouped.columns:
        raise ValueError(f"the grouped runs carry no {left_column}.")
    if right_column not in holdout.columns:
        raise ValueError(f"the holdout runs carry no {right_column}.")

    left = grouped[["feature_set", "model_type", "columns", left_column]].rename(
        columns={left_column: "grouped_cv"}
    )
    right = holdout[["feature_set", "model_type", right_column]].rename(
        columns={right_column: "holdout"}
    )
    merged = left.merge(right, on=["feature_set", "model_type"], how="inner")
    if merged.empty:
        raise ValueError(
            "the two arms share no (feature set, classifier) pair, so there is "
            "nothing to compare."
        )
    merged["inflation"] = merged["holdout"] - merged["grouped_cv"]
    return merged.sort_values("inflation", ascending=False).reset_index(drop=True)
