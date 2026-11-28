"""Score new peptides with a configuration a run already selected.

No model object is stored anywhere in this study, and that is deliberate. A
pickled estimator is only loadable by the library version that wrote it, and
the one thing this study cannot afford is an artifact that silently stops
matching the environment it was made in. What is stored is the *configuration*
and the folds, which are enough to rebuild the identical model: the seed is
fixed, the selection is recorded, and `Ensemble.train.fit_full` is
deterministic given the same data and library versions.

So `predict_with_run` refits before predicting, and it checks the environment
first. If the libraries have moved, it says so rather than returning numbers
that look like the ones in the paper.
"""

from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd

from Ensemble.CFG import CFG, environment_differences, environment_record
from Ensemble.dataset import load_dataset
from Ensemble.evaluation import METRIC_KEYS, METRIC_LABELS, calculate_metrics
from Ensemble.preprocess import features_for
from Ensemble.train import fit_full

#: Fields restored from a report. Paths and the tuning table are left at their
#: defaults, because where the data lives is a property of the machine running
#: the prediction, not of the run being reproduced.
_SKIP_FIELDS = {"DATA_DIR", "ASSET_DIR", "OUTPUT_DIR", "TUNING_CANDIDATES"}


def config_from_report(report_path: str | Path) -> CFG:
    """Rebuild the configuration a run was selected with."""
    report_path = Path(report_path)
    if report_path.is_dir():
        report_path = report_path / "internal_report.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"no internal report at {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    stored = report.get("config", {})

    known = {field.name: field for field in fields(CFG)}
    restored: dict[str, object] = {}
    for name, value in stored.items():
        if name in _SKIP_FIELDS or name not in known:
            continue
        # Tuples survive JSON as lists; the dataclass expects the tuple.
        default = getattr(CFG(), name)
        if isinstance(default, tuple) and isinstance(value, list):
            value = tuple(value)
        restored[name] = value
    config = CFG(**restored)
    config.validate()
    if config.run_id != report["run_id"]:
        raise RuntimeError(
            f"the restored configuration names run {config.run_id!r} but the "
            f"report is for {report['run_id']!r}; the report is inconsistent."
        )
    return config


def check_environment(report_path: str | Path, strict: bool = False) -> dict:
    """Compare this environment with the one that produced the run."""
    report_path = Path(report_path)
    if report_path.is_dir():
        report_path = report_path / "internal_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    recorded = report.get("environment", {})
    current = environment_record()
    drifted = {
        name: (value, current.get(name, "absent"))
        for name, value in recorded.items()
        if current.get(name) != value
    }
    if drifted:
        print("  WARNING: the libraries have moved since this run was made.")
        print(f"  {'library':<20}{'then':<14}{'now':<14}")
        for name, (then, now) in drifted.items():
            print(f"  {name:<20}{then:<14}{now:<14}")
        print("  A refit here will not reproduce the published numbers exactly.")
        if strict:
            raise RuntimeError(
                "refusing to predict: this environment differs from the run's."
            )
    else:
        print("  environment matches the run that produced this configuration.")
    return {"recorded": recorded, "current": current, "drifted": drifted}


def predict_with_run(
    run_directory: str | Path,
    target_frame: pd.DataFrame,
    *,
    development_frame: pd.DataFrame | None = None,
    data_dir: str | Path = "dataset",
    asset_dir: str | Path | None = None,
    strict_environment: bool = False,
    verbose: bool = True,
) -> pd.DataFrame:
    """Refit the run's configuration and score `target_frame`.

    `development_frame` is the set to fit on. Left out, it is loaded with the
    run's own cleaning settings, which is what reproduces the published model.
    """
    run_directory = Path(run_directory)
    config = config_from_report(run_directory)
    if verbose:
        print(f"  run {config.run_id}  ({config.FEATURE_SET})")
        check_environment(run_directory, strict=strict_environment)
    elif strict_environment:
        check_environment(run_directory, strict=True)

    if development_frame is None:
        development_frame = load_dataset(
            "bcell",
            data_dir,
            max_peptide_length=config.MAX_PEPTIDE_LENGTH,
            feature_set=config.FEATURE_SET,
            asset_dir=asset_dir,
            verbose=verbose,
        )
    labels = development_frame["target"].to_numpy(dtype=int)

    mapping = None
    needs_mapping = (
        config.FEATURE_SET == "perbandingan_3" or "protid" in config.active_groups
    )
    if needs_mapping:
        features, mapping = features_for(
            config, development_frame, return_mapping=True
        )
    else:
        features = features_for(config, development_frame)

    target_features = features_for(
        config, target_frame, protein_id_mapping=mapping
    )
    absent = [c for c in features.columns if c not in target_features.columns]
    if absent:
        raise RuntimeError(
            f"the target set lacks {len(absent)} column(s) the model needs: "
            f"{absent[:10]}"
        )
    target_features = target_features.reindex(columns=features.columns)

    if needs_mapping:
        unseen = int((target_features.get("parent_protein_id", pd.Series(dtype=float)) == -1).sum())
        if unseen and verbose:
            print(
                f"  {unseen} of {len(target_frame)} target rows carry a protein "
                "the model never saw, encoded as -1. This configuration cannot "
                "transfer to them; the result is reported, not corrected."
            )

    model, _ = fit_full(config, features, labels, verbose=verbose)
    probabilities = model.predict_proba(target_features)[:, 1]

    out = pd.DataFrame(
        {
            "peptide_seq": target_frame["peptide_seq"].to_numpy(),
            "parent_protein_id": target_frame["parent_protein_id"].astype(str).to_numpy(),
            "probability": probabilities,
            "prediction": (probabilities >= config.PREDICTION_THRESHOLD).astype(int),
        }
    )
    if "target" in target_frame.columns:
        out["target"] = target_frame["target"].to_numpy(dtype=int)
        scored = calculate_metrics(
            out["target"], probabilities, config.PREDICTION_THRESHOLD
        )
        if verbose:
            print(f"  scored at threshold {config.PREDICTION_THRESHOLD}:")
            for key in METRIC_KEYS:
                print(f"    {METRIC_LABELS[key]:<12}{scored[key]:.4f}")
        out.attrs["metrics"] = {key: scored[key] for key in METRIC_KEYS}
    out.attrs["run_id"] = config.run_id
    out.attrs["feature_set"] = config.FEATURE_SET
    return out


def rank_within_protein(predictions: pd.DataFrame) -> pd.DataFrame:
    """Add each peptide's rank inside its own protein.

    The deployment task is choosing which peptides of one protein to synthesise,
    so the rank within the protein is what a user acts on -- not the raw
    probability, which carries the protein's own baseline with it.
    """
    out = predictions.copy()
    out["rank_in_protein"] = (
        out.groupby("parent_protein_id")["probability"]
        .rank(ascending=False, method="min")
        .astype(int)
    )
    out["peptides_in_protein"] = out.groupby("parent_protein_id")[
        "probability"
    ].transform("size")
    return out.sort_values(
        ["parent_protein_id", "rank_in_protein"]
    ).reset_index(drop=True)
