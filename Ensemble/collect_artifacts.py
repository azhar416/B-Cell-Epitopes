"""Gather the separate notebooks' outputs into one reviewable folder.

Each comparison runs in its own Kaggle notebook and writes into its own
session's `/kaggle/working`. Those folders are then downloaded separately, so
what reaches the repository is several unrelated trees that have to be merged
before anything can be tabulated.

This module does that merge and, more importantly, **refuses to merge quietly
when the pieces do not belong together**. A manifest records what came from
where, and `collect` reports the fold signatures and library versions it found
so a mismatch is visible at the moment the folders are combined rather than
three tables later.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

import pandas as pd

#: Files a run directory is expected to carry. The internal report is the only
#: required one: without it there are no folds and no selection, so there is no
#: run.
RUN_FILES = (
    "internal_report.json",
    "internal_oof.csv",
    "internal_fold_metrics.csv",
    "external_report.json",
    "external_predictions.csv",
    "feature_weights.csv",
)
REQUIRED_FILE = "internal_report.json"


def find_runs(source: str | Path) -> list[Path]:
    """Every run directory under `source`, however deeply it is nested.

    A downloaded Kaggle output may arrive wrapped in one or more extra
    directories, so the search is by the required file rather than by depth.
    """
    source = Path(source)
    if not source.is_dir():
        raise FileNotFoundError(f"not a directory: {source}")
    return sorted(path.parent for path in source.rglob(REQUIRED_FILE))


def describe_runs(directories) -> pd.DataFrame:
    """One row per run directory: what it is, and what it was made with."""
    rows = []
    for directory in directories:
        report = json.loads(
            (directory / REQUIRED_FILE).read_text(encoding="utf-8")
        )
        environment = report.get("environment", {})
        rows.append(
            {
                "run_id": report["run_id"],
                "feature_set": report["feature_set"],
                "model_type": report["model_type"],
                "columns": report["columns"],
                "rows": report["rows"],
                "fold_signature": report["fold_signature"],
                "use_smote": bool(report["config"]["USE_SMOTE"]),
                "threshold": report["config"]["PREDICTION_THRESHOLD"],
                "has_external": (directory / "external_report.json").is_file(),
                "canonical_image": bool(
                    report.get("environment_matches_canonical", False)
                ),
                "sklearn": environment.get("sklearn_version", "?"),
                "numpy": environment.get("numpy_version", "?"),
                "pandas": environment.get("pandas_version", "?"),
                "source": str(directory),
            }
        )
    return pd.DataFrame(rows)


def collect(
    sources,
    destination: str | Path,
    *,
    overwrite: bool = False,
    strict: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """Copy every run found under `sources` into one `<feature_set>/<run_id>` tree.

    With `strict`, a disagreement that would invalidate a merged table -- more
    than one fold signature, or more than one version of a library that decides
    the split -- raises before anything is copied. Pass strict=False to collect
    anyway; the manifest will still record the disagreement.
    """
    if isinstance(sources, (str, Path)):
        sources = [sources]
    destination = Path(destination)

    directories: list[Path] = []
    for source in sources:
        found = find_runs(source)
        if not found and verbose:
            print(f"  nothing to collect under {source}")
        directories.extend(found)
    if not directories:
        raise FileNotFoundError(
            f"no directory containing {REQUIRED_FILE} was found under {sources}"
        )

    described = describe_runs(directories)
    signatures = sorted(described["fold_signature"].unique())
    problems: list[str] = []
    if len(signatures) > 1:
        grouped = {
            signature: sorted(
                described.loc[described["fold_signature"] == signature, "run_id"]
            )
            for signature in signatures
        }
        problems.append(
            f"{len(signatures)} fold signatures among these runs: {grouped}"
        )
    for column in ("sklearn", "numpy", "pandas"):
        versions = sorted(described[column].unique())
        if len(versions) > 1:
            problems.append(f"{column} differs across runs: {versions}")

    duplicates = [
        run_id for run_id, count in Counter(described["run_id"]).items() if count > 1
    ]
    if duplicates:
        problems.append(
            f"the same run id appears in more than one source: {duplicates}. "
            "One would overwrite the other."
        )

    if verbose:
        print(f"  found {len(directories)} run(s) in {len(list(sources))} source(s)")
        print(f"  fold signature(s): {', '.join(signatures)}")
        print(f"  {int(described['has_external'].sum())} carry an external leg, "
              f"{int(described['canonical_image'].sum())} were made on the "
              "canonical image")
        for problem in problems:
            print(f"  PROBLEM: {problem}")
    if problems and strict:
        raise ValueError(
            "refusing to collect these runs into one tree:\n  - "
            + "\n  - ".join(problems)
            + "\n  Pass strict=False to collect anyway; the tables built from "
            "the result will not be a single comparison."
        )

    copied = []
    for _, run in described.iterrows():
        target = destination / run["feature_set"] / run["run_id"]
        if target.exists() and not overwrite:
            if verbose:
                print(f"  skipping {run['run_id']}: {target} exists "
                      "(pass overwrite=True to replace it)")
            continue
        target.mkdir(parents=True, exist_ok=True)
        source_directory = Path(run["source"])
        for name in RUN_FILES:
            candidate = source_directory / name
            if candidate.is_file():
                shutil.copy2(candidate, target / name)
                copied.append(f"{run['feature_set']}/{run['run_id']}/{name}")
    if verbose:
        print(f"  copied {len(copied)} file(s) into {destination}")

    manifest = {
        "destination": str(destination),
        "sources": [str(source) for source in sources],
        "runs": len(described),
        "fold_signatures": signatures,
        "problems": problems,
        "single_comparison": not problems,
        "files": copied,
    }
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "collection_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8"
    )
    described.to_csv(destination / "collected_runs.csv", index=False)
    return described


def missing_runs(described: pd.DataFrame, expected_models, expected_sets) -> pd.DataFrame:
    """Which (feature set, classifier) pairs have not been run yet.

    With one notebook per comparison it is easy to finish three of four and
    tabulate what is there. This names the gap instead.
    """
    present = set(zip(described["feature_set"], described["model_type"]))
    rows = [
        {"feature_set": feature_set, "model_type": model_type,
         "present": (feature_set, model_type) in present}
        for feature_set in expected_sets
        for model_type in expected_models
    ]
    frame = pd.DataFrame(rows)
    return frame.loc[~frame["present"]].drop(columns="present").reset_index(drop=True)
