"""Render the published-hyperparameter runs as arms `combine_results` can read.

A published set whose paper also states its hyperparameters gets a second run:
that paper's classifier, configured as the paper configured it, scored under
both protocols. Those runs arrive in their own directories, because they carry
the same `run_id` as the shared-grid run and would otherwise overwrite it.

This module turns them into the arm layout the rest of the pipeline expects,
under a feature-set label with a code of its own -- `FS-3ref` beside `FS-3` --
so that a lookup can never match the two and report one as the other.

Run from the `Ensemble` directory, after placing the downloaded outputs:

    python reference_hyperparameter_tables.py

It writes `artifacts/<CODE>ref/` for the grouped protocol and
`artifacts/Leak_<CODE>ref/` for the ungrouped one, then both are picked up by
`combine_results` on its next run.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from Ensemble.summary_table import external_table, internal_table, load_runs

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"

#: Where each notebook leaves its output, relative to an arm's directory.
GROUPED_SOURCE = "artifacts_published_hyperparameters"
#: The leaky companion writes one summary CSV rather than an arm layout, so it
#: is read from wherever it was filed.
HOLDOUT_SOURCE = "FS3_extra_trees_holdout.csv"
HOLDOUT_ROW = "published hyperparameters"

SUFFIX = "ref"


def _relabel(label: str) -> str:
    """'FS-3 (Gurcan et al. 2025)' -> 'FS-3ref (Gurcan et al. 2025, ...)'."""
    code, _, rest = str(label).partition(" (")
    citation = rest.rstrip(")").strip()
    tail = f"{citation}, published hyperparameters" if citation else (
        "published hyperparameters"
    )
    return f"{code}{SUFFIX} ({tail})"


def grouped(verbose: bool = True) -> list[Path]:
    """One arm directory per published-hyperparameter run under grouped CV."""
    written = []
    for source in sorted(ARTIFACTS.glob(f"*/{GROUPED_SOURCE}")):
        runs = load_runs(source, verbose=False)
        if runs.empty:
            continue
        internal, external = internal_table(runs), external_table(runs)
        label = _relabel(internal["Feature Set"].iloc[0])
        internal["Feature Set"] = label
        external["Feature Set"] = label
        code = label.split(" ")[0]
        destination = ARTIFACTS / code.replace("-", "")
        destination.mkdir(parents=True, exist_ok=True)
        internal.to_csv(destination / "internal_table.tsv", sep="\t", index=False)
        external.to_csv(destination / "external_table.tsv", sep="\t", index=False)
        written.append(destination)
        if verbose:
            print(f"  {source.parent.name}: {len(runs)} run(s) -> {destination}")
            print(f"    {label}")
    return written


def holdout(verbose: bool = True) -> list[Path]:
    """The same runs under the ungrouped split, from the companion's CSV.

    The leaky notebook fits two configurations: the pipeline default, which
    exists only to prove the split reproduces, and the published setting.
    Only the second is carried here -- the first duplicates a run already in
    the leaky arm's own table.
    """
    written = []
    for source in sorted(ARTIFACTS.glob(f"*/{HOLDOUT_SOURCE}")):
        frame = pd.read_csv(source)
        chosen = frame.loc[frame["setting"] == HOLDOUT_ROW]
        if chosen.empty:
            if verbose:
                print(f"  {source}: no {HOLDOUT_ROW!r} row, skipped")
            continue
        record = chosen.iloc[0]

        # The label has to match the grouped side exactly, or the two
        # protocols will not line up for the same method.
        reference = sorted(ARTIFACTS.glob(f"*{SUFFIX}/internal_table.tsv"))
        if not reference:
            raise FileNotFoundError(
                "the grouped arm must be rendered first; run grouped()."
            )
        label = pd.read_csv(reference[0], sep="\t")["Feature Set"].iloc[0]
        code = label.split(" ")[0]

        columns = int(
            pd.read_csv(reference[0], sep="\t")["Columns"].iloc[0]
        )
        metrics = ("roc_auc", "pr_auc", "accuracy", "recall", "precision",
                   "f1", "mcc")
        names = ("ROC AUC", "PR AUC", "Accuracy", "Recall", "Precision",
                 "F1 Score", "MCC")
        shared = {"Feature Set": label, "Combination": "-", "Model": "ET",
                  "Columns": columns}
        internal = pd.DataFrame([{
            **shared,
            **{name: round(float(record[f"internal_{key}"]), 4)
               for key, name in zip(metrics, names)},
        }])
        external = pd.DataFrame([{
            **shared,
            **{name: round(float(record[f"external_{key}"]), 4)
               for key, name in zip(metrics, names)},
            "Note": f"split {record['split_signature']}; "
                    f"n_estimators={int(record['n_estimators'])}",
        }])
        destination = ARTIFACTS / f"Leak_{code.replace('-', '')}"
        destination.mkdir(parents=True, exist_ok=True)
        internal.to_csv(destination / "holdout_internal.csv", index=False)
        external.to_csv(destination / "holdout_external.csv", index=False)
        written.append(destination)
        if verbose:
            print(f"  {source.name} -> {destination}")
            print(f"    {label}")
    return written


def main() -> None:
    print("grouped protocol:")
    grouped_written = grouped()
    if not grouped_written:
        print(f"  nothing found; expected a */{GROUPED_SOURCE}/ directory")
    print("ungrouped protocol:")
    holdout_written = holdout()
    if not holdout_written:
        print(f"  nothing found; expected a */{HOLDOUT_SOURCE}")
    print()
    print(f"{len(grouped_written) + len(holdout_written)} arm(s) rendered. "
          "Re-run combine_results to refresh all_results.tsv and summary.tsv.")


if __name__ == "__main__":
    main()
