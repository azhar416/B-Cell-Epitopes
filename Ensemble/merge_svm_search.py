"""Assemble FS4_svm_search.ipynb's eight separate runs into one as-published run.

The eight-candidate search for `svm / perbandingan_4` is 11-12 hours, longer
than one Kaggle session, so `FS4_svm_search.ipynb` runs each candidate as its
own single-candidate run, split over several sessions. Somebody then has to
apply the selection rule across the eight and write the artifact the study's
tables read. The notebook does that itself when one session can see all eight;
this module does it from the downloaded session outputs, so sessions run in
parallel do not need one more session just to merge.

**No model is fitted here.** Each candidate's report already carries the five
fold scores of its own candidate, which is exactly what the selection needs,
and every session scored the external leg for its own candidate, so the
winner's leg is already in the output that holds it. The other candidates'
external figures go into the candidate table beside the internal means; they
are reported and never used to choose. The merge is bookkeeping, which is why it is safe to
run locally on an image whose scikit-learn would not reproduce the folds.

It refuses rather than guesses. A candidate that is missing, a report scored on
a different fold assignment or under a different protocol, a report that is
itself already a merge, or a winner with no external leg: each stops the merge
and says which one it was.

Run from the repository root:

    python -m Ensemble.merge_svm_search Downloads/s1 Downloads/s2 Downloads/s3

It writes `<arm>/<feature_set>/<run_id>/` -- by default the FS-4 arm, so the
merged run replaces that arm's untuned as-published row. The untuned row is not
lost: it is candidate 0 of the search and stays in the session output it
came from.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from Ensemble.CFG import REFERENCE_MODELS, CFG
from Ensemble.model import apply_overrides, tuning_candidates

#: The pairing this search is about. FS-4's own paper reports an SVM, which is
#: why that is the estimator given the search.
FEATURE_SET = "perbandingan_4"
MODEL_TYPE = "svm"

#: The fold assignment every recorded run of this study used.
CANONICAL_SIGNATURE = "46e06b21c948ed68"

#: Where the FS-4 arm's runs live, relative to the repository root.
DEFAULT_DESTINATION = Path(__file__).resolve().parent / "artifacts" / "FS4" / "artifacts"

#: The fields that say which candidate a report is. The directory name is not
#: trusted for this: a downloaded Kaggle output can be nested or renamed, and
#: the resolved hyperparameters cannot be.
MODEL_FIELDS: dict[str, tuple[str, ...]] = {
    "svm": ("SVM_C", "SVM_KERNEL", "SVM_GAMMA", "SVM_DEGREE"),
}

#: What has to agree before a report may stand for one point of the search. The
#: hyperparameters identify the candidate; these are the protocol, and a run
#: under a different protocol is a different number.
PROTOCOL_FIELDS = (
    "USE_SMOTE", "SMOTE_K_NEIGHBORS", "CLASS_WEIGHT", "N_SPLITS",
    "RANDOM_STATE", "PREDICTION_THRESHOLD", "SELECTION_METRIC",
)

INTERNAL_FILES = ("internal_oof.csv", "internal_fold_metrics.csv")
EXTERNAL_FILES = (
    "external_report.json", "external_predictions.csv", "feature_weights.csv",
)


def study_base(
    feature_set: str = FEATURE_SET, model_type: str = MODEL_TYPE
) -> CFG:
    """The configuration every recorded run of this study used.

    Written out here rather than imported from the notebook, because this
    module has to be able to say what it compared a downloaded report against.
    """
    return CFG(
        DATASET_NAME="bcell",
        FEATURE_SET=feature_set,
        MODEL_TYPE=model_type,
        USE_SMOTE=True,
        SMOTE_K_NEIGHBORS=5,
        CLASS_WEIGHT=None,
        N_SPLITS=5,
        RANDOM_STATE=42,
        PREDICTION_THRESHOLD=0.5,
    )


def candidate_name(override: dict | None) -> str:
    """The name `Ensemble.train.tune` gives this candidate."""
    if override is None:
        return "defaults"
    return json.dumps(override, sort_keys=True, default=str)


def candidates(base: CFG) -> tuple[list[dict | None], dict[int, CFG]]:
    """The shared grid for this pairing, and what each candidate resolves to.

    Read from `CFG` through `tuning_candidates`, the same call the notebooks
    make, so this module cannot disagree with the grid the study ran.
    """
    overrides = tuning_candidates(base, True)
    return overrides, {
        number: apply_overrides(base, override)
        for number, override in enumerate(overrides)
    }


def identify(
    report: dict, configs: dict[int, CFG], base: CFG
) -> tuple[int | None, str]:
    """Which candidate this report is, or None with the reason it is not one."""
    fields = MODEL_FIELDS.get(base.MODEL_TYPE.lower())
    if fields is None:
        raise ValueError(
            f"no identifying hyperparameters recorded for "
            f"{base.MODEL_TYPE!r}; add them to MODEL_FIELDS."
        )
    if report.get("feature_set") != base.FEATURE_SET:
        return None, f"feature set {report.get('feature_set')!r}"
    if report.get("model_type") != base.MODEL_TYPE:
        return None, f"classifier {report.get('model_type')!r}"
    scored = report.get("selection", {}).get("comparison", [])
    if len(scored) != 1:
        return None, (
            f"{len(scored)} candidates scored, so it is a merged run rather "
            "than one point of the search"
        )
    stored = report.get("config", {})
    for field in PROTOCOL_FIELDS:
        if field not in stored:
            return None, f"its config records no {field}"
        if stored[field] != getattr(base, field):
            return None, (
                f"{field} is {stored[field]!r}, the study uses "
                f"{getattr(base, field)!r}"
            )
    # A field the report does not record is read as the default it was fitted
    # at: a run made before that field was added to CFG left the estimator's
    # own default in place, so that is what produced it. Only absence is read
    # this way -- a recorded value that disagrees is a different candidate,
    # whatever it says.
    fallback = CFG(DATASET_NAME=base.DATASET_NAME, FEATURE_SET=base.FEATURE_SET,
                   MODEL_TYPE=base.MODEL_TYPE)
    resolved = {
        field: stored[field] if field in stored else getattr(fallback, field)
        for field in fields
    }
    for number, config in configs.items():
        if all(resolved[f] == getattr(config, f) for f in fields):
            return number, ""
    settings = ", ".join(
        f"{f}={resolved[f]!r}" + ("" if f in stored else " (not recorded)")
        for f in fields
    )
    return None, f"no candidate of the grid has {settings}"


def find_candidates(
    sources, base: CFG
) -> tuple[dict[int, Path], list[tuple[Path, str]]]:
    """Scan the given trees for this search's candidate runs.

    Returns the directory found for each candidate number, and everything that
    was looked at and refused, with the reason. A downloaded Kaggle output can
    arrive wrapped in extra directories, so the search is by the report file.
    """
    _, configs = candidates(base)
    found: dict[int, Path] = {}
    refused: list[tuple[Path, str]] = []
    pattern = f"{base.FEATURE_SET}/{base.run_id}/internal_report.json"
    for source in sources:
        source = Path(source)
        if not source.is_dir():
            raise FileNotFoundError(f"not a directory: {source}")
        for path in sorted(source.rglob(pattern)):
            try:
                report = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as problem:
                refused.append((path.parent, f"unreadable: {problem}"))
                continue
            number, why = identify(report, configs, base)
            if number is None:
                refused.append((path.parent, why))
            elif number in found:
                # The same candidate in two outputs: a later session adopts
                # the earlier ones, and a leg-only re-run adds the external
                # leg to a copy. Keep the copy that carries the leg, so the
                # order of the arguments does not decide whether it is found.
                if (
                    (path.parent / "external_report.json").is_file()
                    and not (found[number] / "external_report.json").is_file()
                ):
                    refused.append(
                        (found[number], f"candidate {number} is also at "
                                        f"{path.parent}, which carries the "
                                        "external leg")
                    )
                    found[number] = path.parent
                else:
                    refused.append(
                        (path.parent, f"candidate {number} was already found "
                                      f"at {found[number]}")
                    )
            else:
                found[number] = path.parent
    return found, refused


def comparison(found: dict[int, Path], overrides) -> list[dict]:
    """The eight-candidate comparison block, built from the eight reports.

    Every score here is the score the run it is attributed to produced. Only
    the candidate's name and its index are filled in, because a
    single-candidate run has no way to know which point of the grid it was.
    """
    rows = []
    for number in sorted(found):
        report = json.loads(
            (found[number] / "internal_report.json").read_text(encoding="utf-8")
        )
        entry = dict(report["selection"]["comparison"][0])
        entry["name"] = candidate_name(overrides[number])
        entry["complexity"] = number
        rows.append(entry)
    return rows


def select(rows: list[dict]) -> dict:
    """The study's rule: highest mean fold score, ties to the simplest.

    Identical to `Ensemble.train.select_highest_mean`, which orders on
    `(-mean, complexity)`.
    """
    return min(rows, key=lambda row: (-row["mean"], row["complexity"]))


def external_score(directory: Path) -> float:
    """The external ROC AUC a candidate's own leg scored, or NaN if none."""
    path = Path(directory) / "external_report.json"
    if not path.is_file():
        return float("nan")
    return float(json.loads(path.read_text(encoding="utf-8"))["metrics"]["roc_auc"])


def candidate_table(rows: list[dict], found: dict[int, Path]) -> pd.DataFrame:
    """The eight candidates side by side, highest mean first.

    `external_roc_auc` is each candidate's own external leg, NaN where it was
    never scored. It is reported beside the internal mean and never read by
    the selection.
    """
    chosen = select(rows)
    table = pd.DataFrame([
        {
            "candidate": row["complexity"],
            "settings": row["name"],
            "mean_roc_auc": row["mean"],
            "std_roc_auc": row["std"],
            "se_roc_auc": row["se"],
            "external_roc_auc": external_score(found[row["complexity"]]),
            "selected": row["complexity"] == chosen["complexity"],
            "directory": str(found[row["complexity"]]),
        }
        for row in rows
    ])
    return table.sort_values(
        ["mean_roc_auc", "candidate"], ascending=[False, True]
    ).reset_index(drop=True)


def merge(
    sources,
    destination: str | Path = DEFAULT_DESTINATION,
    *,
    base: CFG | None = None,
    signature: str | None = CANONICAL_SIGNATURE,
    verbose: bool = True,
) -> dict:
    """Write the merged as-published run from the downloaded session outputs.

    `signature` is the fold assignment the runs must have been scored on. The
    eight must agree with each other in any case; passing None only drops the
    check against a specific expected value.
    """
    base = study_base() if base is None else base
    expected = REFERENCE_MODELS.get(base.FEATURE_SET)
    if expected is not None and expected != base.MODEL_TYPE:
        raise ValueError(
            f"{base.FEATURE_SET} is recorded as published with {expected!r}, "
            f"not {base.MODEL_TYPE!r}. Filing a search over another estimator "
            "as as-published would attribute to that paper a model it never "
            "reported."
        )

    overrides, configs = candidates(base)
    found, refused = find_candidates(sources, base)
    if verbose:
        for directory, why in refused:
            print(f"  skipped {directory}: {why}")
        for number in sorted(found):
            print(f"  candidate {number} <- {found[number]}")

    missing = [n for n in range(len(overrides)) if n not in found]
    if missing:
        raise ValueError(
            f"candidates {missing} were not found in {[str(s) for s in sources]}. "
            "The merge needs all "
            f"{len(overrides)}: the selection is a maximum over the grid, and "
            "a maximum over part of it is a different number. Run the missing "
            "candidates in FS4_svm_search.ipynb first."
        )

    reports = {
        number: json.loads(
            (directory / "internal_report.json").read_text(encoding="utf-8")
        )
        for number, directory in found.items()
    }
    signatures = sorted({report["fold_signature"] for report in reports.values()})
    if len(signatures) != 1:
        raise ValueError(
            f"the candidates were scored on {len(signatures)} different fold "
            f"assignments {signatures}, so their means are not comparable."
        )
    if signature is not None and signatures[0] != signature:
        raise ValueError(
            f"the candidates were scored on fold signature {signatures[0]}, "
            f"not the canonical {signature}. A run on another split cannot be "
            "compared with the rest of the study."
        )

    rows = comparison(found, overrides)
    chosen = select(rows)
    winner = int(chosen["complexity"])
    table = candidate_table(rows, found)

    # The winner's own report, with its one-candidate selection block replaced
    # by the real eight-candidate comparison, so the artifact says what it was
    # selected over. The `search` block records that the eight were run
    # separately and names the directories they came from.
    merged = json.loads(json.dumps(reports[winner]))
    total = sum(float(reports[n].get("seconds") or 0.0) for n in sorted(reports))
    merged["selected_override"] = overrides[winner]
    merged["selection"] = {
        "metric": merged["selection"]["metric"],
        "rule": "highest mean fold score; ties to the simplest candidate",
        "chosen": chosen["name"],
        "chosen_mean": chosen["mean"],
        "best_mean_candidate": chosen["name"],
        "best_mean": chosen["mean"],
        "comparison": rows,
    }
    merged["seconds"] = round(total, 1)
    merged["search"] = {
        "assembled_by": "Ensemble/merge_svm_search.py",
        "why": (
            "The eight-candidate search for this pairing is about 11-12 hours, "
            "longer than one Kaggle session, and run_both writes nothing until "
            "the last candidate finishes. Each candidate was therefore run as "
            "its own single-candidate run, and the eight were merged here "
            "under the study's selection rule. Every fold score in "
            "selection.comparison is the score its own run produced, and no "
            "model was fitted by the merge."
        ),
        "candidates": len(overrides),
        "selected_candidate": winner,
        "candidate_directories": {
            str(n): str(found[n]) for n in sorted(found)
        },
        "candidate_seconds": {
            str(n): reports[n].get("seconds") for n in sorted(reports)
        },
        "total_search_seconds": round(total, 1),
    }

    run_directory = Path(destination) / base.FEATURE_SET / base.run_id
    previous = run_directory / "internal_report.json"
    if verbose and previous.is_file():
        before = json.loads(previous.read_text(encoding="utf-8"))
        print(
            f"  replacing the run already at {run_directory}: "
            f"{len(before['selection']['comparison'])} candidate(s), "
            f"{before['internal']['mean_roc_auc']:.4f}"
        )

    # The winner's external leg has to come from the session that scored it. There
    # is no fallback here on purpose: fitting it would need the canonical
    # image, and this module is meant to run anywhere.
    winner_external = found[winner] / "external_report.json"
    if not winner_external.is_file():
        raise ValueError(
            f"candidate {winner} won the search but carries no "
            "external_report.json, so the external leg has never been scored "
            "at those settings. Fitting it needs the canonical image: run "
            f"FS4_svm_search.ipynb with CANDIDATE = {winner} and the output "
            "that holds it attached, which fits that one leg and nothing "
            "else, then pass that session's output here as well."
        )

    run_directory.mkdir(parents=True, exist_ok=True)
    (run_directory / "internal_report.json").write_text(
        json.dumps(merged, indent=2, default=str) + "\n", encoding="utf-8"
    )
    copied = ["internal_report.json"]
    for name in INTERNAL_FILES + EXTERNAL_FILES:
        source = found[winner] / name
        if source.is_file():
            shutil.copy2(source, run_directory / name)
            copied.append(name)
    table.to_csv(run_directory / "search_candidates.csv", index=False)
    (run_directory / "search_selection.json").write_text(
        json.dumps(
            {
                "selected_candidate": winner,
                "name": chosen["name"],
                "override": overrides[winner],
                "settings": {
                    field: getattr(configs[winner], field)
                    for field in MODEL_FIELDS[base.MODEL_TYPE.lower()]
                },
                "fold_signature": signatures[0],
                "assembled_by": "Ensemble/merge_svm_search.py",
            },
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )

    external = json.loads(winner_external.read_text(encoding="utf-8"))
    summary = {
        "run_directory": run_directory,
        "selected_candidate": winner,
        "selected": chosen["name"],
        "internal_mean_roc_auc": chosen["mean"],
        "defaults_mean_roc_auc": rows[0]["mean"],
        "search_gain": chosen["mean"] - rows[0]["mean"],
        "external_roc_auc": external["metrics"]["roc_auc"],
        "fold_signature": signatures[0],
        "candidates": len(overrides),
        "files": copied,
        "table": table,
    }
    if verbose:
        print()
        print(table.drop(columns="directory").to_string(
            index=False, float_format=lambda value: f"{value:.4f}"
        ))
        print()
        print(f"selected candidate {winner}: {chosen['name']}")
        print(f"  internal {chosen['mean']:.4f} +/- {chosen['std']:.4f}")
        print(f"  candidate 0 (defaults, the untuned as-published row) "
              f"{rows[0]['mean']:.4f}")
        print(f"  the search is worth {summary['search_gain']:+.4f} on the "
              "internal mean")
        print(f"  external {summary['external_roc_auc']:.4f}, taken from "
              f"candidate {winner}'s own run")
        print()
        print(f"wrote {run_directory}")
        for name in copied + ["search_candidates.csv", "search_selection.json"]:
            print(f"  {name}")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Merge FS4_svm_search.ipynb's eight candidate runs into one "
            "as-published run. Fits nothing."
        )
    )
    parser.add_argument(
        "sources", nargs="+",
        help="the downloaded session outputs, in any order and however nested",
    )
    parser.add_argument(
        "--into", default=str(DEFAULT_DESTINATION),
        help=f"the arm's artifacts directory (default: {DEFAULT_DESTINATION})",
    )
    parser.add_argument(
        "--signature", default=CANONICAL_SIGNATURE,
        help="the fold signature the runs must carry; 'any' to only require "
             "that the candidates agree with each other",
    )
    arguments = parser.parse_args(argv)
    summary = merge(
        arguments.sources,
        arguments.into,
        signature=None if arguments.signature == "any" else arguments.signature,
    )
    print()
    print("Next, from the repository root:")
    print("  python -m Ensemble.hyperparameter_table")
    print("and rebuild the combined tables as README.md step 3 shows. That row")
    print(f"will then read candidates_evaluated = {summary['candidates']} like "
          "the rest of the study.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
