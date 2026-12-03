"""Assemble every arm's rendered tables into one long-format TSV.

The study produces results in three shapes that cannot share a row as they
stand. The grouped single-model arm reports `mean +/- SD` over five folds plus
a per-protein figure; the ensemble arm reports ROC-AUC only, because that is
the metric its selection and admission tests use; the holdout arm reports one
value per metric, because a single split has nothing to average. Merging them
into a wide table would mean inventing columns for the cells that do not exist.

So the combined table is long: one row per
(protocol, arm, configuration, leg, metric), with `value` and, where the arm
produced one, `sd`. Nothing is filled in, nothing is coerced, and a cell that
was never measured is simply absent rather than blank or zero.

The `protocol` column is the one that must never be dropped when reading this
file. A grouped-cv row and a holdout row for the same configuration are not two
measurements of one quantity; they are measurements of two different protocols,
and the difference between them is a result in its own right.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from Ensemble.CFG import (
    REFERENCE_HYPERPARAMETERS,
    REFERENCE_MODELS,
    reference_models_ready,
)
from Ensemble.evaluation import METRICS as _METRICS
from Ensemble.summary_table import MODEL_LABELS

#: The manuscript's metric names, as the rendered tables spell them.
METRIC_COLUMNS = (
    "ROC AUC", "PR AUC", "Accuracy", "Recall", "Precision", "F1 Score", "MCC",
)

#: The ensemble tables name their columns by metric key, not by the label the
#: rendered tables use, so the two spellings are paired here once.
KEY_TO_LABEL = dict(_METRICS)

#: `mean +/- SD`, which only the cross-validated arms produce.
_CELL = re.compile(r"^\s*(-?\d+\.?\d*)\s*\+/-\s*(-?\d+\.?\d*)\s*$")

COLUMNS = (
    "protocol", "arm", "feature_set", "configuration", "model", "columns",
    "leg", "metric", "value", "sd", "note",
)


def split_cell(cell) -> tuple[float | None, float | None]:
    """`0.6687 +/- 0.0598` -> (0.6687, 0.0598); `0.6661` -> (0.6661, None).

    Returns (None, None) for a cell that holds no number -- `n/a`, `-`, or an
    empty string -- so that an unmeasured quantity stays unmeasured instead of
    becoming a zero.
    """
    if cell is None or (isinstance(cell, float) and pd.isna(cell)):
        return None, None
    text = str(cell).strip()
    if not text or text in {"-", "n/a", "nan"}:
        return None, None
    match = _CELL.match(text)
    if match:
        return float(match.group(1)), float(match.group(2))
    try:
        return float(text), None
    except ValueError:
        return None, None


def normalise_model(model) -> str:
    """One spelling per classifier, whichever arm wrote the row.

    The cross-validated tables render `MODEL_LABELS` ("RF"); the holdout arm
    renders the raw `MODEL_TYPE` ("random_forest"). Both name the same
    estimator, and if they are not reconciled the two protocols never line up
    -- which is a silent failure, because the combined table still builds and
    simply has nothing to compare.
    """
    text = str(model).strip()
    if text in MODEL_LABELS:
        return MODEL_LABELS[text]
    return text


def normalise_combination(combination) -> str:
    """One spelling per feature combination.

    `active_groups` is canonically ordered on both sides, so the groups agree;
    only the separator differs -- " + " in the cross-validated tables, ", " in
    the holdout ones.
    """
    text = str(combination).strip()
    if not text or text == "-":
        return "-"
    parts = [part.strip() for part in re.split(r"[,+]", text) if part.strip()]
    return " + ".join(parts) if parts else "-"


def arm_of(feature_set) -> str:
    """Which arm a row belongs to, from its feature set alone.

    Derived rather than passed in, so that the same configuration carries the
    same arm under both protocols. A label that differed between them -- the
    holdout arm runs the published sets and the proposed combinations
    together -- would stop the two protocols lining up, which is the one thing
    this table exists to let you do.
    """
    return "proposed" if str(feature_set).strip().lower() == "proposed" else "published"


def _configuration(record) -> str:
    """What a row is a configuration of: its combination, else its set."""
    combination = normalise_combination(record.get("Combination", "-"))
    return combination if combination != "-" else str(record["Feature Set"])


def _rows(frame, *, protocol, arm, leg, note_column="Note"):
    """One row per metric, from a rendered internal/external table.

    `arm` is ignored when the row names its own feature set; see `arm_of`.
    """
    out = []
    for _, record in frame.iterrows():
        note = record.get(note_column, "")
        note = "" if pd.isna(note) else str(note)
        for metric in METRIC_COLUMNS:
            if metric not in record:
                continue
            value, sd = split_cell(record[metric])
            if value is None:
                continue
            out.append({
                "protocol": protocol,
                "arm": arm_of(record["Feature Set"]),
                "feature_set": record["Feature Set"],
                "configuration": _configuration(record),
                "model": normalise_model(record["Model"]),
                "columns": int(record["Columns"]),
                "leg": leg,
                "metric": metric,
                "value": value,
                "sd": sd,
                "note": note,
            })
        # The grouped arm's per-protein figure has no external counterpart and
        # no SD, so it travels as its own metric rather than a column.
        if leg == "internal" and "Per-protein ROC" in record:
            value, _ = split_cell(record["Per-protein ROC"])
            if value is not None:
                out.append({
                    "protocol": protocol, "arm": arm_of(record["Feature Set"]),
                    "feature_set": record["Feature Set"],
                    "configuration": _configuration(record),
                    "model": normalise_model(record["Model"]),
                    "columns": int(record["Columns"]),
                    "leg": leg, "metric": "Per-protein ROC",
                    "value": value, "sd": None, "note": note,
                })
    return out


def _passed(record) -> bool:
    """Whether all three checks held.

    `passes_all_three` is the current column. Artifacts written before the
    rename carry `admitted`, so both are accepted and neither is required:
    a table with neither simply reports nothing about the checks.
    """
    for column in ("passes_all_three", "admitted"):
        if column in record and not pd.isna(record[column]):
            return bool(record[column])
    return False


def _ensemble_rows(internal, external, *, protocol="grouped-cv"):
    """The ensemble arm, whose tables carry their own column names."""
    out = []
    for _, record in internal.iterrows():
        common = {
            "protocol": protocol, "arm": "ensemble",
            "feature_set": "Proposed",
            "configuration": f"{record['partition']}: {record['members']} "
                             f"({record['voting']})",
            "model": record["partition"], "columns": int(record["columns"]),
            "note": "" if _passed(record) else "did not pass all three checks",
        }
        # Every metric the selection stored. Older files carry only
        # `cell_roc_auc`, because `select_ensembles` used to compute the one
        # metric it selects on; those simply contribute fewer rows.
        for key, label in KEY_TO_LABEL.items():
            column = f"cell_{key}"
            if column not in record:
                continue
            value, sd = split_cell(record[column])
            if value is None:
                continue
            out.append({**common, "leg": "internal", "metric": label,
                        "value": value, "sd": sd})
        if "per_protein_mean" in record and not pd.isna(record["per_protein_mean"]):
            out.append({**common, "leg": "internal", "metric": "Per-protein ROC",
                        "value": float(record["per_protein_mean"]), "sd": None})

    if external is None:
        return out
    names = {f"external_{key}": label for key, label in KEY_TO_LABEL.items()}
    passed = {
        (r["partition"], r["voting"]): _passed(r)
        for _, r in internal.iterrows()
    }
    for _, record in external.iterrows():
        key = (record["partition"], record["voting"])
        note = [] if passed.get(key, False) else ["did not pass all three checks"]
        if record.get("degenerate"):
            note.append("degenerate at this threshold")
        common = {
            "protocol": protocol, "arm": "ensemble",
            "feature_set": "Proposed",
            "configuration": f"{record['partition']}: {record['members']} "
                             f"({record['voting']})",
            "model": record["partition"], "columns": int(record["columns"]),
            "note": "; ".join(note),
        }
        for column, metric in names.items():
            if column not in record:
                continue
            out.append({**common, "leg": "external", "metric": metric,
                        "value": float(record[column]), "sd": None})
    return out


def _read(path: Path):
    if not path.is_file():
        return None
    separator = "\t" if path.suffix == ".tsv" else ","
    return pd.read_csv(path, sep=separator)


def combine(root, verbose: bool = True) -> pd.DataFrame:
    """Every result under `root`, in one long frame.

    Walks the arms this study writes: one directory per comparison plus
    `proposed` for the grouped single-model runs and the ensemble, and `Leak`
    for the ungrouped holdout replication. A directory that is absent is
    skipped, so the table can be built before every arm has run.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a directory.")

    rows, sources = [], []
    for directory in sorted(p for p in root.iterdir() if p.is_dir()):
        name = directory.name
        # Any directory whose name begins with `leak` is the ungrouped
        # protocol, not only the one called exactly that. The published
        # sets and the proposed combinations share one `Leak` directory,
        # but a run added later -- a published set under its own paper's
        # hyperparameters, say -- arrives in a directory of its own, and
        # appending it to a generated table would be undone the next time
        # that table was rebuilt.
        if name.lower().startswith("leak"):
            # The arm is read per row from the feature set, not from the
            # directory: this one holds both the published sets and the
            # proposed combinations.
            protocol, arm = "holdout", None
            internal = _read(directory / "holdout_internal.csv")
            external = _read(directory / "holdout_external.csv")
        else:
            protocol = "grouped-cv"
            arm = "proposed" if name == "proposed" else "published"
            internal = _read(directory / "internal_table.tsv")
            external = _read(directory / "external_table.tsv")
        if internal is not None:
            rows += _rows(internal, protocol=protocol, arm=arm, leg="internal")
            sources.append(f"{name}/internal ({len(internal)})")
        if external is not None:
            rows += _rows(external, protocol=protocol, arm=arm, leg="external")
            sources.append(f"{name}/external ({len(external)})")

        ensemble_internal = _read(directory / "ensemble_internal.csv")
        if ensemble_internal is not None:
            rows += _ensemble_rows(
                ensemble_internal, _read(directory / "ensemble_external.csv"),
                protocol=protocol,
            )
            sources.append(f"{name}/ensemble ({len(ensemble_internal)})")

    if not rows:
        raise FileNotFoundError(
            f"no rendered result tables found under {root}. Expected "
            "internal_table.tsv, holdout_internal.csv or ensemble_internal.csv "
            "in its subdirectories."
        )
    frame = pd.DataFrame(rows, columns=list(COLUMNS))
    frame = frame.sort_values(
        ["protocol", "arm", "feature_set", "configuration", "model", "leg",
         "metric"]
    ).reset_index(drop=True)
    if verbose:
        print(f"  {len(frame):,} rows from {len(sources)} table(s)")
        for source in sources:
            print(f"    {source}")
    return frame


def write(root, destination=None, verbose: bool = True) -> Path:
    """Build the combined table and write it as a tab-separated file."""
    frame = combine(root, verbose=verbose)
    destination = Path(destination or Path(root) / "all_results.tsv")
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, sep="\t", index=False, float_format="%.6f")
    if verbose:
        print(f"  wrote {destination}")
    return destination


def _lookup(frame, *, protocol, leg, metric="ROC AUC", **keys):
    """The one row matching these keys, or None."""
    chosen = frame.loc[
        (frame["protocol"] == protocol)
        & (frame["leg"] == leg)
        & (frame["metric"] == metric)
    ]
    for column, value in keys.items():
        chosen = chosen.loc[chosen[column] == value]
    return None if chosen.empty else chosen.iloc[0]


def _cell(row) -> str:
    if row is None:
        return "-"
    if row["sd"] is None or pd.isna(row["sd"]):
        return f"{row['value']:.4f}"
    return f"{row['value']:.4f} +/- {row['sd']:.4f}"


#: How each reference classifier combines models, where it does.
#:
#: `Source` and `Type` are two different questions and collapsing them hides a
#: comparison: Jain et al. 2021's published method is itself an ensemble -- a
#: stack of gradient boosting and random forest under an XGBoost meta-learner
#: -- so the study holds two ensembles, one published and one proposed, and
#: they belong side by side.
#:
#: Note the narrower sense of the word here. A random forest is an ensemble of
#: trees, and so is XGBoost; what this column marks is a model that combines
#: several *distinct* fitted models, which is the thing the proposed arm is
#: testing.
ENSEMBLE_MODELS = {
    "stacked_ensemble": "stacking ensemble",
}

#: What each (protocol, leg) pair is called in the readable table.
VIEWS = (
    ("grouped-cv", "internal", "grouped CV, internal"),
    ("grouped-cv", "external", "grouped CV, external (SARS)"),
    ("holdout", "internal", "ungrouped 80/20, internal"),
    ("holdout", "external", "ungrouped 80/20, external (SARS)"),
)


def summary(root, verbose: bool = True) -> pd.DataFrame:
    """One row per method and view, with every metric the manuscript reports.

    `combine` keeps every measurement, which is what a supplement is for and
    what makes it unreadable. This keeps the methods the study actually
    reports -- each published method as its own paper configured it, the
    proposed arm's best single model, and the proposed ensemble -- and shows
    each of them under the four views that carry the argument: this study's
    grouped cross-validation and its external set, then the published
    protocol and *its* external set. The fourth is what makes the third
    readable: the external column barely moves between protocols, because the
    external set is a protein neither split can reach, so a large move in the
    internal column is the leak and not a harder or easier task.

    Both the single model and the ensemble are chosen on the grouped internal
    number, never on the leaky one.

    All seven metrics appear for every row that has them. A metric a run never
    produced is a dash, never a zero and never a blank that could be read as
    one.
    """
    frame = combine(root, verbose=False)
    methods = _methods(frame)
    if not methods:
        raise ValueError("no reportable method found; has any arm run?")

    rows = []
    for method in methods:
        for protocol, leg, view in VIEWS:
            cells, found = {}, False
            for metric in METRIC_COLUMNS:
                row = _lookup(
                    frame, protocol=protocol, leg=leg, metric=metric,
                    **method["keys"],
                )
                cells[metric] = _cell(row)
                found = found or row is not None
            if not found:
                continue
            rows.append({
                "Method": method["name"],
                "Source": method["source"],
                "Type": method["type"],
                "Configuration": method["configuration"],
                "Columns": method["columns"],
                "View": view,
                **cells,
                "Note": method["note"],
            })
    table = pd.DataFrame(rows)
    if verbose:
        print(f"  {table['Method'].nunique()} method(s), {len(table)} rows")
    return table


def _methods(frame) -> list[dict]:
    """The methods worth a row, in the order the manuscript reports them."""
    found = []
    for feature_set in reference_models_ready():
        model = MODEL_LABELS.get(
            REFERENCE_MODELS[feature_set], REFERENCE_MODELS[feature_set]
        )
        # Matched on the leading code, exactly. `startswith` would make FS-1
        # pick up FS-1b's rows, which is silent: the table still builds and
        # one set quietly reports another's numbers.
        code = _short(feature_set)
        published = frame.loc[
            (frame["arm"] == "published")
            & (frame["feature_set"].map(_code) == code)
        ]
        if published.empty:
            continue
        name = published["feature_set"].iloc[0]
        keys = {"feature_set": name, "model": model}
        anchor = _lookup(frame, protocol="grouped-cv", leg="internal", **keys)
        if anchor is None:
            continue
        found.append({
            "name": f"{_cite(name)} (as published)",
            "source": "published",
            "type": ENSEMBLE_MODELS.get(
                REFERENCE_MODELS[feature_set], "single model"
            ),
            "configuration": model, "columns": int(anchor["columns"]),
            "keys": keys, "note": "", "sort": float(anchor["value"]),
        })

    # A published set whose paper also states its hyperparameters gets a
    # second row, run on those settings. The first row is that paper's
    # classifier configured by this study's shared grid; this one is the
    # paper's method as the paper itself configured it. Reporting both is the
    # point: the grid row answers "do these features hold up", and this one
    # answers "does the published method hold up", and they are different
    # questions with different answers.
    #
    # The arm is found by convention -- its feature-set code is the set's own
    # code with `ref` appended, so FS-3's published-hyperparameter arm is
    # labelled FS-3ref. Keeping the codes distinct is what stops `_lookup`
    # from matching two rows and silently reporting one as the other.
    for feature_set, entry in REFERENCE_HYPERPARAMETERS.items():
        code = f"{_short(feature_set)}ref"
        variant = frame.loc[
            (frame["arm"] == "published")
            & (frame["feature_set"].map(_code) == code)
        ]
        if variant.empty:
            continue
        name = variant["feature_set"].iloc[0]
        model = MODEL_LABELS.get(
            entry["model_type"], str(entry["model_type"])
        )
        keys = {"feature_set": name, "model": model}
        anchor = _lookup(frame, protocol="grouped-cv", leg="internal", **keys)
        if anchor is None:
            continue
        settings = ", ".join(
            f"{key}={value}" for key, value in entry["override"].items()
        )
        found.append({
            "name": f"{_cite(name)} (published hyperparameters)",
            "source": "published",
            "type": ENSEMBLE_MODELS.get(
                entry["model_type"], "single model"
            ),
            "configuration": model, "columns": int(anchor["columns"]),
            "keys": keys,
            "note": f"{settings}; {entry['source']}",
            "sort": float(anchor["value"]),
        })

    proposed = frame.loc[
        (frame["arm"] == "proposed") & (frame["protocol"] == "grouped-cv")
        & (frame["leg"] == "internal") & (frame["metric"] == "ROC AUC")
    ]
    if not proposed.empty:
        best = proposed.loc[proposed["value"].idxmax()]
        found.append({
            "name": "Proposed, single model",
            "source": "proposed", "type": "single model",
            "configuration": f"{best['configuration']} / {best['model']}",
            "columns": int(best["columns"]),
            "keys": {"feature_set": best["feature_set"],
                     "configuration": best["configuration"],
                     "model": best["model"]},
            "note": f"best of {len(proposed)} configurations",
            "sort": float(best["value"]),
        })

    # Restricted to grouped CV deliberately. Without it `idxmax` below picks
    # the leaky arm, whose internal ROC is ~0.90 against ~0.67, and the
    # study's headline ensemble would be the one chosen by the inflated
    # number. The single-model block above has always had this guard.
    ensemble = frame.loc[
        (frame["arm"] == "ensemble") & (frame["protocol"] == "grouped-cv")
        & (frame["leg"] == "internal") & (frame["metric"] == "ROC AUC")
    ]
    if not ensemble.empty:
        best = ensemble.loc[ensemble["value"].idxmax()]
        found.append({
            "name": "Proposed, disjoint ensemble",
            "source": "proposed", "type": "disjoint-feature ensemble",
            "configuration": best["configuration"],
            "columns": int(best["columns"]),
            "keys": {"feature_set": best["feature_set"],
                     "configuration": best["configuration"],
                     "model": best["model"]},
            "note": best["note"] or f"best of {len(ensemble)}",
            "sort": float(best["value"]),
        })
    return sorted(found, key=lambda entry: entry["sort"], reverse=True)


def inflation(root, metric: str = "ROC AUC", verbose: bool = True) -> pd.DataFrame:
    """What the published protocol adds, per method, for one metric.

    A lower bound: the cross-validated arm was tuned over eight candidates and
    the holdout arm was not, so a matched comparison would show more.
    """
    frame = combine(root, verbose=False)
    rows = []
    for method in _methods(frame):
        grouped = _lookup(frame, protocol="grouped-cv", leg="internal",
                          metric=metric, **method["keys"])
        leak = _lookup(frame, protocol="holdout", leg="internal",
                       metric=metric, **method["keys"])
        if grouped is None or leak is None:
            continue
        rows.append({
            "Method": method["name"],
            "grouped CV": round(float(grouped["value"]), 4),
            "ungrouped 80/20": round(float(leak["value"]), 4),
            "inflation": round(float(leak["value"] - grouped["value"]), 4),
        })
    if not rows:
        raise ValueError(
            "no method ran under both protocols, so there is no inflation to "
            "report."
        )
    table = pd.DataFrame(rows).sort_values("inflation", ascending=False)
    if verbose:
        print(f"  {len(table)} method(s) ran under both protocols")
    return table.reset_index(drop=True)


def _cite(label: str) -> str:
    """'FS-1 (Cihan et al. 2022, as published...)' -> 'FS-1 Cihan 2022'."""
    code, _, rest = label.partition(" (")
    citation = rest.split(",")[0].replace(" et al.", "").strip(" )")
    return f"{code} {citation}".strip() if citation else code


def _code(label: str) -> str:
    """The feature-set code a rendered label starts with: 'FS-1b (...)' -> 'FS-1b'."""
    return str(label).split(" ")[0].strip()


def _short(feature_set: str) -> str:
    """'perbandingan_1b' -> 'FS-1b', the prefix the rendered label carries."""
    tail = feature_set.replace("perbandingan_", "")
    return f"FS-{tail}"


def write_summary(root, destination=None, verbose: bool = True) -> Path:
    """Write the readable table beside the full one."""
    table = summary(root, verbose=verbose)
    destination = Path(destination or Path(root) / "summary.tsv")
    destination.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(destination, sep="	", index=False)
    if verbose:
        print(f"  wrote {destination}")
    return destination


def wide(frame: pd.DataFrame, metric: str = "ROC AUC") -> pd.DataFrame:
    """One metric, one row per configuration, a column per protocol and leg.

    A convenience view for reading, not the file's own shape: pivoting means
    accepting blanks where an arm did not measure something, which is exactly
    what the long format exists to avoid.
    """
    chosen = frame.loc[frame["metric"] == metric]
    if chosen.empty:
        raise ValueError(f"no rows carry the metric {metric!r}.")
    table = chosen.pivot_table(
        index=["arm", "feature_set", "configuration", "model", "columns"],
        columns=["protocol", "leg"],
        values="value",
    )
    table.columns = [f"{protocol}_{leg}" for protocol, leg in table.columns]
    return table.reset_index()
