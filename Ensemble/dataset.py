"""Load, clean, and split the datasets.

Two things here are load-bearing for the whole study.

**The development set is cleaned once, the same way, for every feature set.**
Peptides that also occur in SARS leave the B-cell set during cleaning, not in
the external arm, so "never trained on" is true of the protocol rather than of
one arm of it. Every notebook therefore starts from the same rows in the same
order, whichever feature set it goes on to build.

**The folds are reproducible and checkable across notebooks.** The comparisons
now live in separate notebooks that may be run days apart. `fold_signature`
turns a split into a short hash so a notebook can assert it received the same
folds as the others instead of assuming it, which a single sweep never had to
worry about.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from Ensemble.CFG import EMBEDDING_FEATURE_SETS
from Ensemble.preprocess import PROTTRANS_PREFIX, normalize_sequence

DATASET_FILENAMES = {"bcell": "input_bcell.csv", "sars": "input_sars.csv"}
REQUIRED_COLUMNS = ("peptide_seq", "target", "parent_protein_id")

#: Where each dataset's cached embedding lives, relative to the asset root.
EMBEDDING_DIRECTORIES = {
    ("perbandingan_4", "bcell"): "perbandingan_4/bcell_prott5",
    ("perbandingan_4", "sars"): "perbandingan_4/sars_prott5",
}


def find_data_dir(filename: str, preferred: Path | None = None) -> Path:
    """The directory holding `filename`, preferring a known location.

    On Kaggle the dataset arrives under /kaggle/input at a path that depends on
    how it was attached, so it is searched for rather than assumed.
    """
    if preferred is not None and (Path(preferred) / filename).is_file():
        return Path(preferred)
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        found = sorted(kaggle_input.rglob(filename))
        if len(found) == 1:
            return found[0].parent
        if len(found) > 1:
            raise FileNotFoundError(
                f"{filename} occurs {len(found)} times under {kaggle_input}; "
                "pass the directory explicitly so the run is unambiguous."
            )
    raise FileNotFoundError(f"could not locate {filename}.")


def _read_and_normalise(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"dataset file not found: {path}")
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"{path.name} contains no rows.")
    missing = sorted(set(REQUIRED_COLUMNS).difference(frame.columns))
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")

    frame = frame.copy().reset_index(drop=True)
    frame["peptide_seq"] = [
        normalize_sequence(value, row_label=index)
        for index, value in frame["peptide_seq"].items()
    ]
    if frame["parent_protein_id"].isna().any():
        raise ValueError("parent_protein_id must not contain missing values.")
    labels = pd.to_numeric(frame["target"], errors="raise")
    if labels.isna().any() or not labels.isin((0, 1)).all():
        raise ValueError("target must contain only the binary labels 0 and 1.")
    frame["target"] = labels.astype("int64")
    return frame


def _clean(frame: pd.DataFrame, max_peptide_length: int) -> tuple[pd.DataFrame, dict]:
    """Drop overlength, self-contradictory and duplicated peptides.

    A peptide carrying both labels somewhere in the file is removed entirely
    rather than resolved, because there is no principled way to pick which
    label is right and keeping one would decide it silently.
    """
    report = {"input_rows": len(frame)}

    overlength = frame["peptide_seq"].str.len() > max_peptide_length
    report["removed_overlength"] = int(overlength.sum())
    frame = frame.loc[~overlength].copy()

    contradictory = frame.groupby("peptide_seq")["target"].transform("nunique") > 1
    report["removed_conflicting"] = int(contradictory.sum())
    frame = frame.loc[~contradictory].copy()

    duplicated = frame["peptide_seq"].duplicated(keep="first")
    report["removed_duplicate"] = int(duplicated.sum())
    frame = frame.loc[~duplicated].reset_index(drop=True)

    return frame, report


def _attach_embedding(
    frame: pd.DataFrame, feature_set: str, dataset_name: str, asset_dir: Path
) -> pd.DataFrame:
    """Join the cached embedding by peptide, one row to one row.

    The join is checked rather than trusted: every peptide must be found, the
    row count must not change, and the row order must be preserved, because a
    silent reorder here would misalign every label in the study.
    """
    key = (feature_set, dataset_name)
    if key not in EMBEDDING_DIRECTORIES:
        raise ValueError(
            f"no cached embedding is registered for {feature_set} / {dataset_name}."
        )
    directory = Path(asset_dir) / EMBEDDING_DIRECTORIES[key]
    if not directory.is_dir():
        raise FileNotFoundError(
            f"embedding cache not found: {directory}. FS-4 reads the committed "
            "cache; no encoder runs in this study."
        )
    vectors = np.load(directory / "embeddings.npy")
    sequences = np.load(directory / "sequences.npy", allow_pickle=True)
    if vectors.ndim != 2 or vectors.shape[0] != sequences.shape[0]:
        raise ValueError(
            f"{directory}: {vectors.shape[0]} vectors for "
            f"{sequences.shape[0]} sequences."
        )

    lookup: dict[str, int] = {}
    for position, value in enumerate(sequences):
        lookup.setdefault(normalize_sequence(value), position)
    rows = []
    unseen = []
    for peptide in frame["peptide_seq"]:
        position = lookup.get(peptide)
        if position is None:
            unseen.append(peptide)
        else:
            rows.append(position)
    if unseen:
        raise ValueError(
            f"{len(unseen)} peptide(s) are absent from the {dataset_name} "
            f"embedding cache, for example {unseen[:3]}. The cache was built "
            "for a different cleaning; rebuild it or fix max_peptide_length."
        )

    columns = [f"{PROTTRANS_PREFIX}{index}" for index in range(vectors.shape[1])]
    attached = pd.DataFrame(
        np.asarray(vectors[rows], dtype=float), columns=columns, index=frame.index
    )
    merged = pd.concat([frame, attached], axis=1)
    if len(merged) != len(frame):
        raise RuntimeError("attaching the embedding changed the row count.")
    if not merged["peptide_seq"].equals(frame["peptide_seq"]):
        raise RuntimeError("attaching the embedding reordered the rows.")
    return merged


def load_dataset(
    dataset_name: str = "bcell",
    data_dir: str | Path = "dataset",
    *,
    max_peptide_length: int = 20,
    feature_set: str = "proposed",
    asset_dir: str | Path | None = None,
    exclude_external_peptides: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """One cleaned dataset, with the embedding attached when FS-4 needs it.

    `exclude_external_peptides` removes from B-cell every peptide that also
    occurs in SARS. It defaults to True and should stay True: it is what makes
    the external evaluation an evaluation on unseen peptides.
    """
    dataset_name = dataset_name.lower()
    if dataset_name not in DATASET_FILENAMES:
        raise ValueError(
            "dataset_name must be 'bcell' or 'sars'; input_covid.csv has no labels."
        )
    if max_peptide_length < 1:
        raise ValueError("max_peptide_length must be positive.")

    data_dir = Path(data_dir)
    frame = _read_and_normalise(data_dir / DATASET_FILENAMES[dataset_name])
    frame, report = _clean(frame, max_peptide_length)

    report["removed_in_external"] = 0
    if dataset_name == "bcell" and exclude_external_peptides:
        external_path = data_dir / DATASET_FILENAMES["sars"]
        if external_path.is_file():
            external = _read_and_normalise(external_path)
            external, _ = _clean(external, max_peptide_length)
            overlap = frame["peptide_seq"].isin(set(external["peptide_seq"]))
            report["removed_in_external"] = int(overlap.sum())
            frame = frame.loc[~overlap].reset_index(drop=True)
        elif verbose:
            print(
                f"  note: {external_path.name} is absent, so the overlap with "
                "the external set could not be removed."
            )

    if frame.empty:
        raise ValueError(f"cleaning removed every row of {dataset_name}.")
    if frame["target"].nunique() != 2:
        raise ValueError(f"the cleaned {dataset_name} set has only one class.")

    if feature_set in EMBEDDING_FEATURE_SETS:
        if asset_dir is None:
            raise ValueError(
                f"feature_set={feature_set!r} needs asset_dir so the cached "
                "embedding can be found."
            )
        frame = _attach_embedding(frame, feature_set, dataset_name, Path(asset_dir))

    report["output_rows"] = len(frame)
    report["positives"] = int(frame["target"].sum())
    report["proteins"] = int(frame["parent_protein_id"].nunique())
    frame.attrs["cleaning_report"] = report
    frame.attrs["dataset_name"] = dataset_name

    if verbose:
        print(
            f"  {dataset_name}: {report['input_rows']:,} -> "
            f"{report['output_rows']:,} rows "
            f"(-{report['removed_overlength']} overlength, "
            f"-{report['removed_conflicting']} conflicting-label, "
            f"-{report['removed_duplicate']} duplicate, "
            f"-{report['removed_in_external']} also in SARS)"
        )
        print(
            f"  {report['positives']:,} positive "
            f"({report['positives'] / report['output_rows']:.4f} prevalence), "
            f"{report['proteins']:,} protein(s)"
        )
    return frame


def make_folds(
    labels,
    groups,
    dataset_name: str = "bcell",
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], str]:
    """Five stratified folds, grouped by protein except where that is moot.

    B-cell is grouped on `parent_protein_id`, so no protein appears in both the
    training and the validation side of a fold. SARS is a single protein, so
    grouping there would leave one empty fold; it falls back to plain
    stratification and the returned strategy name says so.
    """
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    groups = np.asarray(groups).reshape(-1)
    if labels.size == 0 or labels.size != groups.size:
        raise ValueError("labels and groups must be the same non-zero length.")
    if np.unique(labels).size != 2:
        raise ValueError("cross-validation needs examples of both classes.")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")

    distinct_groups = np.unique(groups).size
    if dataset_name.lower() == "sars" or distinct_groups < n_splits:
        splitter = StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state
        )
        folds = [
            (train, test) for train, test in splitter.split(np.zeros(labels.size), labels)
        ]
        strategy = f"stratified_{n_splits}_fold"
        if dataset_name.lower() != "sars":
            strategy += f"_ungrouped_only_{distinct_groups}_groups"
        return folds, strategy

    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    folds = [
        (train, test)
        for train, test in splitter.split(np.zeros(labels.size), labels, groups)
    ]
    for number, (train, test) in enumerate(folds, start=1):
        if np.unique(labels[test]).size != 2:
            raise ValueError(
                f"fold {number} holds a single class, so it cannot be scored."
            )
        if set(groups[train]) & set(groups[test]):
            raise RuntimeError(f"fold {number} shares a protein across the split.")
    return folds, f"stratified_protein_group_{n_splits}_fold"


def fold_signature(folds) -> str:
    """A short hash of a split, so separate notebooks can prove they match.

    Each comparison now runs in its own notebook. Printing this and comparing
    it against the other notebooks' value is how a difference in row order or
    library version is caught before four incomparable tables are merged.
    """
    digest = hashlib.sha256()
    for _, test_index in folds:
        digest.update(np.asarray(test_index, dtype=np.int64).tobytes())
        digest.update(b"|")
    return digest.hexdigest()[:16]


def group_index(groups) -> dict[str, np.ndarray]:
    """Row positions of each group, for per-protein scoring."""
    index: dict[str, list[int]] = {}
    for position, name in enumerate(np.asarray(groups).reshape(-1)):
        index.setdefault(str(name), []).append(position)
    return {name: np.asarray(rows) for name, rows in index.items()}


def describe_split(folds, labels, groups, strategy: str) -> str:
    """A line per run recording what the split actually was."""
    labels = np.asarray(labels).reshape(-1)
    sizes = [len(test) for _, test in folds]
    return (
        f"{strategy}: folds {sizes}, "
        f"signature {fold_signature(folds)}, "
        f"{np.unique(np.asarray(groups)).size} groups, "
        f"{labels.sum()} positives of {labels.size}"
    )


def save_cleaning_report(frame: pd.DataFrame, destination: str | Path) -> Path:
    """Write the cleaning counts beside a run's results."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(frame.attrs.get("cleaning_report", {}), indent=2) + "\n",
        encoding="utf-8",
    )
    return destination
