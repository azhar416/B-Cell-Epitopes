"""Turn a cleaned dataframe into the feature matrix a run asks for.

One entry point, `build_features`, serves the proposed arm and every published
comparison. Each published set is reconstructed from what its paper states, and
the docstring of each branch records that statement, because the reconstruction
is a claim about the paper and has to be checkable without re-reading it.

Column order is deterministic everywhere: groups appear in `ALL_GROUPS` order
and the columns inside a group in a fixed order. Two matrices built from the
same specification therefore line up column by column, which is what makes a
refit on one dataset usable to score another.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from Ensemble.CFG import ALL_GROUPS, GROUP_WIDTHS

#: The twenty standard residues, in the order every composition block uses.
AMINO_ACIDS = tuple("ACDEFGHIKLMNPQRSTVWY")
AMINO_ACID_INDEX = {residue: position for position, residue in enumerate(AMINO_ACIDS)}

#: The four published propensity scales, each a property of the peptide.
PROP_COLUMNS = ("chou_fasman", "emini", "kolaskar_tongaonkar", "parker")
#: Four descriptors computed from the parent protein, so every peptide of a
#: protein carries the same value. Under protein-grouped folds they identify
#: the protein rather than describe the peptide, which is why they are their own
#: group and not part of the propensity block.
PROTGLOBAL_COLUMNS = ("isoelectric_point", "aromaticity", "hydrophobicity", "stability")
#: The four FS-3 uses, which is a different subset of the same descriptors.
FS3_DESCRIPTOR_COLUMNS = ("hydrophobicity", "isoelectric_point", "emini", "parker")

PROTTRANS_PREFIX = "prott5_"

AAC_COLUMNS = tuple(f"aac_{residue}" for residue in AMINO_ACIDS)
DPC_COLUMNS = tuple(
    f"dpc_{first}{second}" for first in AMINO_ACIDS for second in AMINO_ACIDS
)
FLANK_COLUMNS = (
    tuple(f"flank_left_{residue}" for residue in AMINO_ACIDS)
    + tuple(f"flank_right_{residue}" for residue in AMINO_ACIDS)
    + ("flank_left_available", "flank_right_available")
)


def normalize_sequence(value, row_label=None) -> str:
    """Upper-case, whitespace-free sequence, validated as a sequence.

    Non-standard residues (X, B, Z, U, O) are kept in the string and simply do
    not increment any composition counter, so a peptide carrying one is scored
    on the residues that are interpretable instead of being dropped.
    """
    where = "" if row_label is None else f" (row {row_label})"
    if value is None or (isinstance(value, float) and np.isnan(value)):
        raise ValueError(f"sequence is missing{where}.")
    text = str(value).strip().upper().replace(" ", "").replace("\n", "")
    if not text:
        raise ValueError(f"sequence is empty{where}.")
    if not text.isalpha():
        raise ValueError(
            f"sequence contains non-letter characters{where}: {text[:30]!r}"
        )
    return text


def _require(frame: pd.DataFrame, columns, feature_set: str) -> None:
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise ValueError(f"{feature_set} needs columns that are absent: {missing}")


def _positions(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """1-based start and end positions, validated as a usable interval."""
    start = pd.to_numeric(frame["start_position"], errors="raise")
    end = pd.to_numeric(frame["end_position"], errors="raise")
    if start.isna().any() or end.isna().any():
        raise ValueError("start_position and end_position must not be missing.")
    if not (start % 1 == 0).all() or not (end % 1 == 0).all():
        raise ValueError("start_position and end_position must be whole numbers.")
    if (start < 1).any():
        raise ValueError("positions must be 1-based; a start below 1 was found.")
    if (end < start).any():
        raise ValueError("end_position must be at least start_position.")
    return start, end


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    values = pd.to_numeric(frame[column], errors="coerce")
    if values.isna().any():
        raise ValueError(
            f"column {column!r} holds {int(values.isna().sum())} value(s) that "
            "are not numeric; the matrix would carry NaNs into the fit."
        )
    return values.astype(float)


def _peptides(frame: pd.DataFrame, column: str = "peptide_seq") -> list[str]:
    return [
        normalize_sequence(value, row_label=index)
        for index, value in frame[column].items()
    ]


def encode_protein_ids(frame: pd.DataFrame, mapping: dict[str, int] | None = None):
    """Map protein identifiers to integers, returning (codes, mapping).

    A protein absent from the mapping gets -1. That is the honest encoding for
    an external protein, and it is also why `protid` cannot work externally:
    every SARS row takes a value no tree ever split on. The group stays
    available so the failure is measured, not argued.
    """
    identifiers = frame["parent_protein_id"]
    if identifiers.isna().any():
        raise ValueError("parent_protein_id must not contain missing values.")
    identifiers = identifiers.astype(str)
    if mapping is None:
        mapping = {
            identifier: position
            for position, identifier in enumerate(sorted(identifiers.unique()))
        }
    codes = np.array(
        [mapping.get(identifier, -1) for identifier in identifiers], dtype=float
    )
    return codes, mapping


# ---------------------------------------------------------------------------
# Composition blocks
# ---------------------------------------------------------------------------
def _composition(sequences) -> np.ndarray:
    """Fraction of each standard residue, one row per sequence."""
    out = np.zeros((len(sequences), len(AMINO_ACIDS)), dtype=float)
    for row, sequence in enumerate(sequences):
        if not sequence:
            continue
        for residue in sequence:
            position = AMINO_ACID_INDEX.get(residue)
            if position is not None:
                out[row, position] += 1.0
        out[row] /= len(sequence)
    return out


def _dipeptide_composition(sequences) -> np.ndarray:
    """Fraction of each ordered residue pair, one row per sequence.

    Normalised by the number of pairs the sequence contains, not by its length,
    so a 9-mer and a 20-mer are on the same footing. A sequence shorter than two
    residues contributes a row of zeros rather than raising, because its length
    is already carried by the `len` group.
    """
    width = len(AMINO_ACIDS)
    out = np.zeros((len(sequences), width * width), dtype=float)
    for row, sequence in enumerate(sequences):
        pairs = len(sequence) - 1
        if pairs < 1:
            continue
        for position in range(pairs):
            first = AMINO_ACID_INDEX.get(sequence[position])
            second = AMINO_ACID_INDEX.get(sequence[position + 1])
            if first is not None and second is not None:
                out[row, first * width + second] += 1.0
        out[row] /= pairs
    return out


def _flank_composition(frame: pd.DataFrame, peptides, window: int) -> np.ndarray:
    """Composition of the residues flanking the peptide, each side separately.

    The two availability flags say whether a full window existed on that side.
    A peptide at the very start of a protein has no left context, and a model
    that is not told so would read an all-zero composition as a real one.
    """
    _require(frame, ("protein_seq",), "the flank group")
    start, _ = _positions(frame)
    proteins = [
        normalize_sequence(value, row_label=index)
        for index, value in frame["protein_seq"].items()
    ]
    left_sequences, right_sequences = [], []
    availability = np.zeros((len(peptides), 2), dtype=float)
    start_values = start.to_numpy(dtype=int)
    for row, (protein, peptide) in enumerate(zip(proteins, peptides)):
        begin = start_values[row] - 1
        finish = begin + len(peptide)
        left = protein[max(0, begin - window):begin]
        right = protein[finish:finish + window]
        left_sequences.append(left)
        right_sequences.append(right)
        availability[row, 0] = 1.0 if len(left) == window else 0.0
        availability[row, 1] = 1.0 if len(right) == window else 0.0
    return np.hstack(
        [_composition(left_sequences), _composition(right_sequences), availability]
    )


def prottrans_columns(frame: pd.DataFrame) -> tuple[str, ...]:
    """The embedding columns of a frame, ordered by their numeric suffix."""
    indexed = []
    for column in frame.columns:
        if not isinstance(column, str) or not column.startswith(PROTTRANS_PREFIX):
            continue
        suffix = column[len(PROTTRANS_PREFIX):]
        if suffix.isdigit():
            indexed.append((int(suffix), column))
    return tuple(column for _, column in sorted(indexed))


# ---------------------------------------------------------------------------
# The published comparisons
# ---------------------------------------------------------------------------
def _build_fs1(frame: pd.DataFrame, peptide_level_only: bool) -> pd.DataFrame:
    """Cihan et al. 2022.

    The paper engineers its two datasets differently. For B-cell it removes
    only the categorical columns and states that "Position, protein length, and
    peptide length variables were added", and its Table 2 shows the four
    protein descriptors varying across the proteins -- so the published B-cell
    profile keeps them, giving eleven columns. For SARS-CoV it drops
    protein_length and the four descriptors because "all peptides in the
    SARS-CoV dataset were identified from the same protein sequence", which
    makes them constant.

    `perbandingan_1` is the eleven-column profile as published for B-cell.
    `perbandingan_1b` is the six peptide-level columns, which is the paper's
    own SARS-CoV engineering applied consistently to both datasets. Both drop
    the protein identifier and both replace start/end with
    position = (end - start) + 1, which the paper states for each dataset.
    """
    needed = {"peptide_seq", "start_position", "end_position", *PROP_COLUMNS}
    if not peptide_level_only:
        needed |= {*PROTGLOBAL_COLUMNS, "protein_seq"}
    _require(frame, needed, "FS-1")
    peptides = _peptides(frame)
    start, end = _positions(frame)

    features = pd.DataFrame(
        {
            "peptide_length": [float(len(sequence)) for sequence in peptides],
            # Equals peptide_length on this data, where the recorded coordinates
            # span the peptide exactly. Kept because the paper lists both.
            "position": (end - start + 1).astype(float),
        },
        index=frame.index,
    )
    for column in PROP_COLUMNS:
        features[column] = _numeric(frame, column)
    if not peptide_level_only:
        for column in PROTGLOBAL_COLUMNS:
            features[column] = _numeric(frame, column)
        features["protein_length"] = [
            float(len(normalize_sequence(value))) for value in frame["protein_seq"]
        ]
    return features


def _build_fs2(frame: pd.DataFrame) -> pd.DataFrame:
    """Jain et al. 2021: peptide length plus all eight descriptors.

    Peptide length follows the paper's position formula, (end - start) + 1,
    rather than the length of the sequence string. The two agree on this data;
    the formula is used because that is what the paper specifies.
    """
    _require(
        frame,
        {"peptide_seq", "start_position", "end_position", *PROP_COLUMNS,
         *PROTGLOBAL_COLUMNS},
        "FS-2",
    )
    _peptides(frame)  # validate the sequences even though length comes from positions
    start, end = _positions(frame)
    features = pd.DataFrame(
        {"peptide_length": (end - start + 1).astype(float)}, index=frame.index
    )
    for column in PROP_COLUMNS + PROTGLOBAL_COLUMNS:
        features[column] = _numeric(frame, column)
    return features


def _build_fs3(
    frame: pd.DataFrame, protein_id_mapping: dict[str, int] | None
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Gurcan et al. 2025: nine columns, including the protein identifier.

    The identifier is part of the published profile, so it is reconstructed
    faithfully. It is also the reason this set cannot transfer: on an external
    protein every row encodes to -1, a value no model saw in training. That is
    reported with the result rather than corrected here.
    """
    _require(
        frame,
        {"peptide_seq", "parent_protein_id", "protein_seq", "start_position",
         "end_position", *FS3_DESCRIPTOR_COLUMNS},
        "FS-3",
    )
    peptides = _peptides(frame)
    start, end = _positions(frame)
    codes, mapping = encode_protein_ids(frame, protein_id_mapping)
    features = pd.DataFrame(
        {
            "parent_protein_id": codes,
            "peptide_seq_length": [float(len(sequence)) for sequence in peptides],
            "hydrophobicity": _numeric(frame, "hydrophobicity"),
            "isoelectric_point": _numeric(frame, "isoelectric_point"),
            "emini": _numeric(frame, "emini"),
            "parker": _numeric(frame, "parker"),
            "end_position": end.astype(float),
            "start_position": start.astype(float),
            "protein_seq_length": [
                float(len(normalize_sequence(value))) for value in frame["protein_seq"]
            ],
        },
        index=frame.index,
    )
    return features, mapping


def _build_fs4(frame: pd.DataFrame) -> pd.DataFrame:
    """BLMPred 2026: the mean-pooled ProtT5 embedding of the peptide.

    Renumbered from FS-5 in the earlier study. The columns are precomputed and
    attached by `Ensemble.dataset`, read from the cache committed under
    `Ensemble/assets/perbandingan_4`, so no encoder runs here.
    """
    columns = prottrans_columns(frame)
    if not columns:
        raise ValueError(
            "FS-4 needs the prott5_* columns. Load the dataset with "
            "feature_set='perbandingan_4' so the cached embedding is attached."
        )
    features = frame.loc[:, list(columns)].apply(
        pd.to_numeric, errors="coerce"
    ).astype(float)
    if features.isna().to_numpy().any():
        raise ValueError(
            "the attached embedding holds missing values, so the rows and the "
            "cache are not aligned."
        )
    return features


# ---------------------------------------------------------------------------
# The proposed arm
# ---------------------------------------------------------------------------
def _build_proposed(
    frame: pd.DataFrame,
    groups,
    flank_window: int,
    protein_id_mapping: dict[str, int] | None,
) -> tuple[pd.DataFrame, dict[str, int] | None]:
    """The requested groups, in canonical order, and nothing else.

    Only the named groups are built. There is no path by which an unnamed group
    reaches the matrix, which is the property the earlier nine-boolean
    configuration could not guarantee.
    """
    ordered = tuple(group for group in ALL_GROUPS if group in set(groups))
    unknown = sorted(set(groups) - set(ALL_GROUPS))
    if unknown:
        raise ValueError(f"unknown feature groups: {unknown}")
    if not ordered:
        raise ValueError("the proposed arm needs at least one feature group.")

    peptides = _peptides(frame)
    blocks: list[pd.DataFrame] = []
    mapping = protein_id_mapping

    for group in ordered:
        if group == "aac":
            blocks.append(
                pd.DataFrame(
                    _composition(peptides), columns=list(AAC_COLUMNS), index=frame.index
                )
            )
        elif group == "dpc":
            blocks.append(
                pd.DataFrame(
                    _dipeptide_composition(peptides),
                    columns=list(DPC_COLUMNS),
                    index=frame.index,
                )
            )
        elif group == "prop":
            _require(frame, PROP_COLUMNS, "the prop group")
            blocks.append(
                pd.DataFrame(
                    {column: _numeric(frame, column) for column in PROP_COLUMNS},
                    index=frame.index,
                )
            )
        elif group == "flank":
            blocks.append(
                pd.DataFrame(
                    _flank_composition(frame, peptides, flank_window),
                    columns=list(FLANK_COLUMNS),
                    index=frame.index,
                )
            )
        elif group == "len":
            blocks.append(
                pd.DataFrame(
                    {"peptide_length": [float(len(s)) for s in peptides]},
                    index=frame.index,
                )
            )
        elif group == "protglobal":
            _require(frame, PROTGLOBAL_COLUMNS, "the protglobal group")
            blocks.append(
                pd.DataFrame(
                    {column: _numeric(frame, column) for column in PROTGLOBAL_COLUMNS},
                    index=frame.index,
                )
            )
        elif group == "protlen":
            _require(frame, ("protein_seq",), "the protlen group")
            blocks.append(
                pd.DataFrame(
                    {
                        "protein_length": [
                            float(len(normalize_sequence(value)))
                            for value in frame["protein_seq"]
                        ]
                    },
                    index=frame.index,
                )
            )
        elif group == "pos":
            start, end = _positions(frame)
            blocks.append(
                pd.DataFrame(
                    {
                        "start_position": start.astype(float),
                        "end_position": end.astype(float),
                    },
                    index=frame.index,
                )
            )
        else:  # protid
            codes, mapping = encode_protein_ids(frame, mapping)
            blocks.append(
                pd.DataFrame({"parent_protein_id": codes}, index=frame.index)
            )

    features = pd.concat(blocks, axis=1)
    expected = sum(GROUP_WIDTHS[group] for group in ordered)
    if features.shape[1] != expected:
        raise RuntimeError(
            f"groups {ordered} should give {expected} columns but gave "
            f"{features.shape[1]}; a column name collided."
        )
    return features, mapping


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def build_features(
    frame: pd.DataFrame,
    feature_set: str = "proposed",
    groups=(),
    *,
    flank_window: int = 3,
    protein_id_mapping: dict[str, int] | None = None,
    return_mapping: bool = False,
):
    """The feature matrix this specification describes.

    `protein_id_mapping` must be passed when building an external matrix, so
    that a protein identifier encodes to the same integer it did in training --
    or to -1 if it was never seen, which is the honest answer.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame.")
    if frame.empty:
        raise ValueError("frame holds no rows.")

    mapping = protein_id_mapping
    if feature_set in ("perbandingan_1", "perbandingan_1b"):
        features = _build_fs1(frame, feature_set == "perbandingan_1b")
    elif feature_set == "perbandingan_2":
        features = _build_fs2(frame)
    elif feature_set == "perbandingan_3":
        features, mapping = _build_fs3(frame, mapping)
    elif feature_set == "perbandingan_4":
        features = _build_fs4(frame)
    elif feature_set == "proposed":
        features, mapping = _build_proposed(frame, groups, flank_window, mapping)
    else:
        raise ValueError(
            f"unknown feature_set {feature_set!r}; FS-4 is the ProtT5 set "
            "(the earlier study's perbandingan_5) and Liu et al. 2024 is not "
            "part of this study."
        )

    if features.isna().to_numpy().any():
        raise ValueError(
            f"{feature_set} produced missing values, which no model here accepts."
        )
    if len(features) != len(frame):
        raise RuntimeError(
            f"{feature_set} returned {len(features)} rows for {len(frame)} input "
            "rows; the matrix and the labels would not line up."
        )
    return (features, mapping) if return_mapping else features


def features_for(config, frame: pd.DataFrame, **kwargs):
    """`build_features` driven by a CFG, so a run cannot disagree with itself."""
    return build_features(
        frame,
        feature_set=config.FEATURE_SET,
        groups=config.active_groups,
        flank_window=config.FLANK_WINDOW,
        **kwargs,
    )


def constant_within_group(features: pd.DataFrame, groups) -> tuple[str, ...]:
    """Columns that never vary inside a group, so they rank nothing within it.

    A column like this can only move whole proteins relative to each other.
    Pooled ROC-AUC rewards that; ranking peptides inside one protein, which is
    the deployment task, does not.
    """
    if features.shape[1] == 0:
        return ()
    distinct = features.groupby(np.asarray(groups), sort=False).nunique().max()
    return tuple(column for column in features.columns if distinct[column] == 1)
