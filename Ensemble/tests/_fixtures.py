"""A small synthetic dataset with the real schema.

The tests run against this rather than the 14,323-row file, so the suite stays
fast enough to run on every change. The columns, their names and their ranges
match `dataset/input_bcell.csv`; the signal is planted, which is what lets a
test assert that a model learns something rather than only that it runs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RESIDUES = "ACDEFGHIKLMNPQRSTVWY"


def synthetic_frame(
    proteins: int = 12,
    peptides_per_protein: int = 24,
    seed: int = 7,
    positive_rate: float = 0.3,
) -> pd.DataFrame:
    """A frame with the real schema, protein structure, and a planted signal.

    The label depends on the peptide's tryptophan content and on `parker`, both
    peptide-level, so a peptide-level feature set can learn it and a
    protein-level one cannot. Several tests rest on that asymmetry.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for protein_number in range(proteins):
        protein_length = int(rng.integers(220, 700))
        protein_sequence = "".join(
            rng.choice(list(RESIDUES), size=protein_length)
        )
        # One value per protein, as the real protein-level descriptors are.
        descriptors = {
            "isoelectric_point": float(rng.uniform(4.5, 9.5)),
            "aromaticity": float(rng.uniform(0.02, 0.14)),
            "hydrophobicity": float(rng.uniform(-0.6, 0.6)),
            "stability": float(rng.uniform(20.0, 55.0)),
        }
        for _ in range(peptides_per_protein):
            length = int(rng.integers(8, 16))
            start = int(rng.integers(1, protein_length - length - 1))
            end = start + length - 1
            peptide = protein_sequence[start - 1:end]
            parker = float(rng.uniform(-6.0, 6.0))
            # Planted, peptide-level signal.
            score = peptide.count("W") * 0.8 + parker * 0.25
            probability = 1.0 / (1.0 + np.exp(-(score - 0.6)))
            target = int(rng.uniform() < probability * (positive_rate / 0.35))
            rows.append(
                {
                    "parent_protein_id": f"PROT{protein_number:03d}",
                    "protein_seq": protein_sequence,
                    "start_position": start,
                    "end_position": end,
                    "peptide_seq": peptide,
                    "chou_fasman": float(rng.uniform(0.6, 1.4)),
                    "emini": float(rng.uniform(0.1, 4.0)),
                    "kolaskar_tongaonkar": float(rng.uniform(0.85, 1.15)),
                    "parker": parker,
                    **descriptors,
                    "target": target,
                }
            )
    frame = pd.DataFrame(rows)
    # Both classes must be present in every protein for the per-protein tests.
    for protein, group in frame.groupby("parent_protein_id"):
        if group["target"].nunique() == 1:
            index = group.index[0]
            frame.loc[index, "target"] = 1 - int(frame.loc[index, "target"])
    frame.attrs["dataset_name"] = "bcell"
    return frame.reset_index(drop=True)


def external_frame(seed: int = 99, peptides: int = 60) -> pd.DataFrame:
    """A single-protein frame, as SARS is, with no peptide shared with the above.

    Being one protein is the property that matters: every protein-level column
    is constant across the whole set, so a feature set resting on one cannot
    discriminate here at all.
    """
    frame = synthetic_frame(
        proteins=1, peptides_per_protein=peptides, seed=seed
    )
    frame["parent_protein_id"] = "EXTERNAL1"
    frame.attrs["dataset_name"] = "sars"
    return frame


def disjoint_pair(seed: int = 7):
    """A development frame and an external frame sharing no peptide."""
    development = synthetic_frame(seed=seed)
    external = external_frame(seed=seed + 1000)
    shared = set(development["peptide_seq"]) & set(external["peptide_seq"])
    if shared:
        external = external.loc[
            ~external["peptide_seq"].isin(shared)
        ].reset_index(drop=True)
        external.attrs["dataset_name"] = "sars"
    return development, external
