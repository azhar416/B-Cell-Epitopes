"""The feature matrices are what every later number rests on.

These tests hold three kinds of claim. That each published set has the width
and the columns its paper specifies. That the proposed arm builds exactly the
groups it was asked for and nothing else -- the property the earlier
nine-boolean configuration could not guarantee. And that the two structural
facts the study reports are facts: protein-level columns are constant inside a
protein, and an unseen protein encodes to -1.
"""

from __future__ import annotations

import itertools
import unittest

import numpy as np
import pandas as pd

from Ensemble.CFG import ALL_GROUPS, GROUP_WIDTHS, PEPTIDE_LEVEL_GROUPS
from Ensemble.preprocess import (
    AAC_COLUMNS,
    DPC_COLUMNS,
    FLANK_COLUMNS,
    PROP_COLUMNS,
    PROTGLOBAL_COLUMNS,
    build_features,
    constant_within_group,
    encode_protein_ids,
    normalize_sequence,
)
from Ensemble.tests._fixtures import disjoint_pair, synthetic_frame


class SequenceTests(unittest.TestCase):
    def test_a_sequence_is_upper_cased_and_stripped(self):
        self.assertEqual(normalize_sequence("  aCd ef \n"), "ACDEF")

    def test_a_missing_sequence_is_refused(self):
        for value in (None, float("nan"), "", "   "):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    normalize_sequence(value)

    def test_a_sequence_with_digits_is_refused(self):
        with self.assertRaises(ValueError):
            normalize_sequence("ACD3F")

    def test_the_row_label_appears_in_the_message(self):
        with self.assertRaises(ValueError) as caught:
            normalize_sequence("", row_label=41)
        self.assertIn("41", str(caught.exception))


class PublishedFeatureSetTests(unittest.TestCase):
    """Each reconstruction must match what its paper specifies."""

    WIDTHS = {
        "perbandingan_1": 11,
        "perbandingan_1b": 6,
        "perbandingan_2": 9,
        "perbandingan_3": 9,
    }

    def setUp(self):
        self.frame = synthetic_frame()

    def test_each_set_has_its_published_width(self):
        for name, width in self.WIDTHS.items():
            with self.subTest(feature_set=name):
                self.assertEqual(build_features(self.frame, name).shape[1], width)

    def test_fs1_keeps_the_protein_block_and_fs1b_drops_it(self):
        full = build_features(self.frame, "perbandingan_1")
        peptide_only = build_features(self.frame, "perbandingan_1b")
        for column in PROTGLOBAL_COLUMNS + ("protein_length",):
            self.assertIn(column, full.columns)
            self.assertNotIn(column, peptide_only.columns)

    def test_both_fs1_variants_drop_the_protein_identifier(self):
        for name in ("perbandingan_1", "perbandingan_1b"):
            with self.subTest(feature_set=name):
                self.assertNotIn(
                    "parent_protein_id", build_features(self.frame, name).columns
                )

    def test_fs1_replaces_start_and_end_with_position(self):
        built = build_features(self.frame, "perbandingan_1")
        self.assertIn("position", built.columns)
        self.assertNotIn("start_position", built.columns)
        self.assertNotIn("end_position", built.columns)
        expected = (
            self.frame["end_position"] - self.frame["start_position"] + 1
        ).astype(float)
        pd.testing.assert_series_equal(
            built["position"], expected, check_names=False
        )

    def test_fs2_carries_peptide_length_and_all_eight_descriptors(self):
        built = build_features(self.frame, "perbandingan_2")
        self.assertEqual(
            list(built.columns),
            ["peptide_length", *PROP_COLUMNS, *PROTGLOBAL_COLUMNS],
        )

    def test_fs3_keeps_the_protein_identifier_as_published(self):
        built = build_features(self.frame, "perbandingan_3")
        self.assertIn("parent_protein_id", built.columns)
        self.assertIn("start_position", built.columns)
        self.assertIn("end_position", built.columns)

    def test_a_missing_column_is_named_rather_than_filled(self):
        short = self.frame.drop(columns=["parker"])
        with self.assertRaises(ValueError) as caught:
            build_features(short, "perbandingan_2")
        self.assertIn("parker", str(caught.exception))

    def test_fs4_without_the_embedding_says_what_to_do(self):
        with self.assertRaises(ValueError) as caught:
            build_features(self.frame, "perbandingan_4")
        self.assertIn("perbandingan_4", str(caught.exception))

    def test_the_old_fs5_name_is_refused_with_an_explanation(self):
        """FS-5 was renumbered to FS-4; Liu et al. 2024 left the study."""
        with self.assertRaises(ValueError) as caught:
            build_features(self.frame, "perbandingan_5")
        message = str(caught.exception)
        self.assertIn("FS-4", message)
        self.assertIn("Liu", message)

    def test_no_set_produces_missing_values(self):
        for name in self.WIDTHS:
            with self.subTest(feature_set=name):
                built = build_features(self.frame, name)
                self.assertFalse(built.isna().to_numpy().any())


class ProposedArmTests(unittest.TestCase):
    def setUp(self):
        self.frame = synthetic_frame()

    def test_every_group_has_its_declared_width(self):
        for group in ALL_GROUPS:
            with self.subTest(group=group):
                built = build_features(self.frame, "proposed", (group,))
                self.assertEqual(built.shape[1], GROUP_WIDTHS[group])

    def test_the_whole_peptide_level_power_set_builds_at_the_right_width(self):
        for size in range(1, len(PEPTIDE_LEVEL_GROUPS) + 1):
            for combination in itertools.combinations(PEPTIDE_LEVEL_GROUPS, size):
                with self.subTest(combination=combination):
                    built = build_features(self.frame, "proposed", combination)
                    self.assertEqual(
                        built.shape[1],
                        sum(GROUP_WIDTHS[group] for group in combination),
                    )

    def test_only_the_named_groups_reach_the_matrix(self):
        """The property the nine-boolean configuration could not guarantee."""
        built = build_features(self.frame, "proposed", ("prop", "len"))
        self.assertEqual(
            list(built.columns), [*PROP_COLUMNS, "peptide_length"]
        )
        for column in AAC_COLUMNS + DPC_COLUMNS + FLANK_COLUMNS:
            self.assertNotIn(column, built.columns)
        for column in PROTGLOBAL_COLUMNS:
            self.assertNotIn(column, built.columns)

    def test_column_order_is_canonical_not_call_order(self):
        first = build_features(self.frame, "proposed", ("len", "aac", "prop"))
        second = build_features(self.frame, "proposed", ("aac", "prop", "len"))
        self.assertEqual(list(first.columns), list(second.columns))
        self.assertTrue(list(first.columns)[0].startswith("aac_"))

    def test_an_unknown_group_is_refused(self):
        with self.assertRaises(ValueError) as caught:
            build_features(self.frame, "proposed", ("prop", "nonsense"))
        self.assertIn("nonsense", str(caught.exception))

    def test_an_empty_proposed_arm_is_refused(self):
        with self.assertRaises(ValueError):
            build_features(self.frame, "proposed", ())

    def test_composition_rows_sum_to_one(self):
        built = build_features(self.frame, "proposed", ("aac",))
        np.testing.assert_allclose(
            built.to_numpy().sum(axis=1), 1.0, rtol=1e-9, atol=1e-9
        )

    def test_dipeptide_rows_sum_to_one(self):
        built = build_features(self.frame, "proposed", ("dpc",))
        np.testing.assert_allclose(
            built.to_numpy().sum(axis=1), 1.0, rtol=1e-9, atol=1e-9
        )

    def test_flank_availability_flags_are_binary(self):
        built = build_features(self.frame, "proposed", ("flank",))
        for column in ("flank_left_available", "flank_right_available"):
            self.assertTrue(set(np.unique(built[column])) <= {0.0, 1.0})

    def test_a_peptide_at_the_protein_start_has_no_left_context(self):
        frame = synthetic_frame(proteins=1, peptides_per_protein=1)
        frame.loc[0, "start_position"] = 1
        frame.loc[0, "end_position"] = 10
        frame.loc[0, "peptide_seq"] = frame.loc[0, "protein_seq"][:10]
        built = build_features(frame, "proposed", ("flank",))
        self.assertEqual(built["flank_left_available"].iloc[0], 0.0)
        self.assertEqual(built["flank_right_available"].iloc[0], 1.0)


class ProteinLevelTests(unittest.TestCase):
    """The two structural facts the study reports, held as tests."""

    def setUp(self):
        self.frame = synthetic_frame()
        self.groups = self.frame["parent_protein_id"].astype(str).to_numpy()

    def test_protein_level_groups_never_vary_inside_a_protein(self):
        for group in ("protglobal", "protlen"):
            with self.subTest(group=group):
                built = build_features(self.frame, "proposed", (group,))
                frozen = constant_within_group(built, self.groups)
                self.assertEqual(len(frozen), built.shape[1])

    def test_peptide_level_groups_do_vary_inside_a_protein(self):
        built = build_features(self.frame, "proposed", ("prop", "len"))
        self.assertEqual(constant_within_group(built, self.groups), ())

    def test_an_unseen_protein_encodes_to_minus_one(self):
        development, external = disjoint_pair()
        _, mapping = build_features(
            development, "proposed", ("protid",), return_mapping=True
        )
        built = build_features(
            external, "proposed", ("protid",), protein_id_mapping=mapping
        )
        self.assertTrue(bool((built["parent_protein_id"] == -1).all()))

    def test_fs3_also_encodes_an_unseen_protein_to_minus_one(self):
        development, external = disjoint_pair()
        _, mapping = build_features(
            development, "perbandingan_3", return_mapping=True
        )
        built = build_features(
            external, "perbandingan_3", protein_id_mapping=mapping
        )
        self.assertTrue(bool((built["parent_protein_id"] == -1).all()))

    def test_a_known_protein_keeps_its_training_code(self):
        codes, mapping = encode_protein_ids(self.frame)
        again, _ = encode_protein_ids(self.frame, mapping)
        np.testing.assert_array_equal(codes, again)


class PositionValidationTests(unittest.TestCase):
    def setUp(self):
        self.frame = synthetic_frame(proteins=2, peptides_per_protein=4)

    def test_a_zero_start_is_refused_as_not_one_based(self):
        frame = self.frame.copy()
        frame.loc[0, "start_position"] = 0
        with self.assertRaises(ValueError) as caught:
            build_features(frame, "perbandingan_2")
        self.assertIn("1-based", str(caught.exception))

    def test_an_end_before_the_start_is_refused(self):
        frame = self.frame.copy()
        frame.loc[0, "end_position"] = frame.loc[0, "start_position"] - 1
        with self.assertRaises(ValueError):
            build_features(frame, "perbandingan_2")

    def test_a_fractional_position_is_refused(self):
        frame = self.frame.copy()
        frame["start_position"] = frame["start_position"].astype(float)
        frame.loc[0, "start_position"] = 3.5
        with self.assertRaises(ValueError):
            build_features(frame, "perbandingan_2")

    def test_a_non_numeric_descriptor_is_refused_rather_than_coerced(self):
        frame = self.frame.copy()
        frame["parker"] = frame["parker"].astype(object)
        frame.loc[0, "parker"] = "not a number"
        with self.assertRaises(ValueError) as caught:
            build_features(frame, "proposed", ("prop",))
        self.assertIn("parker", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
