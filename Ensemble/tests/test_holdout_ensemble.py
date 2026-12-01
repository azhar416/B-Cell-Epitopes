"""The ensemble under the leaky protocol: the same question, one split.

The risk this arm carries is not that it scores badly -- it is that it scores
*well for the wrong reason* and nobody notices, because a single split has no
fold spread to make a fluke obvious. So the tests here are mostly about the
arithmetic being the arithmetic it claims: that the per-protein index points
into the test vector and not into the development frame, that the first check
is visibly a different quantity from the grouped arm's, that a single split
never grows a standard deviation, and that the cache returns what it stored.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from Ensemble.CFG import CFG
from Ensemble.evaluation import METRIC_KEYS
from Ensemble.holdout import stratified_split
from Ensemble.partitions import PARTITIONS, required_spaces
from Ensemble.tests._fixtures import disjoint_pair
import Ensemble.holdout_ensemble as he

ROSTER = ("extra_trees", "logistic_regression")


def quick_config(groups, model_type):
    return CFG(
        FEATURE_SET="proposed",
        GROUPS=tuple(groups),
        MODEL_TYPE=model_type,
        USE_SMOTE=True,
        CLASS_WEIGHT=None,
        RANDOM_STATE=42,
        N_SPLITS=3,
        LOGISTIC_REGRESSION_MAX_ITER=200,
    )


class _Fitted(unittest.TestCase):
    """One fit of the whole arm, shared by the classes below."""

    @classmethod
    def setUpClass(cls):
        cls.development, cls.external = disjoint_pair()
        cls.labels = cls.development["target"].to_numpy(dtype=int)
        cls.groups = cls.development["parent_protein_id"].astype(str).to_numpy()
        cls.split = stratified_split(cls.labels, 0.2, 42)
        cls.train_index, cls.test_index = cls.split
        cls.library, cls.vectors, cls.external_vectors = he.build_vectors(
            quick_config, cls.development, cls.external,
            split=cls.split, roster=ROSTER, verbose=False,
        )
        cls.test_labels = cls.labels[cls.test_index]
        cls.protein_index = he._protein_index(cls.groups, cls.test_index)
        cls.selected = he.select_ensembles(
            cls.library, cls.vectors, cls.test_labels, cls.protein_index,
            fixed_model="extra_trees",
        )


class FilenameTests(unittest.TestCase):
    """A space name is not a filename, and the difference is silent on Linux."""

    def test_the_colon_in_a_union_name_never_reaches_the_filesystem(self):
        # "U:aac+prop+len" names a drive on Windows, so an unsanitised path
        # writes somewhere else entirely instead of raising.
        name = he._filename(he._slot("U:aac+prop+len", "xgboost"))
        self.assertNotIn(":", name)
        self.assertNotIn("+", name)
        self.assertNotIn("/", name)
        self.assertNotIn("\\", name)

    def test_every_slot_the_study_needs_gets_its_own_filename(self):
        roster = ("random_forest", "logistic_regression", "extra_trees",
                  "xgboost", "mlp", "knn", "hist_gradient_boosting")
        slots = [
            he._slot(space, model)
            for space in required_spaces() for model in roster
        ]
        names = {he._filename(slot) for slot in slots}
        self.assertEqual(len(names), len(slots))

    def test_names_that_sanitise_alike_stay_distinct(self):
        # Sanitising alone maps both of these to "AAC_FLANK".
        self.assertNotEqual(
            he._filename("AAC+FLANK::xgboost"),
            he._filename("AAC:FLANK::xgboost"),
        )


class ProteinIndexTests(_Fitted):
    """The subtlest way to get a wrong answer here and not see it."""

    def test_the_index_points_into_the_test_vector_not_the_frame(self):
        # Every position must be addressable in a vector of len(test_index).
        for protein, positions in self.protein_index.items():
            self.assertTrue(
                (positions < self.test_index.size).all(),
                f"{protein} indexes past the end of the test vector",
            )
            self.assertTrue((positions >= 0).all())

    def test_every_test_row_belongs_to_exactly_one_protein(self):
        counted = sum(len(p) for p in self.protein_index.values())
        self.assertEqual(counted, self.test_index.size)
        pooled = np.concatenate(list(self.protein_index.values()))
        self.assertEqual(len(set(pooled.tolist())), self.test_index.size)

    def test_the_protein_named_is_the_protein_of_that_row(self):
        for protein, positions in self.protein_index.items():
            rows = self.test_index[positions]
            self.assertEqual(set(self.groups[rows].tolist()), {protein})


class SelectionTests(_Fitted):
    def test_one_row_per_partition_and_rule(self):
        self.assertEqual(
            len(self.selected), len(PARTITIONS) * len(he.VOTING_RULES)
        )

    def test_all_seven_metrics_are_present(self):
        for key in METRIC_KEYS:
            for prefix in ("mean_", "std_", "cell_"):
                self.assertIn(f"{prefix}{key}", self.selected.columns)

    def test_one_split_reports_no_spread(self):
        # A single evaluation has no standard deviation. Inventing one would
        # be parsed downstream as a real "a +/- b" cell.
        for key in METRIC_KEYS:
            self.assertTrue(self.selected[f"std_{key}"].isna().all())
            self.assertFalse(
                self.selected[f"cell_{key}"].str.contains(r"\+/-").any()
            )
            self.assertFalse(
                self.selected[f"cell_{key}"].str.contains("±").any()
            )

    def test_the_first_check_is_named_as_a_different_quantity(self):
        # Hanley-McNeil is not the grouped arm's fold spread, and reusing the
        # column name would let the two be compared as if it were.
        self.assertIn("best_member_hm_se", self.selected.columns)
        self.assertNotIn("best_member_se", self.selected.columns)

    def test_the_hanley_mcneil_error_is_positive_and_finite(self):
        se = self.selected["best_member_hm_se"]
        self.assertTrue((se > 0).all())
        self.assertTrue(np.isfinite(se).all())

    def test_passes_all_three_is_the_conjunction_of_the_three(self):
        expected = (
            self.selected["beats_best_member_by_one_se"]
            & self.selected["beats_the_union_baseline"]
            & self.selected["wins_the_per_protein_test"]
        )
        pd.testing.assert_series_equal(
            self.selected["passes_all_three"], expected, check_names=False
        )

    def test_the_mode_says_which_arm_the_row_came_from(self):
        self.assertEqual(set(self.selected["mode"]), {"holdout"})

    def test_the_classifier_is_recorded_on_every_row(self):
        self.assertEqual(set(self.selected["classifier"]), {"extra_trees"})

    def test_a_partition_whose_space_was_not_fitted_is_skipped_not_faked(self):
        thin = self.library.loc[self.library["space"] != "AAC"]
        out = he.select_ensembles(
            thin, self.vectors, self.test_labels, self.protein_index,
            fixed_model="extra_trees",
        )
        # P1, P3, P7, E1, E2 all have AAC as a member.
        self.assertNotIn("P1", set(out["partition"]))
        self.assertIn("P5", set(out["partition"]))


class NoiseTests(_Fitted):
    """Noise must not pass. The checks exist to stop exactly this."""

    def test_random_vectors_pass_nothing(self):
        rng = np.random.default_rng(0)
        noise = {
            slot: rng.random(self.test_index.size) for slot in self.vectors
        }
        out = he.select_ensembles(
            self.library, noise, self.test_labels, self.protein_index,
            fixed_model="extra_trees",
        )
        self.assertFalse(bool(out["passes_all_three"].any()))

    def test_an_ensemble_of_one_vector_with_itself_gains_nothing(self):
        # Two identical members average to themselves, so the ensemble can
        # never clear its own member by a positive margin.
        one = self.vectors[he._slot("PL", "extra_trees")]
        for rule in he.VOTING_RULES:
            combined = he.combine([one, one.copy()], rule)
            if rule == "soft":
                np.testing.assert_allclose(combined, one)
            else:
                # Rank voting replaces values with ranks, so what is preserved
                # exactly is the ordering, not the numbers: Spearman is 1 while
                # Pearson need not be. ROC-AUC reads only the ordering.
                np.testing.assert_array_equal(
                    rankdata(combined), rankdata(one)
                )


class AcrossClassifiersTests(_Fitted):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.across = he.across_classifiers(
            cls.library, cls.vectors, cls.test_labels, cls.protein_index,
            roster=ROSTER,
        )

    def test_one_block_per_classifier(self):
        self.assertEqual(
            len(self.across),
            len(PARTITIONS) * len(he.VOTING_RULES) * len(ROSTER),
        )
        self.assertEqual(set(self.across["classifier"]), set(ROSTER))

    def test_the_counts_cannot_exceed_the_classifiers_tried(self):
        table = he.consistency(self.across)
        self.assertTrue((table["classifiers"] <= len(ROSTER)).all())
        for column in ("beats member", "beats union", "wins per-protein",
                       "passes all three", "gain positive"):
            self.assertTrue((table[column] <= table["classifiers"]).all())

    def test_the_conjunction_never_exceeds_the_narrowest_of_the_three(self):
        table = he.consistency(self.across)
        narrowest = table[
            ["beats member", "beats union", "wins per-protein"]
        ].min(axis=1)
        self.assertTrue((table["passes all three"] <= narrowest).all())


class ExternalTests(_Fitted):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.scored = he.score_external(
            cls.library, cls.external_vectors,
            cls.external["target"].to_numpy(dtype=int),
            fixed_model="extra_trees",
        )

    def test_one_row_per_partition_and_rule(self):
        self.assertEqual(
            len(self.scored), len(PARTITIONS) * len(he.VOTING_RULES)
        )

    def test_the_external_leg_carries_no_spread(self):
        # Scored once by one model: a mean +/- sd over it would describe
        # nothing. The interval reported is the sampling error instead.
        self.assertFalse(
            any(column.startswith("std_") for column in self.scored.columns)
        )
        self.assertIn("hanley_mcneil_se", self.scored.columns)
        self.assertIn("ci95_half_width", self.scored.columns)

    def test_all_seven_metrics_are_present(self):
        for key in METRIC_KEYS:
            self.assertIn(f"external_{key}", self.scored.columns)

    def test_the_interval_is_the_error_times_one_point_nine_six(self):
        np.testing.assert_allclose(
            self.scored["ci95_half_width"],
            self.scored["hanley_mcneil_se"] * 1.96,
        )


class CacheTests(unittest.TestCase):
    def test_the_cache_returns_exactly_what_it_stored(self):
        development, external = disjoint_pair()
        labels = development["target"].to_numpy(dtype=int)
        split = stratified_split(labels, 0.2, 42)
        with tempfile.TemporaryDirectory() as directory:
            first, vectors, externals = he.build_vectors(
                quick_config, development, external, split=split,
                roster=("extra_trees",), cache_dir=directory, verbose=False,
            )
            second, cached, cached_external = he.build_vectors(
                quick_config, development, external, split=split,
                roster=("extra_trees",), cache_dir=directory, verbose=False,
            )
        self.assertEqual(set(vectors), set(cached))
        for slot in vectors:
            np.testing.assert_array_equal(vectors[slot], cached[slot])
        for slot in externals:
            np.testing.assert_array_equal(
                externals[slot], cached_external[slot]
            )
        self.assertEqual(len(first), len(second))

    def test_an_unknown_space_is_refused_rather_than_silently_skipped(self):
        development, _ = disjoint_pair()
        labels = development["target"].to_numpy(dtype=int)
        split = stratified_split(labels, 0.2, 42)
        with self.assertRaises(KeyError):
            he.build_vectors(
                quick_config, development, split=split,
                spaces=("NOT_A_SPACE",), roster=("extra_trees",),
                verbose=False,
            )


class LibraryTests(_Fitted):
    def test_every_required_space_was_fitted_on_every_classifier(self):
        self.assertTrue(he.library_is_complete(self.library, roster=ROSTER))
        have = set(zip(self.library["space"], self.library["model_type"]))
        self.assertEqual(len(have), len(required_spaces()) * len(ROSTER))

    def test_an_incomplete_library_says_so(self):
        self.assertFalse(
            he.library_is_complete(
                self.library.iloc[:3], roster=ROSTER
            )
        )
        self.assertFalse(he.library_is_complete(pd.DataFrame(), roster=ROSTER))

    def test_the_library_records_that_nothing_was_tuned(self):
        # The grouped arm tunes over eight candidates; this arm cannot, and
        # the asymmetry has to be visible in the artifact rather than only in
        # the prose.
        self.assertTrue((~self.library["tuned"].astype(bool)).all())

    def test_every_run_shares_the_one_split(self):
        self.assertEqual(self.library["split_signature"].nunique(), 1)


if __name__ == "__main__":
    unittest.main()
