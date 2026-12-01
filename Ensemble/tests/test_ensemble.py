"""The ensemble selection, held as tests rather than trusted in a notebook.

Three claims carry the arm. That the nested mode never reads a fold it was
chosen on, which is what makes it sound. That the three checks
are all required, so a partition cannot be reported for passing one. And that
a library built on different folds is refused outright, because averaging
vectors from different splits produces a number that looks fine and means
nothing.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from Ensemble.CFG import CFG
from Ensemble.dataset import group_index, make_folds
from Ensemble.ensemble import (
    VectorStore,
    across_classifiers,
    consistency,
    combine,
    expected_spaces,
    external_configuration,
    hanley_mcneil,
    item_key,
    item_paths,
    library_is_complete,
    load_library,
    member_vector,
    optimism,
    pick,
    save_library_item,
    score_ensemble_external,
    select_ensembles,
)
from Ensemble.partitions import required_spaces, space_groups
from Ensemble.tests._fixtures import disjoint_pair

SIGNATURE = "0123456789abcdef"


def _folds(n_rows, n_splits=5, seed=0):
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_rows)
    chunks = np.array_split(order, n_splits)
    return [
        (np.setdiff1d(np.arange(n_rows), chunk), np.sort(chunk))
        for chunk in chunks
    ]


def _write_library(directory, *, rows=200, models=("a_model", "b_model"),
                   candidates=2, signature=SIGNATURE, seed=0, spaces=None):
    """A synthetic library: every space, model and candidate, planted scores."""
    rng = np.random.default_rng(seed)
    spaces = dict(required_spaces()) if spaces is None else dict(spaces)
    for space, groups in spaces.items():
        for model_index, model_type in enumerate(models):
            for candidate in range(candidates):
                # A per-item mean that is distinct and predictable, so the
                # tests can say which row a rule must choose.
                base = 0.50 + 0.01 * model_index + 0.002 * candidate
                scores = [base + 0.001 * k for k in range(len(_folds(rows)))]
                save_library_item(
                    directory,
                    {
                        "space": space,
                        "groups": list(groups),
                        "columns": 1,
                        "model_type": model_type,
                        "candidate": candidate,
                        "override": None if candidate == 0 else {"X": candidate},
                        "name": "defaults" if candidate == 0 else f"c{candidate}",
                        "fold_scores": scores,
                        "mean_roc_auc": float(np.mean(scores)),
                        "std_roc_auc": float(np.std(scores)),
                        "se_roc_auc": 0.001,
                        "pooled_roc_auc": float(np.mean(scores)),
                        "per_protein_roc_auc": float(np.mean(scores)),
                        "fold_signature": signature,
                    },
                    rng.random(rows),
                )


class StorageTests(unittest.TestCase):
    def test_a_key_survives_the_characters_a_union_name_uses(self):
        key = item_key("U:aac+prop+len", "random_forest", 3)
        self.assertNotIn(":", key)
        self.assertNotIn("+", key)
        self.assertTrue(key.endswith("__03"))

    def test_an_item_round_trips(self):
        with TemporaryDirectory() as directory:
            vector = np.linspace(0, 1, 50)
            save_library_item(
                directory,
                {"space": "PL", "model_type": "m", "candidate": 0,
                 "fold_scores": [0.5], "fold_signature": SIGNATURE},
                vector,
            )
            item_path, vector_path = item_paths(directory, "PL", "m", 0)
            self.assertTrue(item_path.is_file())
            np.testing.assert_allclose(
                np.load(vector_path).astype(float), vector, atol=1e-6
            )

    def test_a_record_without_its_vector_is_refused(self):
        with TemporaryDirectory() as directory:
            save_library_item(
                directory,
                {"space": "PL", "model_type": "m", "candidate": 0,
                 "fold_scores": [0.5], "fold_signature": SIGNATURE},
                np.zeros(10),
            )
            _, vector_path = item_paths(directory, "PL", "m", 0)
            vector_path.unlink()
            library, vectors = load_library(directory)
            with self.assertRaises(FileNotFoundError):
                vectors(library.iloc[0])

    def test_a_vector_of_the_wrong_length_is_refused(self):
        with TemporaryDirectory() as directory:
            save_library_item(
                directory,
                {"space": "PL", "model_type": "m", "candidate": 0,
                 "fold_scores": [0.5], "fold_signature": SIGNATURE},
                np.zeros(10),
            )
            library, vectors = load_library(directory, expected_rows=99)
            with self.assertRaises(RuntimeError) as caught:
                vectors(library.iloc[0])
            self.assertIn("different dataset", str(caught.exception))


class LoadingTests(unittest.TestCase):
    def test_an_empty_directory_is_refused(self):
        with TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                load_library(directory)

    def test_a_mismatched_fold_signature_is_refused(self):
        with TemporaryDirectory() as directory:
            _write_library(directory, signature="deadbeefdeadbeef")
            with self.assertRaises(RuntimeError) as caught:
                load_library(directory, expected_signature=SIGNATURE)
            message = str(caught.exception)
            self.assertIn("do not line up row by row", message)
            self.assertIn("deadbeefdeadbeef", message)

    def test_a_missing_space_is_named(self):
        with TemporaryDirectory() as directory:
            _write_library(directory, spaces={"PL": ("prop", "len")})
            with self.assertRaises(RuntimeError) as caught:
                load_library(directory, expected_spaces=expected_spaces())
            self.assertIn("union baseline", str(caught.exception))

    def test_a_complete_library_loads(self):
        with TemporaryDirectory() as directory:
            _write_library(directory)
            library, vectors = load_library(
                directory,
                expected_signature=SIGNATURE,
                expected_spaces=expected_spaces(),
            )
        self.assertEqual(
            library["space"].nunique(), len(required_spaces())
        )

    def test_completeness_is_reported_without_raising(self):
        with TemporaryDirectory() as directory:
            self.assertFalse(library_is_complete(directory, expected_spaces()))
            _write_library(directory)
            self.assertTrue(library_is_complete(directory, expected_spaces()))


class PickTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._directory = TemporaryDirectory()
        _write_library(cls._directory.name)
        cls.library, cls.vectors = load_library(cls._directory.name)

    @classmethod
    def tearDownClass(cls):
        cls._directory.cleanup()

    def test_the_fixed_mode_only_ever_returns_its_own_classifier(self):
        row = pick(self.library, "PL", "fixed", fixed_model="a_model")
        self.assertEqual(row["model_type"], "a_model")

    def test_the_pooled_mode_takes_the_highest_mean_over_everything(self):
        row = pick(self.library, "PL", "pooled", fixed_model="a_model")
        best = self.library.loc[self.library["space"] == "PL", "mean_roc_auc"].max()
        self.assertAlmostEqual(row["mean_roc_auc"], best, places=12)

    def test_a_classifier_absent_from_the_library_is_refused(self):
        with self.assertRaises(ValueError) as caught:
            pick(self.library, "PL", "fixed", fixed_model="nonexistent")
        self.assertIn("nonexistent", str(caught.exception))

    def test_an_unknown_space_is_refused(self):
        with self.assertRaises(ValueError):
            pick(self.library, "NOPE", "pooled", fixed_model="a_model")

    def test_an_unknown_mode_is_refused(self):
        with self.assertRaises(ValueError):
            pick(self.library, "PL", "sideways", fixed_model="a_model")

    def test_a_fold_index_outside_the_record_is_refused(self):
        with self.assertRaises(ValueError):
            pick(
                self.library, "PL", "nested",
                fixed_model="a_model", exclude_fold=99,
            )


class NestedAssemblyTests(unittest.TestCase):
    """The property that makes the nested mode admissible."""

    def setUp(self):
        self.rows = 200
        self.folds = _folds(self.rows)
        self._directory = TemporaryDirectory()
        _write_library(self._directory.name, rows=self.rows)
        self.library, self.vectors = load_library(self._directory.name)

    def tearDown(self):
        self._directory.cleanup()

    def test_every_row_is_assigned_exactly_once(self):
        vector, chosen = member_vector(
            self.library, self.vectors, "PL", "nested", self.folds,
            self.rows, fixed_model="a_model",
        )
        self.assertEqual(vector.size, self.rows)
        self.assertFalse(np.isnan(vector).any())
        self.assertEqual(len(chosen), len(self.folds))

    def test_each_fold_is_read_from_a_row_chosen_without_it(self):
        """Checked directly: the choice for fold k ignores fold k's score."""
        for number in range(len(self.folds)):
            with_fold = pick(
                self.library, "PL", "pooled", fixed_model="a_model"
            )
            without_fold = pick(
                self.library, "PL", "nested",
                fixed_model="a_model", exclude_fold=number,
            )
            scores = np.asarray(without_fold["fold_scores"], dtype=float)
            kept = [k for k in range(len(scores)) if k != number]
            best = max(
                np.mean(
                    np.asarray(row["fold_scores"], dtype=float)[kept]
                )
                for _, row in self.library.loc[
                    self.library["space"] == "PL"
                ].iterrows()
            )
            with self.subTest(fold=number):
                self.assertAlmostEqual(
                    float(np.mean(scores[kept])), best, places=12
                )
                self.assertIsNotNone(with_fold["model_type"])

    def test_folds_that_do_not_cover_the_data_are_refused(self):
        short = [(train, test) for train, test in self.folds[:-1]]
        with self.assertRaises(RuntimeError) as caught:
            member_vector(
                self.library, self.vectors, "PL", "nested", short,
                self.rows, fixed_model="a_model",
            )
        self.assertIn("never assigned", str(caught.exception))

    def test_a_non_nested_mode_returns_one_row_repeated(self):
        _, chosen = member_vector(
            self.library, self.vectors, "PL", "pooled", self.folds,
            self.rows, fixed_model="a_model",
        )
        self.assertEqual(len({row["model_type"] for row in chosen}), 1)


class CombineTests(unittest.TestCase):
    def test_soft_voting_is_the_mean_of_the_probabilities(self):
        a = np.array([0.1, 0.9, 0.5])
        b = np.array([0.3, 0.7, 0.5])
        np.testing.assert_allclose(combine([a, b], "soft"), [0.2, 0.8, 0.5])

    def test_rank_voting_depends_only_on_the_ordering(self):
        a = np.array([0.1, 0.2, 0.3])
        stretched = np.array([0.001, 0.5, 0.999])
        b = np.array([0.4, 0.5, 0.6])
        np.testing.assert_allclose(
            combine([a, b], "rank"), combine([stretched, b], "rank")
        )

    def test_soft_voting_does_not_have_that_property(self):
        a = np.array([0.1, 0.2, 0.3])
        stretched = np.array([0.001, 0.5, 0.999])
        b = np.array([0.4, 0.5, 0.6])
        self.assertFalse(
            np.allclose(combine([a, b], "soft"), combine([stretched, b], "soft"))
        )

    def test_averaging_with_a_constant_preserves_the_order(self):
        """Why P5's protein-only member cannot change the external ranking."""
        signal = np.array([0.2, 0.4, 0.6, 0.8])
        constant = np.full(4, 0.5)
        combined = combine([signal, constant], "soft")
        np.testing.assert_array_equal(
            np.argsort(combined), np.argsort(signal)
        )

    def test_one_member_is_not_an_ensemble(self):
        with self.assertRaises(ValueError):
            combine([np.array([0.5, 0.5])], "soft")

    def test_an_unknown_rule_is_refused(self):
        with self.assertRaises(ValueError):
            combine([np.zeros(3), np.ones(3)], "telepathy")


class AdmissionTests(unittest.TestCase):
    """All three tests are required, so each must be able to fail alone."""

    @classmethod
    def setUpClass(cls):
        development, _ = disjoint_pair()
        cls.labels = development["target"].to_numpy(dtype=int)
        groups = development["parent_protein_id"].astype(str).to_numpy()
        cls.folds, _ = make_folds(cls.labels, groups, "bcell", 5, 42)
        cls.index_of = group_index(groups)
        cls.usable = [
            protein for protein, index in cls.index_of.items()
            if cls.labels[index].min() != cls.labels[index].max()
        ]
        cls._directory = TemporaryDirectory()
        _write_library(cls._directory.name, rows=cls.labels.size, seed=7)
        cls.library, cls.vectors = load_library(
            cls._directory.name, expected_rows=cls.labels.size
        )
        cls.selected = select_ensembles(
            cls.library, cls.vectors, cls.labels, cls.folds,
            cls.index_of, cls.usable,
            partitions=("P1", "P5"), fixed_model="a_model",
        )

    @classmethod
    def tearDownClass(cls):
        cls._directory.cleanup()

    def test_one_row_per_partition_mode_and_rule(self):
        self.assertEqual(len(self.selected), 2 * 3 * 2)

    def test_every_check_column_is_present_and_boolean(self):
        for column in ("beats_best_member_by_one_se",
                       "beats_the_union_baseline",
                       "wins_the_per_protein_test", "passes_all_three"):
            with self.subTest(column=column):
                self.assertIn(column, self.selected.columns)
                self.assertTrue(
                    self.selected[column].map(
                        lambda value: isinstance(value, (bool, np.bool_))
                    ).all()
                )

    def test_passes_all_three_is_the_conjunction_of_the_three(self):
        expected = (
            self.selected["beats_best_member_by_one_se"]
            & self.selected["beats_the_union_baseline"]
            & self.selected["wins_the_per_protein_test"]
        )
        pd.testing.assert_series_equal(
            self.selected["passes_all_three"], expected, check_names=False
        )

    def test_random_vectors_pass_nothing(self):
        """The library here is noise, so nothing should pass all three."""
        self.assertFalse(bool(self.selected["passes_all_three"].any()))

    def test_the_union_baseline_is_recorded_for_every_row(self):
        self.assertTrue(self.selected["union_mean"].notna().all())
        self.assertTrue((self.selected["proteins_compared"] > 0).all())

    def test_every_manuscript_metric_is_computed_not_only_the_one_selected_on(self):
        """Selection ranks on ROC-AUC; the table reports seven metrics.

        The external leg always carried all seven, so a table with seven on
        one side and one on the other could not be read across.
        """
        from Ensemble.evaluation import METRIC_KEYS
        for key in METRIC_KEYS:
            with self.subTest(metric=key):
                self.assertIn(f"mean_{key}", self.selected.columns)
                self.assertIn(f"std_{key}", self.selected.columns)
                self.assertIn(f"cell_{key}", self.selected.columns)

    def test_every_metric_cell_carries_a_spread(self):
        from Ensemble.evaluation import METRIC_KEYS
        for key in METRIC_KEYS:
            with self.subTest(metric=key):
                self.assertTrue(
                    self.selected[f"cell_{key}"].str.contains(r"\+/-").all()
                )

    def test_the_cell_is_mean_plus_minus_sd(self):
        self.assertTrue(self.selected["cell_roc_auc"].str.contains(r"\+/-").all())

    def test_p5_records_its_union_as_the_phase_one_combination(self):
        p5 = self.selected.loc[self.selected["partition"] == "P5"]
        self.assertEqual(set(p5["union_space"]), {"PLP"})

    def test_optimism_is_pooled_minus_nested(self):
        table = optimism(self.selected)
        self.assertIn("pooled - nested", table.columns)
        np.testing.assert_allclose(
            table["pooled - nested"].to_numpy(),
            (table["pooled"] - table["nested"]).to_numpy(),
        )


class AcrossClassifiersTests(AdmissionTests):
    """Does a partition help generally, or only under one classifier?"""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.across = across_classifiers(
            cls.library, cls.vectors, cls.labels, cls.folds,
            cls.index_of, cls.usable,
            partitions=("P1", "P5"), classifiers=("a_model", "b_model"),
        )

    def test_one_block_of_rows_per_classifier(self):
        self.assertEqual(sorted(self.across["classifier"].unique()),
                         ["a_model", "b_model"])
        self.assertEqual(len(self.across), 2 * 2 * 2)  # classifiers x parts x rules

    def test_every_row_used_only_its_own_classifier(self):
        """Held fixed means held fixed: no member may pick another."""
        import json as _json
        for _, row in self.across.iterrows():
            chosen = _json.loads(row["classifiers"])
            with self.subTest(partition=row["partition"],
                              classifier=row["classifier"]):
                for members in chosen.values():
                    self.assertEqual(members, [row["classifier"]])

    def test_a_classifier_absent_from_the_library_is_refused(self):
        with self.assertRaises(ValueError) as caught:
            across_classifiers(
                self.library, self.vectors, self.labels, self.folds,
                self.index_of, self.usable,
                partitions=("P1",), classifiers=("not_in_the_library",),
            )
        self.assertIn("not_in_the_library", str(caught.exception))

    def test_no_classifier_at_all_is_refused(self):
        with self.assertRaises(ValueError):
            across_classifiers(
                self.library, self.vectors, self.labels, self.folds,
                self.index_of, self.usable,
                partitions=("P1",), classifiers=(),
            )

    def test_consistency_counts_one_row_per_partition_and_rule(self):
        table = consistency(self.across)
        self.assertEqual(len(table), 2 * 2)
        self.assertTrue((table["classifiers"] == 2).all())

    def test_the_counts_cannot_exceed_the_classifiers_tried(self):
        table = consistency(self.across)
        for column in ("beats best member", "beats union",
                       "wins per-protein", "passes all three",
                       "gain positive in"):
            with self.subTest(column=column):
                self.assertTrue((table[column] <= table["classifiers"]).all())
                self.assertTrue((table[column] >= 0).all())

    def test_the_conjunction_never_exceeds_the_narrowest_of_the_three(self):
        table = consistency(self.across)
        narrowest = table[
            ["beats best member", "beats union", "wins per-protein"]
        ].min(axis=1)
        self.assertTrue((table["passes all three"] <= narrowest).all())

    def test_the_gain_range_brackets_its_median(self):
        table = consistency(self.across)
        self.assertTrue((table["worst gain"] <= table["median gain"]).all())
        self.assertTrue((table["median gain"] <= table["best gain"]).all())

    def test_a_metric_the_rows_do_not_carry_is_refused(self):
        with self.assertRaises(ValueError):
            consistency(self.across, metric="telepathy")


class ExternalLegTests(unittest.TestCase):
    """One prediction over the external set; no folds there to average."""

    @classmethod
    def setUpClass(cls):
        cls.rows = 300
        cls.folds = _folds(cls.rows)
        cls.labels = np.resize([0, 1], cls.rows)
        cls.external_labels = np.resize([0, 0, 1], 120)
        cls._directory = TemporaryDirectory()
        _write_library(cls._directory.name, rows=cls.rows, seed=3)
        cls.library, cls.vectors = load_library(
            cls._directory.name, expected_rows=cls.rows
        )

    @classmethod
    def tearDownClass(cls):
        cls._directory.cleanup()

    def _config_for(self, space, model_type, override):
        return CFG(
            FEATURE_SET="proposed", GROUPS=space_groups(space),
            MODEL_TYPE="random_forest", USE_SMOTE=False,
            CLASS_WEIGHT="balanced",
        )

    def test_the_majority_vote_across_folds_is_reported(self):
        config, votes = external_configuration(
            self.library, self.vectors, "PL", "nested", self.folds, self.rows,
            fixed_model="a_model", config_for=self._config_for,
        )
        self.assertEqual(sum(votes.values()), len(self.folds))
        self.assertIsInstance(config, CFG)

    def test_the_record_carries_one_value_per_metric_and_no_spread(self):
        rng = np.random.default_rng(0)

        def fit_member(config, space):
            return rng.random(self.external_labels.size)

        record = score_ensemble_external(
            self.library, self.vectors, "P1", "pooled", "soft",
            self.folds, self.labels, self.external_labels,
            fixed_model="a_model", config_for=self._config_for,
            fit_member=fit_member,
        )
        self.assertIsInstance(record["external_roc_auc"], float)
        for key in record:
            self.assertFalse(key.startswith("external_mean_"))
            self.assertFalse(key.startswith("external_std_"))
        self.assertGreater(record["external_roc_auc_se"], 0.0)
        self.assertEqual(
            record["probabilities"].size, self.external_labels.size
        )

    def test_every_member_is_fitted_exactly_once(self):
        seen = []

        def fit_member(config, space):
            seen.append(space)
            return np.linspace(0, 1, self.external_labels.size)

        score_ensemble_external(
            self.library, self.vectors, "E1", "pooled", "soft",
            self.folds, self.labels, self.external_labels,
            fixed_model="a_model", config_for=self._config_for,
            fit_member=fit_member,
        )
        self.assertEqual(sorted(seen), ["AAC", "FLANK", "PL"])

    def test_a_degenerate_result_is_flagged(self):
        def fit_member(config, space):
            return np.ones(self.external_labels.size)

        record = score_ensemble_external(
            self.library, self.vectors, "P1", "pooled", "soft",
            self.folds, self.labels, self.external_labels,
            fixed_model="a_model", config_for=self._config_for,
            fit_member=fit_member,
        )
        self.assertTrue(record["degenerate"])


class HanleyTests(unittest.TestCase):
    def test_the_external_sets_standard_error_is_near_three_hundredths(self):
        self.assertAlmostEqual(hanley_mcneil(0.60, 103, 364), 0.032, places=2)

    def test_a_larger_set_resolves_more_finely(self):
        self.assertLess(
            hanley_mcneil(0.60, 1030, 3640), hanley_mcneil(0.60, 103, 364)
        )

    def test_one_class_only_is_not_a_number(self):
        self.assertTrue(np.isnan(hanley_mcneil(0.60, 0, 364)))


if __name__ == "__main__":
    unittest.main()
