"""The leaky protocol has to be leaky on purpose, and provably so.

This arm exists to reproduce someone else's protocol, so the tests are about
the departures being the ones intended and no others: the split ignores the
protein, the leakage is measured rather than assumed, the two arms cannot be
confused for each other, and a set of runs that does not share one split is
refused.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from Ensemble.CFG import CFG
from Ensemble.dataset import make_folds
from Ensemble.evaluation import METRIC_KEYS
from Ensemble.holdout import (
    HOLDOUT_FILE,
    compare_protocols,
    describe_leakage,
    load_holdout_runs,
    run_holdout,
    split_signature,
    stratified_split,
)
from Ensemble.tests._fixtures import disjoint_pair
from Ensemble.train import run_internal


def quick(model_type="extra_trees", **extra):
    settings = {
        "FEATURE_SET": "perbandingan_2",
        "MODEL_TYPE": model_type,
        "USE_SMOTE": True,
        "CLASS_WEIGHT": None,
        "RANDOM_STATE": 42,
        "N_SPLITS": 3,
        "LOGISTIC_REGRESSION_MAX_ITER": 200,
    }
    settings.update(extra)
    return CFG(**settings)


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.development, _ = disjoint_pair()
        self.labels = self.development["target"].to_numpy(dtype=int)
        self.groups = self.development["parent_protein_id"].astype(str).to_numpy()

    def test_the_split_covers_every_row_exactly_once(self):
        train, test = stratified_split(self.labels)
        self.assertEqual(train.size + test.size, self.labels.size)
        self.assertEqual(len(set(train) & set(test)), 0)

    def test_the_test_side_is_about_one_fifth(self):
        train, test = stratified_split(self.labels, test_size=0.2)
        self.assertAlmostEqual(test.size / self.labels.size, 0.2, places=2)

    def test_the_class_balance_is_preserved_on_both_sides(self):
        train, test = stratified_split(self.labels)
        self.assertAlmostEqual(
            self.labels[train].mean(), self.labels[test].mean(), delta=0.02
        )

    def test_the_split_is_deterministic(self):
        first = stratified_split(self.labels, random_state=42)
        second = stratified_split(self.labels, random_state=42)
        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])

    def test_a_different_seed_gives_a_different_split(self):
        first = stratified_split(self.labels, random_state=0)
        second = stratified_split(self.labels, random_state=1)
        self.assertNotEqual(
            split_signature(*first), split_signature(*second)
        )

    def test_a_test_size_outside_the_unit_interval_is_refused(self):
        for bad in (0.0, 1.0, -0.1, 1.5):
            with self.subTest(test_size=bad):
                with self.assertRaises(ValueError):
                    stratified_split(self.labels, test_size=bad)


class LeakageTests(unittest.TestCase):
    """The departure this arm is for, measured rather than asserted."""

    def setUp(self):
        self.development, _ = disjoint_pair()
        self.labels = self.development["target"].to_numpy(dtype=int)
        self.groups = self.development["parent_protein_id"].astype(str).to_numpy()

    def test_the_ungrouped_split_shares_proteins_across_the_two_sides(self):
        train, test = stratified_split(self.labels)
        report = describe_leakage(self.groups, train, test)
        self.assertGreater(report["test_proteins_also_in_training"], 0)
        self.assertGreater(report["leaked_row_fraction"], 0.5)

    def test_a_grouped_split_leaks_nothing(self):
        """The same measurement on this study's own folds must read zero."""
        folds, _ = make_folds(self.labels, self.groups, "bcell", 3, 42)
        for train, test in folds:
            report = describe_leakage(self.groups, train, test)
            with self.subTest(fold=len(report)):
                self.assertEqual(report["test_proteins_also_in_training"], 0)
                self.assertEqual(report["leaked_row_fraction"], 0.0)

    def test_the_fractions_are_consistent_with_the_counts(self):
        train, test = stratified_split(self.labels)
        report = describe_leakage(self.groups, train, test)
        self.assertAlmostEqual(
            report["leaked_row_fraction"],
            report["test_rows_whose_protein_is_in_training"]
            / report["test_rows"],
            places=12,
        )


class RunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.development, cls.external = disjoint_pair()

    def test_a_run_writes_one_report(self):
        with TemporaryDirectory() as directory:
            run_holdout(
                quick(), self.development, self.external,
                output_dir=directory, verbose=False,
            )
            found = list(Path(directory).rglob(HOLDOUT_FILE))
        self.assertEqual(len(found), 1)

    def test_the_metrics_are_single_values_not_a_spread(self):
        """One test set, so there is nothing to average."""
        record = run_holdout(
            quick(), self.development, self.external, verbose=False
        )
        for key in METRIC_KEYS:
            with self.subTest(metric=key):
                self.assertIsInstance(record["internal"][key], float)
                self.assertIsInstance(record["external"][key], float)

    def test_the_record_states_the_protocol_and_that_it_did_not_tune(self):
        record = run_holdout(quick(), self.development, verbose=False)
        self.assertEqual(record["protocol"], "stratified holdout, ungrouped")
        self.assertFalse(record["tuned"])
        self.assertIn("split_signature", record)
        self.assertNotIn("fold_signature", record)

    def test_the_leak_is_recorded_with_the_result(self):
        record = run_holdout(quick(), self.development, verbose=False)
        self.assertGreater(record["leakage"]["leaked_row_fraction"], 0.0)

    def test_without_an_external_frame_there_is_no_external_block(self):
        record = run_holdout(quick(), self.development, verbose=False)
        self.assertNotIn("external", record)

    def test_an_overlapping_peptide_makes_the_external_leg_refuse(self):
        overlapping = self.development.copy()
        overlapping.loc[0, "peptide_seq"] = self.external["peptide_seq"].iloc[0]
        with self.assertRaises(RuntimeError):
            run_holdout(quick(), overlapping, self.external, verbose=False)

    def test_oversampling_before_the_split_adds_rows_to_the_test_side(self):
        honest = run_holdout(
            quick(), self.development, smote_before_split=False, verbose=False
        )
        leaky = run_holdout(
            quick(), self.development, smote_before_split=True, verbose=False
        )
        self.assertEqual(honest["synthetic_rows_before_split"], 0)
        self.assertGreater(leaky["synthetic_rows_before_split"], 0)
        self.assertGreater(leaky["rows"], honest["rows"])

    def test_the_two_resampling_placements_are_different_protocols(self):
        honest = run_holdout(
            quick(), self.development, smote_before_split=False, verbose=False
        )
        leaky = run_holdout(
            quick(), self.development, smote_before_split=True, verbose=False
        )
        self.assertNotEqual(
            honest["split_signature"], leaky["split_signature"]
        )


class LoadingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.development, cls.external = disjoint_pair()
        cls._directory = TemporaryDirectory()
        labels = cls.development["target"].to_numpy(dtype=int)
        split = stratified_split(labels, 0.2, 42)
        for model_type in ("extra_trees", "logistic_regression"):
            run_holdout(
                quick(model_type), cls.development, cls.external,
                split=split, output_dir=cls._directory.name, verbose=False,
            )
        cls.runs = load_holdout_runs(cls._directory.name, verbose=False)

    @classmethod
    def tearDownClass(cls):
        cls._directory.cleanup()

    def test_every_run_loads(self):
        self.assertEqual(len(self.runs), 2)

    def test_an_empty_directory_is_refused(self):
        with TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                load_holdout_runs(directory, verbose=False)

    def test_two_different_splits_are_refused(self):
        with TemporaryDirectory() as directory:
            labels = self.development["target"].to_numpy(dtype=int)
            for seed, model_type in ((42, "extra_trees"),
                                     (7, "logistic_regression")):
                run_holdout(
                    quick(model_type, RANDOM_STATE=seed), self.development,
                    output_dir=directory, verbose=False,
                )
            with self.assertRaises(ValueError) as caught:
                load_holdout_runs(directory, verbose=False)
        self.assertIn("different split signatures", str(caught.exception))

    def test_mixing_the_two_resampling_placements_is_refused(self):
        with TemporaryDirectory() as directory:
            labels = self.development["target"].to_numpy(dtype=int)
            split = stratified_split(labels, 0.2, 42)
            run_holdout(
                quick("extra_trees"), self.development, split=split,
                smote_before_split=False, output_dir=directory, verbose=False,
            )
            record_path = next(Path(directory).rglob(HOLDOUT_FILE))
            record = json.loads(record_path.read_text(encoding="utf-8"))
            record["smote_before_split"] = True
            record["run_id"] = "other__perbandingan_2"
            other = record_path.parent.parent / "other__perbandingan_2"
            other.mkdir(parents=True)
            (other / HOLDOUT_FILE).write_text(json.dumps(record))
            with self.assertRaises(ValueError) as caught:
                load_holdout_runs(directory, verbose=False)
        self.assertIn("two different protocols", str(caught.exception))


class ComparisonTests(unittest.TestCase):
    """The point of the arm: the same configuration under both protocols."""

    @classmethod
    def setUpClass(cls):
        cls.development, cls.external = disjoint_pair()
        labels = cls.development["target"].to_numpy(dtype=int)
        groups = cls.development["parent_protein_id"].astype(str).to_numpy()
        folds, _ = make_folds(labels, groups, "bcell", 3, 42)
        split = stratified_split(labels, 0.2, 42)

        grouped_rows, cls._directory = [], TemporaryDirectory()
        for model_type in ("extra_trees", "logistic_regression"):
            record = run_internal(
                quick(model_type), cls.development, folds=folds,
                tune_hyperparameters=False, verbose=False,
            )
            grouped_rows.append({
                "feature_set": "perbandingan_2",
                "model_type": model_type,
                "columns": record["columns"],
                "internal_mean_roc_auc": record["internal"]["mean_roc_auc"],
            })
            run_holdout(
                quick(model_type), cls.development, cls.external, split=split,
                output_dir=cls._directory.name, verbose=False,
            )
        cls.grouped = pd.DataFrame(grouped_rows)
        cls.holdout = load_holdout_runs(cls._directory.name, verbose=False)

    @classmethod
    def tearDownClass(cls):
        cls._directory.cleanup()

    def test_one_row_per_shared_configuration(self):
        table = compare_protocols(self.grouped, self.holdout)
        self.assertEqual(len(table), 2)
        self.assertIn("inflation", table.columns)

    def test_inflation_is_the_difference_between_the_two_protocols(self):
        table = compare_protocols(self.grouped, self.holdout)
        np.testing.assert_allclose(
            table["inflation"].to_numpy(),
            (table["holdout"] - table["grouped_cv"]).to_numpy(),
        )

    def test_the_two_arms_differ_in_what_they_let_the_model_see(self):
        """Not that the holdout scores higher -- that is a finding, not code.

        On real data the ungrouped split inflates the figure by about 0.35,
        because peptides of one protein land on both sides of it. On the
        synthetic fixture it does not, because `disjoint_pair` plants its
        signal at the peptide level and gives the proteins no structure to
        memorise. Asserting the inflation here would encode an empirical
        result about the real data into a unit test, where it is false.

        What the code does guarantee is the difference in exposure, and that
        is what is checked.
        """
        self.assertGreater(
            float(self.holdout["leaked_row_fraction"].iloc[0]), 0.5
        )
        table = compare_protocols(self.grouped, self.holdout)
        self.assertEqual(len(table), 2)
        self.assertTrue(table["inflation"].notna().all())

    def test_arms_that_share_nothing_are_refused(self):
        other = self.grouped.copy()
        other["feature_set"] = "perbandingan_9"
        with self.assertRaises(ValueError) as caught:
            compare_protocols(other, self.holdout)
        self.assertIn("nothing to compare", str(caught.exception))

    def test_an_unknown_leg_is_refused(self):
        with self.assertRaises(ValueError):
            compare_protocols(self.grouped, self.holdout, leg="sideways")


if __name__ == "__main__":
    unittest.main()
