"""Merging separate notebooks' runs is where a silent error would do most harm.

Four comparisons now run in four notebooks. Nothing in the file layout stops
runs made on different images, with different fold assignments, from being
printed as one table -- so the refusal to merge them is the behaviour under
test here, alongside the table shapes themselves.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from Ensemble.CFG import CFG, MODEL_TYPES
from Ensemble.collect_artifacts import collect, describe_runs, find_runs, missing_runs
from Ensemble.dataset import make_folds
from Ensemble.evaluation import THRESHOLD_FREE
from Ensemble.summary_table import (
    check_comparable,
    external_table,
    internal_table,
    load_runs,
    render,
    select_best_per_feature_set,
    write_tables,
)
from Ensemble.tests._fixtures import disjoint_pair
from Ensemble.train import run_both


def _build_artifacts(directory, plan, development, external, folds):
    for feature_set, model_type, groups in plan:
        config = CFG(
            FEATURE_SET=feature_set,
            MODEL_TYPE=model_type,
            GROUPS=groups or ("prop", "len"),
            USE_SMOTE=False,
            CLASS_WEIGHT="balanced",
            N_SPLITS=3,
            LOGISTIC_REGRESSION_MAX_ITER=200,
            OUTPUT_DIR=Path(directory),
        )
        run_both(
            config, development, external, folds=folds,
            tune_hyperparameters=False, output_dir=Path(directory), verbose=False,
        )


class TableTests(unittest.TestCase):
    PLAN = (
        ("perbandingan_1", "logistic_regression", ()),
        ("perbandingan_2", "logistic_regression", ()),
        ("perbandingan_2", "extra_trees", ()),
        ("proposed", "logistic_regression", ("prop", "len")),
    )

    @classmethod
    def setUpClass(cls):
        cls.development, cls.external = disjoint_pair()
        labels = cls.development["target"].to_numpy(dtype=int)
        groups = cls.development["parent_protein_id"].astype(str).to_numpy()
        cls.folds, _ = make_folds(labels, groups, "bcell", 3, 42)
        cls._directory = TemporaryDirectory()
        _build_artifacts(
            cls._directory.name, cls.PLAN, cls.development, cls.external, cls.folds
        )
        cls.runs = load_runs(cls._directory.name, verbose=False)

    @classmethod
    def tearDownClass(cls):
        cls._directory.cleanup()

    def test_every_run_loads_once(self):
        self.assertEqual(len(self.runs), len(self.PLAN))

    def test_feature_sets_come_out_in_manuscript_order(self):
        self.assertEqual(
            list(self.runs["feature_set"]),
            ["perbandingan_1", "perbandingan_2", "perbandingan_2", "proposed"],
        )

    def test_the_internal_table_carries_all_seven_metrics(self):
        table = internal_table(self.runs)
        for label in ("ROC AUC", "PR AUC", "Accuracy", "Recall", "Precision",
                      "F1 Score", "MCC"):
            with self.subTest(metric=label):
                self.assertIn(label, table.columns)

    def test_internal_cells_are_mean_plus_minus_sd(self):
        table = internal_table(self.runs)
        self.assertTrue(table["ROC AUC"].str.contains(r"\+/-").all())

    def test_the_external_table_reports_the_internal_delta(self):
        table = external_table(self.runs)
        self.assertIn("Delta", table.columns)
        self.assertTrue(table["Delta"].str.match(r"[+-]").all())

    def test_external_cells_are_single_values_not_mean_plus_minus_sd(self):
        """The external set has no folds, so a spread there would be invented."""
        table = external_table(self.runs)
        self.assertFalse(table["ROC AUC"].str.contains(r"\+/-").any())
        self.assertTrue(table["ROC AUC"].str.fullmatch(r"\d\.\d{4}").all())
        self.assertEqual(
            table.attrs["cells"],
            "one model on all development rows, scored once",
        )

    def test_the_internal_table_is_the_only_one_carrying_a_spread(self):
        self.assertTrue(internal_table(self.runs)["ROC AUC"].str.contains(
            r"\+/-"
        ).all())
        self.assertFalse(external_table(self.runs)["ROC AUC"].str.contains(
            r"\+/-"
        ).any())

    def test_the_external_table_records_the_sets_standard_error(self):
        table = external_table(self.runs)
        self.assertGreater(table.attrs["standard_error"], 0.0)

    def test_a_table_is_rendered_as_tab_separated_text(self):
        text = render(internal_table(self.runs))
        self.assertEqual(text.count("\n"), len(self.runs) + 1)
        self.assertIn("\t", text)

    def test_write_tables_produces_four_files(self):
        with TemporaryDirectory() as directory:
            written = write_tables(self.runs, directory)
        self.assertEqual(len(written), 4)

    def test_an_orphan_external_report_is_not_treated_as_a_run(self):
        with TemporaryDirectory() as directory:
            _build_artifacts(
                directory, self.PLAN[:1], self.development, self.external, self.folds
            )
            orphan = Path(directory) / "perbandingan_4" / "xgboost__perbandingan_4"
            orphan.mkdir(parents=True)
            (orphan / "external_report.json").write_text("{}", encoding="utf-8")
            runs = load_runs(directory, verbose=False)
        self.assertEqual(len(runs), 1)

    def test_an_empty_directory_is_refused(self):
        with TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                load_runs(directory, verbose=False)


class ComparabilityTests(TableTests):
    """The guarantee the single sweep used to give for free."""

    def test_these_runs_share_one_fold_signature(self):
        report = check_comparable(self.runs, strict=False)
        self.assertEqual(len(report["fold_signatures"]), 1)
        self.assertTrue(report["comparable"])

    def test_a_different_fold_signature_is_refused(self):
        tampered = self.runs.copy()
        tampered.loc[0, "fold_signature"] = "deadbeefdeadbeef"
        with self.assertRaises(ValueError) as caught:
            check_comparable(tampered, strict=True)
        self.assertIn("different fold signatures", str(caught.exception))

    def test_a_different_sklearn_version_is_refused(self):
        tampered = self.runs.copy()
        tampered.loc[0, "env_sklearn_version"] = "0.0.1"
        with self.assertRaises(ValueError) as caught:
            check_comparable(tampered, strict=True)
        self.assertIn("sklearn_version differs", str(caught.exception))

    def test_a_different_threshold_is_refused(self):
        tampered = self.runs.copy()
        tampered.loc[0, "threshold"] = 0.3
        with self.assertRaises(ValueError) as caught:
            check_comparable(tampered, strict=True)
        self.assertIn("different thresholds", str(caught.exception))

    def test_the_table_builders_refuse_an_incomparable_set(self):
        tampered = self.runs.copy()
        tampered.loc[0, "fold_signature"] = "deadbeefdeadbeef"
        with self.assertRaises(ValueError):
            internal_table(tampered)

    def test_strict_false_lets_a_caller_look_anyway(self):
        tampered = self.runs.copy()
        tampered.loc[0, "fold_signature"] = "deadbeefdeadbeef"
        table = internal_table(tampered, strict=False)
        self.assertEqual(len(table), len(self.runs))


class MixedCorrectionTests(unittest.TestCase):
    """The correction decides where a fixed threshold falls, so it must match."""

    @classmethod
    def setUpClass(cls):
        cls.development, cls.external = disjoint_pair()
        labels = cls.development["target"].to_numpy(dtype=int)
        groups = cls.development["parent_protein_id"].astype(str).to_numpy()
        folds, _ = make_folds(labels, groups, "bcell", 3, 42)
        cls._directory = TemporaryDirectory()
        directory = Path(cls._directory.name)
        for use_smote, model_type in ((False, "logistic_regression"),
                                      (True, "extra_trees")):
            config = CFG(
                FEATURE_SET="perbandingan_2", MODEL_TYPE=model_type,
                USE_SMOTE=use_smote,
                CLASS_WEIGHT=None if use_smote else "balanced",
                N_SPLITS=3, LOGISTIC_REGRESSION_MAX_ITER=200,
                OUTPUT_DIR=directory,
            )
            run_both(config, cls.development, cls.external, folds=folds,
                     tune_hyperparameters=False, output_dir=directory,
                     verbose=False)
        cls.runs = load_runs(directory, verbose=False)

    @classmethod
    def tearDownClass(cls):
        cls._directory.cleanup()

    def test_the_set_is_seen_as_mixed(self):
        self.assertEqual(self.runs["correction"].nunique(), 2)
        self.assertEqual(
            sorted(self.runs["correction"].unique()),
            ["class_weight:balanced", "smote"],
        )

    def test_a_full_table_of_mixed_runs_is_refused(self):
        with self.assertRaises(ValueError) as caught:
            internal_table(self.runs)
        self.assertIn("imbalance corrections", str(caught.exception))

    def test_an_uncorrected_run_is_a_third_distinct_correction(self):
        """none, class_weight and smote are three different quantities."""
        from Ensemble.summary_table import _correction_label
        self.assertEqual(
            {_correction_label(False, None),
             _correction_label(False, "balanced"),
             _correction_label(True, None)},
            {"none", "class_weight:balanced", "smote"},
        )

    def test_the_two_threshold_free_metrics_are_allowed(self):
        table = internal_table(self.runs, metrics=THRESHOLD_FREE)
        self.assertIn("ROC AUC", table.columns)
        self.assertIn("PR AUC", table.columns)
        self.assertNotIn("Accuracy", table.columns)

    def test_an_unknown_metric_is_refused(self):
        with self.assertRaises(ValueError):
            internal_table(self.runs, metrics=("nonsense",))


class SelectionAcrossModelsTests(TableTests):
    """The classifier each feature set is reported with: the highest mean."""

    def test_one_row_per_feature_set(self):
        selection = select_best_per_feature_set(self.runs)
        self.assertEqual(len(selection), self.runs["feature_set"].nunique())

    def test_every_pick_is_the_highest_mean_in_its_feature_set(self):
        selection = select_best_per_feature_set(self.runs).set_index("feature_set")
        for feature_set, group in self.runs.groupby("feature_set"):
            with self.subTest(feature_set=feature_set):
                self.assertAlmostEqual(
                    selection.loc[feature_set, "mean_roc_auc"],
                    group["internal_mean_roc_auc"].max(),
                    places=12,
                )

    def test_the_pick_names_the_run_that_holds_that_mean(self):
        selection = select_best_per_feature_set(self.runs)
        for row in selection.itertuples():
            match = self.runs.loc[self.runs["run_id"] == row.run_id]
            with self.subTest(run_id=row.run_id):
                self.assertEqual(len(match), 1)
                self.assertEqual(match.iloc[0]["model_type"], row.model_type)

    def test_a_feature_set_with_two_classifiers_records_both_as_compared(self):
        selection = select_best_per_feature_set(self.runs).set_index("feature_set")
        self.assertEqual(selection.loc["perbandingan_2", "classifiers_compared"], 2)
        self.assertEqual(selection.loc["perbandingan_1", "classifiers_compared"], 1)

    def test_what_parsimony_would_have_chosen_is_recorded_alongside(self):
        selection = select_best_per_feature_set(self.runs)
        self.assertIn("one_se_would_have_chosen", selection.columns)
        self.assertIn("one_se_agrees", selection.columns)
        self.assertIn("tied_within_one_se", selection.columns)
        for row in selection.itertuples():
            with self.subTest(feature_set=row.feature_set):
                self.assertEqual(
                    row.one_se_agrees, row.one_se_would_have_chosen == row.model_type
                )

    def test_the_one_se_alternative_is_a_classifier_that_was_run(self):
        selection = select_best_per_feature_set(self.runs)
        for row in selection.itertuples():
            available = set(
                self.runs.loc[
                    self.runs["feature_set"] == row.feature_set, "model_type"
                ]
            )
            with self.subTest(feature_set=row.feature_set):
                self.assertIn(row.one_se_would_have_chosen, available)


class CollectionTests(TableTests):
    def test_runs_are_found_however_deeply_nested(self):
        found = find_runs(self._directory.name)
        self.assertEqual(len(found), len(self.PLAN))

    def test_collecting_builds_a_feature_set_over_run_id_tree(self):
        with TemporaryDirectory() as destination:
            described = collect(self._directory.name, destination, verbose=False)
            self.assertEqual(len(described), len(self.PLAN))
            self.assertTrue(
                (Path(destination) / "perbandingan_2"
                 / "extra_trees__perbandingan_2" / "internal_report.json").is_file()
            )
            manifest = json.loads(
                (Path(destination) / "collection_manifest.json").read_text()
            )
            self.assertTrue(manifest["single_comparison"])

    def test_a_mismatched_fold_signature_blocks_collection(self):
        with TemporaryDirectory() as source, TemporaryDirectory() as destination:
            _build_artifacts(
                source, self.PLAN[:2], self.development, self.external, self.folds
            )
            report_path = next(Path(source).rglob("internal_report.json"))
            report = json.loads(report_path.read_text())
            report["fold_signature"] = "deadbeefdeadbeef"
            report_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaises(ValueError) as caught:
                collect(source, destination, strict=True, verbose=False)
            self.assertIn("fold signatures", str(caught.exception))

    def test_missing_pairs_are_named(self):
        described = describe_runs(find_runs(self._directory.name))
        sets = ("perbandingan_1", "perbandingan_2")
        gaps = missing_runs(described, MODEL_TYPES, sets)
        # Every (set, classifier) pair, less the three the plan actually ran.
        # Derived rather than hardcoded, so adding a classifier to MODEL_TYPES
        # does not fail this test instead of the thing it is meant to check.
        ran = len([entry for entry in self.PLAN if entry[0] in sets])
        self.assertEqual(len(gaps), len(sets) * len(MODEL_TYPES) - ran)


if __name__ == "__main__":
    unittest.main()
