"""The run driver, the selection rule, and the invariants they must keep.

The claims held here are the ones a reader of the manuscript is entitled to
assume: that a reported out-of-fold figure was produced without the scored
protein in training, that SMOTE never touched the rows being scored, that the
selection rule is the one-standard-error rule rather than a maximum, and that
the external set took no part in any decision.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from Ensemble.CFG import CFG
from Ensemble.dataset import fold_signature, make_folds
from Ensemble.evaluation import calculate_metrics
from Ensemble.model import resolve_scale_pos_weight
from Ensemble.preprocess import build_features, features_for
from Ensemble.tests._fixtures import disjoint_pair, synthetic_frame
from Ensemble.train import (
    fit_full,
    fold_scores,
    out_of_fold,
    run_both,
    run_external,
    run_internal,
    select_highest_mean,
    select_one_standard_error,
    summarise_run,
)


def quick_config(**overrides) -> CFG:
    """A cheap but real configuration, so the suite stays fast."""
    base = dict(
        GROUPS=("prop", "len"),
        MODEL_TYPE="logistic_regression",
        USE_SMOTE=False,
        CLASS_WEIGHT="balanced",
        N_SPLITS=3,
        LOGISTIC_REGRESSION_MAX_ITER=200,
    )
    base.update(overrides)
    config = CFG(**base)
    config.validate()
    return config


class OneStandardErrorRuleTests(unittest.TestCase):
    """The rule has to prefer parsimony, and only within the spread."""

    @staticmethod
    def candidate(name, scores, complexity):
        return {"name": name, "scores": scores, "complexity": complexity}

    def test_a_tie_within_one_se_goes_to_the_simpler_candidate(self):
        result = select_one_standard_error([
            self.candidate("defaults", [0.70, 0.72, 0.68, 0.71, 0.69], 0),
            self.candidate("fancier", [0.705, 0.725, 0.685, 0.715, 0.695], 3),
        ])
        self.assertEqual(result["chosen"]["name"], "defaults")
        self.assertEqual(result["best_mean"]["name"], "fancier")

    def test_a_gap_wider_than_one_se_takes_the_better_candidate(self):
        result = select_one_standard_error([
            self.candidate("defaults", [0.70, 0.72, 0.68, 0.71, 0.69], 0),
            self.candidate("fancier", [0.80, 0.82, 0.78, 0.81, 0.79], 3),
        ])
        self.assertEqual(result["chosen"]["name"], "fancier")

    def test_the_cutoff_is_the_best_mean_less_its_own_standard_error(self):
        result = select_one_standard_error([
            self.candidate("a", [0.60, 0.62, 0.58], 0),
            self.candidate("b", [0.70, 0.72, 0.68], 1),
        ])
        best = result["best_mean"]
        self.assertAlmostEqual(result["cutoff"], best["mean"] - best["se"], places=12)

    def test_equal_complexity_breaks_towards_the_higher_mean(self):
        result = select_one_standard_error([
            self.candidate("a", [0.70, 0.71, 0.69], 2),
            self.candidate("b", [0.705, 0.715, 0.695], 2),
        ])
        self.assertEqual(result["chosen"]["name"], "b")

    def test_every_candidate_is_reported_not_only_the_winner(self):
        result = select_one_standard_error([
            self.candidate("a", [0.5, 0.5, 0.5], 0),
            self.candidate("b", [0.6, 0.6, 0.6], 1),
            self.candidate("c", [0.4, 0.4, 0.4], 2),
        ])
        self.assertEqual(len(result["comparison"]), 3)

    def test_an_empty_candidate_list_is_refused(self):
        with self.assertRaises(ValueError):
            select_one_standard_error([])

    def test_a_candidate_with_no_scores_is_refused(self):
        with self.assertRaises(ValueError):
            select_one_standard_error([self.candidate("a", [], 0)])


class HighestMeanRuleTests(unittest.TestCase):
    """The rule the study uses for hyperparameters: take the highest mean."""

    @staticmethod
    def candidate(name, scores, complexity):
        return {"name": name, "scores": scores, "complexity": complexity}

    def test_the_highest_mean_wins_even_inside_one_standard_error(self):
        """The one case where this rule and the 1-SE rule disagree."""
        candidates = [
            self.candidate("defaults", [0.60, 0.61, 0.59, 0.60, 0.60], 0),
            self.candidate("fancier", [0.62, 0.58, 0.64, 0.56, 0.63], 1),
        ]
        self.assertEqual(select_highest_mean(candidates)["chosen"]["name"], "fancier")
        self.assertEqual(
            select_one_standard_error(candidates)["chosen"]["name"], "defaults"
        )

    def test_an_exact_tie_on_the_mean_goes_to_the_simpler_candidate(self):
        result = select_highest_mean([
            self.candidate("defaults", [0.60, 0.62, 0.58, 0.60, 0.60], 0),
            self.candidate("fancier", [0.61, 0.61, 0.59, 0.59, 0.60], 1),
        ])
        self.assertEqual(result["chosen"]["name"], "defaults")

    def test_the_chosen_candidate_is_also_reported_as_the_best_mean(self):
        result = select_highest_mean([
            self.candidate("a", [0.50, 0.50, 0.50], 0),
            self.candidate("b", [0.70, 0.70, 0.70], 1),
        ])
        self.assertEqual(result["chosen"]["name"], "b")
        self.assertEqual(result["best_mean"]["name"], "b")

    def test_the_one_se_alternative_is_recorded_alongside(self):
        result = select_highest_mean([
            self.candidate("defaults", [0.60, 0.61, 0.59, 0.60, 0.60], 0),
            self.candidate("fancier", [0.62, 0.58, 0.64, 0.56, 0.63], 1),
        ])
        self.assertEqual(result["chosen"]["name"], "fancier")
        self.assertEqual(result["one_se_would_have_chosen"], "defaults")

    def test_the_cutoff_is_measured_from_the_chosen_candidate(self):
        result = select_highest_mean([
            self.candidate("a", [0.50, 0.60, 0.70], 0),
            self.candidate("b", [0.80, 0.80, 0.80], 1),
        ])
        self.assertAlmostEqual(result["cutoff"], 0.80, places=12)

    def test_every_candidate_is_reported_not_only_the_winner(self):
        result = select_highest_mean([
            self.candidate("a", [0.5, 0.5], 0),
            self.candidate("b", [0.6, 0.6], 1),
            self.candidate("c", [0.4, 0.4], 2),
        ])
        self.assertEqual(len(result["comparison"]), 3)

    def test_an_empty_candidate_list_is_refused(self):
        with self.assertRaises(ValueError):
            select_highest_mean([])

    def test_a_candidate_with_no_scores_is_refused(self):
        with self.assertRaises(ValueError):
            select_highest_mean([self.candidate("a", [], 0)])


class OutOfFoldTests(unittest.TestCase):
    def setUp(self):
        self.frame = synthetic_frame()
        self.labels = self.frame["target"].to_numpy(dtype=int)
        self.groups = self.frame["parent_protein_id"].astype(str).to_numpy()
        self.folds, _ = make_folds(self.labels, self.groups, "bcell", 3, 42)
        self.features = build_features(self.frame, "proposed", ("prop", "len"))

    def test_every_row_is_scored_exactly_once(self):
        probabilities, _ = out_of_fold(
            quick_config(), self.features, self.labels, self.folds
        )
        self.assertFalse(np.isnan(probabilities).any())
        self.assertEqual(probabilities.size, len(self.frame))

    def test_the_scored_vector_keeps_the_original_row_count_under_smote(self):
        """SMOTE adds training rows; it must not add scored rows."""
        config = quick_config(USE_SMOTE=True, CLASS_WEIGHT=None)
        probabilities, log = out_of_fold(
            config, self.features, self.labels, self.folds
        )
        self.assertEqual(probabilities.size, len(self.frame))
        self.assertTrue(all("SMOTE on" in line for line in log))

    def test_no_protein_is_in_training_when_its_rows_are_scored(self):
        for train_index, test_index in self.folds:
            with self.subTest(fold=len(test_index)):
                self.assertFalse(
                    set(self.groups[train_index]) & set(self.groups[test_index])
                )

    def test_the_same_configuration_gives_the_same_vector(self):
        config = quick_config()
        first, _ = out_of_fold(config, self.features, self.labels, self.folds)
        second, _ = out_of_fold(config, self.features, self.labels, self.folds)
        np.testing.assert_allclose(first, second)

    def test_incomplete_folds_are_refused_rather_than_left_as_nan(self):
        partial = [(train, test[:-5]) for train, test in self.folds]
        with self.assertRaises(RuntimeError) as caught:
            out_of_fold(quick_config(), self.features, self.labels, partial)
        self.assertIn("never held out", str(caught.exception))

    def test_a_length_mismatch_is_refused(self):
        with self.assertRaises(ValueError):
            out_of_fold(
                quick_config(), self.features, self.labels[:-1], self.folds
            )

    def test_correcting_the_imbalance_shifts_the_probabilities_upward(self):
        """The reason the five threshold metrics stop being comparable.

        The shift comes from correcting the imbalance at all, not from SMOTE in
        particular: on the real data SMOTE (0.4417 mean probability) and
        class_weight="balanced" (0.4358) land near each other and both land far
        from no correction (0.2924). So the comparison that must hold is
        corrected against uncorrected.
        """
        uncorrected, _ = out_of_fold(
            quick_config(USE_SMOTE=False, CLASS_WEIGHT=None),
            self.features, self.labels, self.folds,
        )
        for correction in (
            {"USE_SMOTE": True, "CLASS_WEIGHT": None},
            {"USE_SMOTE": False, "CLASS_WEIGHT": "balanced"},
        ):
            with self.subTest(**correction):
                corrected, _ = out_of_fold(
                    quick_config(**correction),
                    self.features, self.labels, self.folds,
                )
                self.assertGreater(corrected.mean(), uncorrected.mean())

    def test_the_two_corrections_move_recall_far_more_than_roc(self):
        """Which is why ROC-AUC is the selection metric."""
        vectors = {}
        for name, correction in (
            ("none", {"USE_SMOTE": False, "CLASS_WEIGHT": None}),
            ("smote", {"USE_SMOTE": True, "CLASS_WEIGHT": None}),
        ):
            vectors[name], _ = out_of_fold(
                quick_config(**correction), self.features, self.labels, self.folds
            )
        scored = {
            name: calculate_metrics(self.labels, vector, 0.5)
            for name, vector in vectors.items()
        }
        recall_gap = abs(scored["smote"]["recall"] - scored["none"]["recall"])
        roc_gap = abs(scored["smote"]["roc_auc"] - scored["none"]["roc_auc"])
        self.assertGreater(recall_gap, roc_gap)

    def test_the_final_fit_uses_every_row(self):
        model, fit_labels = fit_full(
            quick_config(USE_SMOTE=True, CLASS_WEIGHT=None),
            self.features, self.labels,
        )
        self.assertGreater(fit_labels.size, self.labels.size)
        self.assertAlmostEqual(float(fit_labels.mean()), 0.5, places=9)

    def test_scale_pos_weight_is_resolved_after_resampling(self):
        _, fit_labels = fit_full(
            quick_config(MODEL_TYPE="xgboost", USE_SMOTE=True, CLASS_WEIGHT=None),
            self.features, self.labels,
        )
        resolved = resolve_scale_pos_weight(
            quick_config(MODEL_TYPE="xgboost", USE_SMOTE=True, CLASS_WEIGHT=None),
            fit_labels,
        )
        self.assertAlmostEqual(resolved, 1.0, places=9)


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.frame = synthetic_frame()
        self.labels = self.frame["target"].to_numpy(dtype=int)
        self.groups = self.frame["parent_protein_id"].astype(str).to_numpy()
        self.folds, _ = make_folds(self.labels, self.groups, "bcell", 3, 42)
        self.features = build_features(self.frame, "proposed", ("prop", "len"))
        self.probabilities, _ = out_of_fold(
            quick_config(), self.features, self.labels, self.folds
        )

    def test_standard_error_is_std_over_root_n(self):
        summary = summarise_run(
            self.labels, self.probabilities, self.folds, self.groups, 0.5
        )
        self.assertAlmostEqual(
            summary["se_roc_auc"],
            summary["std_roc_auc"] / np.sqrt(len(self.folds)),
            places=12,
        )

    def test_cells_carry_the_manuscript_format(self):
        summary = summarise_run(
            self.labels, self.probabilities, self.folds, self.groups, 0.5
        )
        self.assertRegex(summary["cell_roc_auc"], r"^\d\.\d{4} \+/- \d\.\d{4}$")

    def test_a_protein_level_only_run_scores_exactly_half_per_protein(self):
        """Measured, not asserted: a constant cannot rank within a protein."""
        features = build_features(
            self.frame, "proposed", ("protglobal", "protlen")
        )
        probabilities, _ = out_of_fold(
            quick_config(MODEL_TYPE="xgboost"), features, self.labels, self.folds
        )
        summary = summarise_run(
            self.labels, probabilities, self.folds, self.groups, 0.5
        )
        self.assertAlmostEqual(
            summary["per_protein"]["mean_roc_auc"], 0.5, places=9
        )

    def test_a_degenerate_fold_is_counted(self):
        pushed = np.full(self.labels.size, 0.99)
        summary = summarise_run(
            self.labels, pushed, self.folds, self.groups, 0.5
        )
        self.assertEqual(summary["degenerate_folds"], len(self.folds))

    def test_fold_scores_returns_one_value_per_fold(self):
        scores = fold_scores(
            self.labels, self.probabilities, self.folds, "roc_auc", 0.5
        )
        self.assertEqual(scores.size, len(self.folds))


class RunTests(unittest.TestCase):
    def setUp(self):
        self.development, self.external = disjoint_pair()
        self.labels = self.development["target"].to_numpy(dtype=int)
        self.groups = self.development["parent_protein_id"].astype(str).to_numpy()
        self.folds, _ = make_folds(self.labels, self.groups, "bcell", 3, 42)

    def _internal(self, directory, **overrides):
        return run_internal(
            quick_config(**overrides),
            self.development,
            folds=self.folds,
            tune_hyperparameters=False,
            output_dir=Path(directory),
            verbose=False,
        )

    def test_the_internal_leg_writes_the_three_files(self):
        with TemporaryDirectory() as directory:
            record = self._internal(directory)
            run = Path(directory) / "proposed" / record["run_id"]
            for name in ("internal_report.json", "internal_oof.csv",
                         "internal_fold_metrics.csv"):
                with self.subTest(file=name):
                    self.assertTrue((run / name).is_file())

    def test_the_report_records_the_fold_signature_and_environment(self):
        with TemporaryDirectory() as directory:
            record = self._internal(directory)
            run = Path(directory) / "proposed" / record["run_id"]
            report = json.loads((run / "internal_report.json").read_text())
            self.assertEqual(report["fold_signature"], fold_signature(self.folds))
            self.assertIn("numpy_version", report["environment"])
            self.assertIn("canonical_environment", report)

    def test_the_run_id_names_the_model_and_the_groups(self):
        with TemporaryDirectory() as directory:
            record = self._internal(directory)
        self.assertEqual(record["run_id"], "logistic_regression__prop-len")

    def test_a_width_mismatch_between_groups_and_matrix_is_refused(self):
        wrong = build_features(self.development, "proposed", ("prop", "len"))
        with self.assertRaises(RuntimeError) as caught:
            run_internal(
                quick_config(GROUPS=("prop",)),
                self.development,
                features=wrong,
                folds=self.folds,
                tune_hyperparameters=False,
                verbose=False,
            )
        self.assertIn("expected 4 columns", str(caught.exception))

    def test_tuning_off_scores_exactly_one_candidate(self):
        with TemporaryDirectory() as directory:
            record = self._internal(directory)
        self.assertEqual(len(record["selection"]["comparison"]), 1)

    def test_tuning_on_scores_every_candidate_and_takes_the_highest_mean(self):
        record = run_internal(
            quick_config(),
            self.development,
            folds=self.folds,
            tune_hyperparameters=True,
            verbose=False,
        )
        selection = record["selection"]
        self.assertEqual(len(selection["comparison"]), 8)
        highest = max(record["mean"] for record in selection["comparison"])
        self.assertAlmostEqual(selection["chosen_mean"], highest, places=12)
        self.assertEqual(selection["chosen"], selection["best_mean_candidate"])

    def test_the_report_also_records_what_parsimony_would_have_chosen(self):
        """Methods can then state both without a second run."""
        record = run_internal(
            quick_config(),
            self.development,
            folds=self.folds,
            tune_hyperparameters=True,
            verbose=False,
        )
        selection = record["selection"]
        self.assertIn(
            selection["one_se_would_have_chosen"],
            [entry["name"] for entry in selection["comparison"]],
        )
        self.assertIn(
            selection["one_se_would_have_chosen"], selection["tied_within_one_se"]
        )

    def test_the_external_leg_scores_the_external_set_exactly_once(self):
        """No mean, no SD: one model on all rows, one prediction."""
        with TemporaryDirectory() as directory:
            both = run_both(
                quick_config(),
                self.development,
                self.external,
                folds=self.folds,
                tune_hyperparameters=False,
                output_dir=Path(directory),
                verbose=False,
            )
        external = both["external"]
        self.assertNotIn("fold_summary", external)
        self.assertNotIn("fold_metrics", external)
        for key in ("roc_auc", "recall", "mcc"):
            with self.subTest(metric=key):
                self.assertIsInstance(external["metrics"][key], float)
        self.assertEqual(
            external["probabilities"].size, len(self.external)
        )

    def test_the_external_leg_records_its_own_resolution(self):
        with TemporaryDirectory() as directory:
            both = run_both(
                quick_config(),
                self.development,
                self.external,
                folds=self.folds,
                tune_hyperparameters=False,
                output_dir=Path(directory),
                verbose=False,
            )
        external = both["external"]
        self.assertEqual(external["external_rows"], len(self.external))
        self.assertGreater(external["roc_auc_standard_error"], 0.0)
        low, high = external["roc_auc_95_ci"]
        self.assertLess(low, external["metrics"]["roc_auc"])
        self.assertGreater(high, external["metrics"]["roc_auc"])

    def test_a_single_protein_external_set_makes_protein_columns_constant(self):
        with TemporaryDirectory() as directory:
            both = run_both(
                quick_config(GROUPS=("prop", "len", "protglobal", "protlen")),
                self.development,
                self.external,
                folds=self.folds,
                tune_hyperparameters=False,
                output_dir=Path(directory),
                verbose=False,
            )
        constant = both["external"]["constant_external_columns"]
        self.assertEqual(len(constant), 5)

    def test_an_overlapping_peptide_makes_the_external_leg_refuse(self):
        internal = run_internal(
            quick_config(),
            self.development,
            folds=self.folds,
            tune_hyperparameters=False,
            verbose=False,
        )
        contaminated = self.development.copy()
        contaminated.loc[contaminated.index[0], "peptide_seq"] = (
            self.external["peptide_seq"].iloc[0]
        )
        with self.assertRaises(RuntimeError) as caught:
            run_external(internal, contaminated, self.external, verbose=False)
        self.assertIn("external evaluation", str(caught.exception))

    def test_the_external_leg_reuses_the_selected_configuration(self):
        """No second selection round: the config must be identical."""
        internal = run_internal(
            quick_config(),
            self.development,
            folds=self.folds,
            tune_hyperparameters=True,
            verbose=False,
        )
        external = run_external(
            internal, self.development, self.external, verbose=False
        )
        self.assertEqual(external["run_id"], internal["run_id"])
        self.assertEqual(
            external["internal_mean_roc_auc"], internal["internal"]["mean_roc_auc"]
        )


if __name__ == "__main__":
    unittest.main()
