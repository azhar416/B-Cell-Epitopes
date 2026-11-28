"""Estimator construction, across every classifier the study offers.

Adding a classifier touches three files -- the name list, the hyperparameter
fields, the build branch -- and a mismatch between them fails quietly: a model
whose override names a field that does not exist, or one that silently skips
the scaler it needs. These tests sweep `MODEL_TYPES` rather than naming models
one at a time, so a seventh or an eighth is covered the moment it is declared.
"""

from __future__ import annotations

import unittest
from dataclasses import fields

import numpy as np
from sklearn.pipeline import Pipeline

from Ensemble.CFG import CFG, MODELS_WITHOUT_CLASS_WEIGHT, MODEL_TYPES
from Ensemble.dataset import make_folds
from Ensemble.model import (
    SCALED_MODELS,
    apply_overrides,
    build_model,
    model_weights,
    tuning_candidates,
)
from Ensemble.preprocess import features_for
from Ensemble.tests._fixtures import synthetic_frame
from Ensemble.train import out_of_fold


def config_for(model_type, **extra):
    settings = {
        "FEATURE_SET": "proposed",
        "GROUPS": ("prop", "len"),
        "MODEL_TYPE": model_type,
        "USE_SMOTE": True,
        "CLASS_WEIGHT": None,
        "N_SPLITS": 3,
        "LOGISTIC_REGRESSION_MAX_ITER": 200,
        "MLP_MAX_ITER": 60,
        "HGB_ITERATIONS": 40,
    }
    settings.update(extra)
    return CFG(**settings)


class ConstructionTests(unittest.TestCase):
    def test_every_declared_model_builds(self):
        for model_type in MODEL_TYPES:
            with self.subTest(model=model_type):
                built = build_model(config_for(model_type), [0, 1, 0, 1])
                self.assertIsInstance(built, Pipeline)

    def test_the_classifier_step_is_always_named_classifier(self):
        """Downstream code reaches named_steps["classifier"] without asking."""
        for model_type in MODEL_TYPES:
            with self.subTest(model=model_type):
                built = build_model(config_for(model_type), [0, 1, 0, 1])
                self.assertIn("classifier", built.named_steps)
                self.assertEqual(built.steps[-1][0], "classifier")

    def test_only_the_scaled_models_get_a_scaler(self):
        for model_type in MODEL_TYPES:
            built = build_model(config_for(model_type), [0, 1, 0, 1])
            with self.subTest(model=model_type):
                self.assertEqual(
                    "scaler" in built.named_steps, model_type in SCALED_MODELS
                )

    def test_an_unknown_model_is_refused(self):
        with self.assertRaises(ValueError):
            CFG(MODEL_TYPE="telepathy").validate()

    def test_a_scaled_model_is_one_that_needs_scaling(self):
        """k-NN is in the list because unscaled it measures length alone."""
        self.assertIn("knn", SCALED_MODELS)
        self.assertIn("logistic_regression", SCALED_MODELS)
        self.assertNotIn("random_forest", SCALED_MODELS)
        self.assertNotIn("hist_gradient_boosting", SCALED_MODELS)


class ClassWeightTests(unittest.TestCase):
    """The asymmetry is named in CFG, so the name has to stay true."""

    def test_the_listed_models_really_take_no_class_weight(self):
        for model_type in MODELS_WITHOUT_CLASS_WEIGHT:
            built = build_model(config_for(model_type), [0, 1, 0, 1])
            with self.subTest(model=model_type):
                self.assertNotIn(
                    "class_weight",
                    built.named_steps["classifier"].get_params(),
                )

    def test_every_model_corrects_the_imbalance_in_exactly_one_known_way(self):
        """Three mechanisms exist and every model uses exactly one of them.

        class_weight for five of them, scale_pos_weight for XGBoost, and
        nothing at all for the two in MODELS_WITHOUT_CLASS_WEIGHT -- which is
        why the study corrects with SMOTE, the one mechanism that applies to
        all seven identically.
        """
        for model_type in MODEL_TYPES:
            params = build_model(
                config_for(model_type), [0, 1, 0, 1]
            ).named_steps["classifier"].get_params()
            has_weight = "class_weight" in params
            has_scale = "scale_pos_weight" in params
            with self.subTest(model=model_type):
                if model_type in MODELS_WITHOUT_CLASS_WEIGHT:
                    self.assertFalse(has_weight or has_scale)
                elif model_type == "xgboost":
                    self.assertTrue(has_scale)
                    self.assertFalse(has_weight)
                else:
                    self.assertTrue(has_weight)
                    self.assertFalse(has_scale)

    def test_a_balanced_weight_reaches_the_estimator(self):
        for model_type in MODEL_TYPES:
            if model_type in MODELS_WITHOUT_CLASS_WEIGHT or model_type == "xgboost":
                continue
            config = config_for(model_type, USE_SMOTE=False, CLASS_WEIGHT="balanced")
            built = build_model(config, [0, 1, 0, 1])
            with self.subTest(model=model_type):
                self.assertEqual(
                    built.named_steps["classifier"].get_params()["class_weight"],
                    "balanced",
                )

    def test_balanced_subsample_stays_restricted_to_the_forests(self):
        for model_type in MODEL_TYPES:
            config = CFG(MODEL_TYPE=model_type, CLASS_WEIGHT="balanced_subsample")
            with self.subTest(model=model_type):
                if model_type in ("random_forest", "extra_trees"):
                    config.validate()
                else:
                    with self.assertRaises(ValueError):
                        config.validate()


class TuningCandidateTests(unittest.TestCase):
    def test_every_model_offers_the_same_number_of_candidates(self):
        """Otherwise one model pays a larger maximum than the others."""
        counts = {
            model_type: len(tuning_candidates(config_for(model_type)))
            for model_type in MODEL_TYPES
        }
        self.assertEqual(set(counts.values()), {8}, counts)

    def test_candidate_zero_is_always_the_configuration_as_given(self):
        for model_type in MODEL_TYPES:
            with self.subTest(model=model_type):
                self.assertIsNone(tuning_candidates(config_for(model_type))[0])

    def test_tuning_off_leaves_exactly_the_default(self):
        for model_type in MODEL_TYPES:
            with self.subTest(model=model_type):
                self.assertEqual(
                    tuning_candidates(config_for(model_type), tune=False), [None]
                )

    def test_every_override_names_a_field_that_exists(self):
        known = {field.name for field in fields(CFG)}
        for model_type in MODEL_TYPES:
            for override in tuning_candidates(config_for(model_type))[1:]:
                with self.subTest(model=model_type, override=override):
                    self.assertTrue(set(override) <= known, set(override) - known)

    def test_every_override_builds_a_model(self):
        for model_type in MODEL_TYPES:
            config = config_for(model_type)
            for override in tuning_candidates(config)[1:]:
                with self.subTest(model=model_type, override=override):
                    build_model(apply_overrides(config, override), [0, 1, 0, 1])

    def test_an_override_naming_a_missing_field_is_refused(self):
        with self.assertRaises(ValueError) as caught:
            apply_overrides(config_for("knn"), {"KNN_NONSENSE": 3})
        self.assertIn("KNN_NONSENSE", str(caught.exception))

    def test_the_knn_candidates_reach_beyond_the_textbook_five(self):
        """SMOTE interpolates, so a small neighbourhood can be all synthetic."""
        neighbours = {
            override["KNN_NEIGHBORS"]
            for override in tuning_candidates(config_for("knn"))[1:]
            if "KNN_NEIGHBORS" in override
        }
        self.assertTrue(max(neighbours) >= 51, neighbours)


class ValidationTests(unittest.TestCase):
    def test_a_non_positive_k_is_refused(self):
        with self.assertRaises(ValueError):
            config_for("knn", KNN_NEIGHBORS=0).validate()

    def test_an_unknown_weighting_is_refused(self):
        with self.assertRaises(ValueError):
            config_for("knn", KNN_WEIGHTS="telepathy").validate()

    def test_a_metric_other_than_manhattan_or_euclidean_is_refused(self):
        with self.assertRaises(ValueError):
            config_for("knn", KNN_P=3).validate()

    def test_smote_and_class_weight_together_are_still_refused(self):
        for model_type in MODEL_TYPES:
            with self.subTest(model=model_type):
                with self.assertRaises(ValueError):
                    CFG(
                        MODEL_TYPE=model_type,
                        USE_SMOTE=True,
                        CLASS_WEIGHT="balanced",
                    ).validate()


class WeightTests(unittest.TestCase):
    EXPOSES_WEIGHTS = ("random_forest", "extra_trees", "xgboost",
                       "logistic_regression")

    def setUp(self):
        self.frame = synthetic_frame()
        self.features = features_for(config_for("random_forest"), self.frame)
        self.labels = self.frame["target"].to_numpy(dtype=int)

    def test_the_tree_and_linear_models_report_one_weight_per_column(self):
        for model_type in self.EXPOSES_WEIGHTS:
            config = config_for(model_type)
            fitted = build_model(config, self.labels)
            fitted.fit(self.features, self.labels)
            weights = model_weights(fitted, self.features.columns)
            with self.subTest(model=model_type):
                self.assertIsNotNone(weights)
                self.assertEqual(weights.size, self.features.shape[1])

    def test_the_others_report_none_rather_than_something_misread(self):
        for model_type in ("mlp", "knn", "hist_gradient_boosting"):
            config = config_for(model_type)
            fitted = build_model(config, self.labels)
            fitted.fit(self.features, self.labels)
            with self.subTest(model=model_type):
                self.assertIsNone(model_weights(fitted, self.features.columns))

    def test_every_model_is_covered_by_one_of_the_two_cases(self):
        self.assertEqual(
            set(self.EXPOSES_WEIGHTS) | {"mlp", "knn", "hist_gradient_boosting"},
            set(MODEL_TYPES),
        )


class OutOfFoldTests(unittest.TestCase):
    """Every model has to produce a usable out-of-fold vector, new ones too."""

    @classmethod
    def setUpClass(cls):
        cls.frame = synthetic_frame()
        cls.labels = cls.frame["target"].to_numpy(dtype=int)
        groups = cls.frame["parent_protein_id"].astype(str).to_numpy()
        cls.folds, _ = make_folds(cls.labels, groups, "bcell", 3, 42)
        cls.features = features_for(config_for("random_forest"), cls.frame)

    def test_each_model_scores_every_row_exactly_once(self):
        for model_type in MODEL_TYPES:
            config = config_for(model_type)
            probabilities, _ = out_of_fold(
                config, self.features, self.labels, self.folds
            )
            with self.subTest(model=model_type):
                self.assertEqual(probabilities.size, self.labels.size)
                self.assertFalse(np.isnan(probabilities).any())
                self.assertTrue(((probabilities >= 0) & (probabilities <= 1)).all())

    def test_the_two_new_models_are_deterministic_given_the_rows(self):
        for model_type in ("knn", "hist_gradient_boosting"):
            config = config_for(model_type)
            first, _ = out_of_fold(config, self.features, self.labels, self.folds)
            second, _ = out_of_fold(config, self.features, self.labels, self.folds)
            with self.subTest(model=model_type):
                np.testing.assert_allclose(first, second)

    def test_scaling_changes_what_knn_predicts(self):
        """The reason k-NN is in SCALED_MODELS, measured rather than asserted."""
        config = config_for("knn")
        scaled, _ = out_of_fold(config, self.features, self.labels, self.folds)

        unscaled = np.full(self.labels.size, np.nan)
        for train_index, test_index in self.folds:
            pipeline = build_model(config, self.labels[train_index])
            bare = pipeline.named_steps["classifier"]
            bare.fit(self.features.iloc[train_index], self.labels[train_index])
            unscaled[test_index] = bare.predict_proba(
                self.features.iloc[test_index]
            )[:, 1]
        self.assertFalse(np.allclose(scaled, unscaled))


if __name__ == "__main__":
    unittest.main()
