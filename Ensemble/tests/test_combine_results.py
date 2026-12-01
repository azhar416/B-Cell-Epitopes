"""Assembling three differently shaped arms into one file.

The risk here is quiet, not loud: a cell that was never measured becoming a
zero, a `mean +/- SD` losing its SD, or a holdout row and a cross-validated row
for the same configuration being merged as if they measured the same thing.
These tests are about those three, and about the file staying readable when an
arm has not run yet.
"""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from Ensemble.combine_results import VIEWS as combine_results_VIEWS
from Ensemble.combine_results import (
    COLUMNS,
    arm_of,
    normalise_combination,
    normalise_model,
    METRIC_COLUMNS,
    inflation,
    summary,
    write_summary,
    METRIC_COLUMNS,
    combine,
    split_cell,
    wide,
    write,
)

INTERNAL = pd.DataFrame([
    {"Feature Set": "FS-1 (Cihan et al. 2022)", "Combination": "-", "Model": "RF", "Columns": 11,
     "ROC AUC": "0.6330 +/- 0.0751", "PR AUC": "0.4144 +/- 0.1128",
     "Accuracy": "0.4774 +/- 0.0939", "Recall": "0.8741 +/- 0.0461",
     "Precision": "0.3515 +/- 0.1010", "F1 Score": "0.4944 +/- 0.1088",
     "MCC": "0.1999 +/- 0.1102", "Per-protein ROC": "0.5972", "Note": ""},
])
EXTERNAL = pd.DataFrame([
    {"Feature Set": "FS-1 (Cihan et al. 2022)", "Combination": "-", "Model": "RF", "Columns": 11,
     "ROC AUC": "0.6916", "PR AUC": "0.4601", "Accuracy": "0.8201",
     "Recall": "0.3592", "Precision": "0.6727", "F1 Score": "0.4684",
     "MCC": "0.3985", "Note": "5 column(s) constant here"},
])
HOLDOUT = pd.DataFrame([
    {"Feature Set": "FS-1 (Cihan et al. 2022)", "Combination": "-", "Model": "RF", "Columns": 11,
     "ROC AUC": "0.9605", "PR AUC": "0.9100", "Accuracy": "0.9000",
     "Recall": "0.9000", "Precision": "0.9000", "F1 Score": "0.9000",
     "MCC": "0.8000"},
])
ENSEMBLE_INTERNAL = pd.DataFrame([
    {"partition": "P6", "members": "PLP + AAC+FLANK", "voting": "soft",
     "columns": 72, "cell_roc_auc": "0.6704 +/- 0.0373",
     "per_protein_mean": 0.6106, "admitted": False},
])
ENSEMBLE_EXTERNAL = pd.DataFrame([
    {"partition": "P6", "members": "PLP + AAC+FLANK", "voting": "soft",
     "columns": 72, "external_roc_auc": 0.7542, "external_pr_auc": 0.4394,
     "external_accuracy": 0.5974, "external_recall": 0.9320,
     "external_precision": 0.3466, "external_f1": 0.5053,
     "external_mcc": 0.3670, "degenerate": False},
])


LEAK_ENSEMBLE_INTERNAL = pd.DataFrame([
    {"partition": "P6", "members": "PLP + AAC+FLANK", "voting": "soft",
     "mode": "holdout", "columns": 72, "cell_roc_auc": "0.9311",
     "per_protein_mean": 0.8042, "passes_all_three": True},
    # Deliberately a different partition, and the highest internal number in
    # the whole frame: if the summary ever chooses its ensemble row without
    # fixing the protocol, this is the row it picks.
    {"partition": "P1", "members": "PL + AAC", "voting": "rank",
     "mode": "holdout", "columns": 25, "cell_roc_auc": "0.9502",
     "per_protein_mean": 0.8100, "passes_all_three": False},
])
LEAK_ENSEMBLE_EXTERNAL = pd.DataFrame([
    {"partition": "P6", "members": "PLP + AAC+FLANK", "voting": "soft",
     "columns": 72, "external_roc_auc": 0.7001, "external_pr_auc": 0.4001,
     "external_accuracy": 0.6001, "external_recall": 0.9001,
     "external_precision": 0.3001, "external_f1": 0.5001,
     "external_mcc": 0.3001, "degenerate": False},
])


def build_tree(root, *, leak=True, ensemble=True, leak_ensemble=False):
    root = Path(root)
    (root / "FS1").mkdir(parents=True)
    INTERNAL.to_csv(root / "FS1" / "internal_table.tsv", sep="\t", index=False)
    EXTERNAL.to_csv(root / "FS1" / "external_table.tsv", sep="\t", index=False)
    if leak:
        (root / "Leak").mkdir()
        HOLDOUT.to_csv(root / "Leak" / "holdout_internal.csv", index=False)
        if leak_ensemble:
            LEAK_ENSEMBLE_INTERNAL.to_csv(
                root / "Leak" / "ensemble_internal.csv", index=False
            )
            LEAK_ENSEMBLE_EXTERNAL.to_csv(
                root / "Leak" / "ensemble_external.csv", index=False
            )
    if ensemble:
        (root / "proposed").mkdir()
        ENSEMBLE_INTERNAL.to_csv(
            root / "proposed" / "ensemble_internal.csv", index=False
        )
        ENSEMBLE_EXTERNAL.to_csv(
            root / "proposed" / "ensemble_external.csv", index=False
        )
    return root


class CellTests(unittest.TestCase):
    def test_a_mean_and_sd_splits_into_two_numbers(self):
        self.assertEqual(split_cell("0.6330 +/- 0.0751"), (0.6330, 0.0751))

    def test_a_single_value_has_no_sd(self):
        self.assertEqual(split_cell("0.6916"), (0.6916, None))

    def test_an_unmeasured_cell_stays_unmeasured(self):
        """The failure that would be invisible: a missing value becoming zero."""
        for cell in ("-", "", "n/a", None, float("nan"), "nan"):
            with self.subTest(cell=cell):
                self.assertEqual(split_cell(cell), (None, None))

    def test_text_that_is_not_a_number_is_refused_rather_than_coerced(self):
        self.assertEqual(split_cell("degenerate"), (None, None))

    def test_whitespace_around_a_cell_does_not_matter(self):
        self.assertEqual(split_cell("  0.5000 +/- 0.0100 "), (0.5000, 0.0100))

    def test_a_negative_value_survives(self):
        self.assertEqual(split_cell("-0.0688"), (-0.0688, None))
        self.assertEqual(split_cell("-0.0380 +/- 0.0181"), (-0.0380, 0.0181))


class NormalisationTests(unittest.TestCase):
    """The two arms spell the same configuration differently.

    If that is not reconciled the combined table still builds and simply has
    nothing to compare -- a silent failure, which is why it is tested.
    """

    def test_a_raw_model_type_becomes_its_label(self):
        self.assertEqual(normalise_model("random_forest"), "RF")
        self.assertEqual(normalise_model("stacked_ensemble"), "STACK")

    def test_a_label_is_left_alone(self):
        for label in ("RF", "XGBOOST", "SVM", "HGB"):
            with self.subTest(label=label):
                self.assertEqual(normalise_model(label), label)

    def test_both_spellings_meet_in_the_middle(self):
        self.assertEqual(normalise_model("random_forest"), normalise_model("RF"))

    def test_an_unknown_name_is_passed_through_rather_than_dropped(self):
        self.assertEqual(normalise_model("something_new"), "something_new")

    def test_the_two_separators_agree(self):
        self.assertEqual(
            normalise_combination("aac, flank, len"),
            normalise_combination("aac + flank + len"),
        )
        self.assertEqual(normalise_combination("aac, flank, len"),
                         "aac + flank + len")

    def test_a_missing_combination_stays_missing(self):
        for value in ("-", "", "   "):
            with self.subTest(value=value):
                self.assertEqual(normalise_combination(value), "-")

    def test_the_group_order_is_preserved(self):
        """Both arms write canonical order, so reordering would be wrong."""
        self.assertEqual(
            normalise_combination("prop, len, protglobal, protlen"),
            "prop + len + protglobal + protlen",
        )

    def test_a_holdout_row_pairs_with_its_cross_validated_twin(self):
        with TemporaryDirectory() as directory:
            root = Path(build_tree(directory))
            raw = HOLDOUT.copy()
            raw["Model"] = "random_forest"
            raw["Combination"] = "-"
            raw.to_csv(root / "Leak" / "holdout_internal.csv", index=False)
            frame = combine(root, verbose=False)
        paired = frame.loc[
            (frame["metric"] == "ROC AUC") & (frame["leg"] == "internal")
            & (frame["model"] == "RF")
        ]
        self.assertEqual(set(paired["protocol"]), {"grouped-cv", "holdout"})


class ArmTests(unittest.TestCase):
    """The arm has to mean the same thing under both protocols."""

    def test_the_proposed_set_is_the_proposed_arm(self):
        self.assertEqual(arm_of("Proposed"), "proposed")
        self.assertEqual(arm_of("proposed"), "proposed")

    def test_every_published_set_is_the_published_arm(self):
        for name in ("FS-1 (Cihan et al. 2022)", "FS-4 (BLMPred 2026)"):
            with self.subTest(feature_set=name):
                self.assertEqual(arm_of(name), "published")

    def test_the_same_configuration_carries_one_arm_under_both_protocols(self):
        with TemporaryDirectory() as directory:
            frame = combine(build_tree(directory), verbose=False)
        for _, group in frame.groupby(["feature_set", "configuration", "model"]):
            with self.subTest(configuration=group["configuration"].iloc[0]):
                self.assertEqual(group["arm"].nunique(), 1)


class CombineTests(unittest.TestCase):
    def test_a_directory_without_tables_is_refused(self):
        with TemporaryDirectory() as directory:
            (Path(directory) / "empty").mkdir()
            with self.assertRaises(FileNotFoundError):
                combine(directory, verbose=False)

    def test_a_missing_root_is_refused(self):
        with self.assertRaises(FileNotFoundError):
            combine("nowhere-at-all", verbose=False)

    def test_the_schema_is_fixed(self):
        with TemporaryDirectory() as directory:
            frame = combine(build_tree(directory), verbose=False)
        self.assertEqual(list(frame.columns), list(COLUMNS))

    def test_the_two_protocols_stay_apart(self):
        """They are two measurements of different things, not of one thing."""
        with TemporaryDirectory() as directory:
            frame = combine(build_tree(directory), verbose=False)
        self.assertEqual(set(frame["protocol"]), {"grouped-cv", "holdout"})
        same = frame.loc[
            frame["feature_set"].str.startswith("FS-1 ")
            & (frame["metric"] == "ROC AUC")
            & (frame["leg"] == "internal")
        ]
        self.assertEqual(len(same), 2)
        self.assertEqual(same["protocol"].nunique(), 2)

    def test_the_cross_validated_rows_keep_their_sd(self):
        with TemporaryDirectory() as directory:
            frame = combine(build_tree(directory), verbose=False)
        grouped = frame.loc[
            (frame["protocol"] == "grouped-cv") & (frame["leg"] == "internal")
            & (frame["metric"] == "ROC AUC") & (frame["arm"] == "published")
        ].iloc[0]
        self.assertAlmostEqual(grouped["value"], 0.6330)
        self.assertAlmostEqual(grouped["sd"], 0.0751)

    def test_the_single_split_rows_have_no_sd(self):
        with TemporaryDirectory() as directory:
            frame = combine(build_tree(directory), verbose=False)
        holdout = frame.loc[frame["protocol"] == "holdout"]
        self.assertTrue(holdout["sd"].isna().all())

    def test_every_metric_of_a_row_is_carried(self):
        with TemporaryDirectory() as directory:
            frame = combine(build_tree(directory), verbose=False)
        internal = frame.loc[
            (frame["arm"] == "published") & (frame["leg"] == "internal")
        ]
        self.assertEqual(
            set(internal["metric"]),
            set(METRIC_COLUMNS) | {"Per-protein ROC"},
        )

    def test_per_protein_is_internal_only(self):
        with TemporaryDirectory() as directory:
            frame = combine(build_tree(directory), verbose=False)
        per_protein = frame.loc[frame["metric"] == "Per-protein ROC"]
        self.assertEqual(set(per_protein["leg"]), {"internal"})

    def test_the_ensemble_keeps_every_metric_the_selection_stored(self):
        """The gap that survived two fixes: data had seven, the reader took one."""
        from Ensemble.evaluation import METRICS
        wide_ensemble = ENSEMBLE_INTERNAL.copy()
        for key, _ in METRICS:
            wide_ensemble[f"cell_{key}"] = "0.5000 +/- 0.0100"
        with TemporaryDirectory() as directory:
            root = Path(build_tree(directory))
            wide_ensemble.to_csv(
                root / "proposed" / "ensemble_internal.csv", index=False
            )
            frame = combine(root, verbose=False)
        present = set(frame.loc[
            (frame["arm"] == "ensemble") & (frame["leg"] == "internal"),
            "metric",
        ])
        for _, label in METRICS:
            self.assertIn(label, present)

    def test_an_older_ensemble_file_still_loads(self):
        """Files written before the fix carry only ROC AUC; that is not an error."""
        with TemporaryDirectory() as directory:
            frame = combine(build_tree(directory), verbose=False)
        present = set(frame.loc[
            (frame["arm"] == "ensemble") & (frame["leg"] == "internal"),
            "metric",
        ])
        self.assertEqual(present, {"ROC AUC", "Per-protein ROC"})

    def test_the_ensemble_rows_carry_the_verdict_from_the_legacy_column(self):
        with TemporaryDirectory() as directory:
            frame = combine(build_tree(directory), verbose=False)
        ensemble = frame.loc[frame["arm"] == "ensemble"]
        self.assertTrue(
            ensemble["note"].str.contains("did not pass all three").all()
        )
        self.assertIn("P6", ensemble["configuration"].iloc[0])

    def test_the_external_note_survives(self):
        with TemporaryDirectory() as directory:
            frame = combine(build_tree(directory), verbose=False)
        note = frame.loc[
            (frame["arm"] == "published") & (frame["leg"] == "external")
        ]["note"].iloc[0]
        self.assertIn("constant here", note)

    def test_an_arm_that_has_not_run_is_simply_absent(self):
        with TemporaryDirectory() as directory:
            frame = combine(
                build_tree(directory, leak=False, ensemble=False), verbose=False
            )
        self.assertEqual(set(frame["protocol"]), {"grouped-cv"})
        self.assertNotIn("ensemble", set(frame["arm"]))

    def test_no_value_is_missing(self):
        """A row exists only when something was measured."""
        with TemporaryDirectory() as directory:
            frame = combine(build_tree(directory), verbose=False)
        self.assertFalse(frame["value"].isna().any())


class LeakyEnsembleTests(unittest.TestCase):
    """The ensemble exists in both arms, and the two must not merge.

    `_ensemble_rows` used to hardcode the protocol, so an ensemble table found
    under Leak/ was filed as grouped-cv -- which would have put a leaky number
    and a grouped number in the same cell of the comparison with nothing to
    tell them apart.
    """

    def setUp(self):
        self._directory = TemporaryDirectory()
        root = Path(self._directory.name)
        build_tree(root, leak_ensemble=True)
        self.frame = combine(root, verbose=False)

    def tearDown(self):
        self._directory.cleanup()

    def test_the_leaky_ensemble_is_filed_under_the_leaky_protocol(self):
        ensemble = self.frame.loc[self.frame["arm"] == "ensemble"]
        protocols = set(ensemble["protocol"])
        self.assertIn("holdout", protocols)
        self.assertIn("grouped-cv", protocols)

    def test_the_same_partition_appears_once_per_protocol(self):
        rows = self.frame.loc[
            (self.frame["arm"] == "ensemble")
            & (self.frame["metric"] == "ROC AUC")
            & (self.frame["configuration"].str.startswith("P6"))
        ]
        self.assertEqual(
            dict(zip(rows["protocol"], rows["value"])),
            {"grouped-cv": 0.6704, "holdout": 0.9311},
        )

    def test_the_note_follows_the_verdict_row_by_row(self):
        leaky = self.frame.loc[
            (self.frame["arm"] == "ensemble")
            & (self.frame["protocol"] == "holdout")
        ]
        passing = leaky.loc[leaky["configuration"].str.startswith("P6")]
        failing = leaky.loc[leaky["configuration"].str.startswith("P1")]
        self.assertFalse(passing.empty)
        self.assertFalse(failing.empty)
        self.assertTrue((passing["note"] == "").all())
        self.assertTrue(
            failing["note"].str.contains("did not pass all three").all()
        )

    def test_the_new_verdict_column_is_read(self):
        # The leaky fixture sets `passes_all_three`, the grouped one the old
        # `admitted`. Both have to be understood, or one arm loses its note.
        grouped = self.frame.loc[
            (self.frame["arm"] == "ensemble")
            & (self.frame["protocol"] == "grouped-cv")
        ]
        self.assertTrue(
            grouped["note"].str.contains("did not pass all three").all()
        )


class WriteTests(unittest.TestCase):
    def test_the_file_round_trips_as_tab_separated(self):
        with TemporaryDirectory() as directory:
            root = build_tree(directory)
            path = write(root, verbose=False)
            self.assertTrue(path.is_file())
            reread = pd.read_csv(path, sep="\t")
        self.assertEqual(list(reread.columns), list(COLUMNS))
        self.assertGreater(len(reread), 0)

    def test_a_destination_can_be_named(self):
        with TemporaryDirectory() as directory:
            root = build_tree(directory)
            target = Path(directory) / "elsewhere" / "combined.tsv"
            path = write(root, target, verbose=False)
        self.assertEqual(path, target)


class SummaryViewTests(unittest.TestCase):
    """Both protocols have an internal AND an external leg; so must the table.

    `VIEWS` carried three entries, so the leaky arm's external measurements --
    149 of them in the real study -- never reached the summary. That column is
    the control the whole protocol argument rests on: it is the one that
    barely moves, which is what makes the internal move attributable to the
    leak rather than to a harder task.
    """

    def setUp(self):
        self._directory = TemporaryDirectory()
        self.root = Path(self._directory.name)
        build_tree(self.root, leak_ensemble=True)
        self.table = summary(self.root, verbose=False)

    def tearDown(self):
        self._directory.cleanup()

    def test_all_four_views_are_declared(self):
        self.assertEqual(
            {(protocol, leg) for protocol, leg, _ in combine_results_VIEWS},
            {("grouped-cv", "internal"), ("grouped-cv", "external"),
             ("holdout", "internal"), ("holdout", "external")},
        )

    def test_the_leaky_external_leg_reaches_the_table(self):
        views = set(self.table["View"])
        self.assertIn("ungrouped 80/20, external (SARS)", views)

    def test_every_view_name_is_distinct(self):
        names = [view for _, _, view in combine_results_VIEWS]
        self.assertEqual(len(names), len(set(names)))


class EnsembleSelectionTests(unittest.TestCase):
    """The headline ensemble is chosen on the honest number.

    The single-model block always fixed the protocol before taking the best;
    the ensemble block did not. Once the leaky arm existed its internal ROC
    (~0.90) dominated the grouped arm's (~0.67), so the study's headline
    ensemble would have been whichever configuration the discredited protocol
    liked most.
    """

    def setUp(self):
        self._directory = TemporaryDirectory()
        self.root = Path(self._directory.name)
        build_tree(self.root, leak_ensemble=True)
        self.table = summary(self.root, verbose=False)
        self.ensemble = self.table.loc[
            self.table["Type"] == "disjoint-feature ensemble"
        ]

    def tearDown(self):
        self._directory.cleanup()

    def test_the_ensemble_row_exists(self):
        self.assertFalse(self.ensemble.empty)

    def test_it_is_the_grouped_arms_best_not_the_leaky_arms(self):
        # Grouped best is P6 (0.6704). Leaky best is P1 (0.9502), which is the
        # highest number anywhere in the frame.
        configurations = set(self.ensemble["Configuration"])
        self.assertEqual(len(configurations), 1)
        chosen = configurations.pop()
        self.assertTrue(
            chosen.startswith("P6"),
            f"the ensemble row was chosen on the leaky number: {chosen!r}",
        )
        self.assertFalse(chosen.startswith("P1"))

    def test_the_chosen_ensemble_still_reports_its_leaky_numbers(self):
        # Choosing on the grouped number must not drop the leaky view: the
        # comparison needs the same configuration under both protocols.
        views = set(self.ensemble["View"])
        self.assertIn("grouped CV, internal", views)
        self.assertIn("ungrouped 80/20, internal", views)


class SummaryTests(unittest.TestCase):
    """The readable table: one row per method and view, all seven metrics."""

    def _tree(self, directory):
        from Ensemble.CFG import REFERENCE_MODELS
        root = Path(build_tree(directory))
        raw = HOLDOUT.copy()
        raw["Model"] = "random_forest"
        raw.to_csv(root / "Leak" / "holdout_internal.csv", index=False)
        original = dict(REFERENCE_MODELS)
        for key in REFERENCE_MODELS:
            REFERENCE_MODELS[key] = None
        REFERENCE_MODELS["perbandingan_1"] = "random_forest"
        return root, original

    def _restore(self, original):
        from Ensemble.CFG import REFERENCE_MODELS
        REFERENCE_MODELS.clear()
        REFERENCE_MODELS.update(original)

    def _summary(self, directory):
        root, original = self._tree(directory)
        try:
            return summary(root, verbose=False)
        finally:
            self._restore(original)

    def test_every_metric_is_a_column(self):
        """The whole point of the shape: no metric is missing from a row."""
        with TemporaryDirectory() as directory:
            table = self._summary(directory)
        for metric in METRIC_COLUMNS:
            self.assertIn(metric, table.columns)

    def test_it_is_short_enough_to_read(self):
        with TemporaryDirectory() as directory:
            table = self._summary(directory)
        self.assertLessEqual(len(table), 40)
        self.assertGreater(len(table), 0)

    def test_each_method_appears_once_per_view(self):
        with TemporaryDirectory() as directory:
            table = self._summary(directory)
        self.assertFalse(table.duplicated(["Method", "View"]).any())

    def test_the_three_views_are_named(self):
        with TemporaryDirectory() as directory:
            table = self._summary(directory)
        self.assertTrue(
            set(table["View"]) <= {
                "grouped CV, internal", "grouped CV, external (SARS)",
                "ungrouped 80/20, internal",
            }
        )

    def test_the_cross_validated_view_keeps_its_spread(self):
        with TemporaryDirectory() as directory:
            table = self._summary(directory)
        row = table.loc[table["View"] == "grouped CV, internal"].iloc[0]
        self.assertIn("+/-", row["ROC AUC"])

    def test_the_single_split_views_carry_no_spread(self):
        with TemporaryDirectory() as directory:
            table = self._summary(directory)
        for view in ("grouped CV, external (SARS)", "ungrouped 80/20, internal"):
            rows = table.loc[table["View"] == view]
            for _, row in rows.iterrows():
                with self.subTest(view=view, method=row["Method"]):
                    self.assertNotIn("+/-", row["ROC AUC"])

    def test_a_metric_that_was_never_measured_is_a_dash(self):
        """Never a zero, and never a blank that could be read as one."""
        with TemporaryDirectory() as directory:
            table = self._summary(directory)
        cells = table[list(METRIC_COLUMNS)].to_numpy().ravel()
        self.assertTrue(all(cell == "-" or cell[0].isdigit() or cell[0] == "-"
                            for cell in cells))

    def test_a_view_a_method_never_ran_is_absent_not_blank(self):
        with TemporaryDirectory() as directory:
            table = self._summary(directory)
        ensemble = table.loc[table["Type"].str.contains("ensemble")]
        self.assertNotIn("ungrouped 80/20, internal", set(ensemble["View"]))

    def test_provenance_and_model_type_are_separate_columns(self):
        """Jain's published method is itself an ensemble; one column hid that."""
        with TemporaryDirectory() as directory:
            table = self._summary(directory)
        self.assertIn("Source", table.columns)
        self.assertIn("Type", table.columns)
        self.assertTrue(set(table["Source"]) <= {"published", "proposed"})

    def test_a_published_stacking_method_is_marked_as_an_ensemble(self):
        from Ensemble.CFG import REFERENCE_MODELS
        from Ensemble.combine_results import ENSEMBLE_MODELS
        self.assertIn("stacked_ensemble", ENSEMBLE_MODELS)
        with TemporaryDirectory() as directory:
            root = Path(build_tree(directory))
            original = dict(REFERENCE_MODELS)
            for key in REFERENCE_MODELS:
                REFERENCE_MODELS[key] = None
            REFERENCE_MODELS["perbandingan_1"] = "stacked_ensemble"
            stacked = INTERNAL.copy()
            stacked["Model"] = "STACK"
            stacked.to_csv(root / "FS1" / "internal_table.tsv",
                           sep="	", index=False)
            try:
                table = summary(root, verbose=False)
            finally:
                REFERENCE_MODELS.clear(); REFERENCE_MODELS.update(original)
        row = table.loc[table["Source"] == "published"].iloc[0]
        self.assertEqual(row["Type"], "stacking ensemble")

    def test_the_ensemble_carries_the_verdict_from_the_legacy_column(self):
        with TemporaryDirectory() as directory:
            table = self._summary(directory)
        ensemble = table.loc[table["Type"].str.contains("ensemble")]
        self.assertTrue(
            ensemble["Note"].str.contains("did not pass all three").all()
        )

    def test_methods_are_ordered_by_the_cross_validated_figure(self):
        with TemporaryDirectory() as directory:
            table = self._summary(directory)
        order, seen = [], set()
        for method in table["Method"]:
            if method not in seen:
                seen.add(method)
                order.append(method)
        values = []
        for method in order:
            cell = table.loc[
                (table["Method"] == method)
                & (table["View"] == "grouped CV, internal"), "ROC AUC"
            ]
            values.append(float(cell.iloc[0].split(" ")[0]))
        self.assertEqual(values, sorted(values, reverse=True))

    def test_it_writes_a_tab_separated_file(self):
        with TemporaryDirectory() as directory:
            root, original = self._tree(directory)
            try:
                path = write_summary(root, verbose=False)
                reread = pd.read_csv(path, sep="	")
            finally:
                self._restore(original)
        self.assertEqual(path.name, "summary.tsv")
        for metric in METRIC_COLUMNS:
            self.assertIn(metric, reread.columns)


    def test_fs1_does_not_pick_up_fs1b_rows(self):
        """`startswith` would: 'FS-1b ...' starts with 'FS-1'."""
        from Ensemble.CFG import REFERENCE_MODELS
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "FS1").mkdir(parents=True)
            both = pd.concat([
                INTERNAL.assign(**{"Feature Set": "FS-1 (Cihan 2022)"}),
                INTERNAL.assign(**{"Feature Set": "FS-1b (Cihan peptide)",
                                   "ROC AUC": "0.1111 +/- 0.0001"}),
            ])
            both.to_csv(root / "FS1" / "internal_table.tsv", sep="	", index=False)
            original = dict(REFERENCE_MODELS)
            for key in REFERENCE_MODELS:
                REFERENCE_MODELS[key] = None
            REFERENCE_MODELS["perbandingan_1"] = "random_forest"
            try:
                table = summary(root, verbose=False)
            finally:
                REFERENCE_MODELS.clear(); REFERENCE_MODELS.update(original)
        self.assertEqual(len(table), 1)
        self.assertIn("FS-1 ", table["Method"].iloc[0])
        self.assertNotIn("0.1111", table["ROC AUC"].iloc[0])


class InflationTests(unittest.TestCase):
    def test_it_reports_the_difference_between_the_protocols(self):
        from Ensemble.CFG import REFERENCE_MODELS
        with TemporaryDirectory() as directory:
            root = Path(build_tree(directory))
            raw = HOLDOUT.copy()
            raw["Model"] = "random_forest"
            raw.to_csv(root / "Leak" / "holdout_internal.csv", index=False)
            original = dict(REFERENCE_MODELS)
            for key in REFERENCE_MODELS:
                REFERENCE_MODELS[key] = None
            REFERENCE_MODELS["perbandingan_1"] = "random_forest"
            try:
                table = inflation(root, verbose=False)
            finally:
                REFERENCE_MODELS.clear(); REFERENCE_MODELS.update(original)
        row = table.iloc[0]
        self.assertAlmostEqual(
            row["inflation"], row["ungrouped 80/20"] - row["grouped CV"],
            places=4,
        )

    def test_without_a_holdout_arm_there_is_nothing_to_report(self):
        from Ensemble.CFG import REFERENCE_MODELS
        with TemporaryDirectory() as directory:
            root = build_tree(directory, leak=False)
            original = dict(REFERENCE_MODELS)
            for key in REFERENCE_MODELS:
                REFERENCE_MODELS[key] = None
            REFERENCE_MODELS["perbandingan_1"] = "random_forest"
            try:
                with self.assertRaises(ValueError):
                    inflation(root, verbose=False)
            finally:
                REFERENCE_MODELS.clear(); REFERENCE_MODELS.update(original)


class WideTests(unittest.TestCase):
    def test_one_row_per_configuration_with_a_column_per_protocol(self):
        with TemporaryDirectory() as directory:
            frame = combine(build_tree(directory), verbose=False)
            table = wide(frame)
        self.assertIn("grouped-cv_internal", table.columns)
        self.assertIn("holdout_internal", table.columns)

    def test_the_inflation_can_be_read_off_it(self):
        with TemporaryDirectory() as directory:
            frame = combine(build_tree(directory), verbose=False)
            table = wide(frame)
        row = table.loc[table["model"] == "RF"].iloc[0]
        self.assertAlmostEqual(
            row["holdout_internal"] - row["grouped-cv_internal"], 0.3275, places=4
        )

    def test_an_unmeasured_metric_is_refused(self):
        with TemporaryDirectory() as directory:
            frame = combine(build_tree(directory), verbose=False)
            with self.assertRaises(ValueError):
                wide(frame, metric="Telepathy")


if __name__ == "__main__":
    unittest.main()
