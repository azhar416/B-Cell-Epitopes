"""The eight-candidate search is merged by hand, so the merge is where a
silent error would do most harm.

Nothing in the file layout stops runs made on different fold assignments, under
different protocols, or at settings outside the grid from being combined into a
report that claims to be one eight-candidate search. The refusals are therefore
the behaviour under test here, alongside the selection rule and the shape of
what gets written.

The runs are real single-candidate runs produced by `run_internal` on the
synthetic frame, not hand-written JSON, so the test exercises the same report
shape the notebook produces.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from Ensemble.CFG import CFG
from Ensemble.dataset import make_folds
from Ensemble.hyperparameter_table import build as build_hyperparameters
from Ensemble.merge_svm_search import (
    MODEL_FIELDS,
    candidate_name,
    candidates,
    find_candidates,
    identify,
    merge,
    select,
    study_base,
)
from Ensemble.model import apply_overrides
from Ensemble.summary_table import load_runs
from Ensemble.tests._fixtures import disjoint_pair
from Ensemble.train import run_external, run_internal

# A cheap stand-in for the real pairing: the same estimator and the same
# eight-candidate grid, on eleven columns instead of ProtT5's 1024. FS-4's own
# features need the committed embedding cache, which the synthetic frame has no
# peptides in.
FEATURE_SET = "proposed"
MODEL_TYPE = "svm"


def _base(directory: Path | None = None) -> CFG:
    return CFG(
        DATASET_NAME="bcell",
        FEATURE_SET=FEATURE_SET,
        GROUPS=("prop", "len"),
        MODEL_TYPE=MODEL_TYPE,
        USE_SMOTE=False,
        CLASS_WEIGHT=None,
        N_SPLITS=3,
        RANDOM_STATE=42,
        PREDICTION_THRESHOLD=0.5,
        OUTPUT_DIR=directory,
    )


class MergeSvmSearch(unittest.TestCase):
    """One search, run as separate candidates, then merged."""

    @classmethod
    def setUpClass(cls):
        cls.development, cls.external = disjoint_pair()
        labels = cls.development["target"].to_numpy(dtype=int)
        groups = cls.development["parent_protein_id"].astype(str).to_numpy()
        cls.folds, _ = make_folds(labels, groups, "bcell", 3, 42)
        cls.overrides, cls.configs = candidates(_base())

    def _run_candidate(self, number: int, root: Path) -> dict:
        """One candidate, as its own single-candidate run."""
        config = apply_overrides(_base(root), self.overrides[number])
        return run_internal(
            config, self.development, folds=self.folds,
            tune_hyperparameters=False, output_dir=root, verbose=False,
        )

    def _run_half(
        self, root: Path, numbers, with_external: bool = True,
        every: bool = False,
    ):
        """A session's worth of candidates, plus its best candidate's leg.

        `every` scores the external leg for each candidate, as the notebook
        does now that every session scores its own candidate.
        """
        records = {}
        for number in numbers:
            records[number] = self._run_candidate(number, root / f"candidate_{number}")
        if every:
            scored = list(numbers)
        elif with_external:
            scored = [min(
                numbers,
                key=lambda n: (-records[n]["internal"]["mean_roc_auc"], n),
            )]
        else:
            scored = []
        for number in scored:
            run_external(
                records[number], self.development, self.external,
                output_dir=root / f"candidate_{number}", verbose=False,
            )
        return records

    @staticmethod
    def _leg(root: Path, number: int) -> Path:
        return (root / f"candidate_{number}" / FEATURE_SET / _base().run_id
                / "external_report.json")

    def _both_halves(self, directory: Path):
        first = self._run_half(directory / "half-1", (0, 1, 2, 3))
        second = self._run_half(directory / "half-2", (4, 5, 6, 7))
        return {**first, **second}

    # -- the grid ---------------------------------------------------------
    def test_grid_is_the_studys_eight(self):
        """The merge reads the grid from CFG, not from a list of its own."""
        self.assertEqual(len(self.overrides), 8)
        self.assertIsNone(self.overrides[0])
        self.assertEqual(candidate_name(None), "defaults")
        # The identifying fields, which are what a report is attributed by.
        # Two candidates sharing all of them could not be told apart.
        resolved = {
            tuple(getattr(config, field) for field in MODEL_FIELDS["svm"])
            for config in self.configs.values()
        }
        self.assertEqual(
            len(resolved), 8,
            "two candidates carry the same identifying settings, so a report "
            "could not be attributed to one of them",
        )

    def test_selection_breaks_ties_towards_the_simpler_candidate(self):
        rows = [
            {"complexity": 5, "mean": 0.60},
            {"complexity": 2, "mean": 0.60},
            {"complexity": 7, "mean": 0.59},
        ]
        self.assertEqual(select(rows)["complexity"], 2)

    # -- the normal path --------------------------------------------------
    def test_merges_two_halves_without_fitting_anything(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            records = self._both_halves(directory)
            summary = merge(
                [directory / "half-1", directory / "half-2"],
                directory / "arm",
                base=_base(),
                signature=None,
                verbose=False,
            )

            means = {
                number: record["internal"]["mean_roc_auc"]
                for number, record in records.items()
            }
            expected = min(means, key=lambda n: (-means[n], n))
            self.assertEqual(summary["selected_candidate"], expected)
            self.assertAlmostEqual(
                summary["internal_mean_roc_auc"], means[expected], places=12
            )
            self.assertAlmostEqual(
                summary["defaults_mean_roc_auc"], means[0], places=12
            )

            report = json.loads(
                (summary["run_directory"] / "internal_report.json")
                .read_text(encoding="utf-8")
            )
            self.assertEqual(len(report["selection"]["comparison"]), 8)
            self.assertEqual(
                [row["complexity"] for row in report["selection"]["comparison"]],
                list(range(8)),
            )
            self.assertEqual(report["selected_override"], self.overrides[expected])
            self.assertEqual(report["search"]["selected_candidate"], expected)
            self.assertEqual(report["search"]["candidates"], 8)
            # Every fold score is the score its own run produced.
            for number, row in enumerate(report["selection"]["comparison"]):
                self.assertAlmostEqual(row["mean"], means[number], places=12)

    def test_external_leg_comes_from_the_half_that_scored_it(self):
        """The best of eight is the best of its own half, so no refit is needed."""
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self._both_halves(directory)
            summary = merge(
                [directory / "half-1", directory / "half-2"],
                directory / "arm",
                base=_base(), signature=None, verbose=False,
            )
            winner = summary["selected_candidate"]
            source = json.loads(
                (Path(summary["table"].set_index("candidate")
                       .loc[winner, "directory"]) / "external_report.json")
                .read_text(encoding="utf-8")
            )
            merged = json.loads(
                (summary["run_directory"] / "external_report.json")
                .read_text(encoding="utf-8")
            )
            self.assertEqual(
                merged["metrics"]["roc_auc"], source["metrics"]["roc_auc"]
            )
            self.assertEqual(
                summary["external_roc_auc"], source["metrics"]["roc_auc"]
            )

    def test_the_merged_run_reads_as_an_ordinary_run(self):
        """Downstream tables must need no special case for it."""
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self._both_halves(directory)
            arm = directory / "artifacts" / "FS4" / "artifacts"
            summary = merge(
                [directory / "half-1", directory / "half-2"], arm,
                base=_base(), signature=None, verbose=False,
            )

            runs = load_runs(arm, verbose=False)
            self.assertEqual(len(runs), 1)
            self.assertTrue(bool(runs["has_external"].iloc[0]))
            self.assertEqual(runs["selected"].iloc[0], summary["selected"])

            table = build_hyperparameters(directory / "artifacts")
            self.assertEqual(len(table), 1)
            self.assertEqual(int(table["candidates_evaluated"].iloc[0]), 8)
            self.assertEqual(table["model_type"].iloc[0], MODEL_TYPE)

    def test_replaces_an_untuned_row_already_in_place(self):
        """The arm's untuned as-published row is what this supersedes."""
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            arm = directory / "arm"
            # The untuned row FS4.ipynb leaves behind: candidate 0 alone.
            self._run_candidate(0, arm)
            before = json.loads(
                (arm / FEATURE_SET / _base().run_id / "internal_report.json")
                .read_text(encoding="utf-8")
            )
            self.assertEqual(len(before["selection"]["comparison"]), 1)

            self._both_halves(directory)
            merge(
                [directory / "half-1", directory / "half-2"], arm,
                base=_base(), signature=None, verbose=False,
            )
            after = json.loads(
                (arm / FEATURE_SET / _base().run_id / "internal_report.json")
                .read_text(encoding="utf-8")
            )
            self.assertEqual(len(after["selection"]["comparison"]), 8)

    # -- an external leg for every candidate ------------------------------
    def test_every_candidate_carries_its_own_external_figure(self):
        """One leg per candidate: the table shows each, the merge copies the winner's."""
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self._run_half(directory / "half-1", (0, 1, 2, 3), every=True)
            self._run_half(directory / "half-2", (4, 5, 6, 7), every=True)
            summary = merge(
                [directory / "half-1", directory / "half-2"],
                directory / "arm",
                base=_base(), signature=None, verbose=False,
            )
            table = summary["table"].set_index("candidate")
            self.assertFalse(table["external_roc_auc"].isna().any())
            for number in range(8):
                half = "half-1" if number < 4 else "half-2"
                leg = json.loads(
                    self._leg(directory / half, number).read_text(encoding="utf-8")
                )
                self.assertEqual(
                    table.loc[number, "external_roc_auc"],
                    leg["metrics"]["roc_auc"],
                )
            written = pd.read_csv(summary["run_directory"] / "search_candidates.csv")
            self.assertIn("external_roc_auc", written.columns)
            self.assertFalse(written["external_roc_auc"].isna().any())

    def test_external_figures_never_decide_the_selection(self):
        """A loser with the best external score still loses."""
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            first = self._run_half(directory / "half-1", (0, 1, 2, 3), every=True)
            second = self._run_half(directory / "half-2", (4, 5, 6, 7), every=True)
            records = {**first, **second}
            means = {n: r["internal"]["mean_roc_auc"] for n, r in records.items()}
            winner = min(means, key=lambda n: (-means[n], n))
            loser = max(means, key=lambda n: (-means[n], n))
            half = "half-1" if loser < 4 else "half-2"
            path = self._leg(directory / half, loser)
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["metrics"]["roc_auc"] = 0.999
            path.write_text(json.dumps(payload), encoding="utf-8")

            summary = merge(
                [directory / "half-1", directory / "half-2"],
                directory / "arm",
                base=_base(), signature=None, verbose=False,
            )
            self.assertEqual(summary["selected_candidate"], winner)
            self.assertNotEqual(summary["external_roc_auc"], 0.999)
            self.assertEqual(
                summary["table"].set_index("candidate")
                .loc[loser, "external_roc_auc"], 0.999,
            )

    def test_external_column_is_empty_where_no_leg_was_scored(self):
        """Sessions that scored only their best leave the rest as NaN, not 0."""
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self._both_halves(directory)
            summary = merge(
                [directory / "half-1", directory / "half-2"],
                directory / "arm",
                base=_base(), signature=None, verbose=False,
            )
            table = summary["table"].set_index("candidate")
            scored = table.index[table["external_roc_auc"].notna()].tolist()
            self.assertEqual(len(scored), 2)
            self.assertIn(summary["selected_candidate"], scored)

    def test_prefers_the_copy_of_a_candidate_that_carries_the_leg(self):
        """A leg-only re-run duplicates a candidate; its copy must win either way round."""
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self._run_half(directory / "first", (2,), with_external=False)
            # The re-run's copy of candidate 2, now with its external leg.
            self._run_half(directory / "rerun", (2,), every=True)
            for order in (["first", "rerun"], ["rerun", "first"]):
                found, refused = find_candidates(
                    [directory / name for name in order], _base()
                )
                self.assertEqual(sorted(found), [2])
                self.assertTrue((found[2] / "external_report.json").is_file())
                self.assertEqual(len(refused), 1)

    # -- the refusals -----------------------------------------------------
    def test_refuses_when_a_candidate_is_missing(self):
        """A maximum over part of the grid is a different number."""
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self._run_half(directory / "half-1", (0, 1, 2, 3))
            with self.assertRaises(ValueError) as caught:
                merge(
                    [directory / "half-1"], directory / "arm",
                    base=_base(), signature=None, verbose=False,
                )
            self.assertIn("[4, 5, 6, 7]", str(caught.exception))

    def test_refuses_a_run_from_another_fold_assignment(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self._both_halves(directory)
            path = (directory / "half-2" / "candidate_7" / FEATURE_SET
                    / _base().run_id / "internal_report.json")
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["fold_signature"] = "deadbeefdeadbeef"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError) as caught:
                merge(
                    [directory / "half-1", directory / "half-2"],
                    directory / "arm",
                    base=_base(), signature=None, verbose=False,
                )
            self.assertIn("fold assignment", str(caught.exception))

    def test_refuses_the_whole_search_on_a_non_canonical_split(self):
        """Agreeing with each other is not enough when a value is expected."""
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self._both_halves(directory)
            with self.assertRaises(ValueError) as caught:
                merge(
                    [directory / "half-1", directory / "half-2"],
                    directory / "arm",
                    base=_base(), signature="46e06b21c948ed68", verbose=False,
                )
            self.assertIn("canonical", str(caught.exception))

    def test_refuses_a_winner_with_no_external_leg(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self._run_half(directory / "half-1", (0, 1, 2, 3), with_external=False)
            self._run_half(directory / "half-2", (4, 5, 6, 7), with_external=False)
            with self.assertRaises(ValueError) as caught:
                merge(
                    [directory / "half-1", directory / "half-2"],
                    directory / "arm",
                    base=_base(), signature=None, verbose=False,
                )
            self.assertIn("external", str(caught.exception))

    def test_identifies_a_report_made_before_a_field_was_added(self):
        """An absent field is read as the default it was fitted at."""
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self._run_candidate(2, directory / "old")
            path = (directory / "old" / FEATURE_SET / _base().run_id
                    / "internal_report.json")
            payload = json.loads(path.read_text(encoding="utf-8"))
            # What a run recorded before SVM_DEGREE existed in CFG looks like.
            self.assertIn("SVM_DEGREE", payload["config"])
            del payload["config"]["SVM_DEGREE"]
            path.write_text(json.dumps(payload), encoding="utf-8")

            found, refused = find_candidates([directory], _base())
            self.assertEqual(sorted(found), [2], refused)

    def test_a_recorded_field_outside_the_grid_is_still_refused(self):
        """Only absence falls back; a value that disagrees is another model."""
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self._run_candidate(2, directory / "other")
            path = (directory / "other" / FEATURE_SET / _base().run_id
                    / "internal_report.json")
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["config"]["SVM_DEGREE"] = 9
            path.write_text(json.dumps(payload), encoding="utf-8")

            found, refused = find_candidates([directory], _base())
            self.assertEqual(found, {})
            self.assertEqual(len(refused), 1)
            self.assertIn("SVM_DEGREE=9", refused[0][1])

    def test_the_grid_varies_the_kernel_not_only_the_penalty(self):
        """Candidates 5 and 7 are the polynomial kernel, at degree 2 and 3."""
        kernels = {n: c.SVM_KERNEL for n, c in self.configs.items()}
        self.assertEqual(kernels[5], "poly")
        self.assertEqual(kernels[7], "poly")
        self.assertEqual(self.configs[5].SVM_DEGREE, 2)
        self.assertEqual(self.configs[7].SVM_DEGREE, 3)
        self.assertNotIn(
            "linear", set(kernels.values()),
            "the linear kernel is about 18x the default's time on 1024 "
            "standardised columns, past one Kaggle session",
        )
        # The simpler degree takes the lower index, so a tie resolves to it.
        self.assertEqual(
            select([{"complexity": 5, "mean": 0.6}, {"complexity": 7, "mean": 0.6}])
            ["complexity"], 5,
        )

    def test_identifies_candidates_by_their_resolved_settings(self):
        """The directory name is not what says which candidate a report is."""
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self._run_candidate(6, directory / "whatever-the-folder-is-called")
            found, refused = find_candidates([directory], _base())
            self.assertEqual(sorted(found), [6])
            self.assertEqual(refused, [])

    def test_refuses_a_report_run_under_a_different_protocol(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self._run_candidate(3, directory / "candidate_3")
            path = (directory / "candidate_3" / FEATURE_SET / _base().run_id
                    / "internal_report.json")
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["config"]["USE_SMOTE"] = True
            path.write_text(json.dumps(payload), encoding="utf-8")
            found, refused = find_candidates([directory], _base())
            self.assertEqual(found, {})
            self.assertEqual(len(refused), 1)
            self.assertIn("USE_SMOTE", refused[0][1])

    def test_refuses_a_report_that_is_itself_a_merge(self):
        """A merged report's numbers belong to whichever candidate won it."""
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self._both_halves(directory)
            merge(
                [directory / "half-1", directory / "half-2"], directory / "arm",
                base=_base(), signature=None, verbose=False,
            )
            found, refused = find_candidates([directory / "arm"], _base())
            self.assertEqual(found, {})
            self.assertEqual(len(refused), 1)
            self.assertIn("merged run", refused[0][1])

    def test_refuses_settings_outside_the_grid(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            config = apply_overrides(
                _base(directory / "off-grid"), {"SVM_C": 7.5}
            )
            run_internal(
                config, self.development, folds=self.folds,
                tune_hyperparameters=False,
                output_dir=directory / "off-grid", verbose=False,
            )
            found, refused = find_candidates([directory], _base())
            self.assertEqual(found, {})
            self.assertIn("no candidate of the grid", refused[0][1])

    def test_identify_names_the_reason_rather_than_guessing(self):
        _, configs = candidates(_base())
        number, why = identify({"feature_set": "perbandingan_1"}, configs, _base())
        self.assertIsNone(number)
        self.assertIn("perbandingan_1", why)


if __name__ == "__main__":
    unittest.main()
