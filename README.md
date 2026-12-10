# Linear B-cell epitope prediction: a protein-grouped re-evaluation

Code and data for a study that re-runs five published feature sets for linear
B-cell epitope prediction, together with a proposed feature-combination search
and an ensemble over disjoint feature blocks, under one evaluation protocol
shared by all of them.

The point of sharing the protocol is that it makes the comparison about the
feature sets. Every arm is scored on the same cleaned rows, the same folds,
the same class-imbalance correction and the same metrics, and each arm prints
a fold signature so that a mismatch is caught before the tables are merged
rather than after.

---

## What is here

```
dataset/            the benchmark, as downloaded
Ensemble/           the pipeline, the notebooks and the tests
  *.py              the library: data, features, models, evaluation, tables
  *.ipynb           one notebook per arm, plus the write-up
  assets/           cached ProtT5 embeddings, needed only by FS-4
  tests/            408 tests over the library
```

### The notebooks

Each arm runs in its own notebook, because each was run in its own Kaggle
session. They are independent and can run in any order.

| notebook | what it runs |
|---|---|
| `FS1.ipynb` | FS-1 and FS-1b, Cihan & Ozger 2022 |
| `FS2.ipynb` | FS-2, Jain et al. 2021 |
| `FS3.ipynb` | FS-3, Gurcan 2025 |
| `FS4.ipynb` | FS-4, BLMPred 2026, ProtT5 embeddings |
| `FS4_svm_search.ipynb` | FS-4's as-published SVM given the same eight-candidate search as every other row, run as eight resumable pieces |
| `kaggle.ipynb` | the proposed arm: a 112-configuration feature-combination sweep, then the disjoint-block ensemble |
| `DataLeak.ipynb` | every one of the above again, under the protocol the reproduced papers use |
| `FS3_reference_hyperparameters.ipynb` | FS-3 with the hyperparameters its own paper states, rather than this study's grid |
| `FS3_reference_hyperparameters_leak.ipynb` | the same, under the ungrouped protocol |
| `result.ipynb` | reads the collected artifacts and produces every figure and table |

`result.ipynb` recomputes everything from the artifact files at run time.
Nothing in it is transcribed, so a figure cannot drift from the run it is
drawn from.

---

## The data

`dataset/input_bcell.csv` is the IEDB-derived benchmark: 14,387 peptide
records, each with its parent protein, start and end position, four
physicochemical propensity scores and a binary epitope label.

Four cleaning rules are applied, in order, by `Ensemble/dataset.py`:

1. peptides longer than 20 residues are dropped (this set contains none);
2. peptide sequences carrying conflicting labels anywhere in the file are
   removed **entirely** rather than resolved, because no principled rule
   picks the correct one — 9 records;
3. remaining duplicate sequences are reduced to their first occurrence —
   20 records;
4. peptides that also occur in the external set are removed — 35 records.

What remains is **14,323 peptides from 758 proteins, 3,870 of them epitopes**.
The distribution is heavily skewed: the median protein contributes two
peptides and 356 contribute exactly one, which is the reason the protocol
groups by protein.

`dataset/input_sars.csv` is the external set: the SARS coronavirus spike
glycoprotein, UniProt **AAU93319**, reduced to 467 peptides by the same
cleaning, of which 103 are epitopes. It is one protein, and no peptide of it
appears in the development data.

`dataset/input_covid.csv` is carried for provenance only. It has no labels,
and the pipeline refuses it.

---

## How it is evaluated

**Internal.** Stratified five-fold cross-validation **grouped on the parent
protein**, random state 42, so no protein contributes peptides to both sides
of a fold. Every arm prints its fold signature; all arms in a comparison must
print the same one.

**External.** The selected configuration is refit on every development row and
predicts the external protein **once**. No decision is taken on that result,
which is what makes it an external evaluation rather than a second round of
selection.

**Class imbalance.** SMOTE, k = 5, applied inside each training fold only.
`CFG.validate` refuses SMOTE and class weighting together, because that would
correct the imbalance twice.

**Selection.** Highest mean fold ROC AUC, ties to the simplest candidate.
Each classifier is given the same eight hyperparameter candidates, the first
of which is the configured default, so a search can never return something
worse than the baseline.

**Metrics.** ROC AUC, PR AUC, accuracy, recall, precision, F1 and MCC, plus
**within-protein ROC AUC** — ROC AUC computed separately inside each protein
and averaged. Pooled ROC AUC compares peptides across different proteins and
so partly rewards telling one protein from another; the within-protein figure
measures the deployment task, which is ordering the peptides of a single
protein. Both are reported.

A second arm repeats everything under a single ungrouped stratified 80/20
split, the protocol the reproduced papers use. That arm is a controlled
replication, not a result of this study: it exists so that the difference
between the two protocols can be attributed to the protocol alone.

---

## Running it

### Environment

Results were produced on Python 3.13.18 with the versions pinned in
`requirements.txt`, and the pipeline checks the installed versions at run time
and says so when they differ:

```bash
pip install -r requirements.txt
```

The scikit-learn version matters more than it looks.
`StratifiedGroupKFold` does not produce the same folds across versions, so a
different scikit-learn changes the fold signature and the run can no longer
be merged with the others. The ungrouped split is stable across versions.

### Order

The notebooks are written to run on Kaggle, where they clone this repository
into the session; they fall back to local paths when run from a checkout.

1. Run the arms you need — `FS1`–`FS4`, `kaggle.ipynb`, `DataLeak.ipynb`.
   Check that each prints the same fold signature.
   `FS4_svm_search.ipynb` is optional and is run after `FS4.ipynb`. One
   candidate can take most of a Kaggle session on its own, so each session
   fits exactly one, set by `CANDIDATE = n` (0-7). The sessions are
   independent and can run at the same time. Each also scores the external
   set for its own candidate, so every candidate gets an external figure;
   those figures are reported beside the internal means and never used to
   choose. A candidate whose folds are done but whose external figure is
   missing is finished by running `CANDIDATE = n` again with the output that
   holds it attached: the folds are taken from the attachment and only the
   external part is fitted. Then merge locally with
   `python -m Ensemble.merge_svm_search <out-1> <out-2> ...`, which fits
   nothing. The merged result replaces `FS4.ipynb`'s untuned as-published row.
2. Download each session's output and merge it with
   `Ensemble/collect_artifacts.py`, which refuses to merge pieces that do not
   belong together.
3. Build the combined tables. Run these from the repository root, so that
   `Ensemble` is importable as a package:

   ```bash
   # only if you ran the published-hyperparameter notebooks
   python -m Ensemble.reference_hyperparameter_tables

   python -c "from Ensemble.combine_results import write, write_summary; \
              write('Ensemble/artifacts'); write_summary('Ensemble/artifacts')"
   python -m Ensemble.hyperparameter_table
   ```

   This writes `all_results.tsv` (every measurement), `summary.tsv` (one row
   per reported method and view) and `hyperparameters.csv` (the candidate
   each run selected) into `Ensemble/artifacts/`.

4. Run `result.ipynb`.

### Tests

```bash
python -m unittest discover -s Ensemble/tests -t . -p "test_*.py"
```

---

## What is not in this repository

**The results.** `Ensemble/artifacts/` is deliberately untracked. The runs are
large, and keeping them out means a figure in `result.ipynb` can only come
from a run someone actually performed rather than from a file that happened to
be committed once. Run the notebooks to produce them.

**Trained models.** Nothing is pickled. A stored estimator is loadable only by
the library version that wrote it, which is the one artifact this study cannot
afford. What is stored is the configuration, the folds and the out-of-fold
probability vectors, which rebuild the identical model: the seed is fixed, the
selection is recorded, and the fit is deterministic given the same data and
versions.

---

## Reference feature sets

Reimplemented from their source publications and evaluated here under this
study's protocol. Their original papers evaluate under a single ungrouped
split, so figures reported there are not comparable with figures reported
here; `DataLeak.ipynb` exists to measure that difference directly.

- **FS-1, FS-1b** — Cihan & Ozger (2022), *Computational Biology and
  Chemistry* 98:107688
- **FS-2** — Jain et al. (2021), *Results in Physics* 21:103813
- **FS-3** — Gurcan (2025), *PeerJ Computer Science* 11:e2970
- **FS-4** — BLMPred, Das & Frishman (2026), *Computational and Structural
  Biotechnology Journal* 31:94–100

Each set's own classifier is recorded in `CFG.REFERENCE_MODELS` with the table
or section it was taken from, so that a comparison never attributes to a paper
a model it did not report.

---

## Citation

<!-- Fill in once the paper has a DOI. -->
