# Arabidopsis revision: reproducible homology-aware cross-validation

This directory documents the revised Arabidopsis mature-transcript experiment.
The notebooks are executable source files and are part of the public workflow.
They are supplied with English headings, comments and messages, portable path
configuration, and no execution outputs.

## Entry points

| File | Purpose |
| --- | --- |
| [01_Arabidopsis_MMseqs80_Components.ipynb](../notebooks/01_Arabidopsis_MMseqs80_Components.ipynb) | Reconstruct mature references, map source candidates to genomic sites, validate/rebuild MMseqs2 components, and save component maps. |
| [02_Arabidopsis_HomologyCV5_Training.ipynb](../notebooks/02_Arabidopsis_HomologyCV5_Training.ipynb) | Create five grouped folds, train the three model modes, evaluate held-out sites, and export mean/SD tables and figures. |
| [arabidopsis.example.json](../configs/arabidopsis.example.json) | Portable default paths and MMseqs2 settings. |
| [revision_support.py](../scripts/revision_support.py) | Load configuration and ensure that imports use the current checkout. |
| [clean_revision_notebooks.py](../scripts/clean_revision_notebooks.py) | Clear execution outputs before committing a locally executed notebook. |
| [verify_revision_install.py](../scripts/verify_revision_install.py) | Check the installed source, synthetic coordinates, features and three model interfaces in the training environment. |
| [SOURCE_VERSION_AUDIT.md](SOURCE_VERSION_AUDIT.md) | Resolve the preprocessing and historical builder differences; document existing prediction-CLI limitations. |
| [PUBLICATION_VALIDATION.md](PUBLICATION_VALIDATION.md) | Scope of the publication cleanup and the checks performed before delivery. |

The homology notebook replaces the combined preprocessing/fixed-split/old-CV
working notebook as the component-building entry point. The training notebook
comes from the supplied **full-mature v2 CV** workflow. The older CV that pooled
an already downsampled `.data` bundle is not the source of this formal experiment.
No previously reported exploratory metrics are bundled as new training results.

## Configuration and execution

Use the environment in which the revised DeepGm6A package was trained. The
workflow uses Python, NumPy, pandas, PyTorch, scikit-learn, joblib, tqdm and
Matplotlib, plus the dependencies imported by DeepGm6A. A Jupyter kernel must
point to that environment. MMseqs2 is required only for a fresh search, not for
reusing the published alignment table. Exact installed Python/library versions
are recorded in each new training run; the notebook does not install or upgrade
packages automatically.

Copy `configs/arabidopsis.example.json` to `configs/arabidopsis.local.json` and
edit the local file to point to the required reference files. The local file is
ignored by Git. Existing source-data folders can retain their current names;
their absolute paths need not appear in public notebooks. All relative config
paths are resolved against the checkout root, regardless of the notebook's
working directory. `DEEPGM6A_CONFIG` can instead select a separate override file.

The configuration keys are:

| Key | Default or interpretation |
| --- | --- |
| `reference_dir` | `reference/arabidopsis`; directory containing the GTF and FASTA below. |
| `mature_dir` | `data/arabidopsis_revision`; corrected v3 source CSVs. |
| `homology_dir` | `results/revision_2026/homology`; retained alignments and component maps. |
| `work_dir` | `../DeepGm6A_revision_outputs/arabidopsis`; generated FASTA, search intermediates, training artifacts and plotting files. |
| `mmseqs_bin` | `mmseqs`, or the path to the installed executable. |
| `mmseqs_threads` | Number of MMseqs2 threads; portable default 8. |

Required reference filenames:

- `Arabidopsis_thaliana.TAIR10.62.Chr.gtf`
- `Athaliana_447_TAIR10.fa`

Run notebook 01 in order. Its default `MMSEQS_ACTION = "reuse"` validates the
published filtered alignment table and rebuilds/verifies the component maps.
Use `"run"` to regenerate the nucleotide search from the reference sequences.
Fresh FASTA/raw search/tmp outputs are kept under `work_dir/homology`.

Run notebook 02 in a **fresh kernel**, from the first cell. Do not share its
kernel with a notebook that has imported another DeepGm6A checkout. The source
location is printed and checked. A GPU selector is set before importing the
package. `NUM_WORKERS=4` retains the Linux training setup; environments that do
not support the notebook's fork-based workers can use zero workers and a new
run record.

`RUN_TRAINING=True` executes all five folds and three modes. For a preflight
only, set it to `False`: reference reconstruction, fold QC, isoform expansion,
lazy/eager feature comparison, and CPU model-interface checks still run. The
run fingerprint ignores this operational switch, so it can then be changed to
`True` without changing the experiment's output directory.

## Source data and count units

| Quantity in corrected v3 source | Transcript-candidate occurrences |
| --- | ---: |
| Positive CSV rows | 213,822 |
| Sampled negative CSV rows | 585,032 |
| Combined CSV rows | 798,854 |

CSV columns are `TranscriptID`, `Position`, and `Class`, with one-based positions
and labels `-1`/`1`. The training workflow converts coordinates to zero-based
positions and labels to `0`/`1`. It checks DRACH context, maps mature coordinates
through the reference annotation, and rejects conflicting labels for a shared
genomic site. Reference, input and code hashes are saved with the run.

The two CSV filenames contain `train` and `test` because they were outputs of
the source-building process. They are concatenated before the formal
homology-aware CV split. Their original membership is not the model's Test
assignment. Genomic sites shared across annotated transcript isoforms are
counted once for splitting, training sampling and evaluation. The generated QC
tables report unique genomic-site counts separately from occurrence counts.

The existing `grp` key format, gene/transcript identifiers, nucleotide sequences,
coordinates, labels and component identifiers are preserved. Naming cleanup is
limited to public workflow files, presentation text and generated output paths.

### Upstream sampling remains part of the task definition

Corrected v3 candidates came from strand-aware consensus peak labels, a 50-nt
peak expansion, a further 500-nt excluded margin, and transcript-based sampling
of eligible distal negatives. The four-category source audit found:

| Category | Transcript-candidate occurrences |
| --- | ---: |
| All DRACH candidates | 1,634,320 |
| Peak positives | 213,822 |
| Margin excluded | 215,652 |
| Eligible distal negatives | 1,204,846 |
| Sampled distal negatives retained in CSVs | 585,032 |

These counts are source-audit records, not a new execution by the publication
cleanup. The source CSVs do not include the 619,814 eligible distal-negative
occurrences that were not sampled upstream. "Full mature" therefore means all
CSV candidates; it must not be described as all transcriptome-wide DRACH sites.
Homology isolation addresses the defined cross-split links. It does not remove
the upstream positional selection effects or turn peak-derived labels into
single-nucleotide experimental ground truth.

## Homology and shared-site components

The search includes all annotated transcripts of genes represented in the
candidate pool. Characters outside `ACGTN` are replaced with `N` for the search
FASTA. The nucleotide self-search uses the original settings:

```text
easy-search
--search-type 3
--min-seq-id 0.8
-c 0.8
--cov-mode 0
--alignment-mode 3
--max-seqs 300
--format-output query,target,fident,qcov,tcov,alnlen
```

After searching, retain alignments satisfying **all three** inequalities:
`fident >= 0.80`, `qcov >= 0.80`, and `tcov >= 0.80`. Gene-level similarity
components join genes linked by retained alignments. Combined components also
join genes sharing a genomic `grp`. Deterministic `SC`/`CC` numbering is retained.

The raw-result check stops if a query reaches the configured output limit.
This check does not prove exhaustive recall of every possible similar sequence.
In reuse mode, only the filtered table is available; the notebook does not
claim to repeat the raw-hit-limit check. Version, command details and source
hashes are recorded when a fresh search is performed.

Both maps are explicitly saved after component validation, independently of
any fixed Train/Validation/Test split. Existing maps are compared on their
relevant columns and retained byte for byte when consistent. A legacy `split`
column may be present but is not used by CV. Different maps or fresh edge sets
require a separate configured output directory.

## Five-fold training protocol

1. Construct a table of unique genomic sites from all corrected source CSVs.
2. Create five `StratifiedGroupKFold` outer partitions using combined components
   and seed 42. Every source genomic site is Test in exactly one outer fold.
3. Inside each outer development set, consider an eight-way grouped split with
   seed `42 + 100 + fold`. Choose the Validation subset whose fraction and
   prevalence are nearest the original workflow's targets. The approximate
   whole-pool proportions are 70% Train, 10% Validation and 20% Test.
4. Retain all positive Train sites. Use seed `1000 + fold` to select up to one
   negative Train site per positive, without replacement. Validation and Test
   receive no additional downsampling. All three modes share this subset.
5. Expand sites to compatible annotated transcript isoforms, preserve the
   source ordering, and check every source occurrence survives expansion.
6. Train using the supplied revised model and select the best checkpoint using
   **Validation trapezoidal PR-AUC**. Evaluate the Test sites after selection.

| Setting | Value retained from the supplied full-mature workflow |
| --- | --- |
| Modes | `full`, `seqonly`, `genomeonly` |
| Display labels | Full, Sequence-only, Position-only |
| Window | 801 nt |
| Maximum transcripts per site | 32 |
| Epochs | 11 |
| Batch size | 20 |
| Gradient accumulation | 4 |
| Optimizer | Adam, learning rate 0.0005 |
| Scheduler | CosineAnnealingWarmRestarts, `T_0=1`, `T_mult=2` |
| Initialization seed | `42 + fold - 1`, reset for each mode |
| Training loader | Shuffle enabled, `drop_last=True` |

### Model-version boundary

The revised `MultiDS` emits `(sequence, embedding, transcript_mask)`. The revised
ensemble requires that mask, filters padded transcript entries before the
backbone, and uses masked attention pooling. Publish the matching `model.py`
and `data.py` together. The source `train.py` provides the audited Validation
checkpoint behavior; `utils.py` supplies feature/window constants. The working
`preprocess.py` supplies the explicit strand-aware exon sorting needed to
reconstruct the corrected mature references.

The supplied revised ensemble no longer uses the older training-time random
zeroing of the last three embedding channels. This publication cleanup does
not reintroduce that augmentation or change the supplied architecture. These
existing differences from the earlier repository are methodological changes,
not English formatting changes. Historical full-object checkpoints and older
two-input callers are not certified compatible with the revised model. Existing
BLAST prediction-CLI coordinate issues are documented separately in
[SOURCE_VERSION_AUDIT.md](SOURCE_VERSION_AUDIT.md); this CV update does not
certify that unrelated path. The
revision notebooks use the revised three-input interface and new run outputs.

## Metrics, error bars, and automatic outputs

The new run is written under:

```text
<work_dir>/CV5_full_mature_train_only_balance_v1/
```

Each fold contains its site assignments, selected Train site IDs, actual sample
counts, model checkpoints, site-level Test predictions, completion receipts and
metrics. A top-level `run_config.json` records the provenance and parameters.
Completed jobs are reused only after checking run and artifact hashes, Test
membership, labels and metrics recomputed from the predictions. An unfinished
mode restarts at epoch one; optimizer/scheduler state is not resumed mid-job.

After all 15 fold-mode evaluations are complete, `figure_data/` contains:

| File | Intended use |
| --- | --- |
| `cv5_summary_mean_sd.csv` | Three mode rows; numeric `<metric>_mean` and `<metric>_SD` columns for figures. |
| `cv5_per_fold_metrics.csv` | Fifteen individual fold-mode results. |
| `cv5_plot_data_long.csv` | One mode/metric row, with Mean, SD and N_folds. |
| `cv5_split_counts.csv` | Train/Validation/Test counts before Train balancing. |
| `cv5_training_sample_counts.csv` | Actual Train counts after balancing and Validation/Test prevalence. |
| `cv5_AUPRC_errorbars.png` and `.svg` | AUPRC mean/SD figure. |
| Corresponding AUROC, MCC and ACC figure pairs | Additional mean/SD figures. |
| `README.txt` | Definitions accompanying the tables. |

`AUPRC` is the trapezoidal area from `precision_recall_curve` and `auc`.
`AP` is `average_precision_score`, reported separately. They are different
calculations; do not relabel one as the other. See the
[scikit-learn AP definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html).
Test ACC, MCC, precision, recall and F1 retain `score >= 0.5`. The package's
Validation log retains `score > 0.5`; the tie convention does not affect the
ranking metrics or checkpoint selection.

SD is the sample standard deviation of the five Test-fold scores (`ddof=1`).
It describes fold-to-fold variation and is not a biological-replicate SD, a
standard error, or a confidence interval. Training data overlap across folds.
Report Test prevalence with PR results. The position-only model uses the full
positional/structural embedding, whereas a relative-position baseline uses one
scalar; those are different experiments.

## Publication workflow

The public notebook names, configuration keys, generated checkpoint names and
result paths use Arabidopsis/English terminology. Local absolute reference
paths remain in the ignored override file. Clear executed notebook outputs
before staging:

```bash
python scripts/verify_revision_install.py
python scripts/clean_revision_notebooks.py
git diff --check
git status --short
```

The original working notebooks and source data remain useful private execution
records. The public entry points contain the reviewed experiment code and the
source/count limitations needed to interpret it. Large raw/search/training
artifacts stay in the configured work directory. Copy final small result
tables to the repository only after the new run is complete and verified.

GitHub renders `.ipynb` files as static notebook views; the source notebooks
must be run in a configured Python/Jupyter environment for execution. See
[GitHub's notebook documentation](https://docs.github.com/en/repositories/working-with-files/using-files/working-with-non-code-files#working-with-jupyter-notebook-files-on-github).
