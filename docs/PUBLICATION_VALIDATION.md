# Publication cleanup and validation

Prepared on 2026-12-15 from the supplied code-review package and reviewed
notebook drafts. This document describes code checks, not newly trained model
results.

## What changed

- Replaced the two review-draft entry points with numbered English notebooks.
- Removed historical fixed-split training, duplicate experiment fragments and
  unused preprocessing helpers from the component workflow.
- Retained the full-mature v2 training experiment and divided its four large
  code cells into documented stages.
- Moved machine paths into an ignored local configuration and verified that
  the package is imported from the selected publication checkout.
- Repaired the review draft's missing explicit write of the combined component
  map. The new component workflow validates and saves the map directly.
- Added reference/workflow hashes and completed-job artifact verification,
  plus atomic writes for metrics and completion receipts.
- Added actual post-balancing Train counts to the plotting package, alongside
  the original pre-balancing split counts.
- Corrected the statistical wording to "15 fold-mode evaluations" and retained
  five-fold sample SD as descriptive fold variability.

The publication cleanup does not change the revised model's architecture,
feature generator, sampling rules, fold seeds, optimizer, scheduler, training
epochs, or Test metric formulas. The installer uses the actual working core source and validates its SHA-256.
It removes only trailing whitespace and normalizes the final newline, requiring
identical Python ASTs including docstring values. Working source files are not
modified. Version 2 also synchronizes the reviewed preprocessing correction and
excludes the specific historical builder described in
[SOURCE_VERSION_AUDIT.md](SOURCE_VERSION_AUDIT.md).

## Checks performed

| Check | Result and scope |
| --- | --- |
| Notebook code syntax | All code cells parse as Python. |
| Notebook presentation | English source and headings; no execution outputs or execution counts; no server-root paths or the former phonetic species name. |
| Component equivalence | Original component-building code and the reorganized code produce identical maps, numbering and row order on ten synthetic graphs containing similarity links, shared-site links and singleton genes. |
| Component persistence | A new combined map is actually written; a matching historical table with an extra split column is retained byte for byte; mismatches are rejected. |
| Edge validation | Checks reject below-threshold edges, invalid numeric ranges, invalid lengths and duplicate directed edges. |
| Fold/sampling equivalence | Original and publication workflows give identical five-fold assignments and selected Train sites on three synthetic datasets with 160 components each and approximately 19%, 38% and 68% positives. |
| Feature/loader code | The ASTs of `seed_all`, `LazySiteDataset` and `loader` match the supplied training workflow. This is a source comparison, not a PyTorch execution check. |
| Training-call comparison | Model, loss, optimizer, scheduler, training, checkpoint loading and evaluation calls retain their original parameters and order. |
| Metric equivalence | Original and cleaned metric functions give identical outputs, including predictions tied at 0.5; AP and trapezoidal PR-AUC remain distinct. |
| Export execution | Both exporters were run on 15 synthetic fold-mode prediction files; per-fold results and numeric mean/sample-SD values agree. Four PNG and four SVG figures were produced. Synthetic values are not included as experimental results. |
| Completed-job validation | Changed artifact hashes, mismatched labels, mismatched metrics and wrong run fingerprints are rejected. |
| Workflow fingerprint | Output cells, execution metadata and the training on/off switch do not change the fingerprint; changed epochs or sampling seeds do. |
| Installer/configuration | An isolated temporary Git checkout populated with the actual uploaded source verified dry-run behavior, source hashes, AST-preserving normalization, backup, local-config exclusion, idempotence, historical-builder exclusion, and both unstaged/staged Git whitespace checks. |

## Not executed in the publication workspace

The full reference GTF/FASTA, mature candidate datasets, installed working
DeepGm6A environment and CUDA training setup are on the user's AutoDL server.
The publication workspace did not execute real-reference reconstruction,
MMseqs2 search, PyTorch forward passes or full GPU training. The notebook
contains real-data feature checks and model-interface smoke checks to run in
that environment. No new AUPRC, AUROC or five-fold SD is asserted by this cleanup.

Historical pretrained checkpoints and original repository callers have not been
certified compatible with the revised transcript-mask model interface. Use the
matching revised source files and a fresh output directory for this workflow.

Version 2 leaves both publication notebooks byte-identical to version 1.
The supplemental preprocessing tests and source decisions are recorded in
[SOURCE_VERSION_AUDIT.md](SOURCE_VERSION_AUDIT.md).
