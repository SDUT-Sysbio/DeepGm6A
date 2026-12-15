# Source-version audit for the Arabidopsis revision

This supplement resolves the two additional package differences reported by
the first publication installer. It is based on the uploaded working package,
the GitHub checkout at commit `2f129daff8f977b49879c89e8a9b9b3559978619`, and
the v3 builder already selected for publication. File hashes and publication
roles are listed in [REVIEWED_SOURCE_FILES.json](REVIEWED_SOURCE_FILES.json).

## Publication decisions

| Source | Decision | Reason |
| --- | --- | --- |
| `deepgm6a/preprocess.py` | Publish the working implementation with the other revised core files. | It explicitly orders exons in transcript direction before sequence construction and coordinate calculations. |
| Working `deepgm6a/make_mature_from_peaks.py` | Keep only in the original working directory; do not copy into the publication package. | It is an unreferenced historical standalone MACS2 builder and has an incorrect negative-strand exon-order transformation. |
| `scripts/preprocessing/make_mature_from_peaks_Revise-v3.py` | Retain as the corrected source-data builder. | It uses separate plus/minus BED peaks and the corrected strand-aware transcript construction. |
| Revised `model.py`, `data.py`, `train.py`, `utils.py` | Publish the matched working implementations. | They provide the model, transcript-mask dataset interface, validation checkpoint selection and feature settings used by the revision notebooks. |
| Other eight package modules | Keep the existing repository versions. | Their working and repository contents are identical in the supplied snapshot. |

Only trailing spaces/tabs and the final newline are normalized in the five
synchronized core files. Each normalized file is required to have an identical
Python AST, including docstring values, to its working source. The source files
on the user's server are not edited. The manifest distinguishes raw working,
GitHub baseline and normalized publication hashes.

## Preprocessing finding

The working `get_mature_splice` explicitly sorts genomic exon intervals:

- Plus strand: ascending genomic start.
- Minus strand: descending genomic start.

It then calculates cumulative splice boundaries from that ordered list. For
minus-strand transcripts it reverse-complements each exon individually and
concatenates in transcript order. The old GitHub implementation used the input
GTF row order, so its correctness depended on that order already matching the
transcript direction. The new implementation removes that dependency.

After excluding docstrings, 14 of the 16 preprocessing function ASTs match the
baseline exactly. `get_genome_pos` caches the sorted splice boundaries and
removes an unreachable final return; valid-input results are unchanged. The
exon-order sorting in `get_mature_splice` is the substantive correction.

Actual functions extracted from the supplied source were tested with synthetic
FASTA/GTF data, using NumPy/pandas without importing PyTorch:

- All six input permutations of three exons on both strands: 12 sequence cases.
- 216 valid mature/genome coordinate round trips.
- 120 checks of intronic or outside-exon positions.
- 12 multi-exon CDS boundary checks.
- 444 full-transcript coordinate round trips.
- Single-exon and CDS boundaries on both strands.

All working-version checks passed. The source functions were not modified.
The two notebooks validate mature candidate bounds and motif context before
calling the mapping function; this review does not add a new coordinate policy.

## Historical builder finding

No provided package module or command entry point imports the historical
`make_mature_from_peaks.py`; the baseline GitHub package does not contain it.
Its negative-strand sequence construction reverses exon order twice relative
to its mapping convention. For the genome `AAAAANNNNNCCCCC` with exons
`[0,5)` and `[10,15)`, the negative-strand mature sequence should be
`GGGGGTTTTT`. The historical script produced `TTTTTGGGGG`; v3 produced the
correct sequence and consistent coordinates.

This is a reason to avoid publishing the historical script as the corrected
data-building entry point. It is not evidence that the corrected v3 candidate
CSVs were built with that historical script. The installer recognizes only
this specific filename and reviewed hash as a source-only ancillary file;
unknown or changed modules still fail its preflight.

## Existing prediction-CLI limitations

The revision CV uses reference reconstruction, `get_genome_pos`,
`get_mature_pos`, grouped datasets and `pred_loop`. It does not use the BLAST
database coordinate-mapping path in the prediction CLI.

The supplied `inference.py` is byte-identical between the working and GitHub
copies. Its existing database-mapping path has separate issues observed in
synthetic checks: the database builder stores fields under string keys `"0"`
and `"6"`, while the mapper reads `"chr"` and integer `6`; the mapper also uses
inclusive exon-length arithmetic where the database records half-open ranges.
These issues are not introduced by this CV publication update and are not
fixed in it. Therefore this release must not claim validation of the complete
BLAST/predict CLI. Historical checkpoint behavior with the revised masked
ensemble also remains uncertified.

## Local installation check

Run the following in the existing DeepGm6A environment after installation:

```bash
python scripts/verify_revision_install.py
```

It verifies reviewed source hashes, the required v3 builder, configured input
file presence, synthetic positive/negative-strand coordinates, the actual
`df2ds_multi` features and masks, and CPU forward passes for all three modes.
It also checks that changing padded transcript values does not change outputs.
It does not train models or process the full reference/candidate datasets.

The publication workspace executed the preprocessing and installation checks.
The complete environment-dependent model check is supplied for the user's
AutoDL environment; no CUDA training result is asserted by this source audit.
