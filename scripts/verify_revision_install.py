#!/usr/bin/env python3
"""Check the installed revision source, coordinates, features and model inputs.

Run in the existing DeepGm6A environment. Uses synthetic examples on CPU and
does not train models, change source data, or validate the BLAST prediction CLI.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_files(repo):
    manifest = json.loads((repo / "docs/REVIEWED_SOURCE_FILES.json").read_text())
    expected_names = set()
    for name, entry in manifest["package_files"].items():
        path = repo / "deepgm6a" / name
        if entry["role"] == "source_only_excluded":
            if path.exists():
                raise RuntimeError(f"The excluded historical builder is in the publication package: {name}")
            continue
        expected_names.add(name)
        expected_hash = entry.get("publication_sha256", entry["working_sha256"])
        if not path.is_file() or file_hash(path) != expected_hash:
            raise RuntimeError(f"Installed source does not match the reviewed publication version: {name}")
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    observed_names = {path.name for path in (repo / "deepgm6a").glob("*.py")}
    if observed_names != expected_names:
        raise RuntimeError(f"Unexpected package source files: {sorted(observed_names ^ expected_names)}")
    for relative, entry in manifest["required_repository_files"].items():
        path = repo / relative
        if not path.is_file() or file_hash(path) != entry["sha256"]:
            raise RuntimeError(f"Required published source differs: {relative}")
    for name in ("01_Arabidopsis_MMseqs80_Components.ipynb", "02_Arabidopsis_HomologyCV5_Training.ipynb"):
        notebook = json.loads((repo / "notebooks" / name).read_text())
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]), filename=f"{name}:cell_{index}")
    print("PASS: reviewed source hashes, required builder, and notebook syntax", flush=True)


def check_coordinates(package):
    genome = "ACGTTGCAACGTAGCTTACGATCGGATCGAACGTAGCTAGCATCGATCGTACG"
    intervals = [(3, 10), (15, 24), (30, 37)]
    coding_intervals = [(5, 10), (15, 24), (30, 35)]
    lines = []
    for strand, name in (("+", "plus"), ("-", "minus")):
        attributes = f'gene_id "g_{name}"; transcript_id "t_{name}"; transcript_biotype "protein_coding";'
        for feature, pieces in (("exon", [intervals[2], intervals[0], intervals[1]]),
                                ("CDS", coding_intervals)):
            for start, end in pieces:
                lines.append(f"1\ttest\t{feature}\t{start + 1}\t{end}\t.\t{strand}\t.\t{attributes}")
    with tempfile.TemporaryDirectory(prefix="deepgm6a-coordinate-check-") as temporary:
        annotation = Path(temporary) / "synthetic.gtf"
        annotation.write_text("\n".join(lines) + "\n")
        gtf = package.read_gtf(str(annotation))
        splice = package.get_mature_splice(gtf, {"1": genome}, grp=["id", "trans"], keepmax=False)
        mature = package.get_mature_cds(gtf, splice, grp=["id", "trans"])
    count = 0
    for strand, name in (("+", "plus"), ("-", "minus")):
        row = mature.loc[(f"g_{name}", f"t_{name}")]
        ordered = sorted(intervals, reverse=(strand == "-"))
        coordinates = [position for start, end in ordered
                       for position in (range(start, end) if strand == "+" else range(end - 1, start - 1, -1))]
        expected = "".join(genome[position] for position in coordinates)
        if strand == "-":
            expected = expected.translate(str.maketrans("ACGT", "TGCA"))
        if row["seq"] != expected:
            raise RuntimeError(f"Incorrect {strand} mature sequence or exon order")
        for position, genome_position in enumerate(coordinates):
            if package.get_genome_pos(position, row, mode="mature") != genome_position:
                raise RuntimeError(f"Incorrect {strand} mature-to-genome mapping")
            if package.get_mature_pos(genome_position, row) != position:
                raise RuntimeError(f"Incorrect {strand} genome-to-mature mapping")
            count += 1
        for genome_position in (0, 10, 14, 24, 29, 37):
            if package.get_mature_pos(genome_position, row) != -1:
                raise RuntimeError("An intronic/outside coordinate was accepted")
        coding_positions = [index for index, coordinate in enumerate(coordinates)
                            if any(start <= coordinate < end for start, end in coding_intervals)]
        expected_cds = {min(coding_positions), max(coding_positions) + 1}
        if set(row["cds"]) != expected_cds:
            raise RuntimeError(f"Incorrect {strand} mature CDS boundaries")
    print(f"PASS: plus/minus sequence, CDS boundaries and {count} coordinate round trips", flush=True)


def check_model_inputs(package):
    import numpy as np
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader
    from deepgm6a.data import df2ds_multi, genseq, genemb

    if 2 * package.utils.half_length + 1 != 801 or package.utils.max_t != 32:
        raise RuntimeError("Expected the reviewed 801-nt / max_t=32 configuration")
    torch.set_num_threads(min(2, os.cpu_count() or 1))
    rows = pd.DataFrame([
        {"grp": "site_a", "seq": "ACGT" * 300, "pos": 400, "label": 1,
         "cds": {100, 1000}, "splice": {0, 300, 900, 1200}},
        {"grp": "site_a", "seq": "TGCA" * 275, "pos": 420, "label": 1,
         "cds": {80, 1000}, "splice": {0, 400, 800, 1100}},
        {"grp": "site_b", "seq": "ACGT" * 250, "pos": 450, "label": 0,
         "cds": {100, 900}, "splice": {0, 250, 750, 1000}},
    ])
    dataset, groups = df2ds_multi(rows, mode="full", return_grp=True)
    if list(groups) != ["site_a", "site_b"] or len(dataset) != 2:
        raise RuntimeError("Unexpected site aggregation/order")
    inputs, labels = next(iter(DataLoader(dataset, batch_size=2, shuffle=False)))
    sequence, embedding, mask = inputs
    if tuple(sequence.shape) != (2, 32, 801) or tuple(embedding.shape) != (2, 32, 801, 12):
        raise RuntimeError("Unexpected feature dimensions")
    if mask.dtype != torch.bool or mask.sum(dim=1).tolist() != [2, 1]:
        raise RuntimeError("Incorrect transcript mask")
    if labels.reshape(-1).tolist() != [1.0, 0.0]:
        raise RuntimeError("Incorrect aggregated labels")
    for group_index, group in enumerate(groups):
        for transcript_index, row in enumerate(rows.loc[rows.grp == group].to_dict("records")):
            expected_sequence = np.asarray(genseq(row["seq"], row["pos"], 400))
            expected_embedding = np.asarray(genemb(row["seq"], row["pos"], 400, row), dtype=np.float32)
            if not np.array_equal(sequence[group_index, transcript_index].numpy(), expected_sequence):
                raise RuntimeError("Sequence feature mismatch")
            if not np.allclose(embedding[group_index, transcript_index].numpy(), expected_embedding, atol=1e-6, rtol=0):
                raise RuntimeError("Structural feature mismatch")
    print("PASS: two synthetic sites, three isoforms, features, masks and labels", flush=True)
    for mode in ("full", "seqonly", "genomeonly"):
        torch.manual_seed(42)
        model = package.DeepGm6A_Ensemble(mode=mode).cpu().eval()
        with torch.no_grad():
            output = model(sequence.clone(), embedding.clone(), mask.clone())
            changed_sequence = sequence.clone()
            changed_embedding = embedding.clone()
            changed_sequence[~mask] = 0
            changed_embedding[~mask] = 123.0
            changed_output = model(changed_sequence, changed_embedding, mask.clone())
            loss = package.TriLoss()(output, labels)
        if tuple(output.shape) != (2, 1) or not torch.isfinite(output).all() or not torch.isfinite(loss):
            raise RuntimeError(f"Invalid model output/loss in {mode}")
        if not torch.allclose(output, changed_output, atol=1e-6, rtol=0):
            raise RuntimeError(f"Padded transcript values affect predictions in {mode}")
        print(f"PASS: {mode} CPU forward, finite loss, masked padding invariance", flush=True)
        del model


def main():
    repo = Path(__file__).resolve().parents[1]
    check_files(repo)
    sys.path.insert(0, str(repo / "scripts"))
    from revision_support import import_project_package, load_revision_config
    paths = load_revision_config(repo)
    required = [
        paths["REFERENCE_DIR"] / "Arabidopsis_thaliana.TAIR10.62.Chr.gtf",
        paths["REFERENCE_DIR"] / "Athaliana_447_TAIR10.fa",
        paths["MATURE_DIR"] / "Arabidopsis_mature_train.csv",
        paths["MATURE_DIR"] / "Arabidopsis_mature_test.csv",
        paths["HOMOLOGY_DIR"] / "Arabidopsis_gene_combined_components.tsv",
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    package = import_project_package(repo)
    print("Imported package:", package.__file__, flush=True)
    check_coordinates(package)
    check_model_inputs(package)
    print("REVISION INSTALL CHECK: PASS", flush=True)
    print("Scope: reviewed CV package and synthetic CPU checks; no full training or BLAST CLI certification.")


if __name__ == "__main__":
    main()
