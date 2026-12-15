#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import gzip
import random
import argparse
import bisect

from collections import defaultdict

import numpy as np
import pandas as pd

from Bio import SeqIO
from tqdm import tqdm


DRACH_PAT = re.compile(
    r"(?=([ATG][AG]AC[ATC]))"
)


# ============================================================
# IO
# ============================================================

def open_text(path):

    if path.endswith(".gz"):
        return gzip.open(
            path,
            "rt",
        )

    return open(
        path,
        "r",
    )


def reverse_complement(seq):

    table = str.maketrans(
        "ACGTUNacgtun",
        "TGCAANtgcaan",
    )

    return (
        seq
        .translate(table)
        [::-1]
    )


def read_seq(fasta_file):

    print(
        "Loading genome FASTA..."
    )

    with open_text(
        fasta_file
    ) as handle:

        seqs = {
            str(rec.id).upper():
                str(rec.seq).upper()
            for rec in SeqIO.parse(
                handle,
                "fasta",
            )
        }

    if not seqs:

        raise RuntimeError(
            "No sequences parsed from FASTA"
        )

    return seqs


def read_gtf(gtf_file):

    print(
        "Parsing GTF..."
    )

    rows = []

    with open_text(
        gtf_file
    ) as f:

        for line in f:

            if (
                not line
                or line.startswith("#")
            ):
                continue

            p = (
                line
                .rstrip()
                .split("\t")
            )

            if (
                len(p) < 9
                or p[2] != "exon"
            ):
                continue

            m_tid = re.search(
                r'transcript_id "([^"]+)"',
                p[8],
            )

            m_gid = re.search(
                r'gene_id "([^"]+)"',
                p[8],
            )

            if m_tid is None:
                continue

            rows.append(
                [
                    str(
                        p[0]
                    ).upper(),

                    int(
                        p[3]
                    ) - 1,

                    int(
                        p[4]
                    ),

                    p[6],

                    (
                        m_gid.group(1)
                        if m_gid
                        else "NA"
                    ),

                    m_tid.group(1),
                ]
            )

    gtf = pd.DataFrame(
        rows,
        columns=[
            "chrom",
            "start",
            "end",
            "strand",
            "gene_id",
            "trans_id",
        ],
    )

    gtf = (
        gtf
        .drop_duplicates()
        .copy()
    )

    if gtf.empty:

        raise RuntimeError(
            "No exon records parsed from GTF"
        )

    return gtf


# ============================================================
# Peaks
# ============================================================

def read_macs2_xls(
    peak_file,
    fold_enrich_cutoff=2.0,
    slop=50,
):

    print(
        "Reading MACS2 peaks "
        f"(cutoff={fold_enrich_cutoff}, "
        f"slop={slop})..."
    )

    peaks_by_chr = defaultdict(
        list
    )

    df = pd.read_csv(
        peak_file,
        sep="\t",
        comment="#",
    )

    required = {
        "chr",
        "start",
        "end",
    }

    missing = (
        required
        - set(
            df.columns
        )
    )

    if missing:

        raise ValueError(
            "Peak file missing columns: "
            f"{sorted(missing)}"
        )

    if (
        "fold_enrichment"
        in df.columns
    ):

        df = df[
            df[
                "fold_enrichment"
            ]
            >= fold_enrich_cutoff
        ].copy()


    for row in df.itertuples(
        index=False
    ):

        chrom = str(
            row.chr
        ).upper()

        start = max(
            0,
            int(row.start)
            - slop,
        )

        end = (
            int(row.end)
            + slop
        )

        if end <= start:
            continue

        peaks_by_chr[
            chrom
        ].append(
            (
                start,
                end,
            )
        )


    for chrom in peaks_by_chr:

        peaks_by_chr[
            chrom
        ] = sorted(
            peaks_by_chr[
                chrom
            ]
        )


    return (
        peaks_by_chr,
        len(df),
    )



def read_bed_peaks(
    peak_file,
    slop=50,
):
    """
    Read standard 0-based half-open BED intervals.

    Peaks are expanded by `slop` on both sides, preserving
    the labeling behavior used by the previous mature builder.

    Overlapping intervals after slop are merged so that
    check_peak_status() receives a sorted, non-overlapping list.
    """

    print(
        "Reading BED peaks "
        f"({peak_file}, slop={slop})..."
    )

    peaks_by_chr = defaultdict(list)
    input_peak_count = 0

    with open_text(peak_file) as f:

        for line_no, line in enumerate(
            f,
            start=1,
        ):

            line = line.strip()

            if (
                not line
                or line.startswith("#")
            ):
                continue

            p = line.split("\t")

            if len(p) < 3:
                raise ValueError(
                    "Invalid BED line "
                    f"{line_no}: {line}"
                )

            chrom = str(
                p[0]
            ).upper()

            start = max(
                0,
                int(p[1]) - slop,
            )

            end = (
                int(p[2])
                + slop
            )

            if end <= start:
                continue

            peaks_by_chr[
                chrom
            ].append(
                (
                    start,
                    end,
                )
            )

            input_peak_count += 1

    for chrom in list(
        peaks_by_chr
    ):

        intervals = sorted(
            peaks_by_chr[
                chrom
            ]
        )

        merged = []

        for start, end in intervals:

            if (
                not merged
                or start
                > merged[-1][1]
            ):

                merged.append(
                    [
                        start,
                        end,
                    ]
                )

            else:

                merged[-1][1] = max(
                    merged[-1][1],
                    end,
                )

        peaks_by_chr[
            chrom
        ] = [
            (
                start,
                end,
            )
            for start, end
            in merged
        ]

    return (
        peaks_by_chr,
        input_peak_count,
    )


def check_peak_status(
    pos,
    peak_list,
    margin=500,
):

    idx = (
        bisect.bisect_right(
            peak_list,
            (
                pos,
                float("inf"),
            ),
        )
        - 1
    )


    if idx >= 0:

        start, end = (
            peak_list[
                idx
            ]
        )

        if (
            start
            <= pos
            < end
        ):

            return "positive"

        if (
            pos
            < end + margin
        ):

            return "margin"


    if (
        idx + 1
        < len(
            peak_list
        )
    ):

        next_start, _ = (
            peak_list[
                idx + 1
            ]
        )

        if (
            pos
            >= next_start - margin
        ):

            return "margin"


    return "negative"


# ============================================================
# Correct mature transcript construction
# ============================================================

def build_transcript(
    genome_seq,
    exon_coords,
    strand,
):

    """
    exon_coords must already be in transcript 5' -> 3' order.

    + strand:
        exon genomic coordinates ascending

    - strand:
        exon genomic coordinates descending;
        reverse-complement EACH exon, then concatenate
    """

    if strand == "+":

        return "".join(
            genome_seq[
                start:end
            ]
            for start, end
            in exon_coords
        )


    if strand == "-":

        return "".join(
            reverse_complement(
                genome_seq[
                    start:end
                ]
            )
            for start, end
            in exon_coords
        )


    raise ValueError(
        f"Unexpected strand: {strand}"
    )


def transcript_to_genome(
    pos0,
    exon_coords,
    strand,
):

    """
    pos0:
        0-based coordinate in mature transcript.

    exon_coords:
        SAME 5' -> 3' exon order used by build_transcript().

    return:
        0-based genomic coordinate.
    """

    cumulative = 0


    for start, end in exon_coords:

        exon_len = (
            end
            - start
        )


        if (
            cumulative
            <= pos0
            < cumulative + exon_len
        ):

            offset = (
                pos0
                - cumulative
            )


            if strand == "+":

                return (
                    start
                    + offset
                )


            if strand == "-":

                return (
                    end
                    - 1
                    - offset
                )


        cumulative += (
            exon_len
        )


    return None


# ============================================================
# Main
# ============================================================

def main():

    ap = argparse.ArgumentParser(
        description=(
            "Generate corrected DeepGm6A "
            "mature train/test CSVs"
        )
    )


    ap.add_argument(
        "--gtf",
        required=True,
    )

    ap.add_argument(
        "--fasta",
        required=True,
    )

    ap.add_argument(
        "--peaks-plus",
        required=True,
        help="0-based BED peaks for + strand transcripts",
    )

    ap.add_argument(
        "--peaks-minus",
        required=True,
        help="0-based BED peaks for - strand transcripts",
    )

    ap.add_argument(
        "--outdir",
        required=True,
    )

    ap.add_argument(
        "--prefix",
        required=True,
    )


    ap.add_argument(
        "--slop",
        type=int,
        default=50,
    )

    ap.add_argument(
        "--margin",
        type=int,
        default=500,
    )

    ap.add_argument(
        "--neg-per-transcript",
        type=int,
        default=10,
    )

    ap.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
    )

    ap.add_argument(
        "--seed",
        type=int,
        default=2025,
    )

    ap.add_argument(
        "--overwrite",
        action="store_true",
    )


    args = ap.parse_args()


    for name, path in [
        (
            "GTF",
            args.gtf,
        ),
        (
            "FASTA",
            args.fasta,
        ),
        (
            "PEAKS_PLUS",
            args.peaks_plus,
        ),
        (
            "PEAKS_MINUS",
            args.peaks_minus,
        ),
    ]:

        if not os.path.exists(
            path
        ):

            raise FileNotFoundError(
                f"{name}: {path}"
            )


    os.makedirs(
        args.outdir,
        exist_ok=True,
    )


    train_path = os.path.join(
        args.outdir,
        f"{args.prefix}_mature_train.csv",
    )

    test_path = os.path.join(
        args.outdir,
        f"{args.prefix}_mature_test.csv",
    )

    qc_path = os.path.join(
        args.outdir,
        f"{args.prefix}_mature_build_qc.tsv",
    )


    existing = [
        p
        for p in [
            train_path,
            test_path,
        ]
        if os.path.exists(p)
    ]


    if (
        existing
        and not args.overwrite
    ):

        raise FileExistsError(
            "Output CSV already exists. "
            "Back it up, then use "
            "--overwrite."
        )


    random.seed(
        args.seed
    )

    np.random.seed(
        args.seed
    )


    seqs = read_seq(
        args.fasta
    )

    gtf = read_gtf(
        args.gtf
    )

    (
        peaks_plus_dict,
        plus_peak_count,
    ) = read_bed_peaks(
        args.peaks_plus,
        args.slop,
    )

    (
        peaks_minus_dict,
        minus_peak_count,
    ) = read_bed_peaks(
        args.peaks_minus,
        args.slop,
    )


    records = []

    counters = defaultdict(
        int
    )


    grouped = gtf.groupby(
        [
            "gene_id",
            "trans_id",
        ],
        sort=False,
    )


    print(
        "Scanning transcripts..."
    )


    for (
        gid,
        tid,
    ), gdf in tqdm(
        grouped,
        desc="transcripts",
    ):

        counters[
            "transcripts_total"
        ] += 1


        strands = (
            gdf[
                "strand"
            ]
            .unique()
        )

        chroms = (
            gdf[
                "chrom"
            ]
            .unique()
        )


        if (
            len(strands) != 1
            or len(chroms) != 1
        ):

            counters[
                "annotation_conflict"
            ] += 1

            continue


        strand = (
            strands[0]
        )

        chrom = (
            chroms[0]
        )


        if chrom not in seqs:

            counters[
                "missing_chromosome"
            ] += 1

            continue


        # ----------------------------------------------------
        # CRITICAL FIX
        #
        # Exons are ordered in mature transcript
        # 5' -> 3' direction.
        #
        # + : ascending genomic coordinates
        # - : descending genomic coordinates
        # ----------------------------------------------------

        gdf = gdf.sort_values(
            "start",
            ascending=(
                strand == "+"
            ),
        )


        exon_coords = list(
            zip(
                gdf[
                    "start"
                ].astype(int),

                gdf[
                    "end"
                ].astype(int),
            )
        )


        # Remove accidental duplicate exon rows
        # while preserving order.
        exon_coords = list(
            dict.fromkeys(
                exon_coords
            )
        )


        t_seq = (
            build_transcript(
                seqs[
                    chrom
                ],
                exon_coords,
                strand,
            )
            .upper()
            .replace(
                "U",
                "T",
            )
        )


        expected_len = sum(
            end - start
            for start, end
            in exon_coords
        )


        if (
            len(t_seq)
            != expected_len
        ):

            raise RuntimeError(
                f"Length mismatch: {tid}"
            )


        if strand == "+":

            counters[
                "plus_transcripts"
            ] += 1

        else:

            counters[
                "minus_transcripts"
            ] += 1

            if (
                len(exon_coords)
                > 1
            ):

                counters[
                    "minus_multi_exon_transcripts"
                ] += 1


        drach_indices = [
            m.start() + 2
            for m
            in DRACH_PAT.finditer(
                t_seq
            )
        ]


        if not drach_indices:

            counters[
                "without_drach"
            ] += 1

            continue


        counters[
            "with_drach"
        ] += 1


        pos_sites = []
        neg_sites = []
        margin_sites = 0


        if strand == "+":
            peak_list = (
                peaks_plus_dict.get(
                    chrom,
                    [],
                )
            )
        elif strand == "-":
            peak_list = (
                peaks_minus_dict.get(
                    chrom,
                    [],
                )
            )
        else:
            raise RuntimeError(
                f"Unexpected transcript strand: {strand}"
            )


        for rel_pos0 in drach_indices:

            # ------------------------------
            # Motif sanity QC
            # ------------------------------

            motif = t_seq[
                rel_pos0 - 2:
                rel_pos0 + 3
            ]


            if (
                len(motif) != 5
                or t_seq[
                    rel_pos0
                ] != "A"
                or re.fullmatch(
                    r"[ATG][AG]AC[ATC]",
                    motif,
                )
                is None
            ):

                raise RuntimeError(
                    "DRACH QC failed: "
                    f"{tid}, "
                    f"pos={rel_pos0}, "
                    f"motif={motif}"
                )


            genome_pos0 = (
                transcript_to_genome(
                    rel_pos0,
                    exon_coords,
                    strand,
                )
            )


            if genome_pos0 is None:

                raise RuntimeError(
                    "Transcript-to-genome "
                    "mapping failed: "
                    f"{tid}, "
                    f"pos={rel_pos0}"
                )


            status = (
                check_peak_status(
                    genome_pos0,
                    peak_list,
                    args.margin,
                )
            )


            # Preserve existing CSV interface:
            # Position is 1-based central A.
            csv_pos = (
                rel_pos0
                + 1
            )


            if status == "positive":

                pos_sites.append(
                    csv_pos
                )


            elif status == "negative":

                neg_sites.append(
                    csv_pos
                )


            elif status == "margin":

                margin_sites += 1


        counters[
            "positive_candidates"
        ] += len(
            pos_sites
        )

        counters[
            "negative_candidates"
        ] += len(
            neg_sites
        )

        counters[
            "margin_excluded"
        ] += margin_sites


        if pos_sites:

            counters[
                "transcripts_with_positive"
            ] += 1

            for p in pos_sites:

                records.append(
                    [
                        tid,
                        p,
                        1,
                    ]
                )


        if neg_sites:

            if pos_sites:

                k = min(
                    len(
                        neg_sites
                    ),

                    len(
                        pos_sites
                    )
                    * args.neg_per_transcript,
                )

            else:

                # Preserve v1 behavior
                k = min(
                    len(
                        neg_sites
                    ),
                    1,
                )


            if k > 0:

                sampled = (
                    random.sample(
                        neg_sites,
                        k,
                    )
                )


                for p in sampled:

                    records.append(
                        [
                            tid,
                            p,
                            -1,
                        ]
                    )


    # ========================================================
    # Build CSV
    # ========================================================

    df = pd.DataFrame(
        records,
        columns=[
            "TranscriptID",
            "Position",
            "Class",
        ],
    )


    if df.empty:

        raise RuntimeError(
            "No mature records generated"
        )


    df = (
        df
        .drop_duplicates()
        .copy()
    )


    # No transcript-position may have both labels.
    label_conflicts = (
        df
        .groupby(
            [
                "TranscriptID",
                "Position",
            ]
        )[
            "Class"
        ]
        .nunique()
        .gt(1)
        .sum()
    )


    if label_conflicts:

        raise RuntimeError(
            "Label conflicts detected: "
            f"{label_conflicts}"
        )


    tids = (
        df[
            "TranscriptID"
        ]
        .drop_duplicates()
        .tolist()
    )


    random.shuffle(
        tids
    )


    split = int(
        len(tids)
        * args.train_ratio
    )


    train_tids = set(
        tids[
            :split
        ]
    )


    train_df = df[
        df[
            "TranscriptID"
        ]
        .isin(
            train_tids
        )
    ].copy()


    test_df = df[
        ~df[
            "TranscriptID"
        ]
        .isin(
            train_tids
        )
    ].copy()


    overlap = (
        set(
            train_df[
                "TranscriptID"
            ]
        )
        & set(
            test_df[
                "TranscriptID"
            ]
        )
    )


    if overlap:

        raise RuntimeError(
            "Train/Test transcript "
            f"overlap: {len(overlap)}"
        )


    train_df.to_csv(
        train_path,
        index=False,
    )


    test_df.to_csv(
        test_path,
        index=False,
    )


    # ========================================================
    # QC summary
    # ========================================================

    qc = [
        (
            "plus_input_peaks",
            plus_peak_count,
        ),
        (
            "minus_input_peaks",
            minus_peak_count,
        ),
        (
            "total_input_peaks",
            plus_peak_count
            + minus_peak_count,
        ),
        (
            "total_rows",
            len(df),
        ),
        (
            "positive_rows",
            int(
                (
                    df[
                        "Class"
                    ]
                    == 1
                ).sum()
            ),
        ),
        (
            "negative_rows",
            int(
                (
                    df[
                        "Class"
                    ]
                    == -1
                ).sum()
            ),
        ),
        (
            "unique_transcripts",
            df[
                "TranscriptID"
            ].nunique(),
        ),
        (
            "train_rows",
            len(
                train_df
            ),
        ),
        (
            "test_rows",
            len(
                test_df
            ),
        ),
        (
            "train_transcripts",
            train_df[
                "TranscriptID"
            ].nunique(),
        ),
        (
            "test_transcripts",
            test_df[
                "TranscriptID"
            ].nunique(),
        ),
        (
            "train_test_transcript_overlap",
            len(
                overlap
            ),
        ),
        (
            "label_conflicts",
            int(
                label_conflicts
            ),
        ),
    ]


    qc.extend(
        sorted(
            counters.items()
        )
    )


    pd.DataFrame(
        qc,
        columns=[
            "metric",
            "value",
        ],
    ).to_csv(
        qc_path,
        sep="\t",
        index=False,
    )


    print(
        "\n"
        + "=" * 70
    )

    print(
        "BUILD COMPLETE"
    )

    print(
        "=" * 70
    )

    print(
        "Train CSV:",
        train_path,
    )

    print(
        "Test CSV:",
        test_path,
    )

    print(
        "QC:",
        qc_path,
    )

    print(
        "Positive:",
        int(
            (
                df[
                    "Class"
                ]
                == 1
            ).sum()
        ),
    )

    print(
        "Negative:",
        int(
            (
                df[
                    "Class"
                ]
                == -1
            ).sum()
        ),
    )

    print(
        "Train/Test transcript overlap:",
        len(
            overlap
        ),
    )

    print(
        "=" * 70
    )


if __name__ == "__main__":
    main()
