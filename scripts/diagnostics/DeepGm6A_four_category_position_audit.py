#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DeepGm6A Arabidopsis v3: location-resolved 4-category candidate audit.

Read-only analysis of the CORRECTED strand-specific mature v3 builder.
Run in Jupyter: %run -i /root/autodl-tmp/DeepGm6A/DeepGm6A_four_category_position_audit.py
Or run standalone from the DeepGm6A environment.

Classes (per transcript-DRACH occurrence):
 - peak_positive
 - margin_excluded
 - eligible_distal_negative (before sampling)
 - sampled_negative (subset of eligible distal negative)
Also reports distal_not_sampled = eligible_distal_negative - sampled_negative.

Matches v3's: strand-specific 2of3 BED, BED 0-based half-open,
slop=50 applied before union merging, margin=500, 10x positives or 1
negative if transcript lacks positives; mature CSV positions are 1-based.
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda iterable, **kwargs: iterable

BASE = Path('/root/autodl-tmp/20260917-Revise-v2/NiNanJie')
ROOT = BASE.parent
GTF_FILE = BASE / 'reference/Arabidopsis_thaliana.TAIR10.62.Chr.gtf'
FASTA_FILE = BASE / 'reference/Athaliana_447_TAIR10.fa'
FWD_BED = BASE / 'final_peaks/Arabidopsis_fwd_2of3.bed'
REV_BED = BASE / 'final_peaks/Arabidopsis_rev_2of3.bed'
MATURE_TRAIN = BASE / 'mature_corrected_v3/Arabidopsis_mature_train.csv'
MATURE_TEST = BASE / 'mature_corrected_v3/Arabidopsis_mature_test.csv'
OUTPUT_DIR = BASE / 'diagnostics/four_category_position'

BINS = 20
SLOP = 50
MARGIN = 500
NEG_PER_POS = 10
MOTIF = re.compile(r'(?=([ATG][AG]AC[ATC]))')
EXPECTED = {
    'all_DRACH': 1_634_320,
    'peak_positive': 213_822,
    'margin_excluded': 215_652,
    'eligible_distal_negative': 1_204_846,
    'sampled_negative': 585_032,
}
BED_EXPECTED = {'+': (6671, 3054700), '-': (6649, 3086300)}


def require_file(path):
    if not path.is_file():
        raise FileNotFoundError(
            f'Missing input: {path}\nDo not replace with 3-of-3 or replicate peaks.'
        )


def load_peaks(path, strand):
    require_file(path)
    peaks = defaultdict(list)
    n = 0
    total_bp = 0
    with open(path, encoding='utf-8') as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip() or line.startswith('#'):
                continue
            fields = line.split()
            if len(fields) < 3:
                raise ValueError(f'Invalid BED at {path}:{line_no}')
            chrom = fields[0].upper()
            s, e = int(fields[1]), int(fields[2])
            if s < 0 or e <= s:
                raise ValueError(f'Invalid BED range {path}:{line_no}: {s}, {e}')
            n += 1
            total_bp += e - s
            # v3 expands BED before merging touching/overlapping intervals.
            peaks[chrom].append((max(0, s - SLOP), e + SLOP))
    if (n, total_bp) != BED_EXPECTED[strand]:
        raise RuntimeError(
            f'{strand} peak BED QC failed: rows/bp {(n, total_bp)}; '
            f'expected {BED_EXPECTED[strand]} (2-of-3 unexpanded BED).'
        )
    result = {}
    for chrom, intervals in peaks.items():
        intervals.sort()
        merged = []
        for s, e in intervals:
            if not merged or s > merged[-1][1]:
                merged.append([s, e])
            else:
                merged[-1][1] = max(merged[-1][1], e)
        result[chrom] = (
            np.asarray([v[0] for v in merged], dtype=np.int64),
            np.asarray([v[1] for v in merged], dtype=np.int64),
        )
    print(f'{strand} strand: {n:,} original peaks, {total_bp:,} bp, '
          f'{sum(len(v[0]) for v in result.values()):,} merged after slop')
    return result


def parse_gtf_exons(gtf_path, transcripts):
    """Read v3-style exon coordinates, deduplicate, order 5' -> 3'."""
    require_file(gtf_path)
    wanted = set(str(t) for t in transcripts)
    attrs_re = re.compile(r'transcript_id\s+"([^"]+)"')
    info = {}
    from gzip import open as gzip_open
    opener = gzip_open if str(gtf_path).endswith('.gz') else open
    with opener(gtf_path, 'rt', encoding='utf-8') as fh:
        for line in fh:
            if not line or line.startswith('#'):
                continue
            p = line.rstrip('\n').split('\t')
            if len(p) < 9 or p[2] != 'exon':
                continue
            match = attrs_re.search(p[8])
            if not match:
                continue
            tid = match.group(1)
            if tid not in wanted:
                continue
            chrom = p[0].upper()
            strand = p[6]
            start = int(p[3]) - 1
            end = int(p[4])
            if strand not in ('+', '-') or start < 0 or end <= start:
                raise ValueError(f'Invalid exon for transcript {tid}')
            row = info.setdefault(tid, {'chrom': chrom, 'strand': strand, 'exons': set()})
            if row['chrom'] != chrom or row['strand'] != strand:
                raise ValueError(f'Conflicting GTF chrom/strand for {tid}')
            row['exons'].add((start, end))
    missing = wanted.difference(info)
    if missing:
        raise RuntimeError(f'{len(missing)} transcripts missing GTF exons: {sorted(missing)[:5]}')
    for item in info.values():
        item['exons'] = np.asarray(
            sorted(item['exons'], key=lambda x: x[0], reverse=item['strand'] == '-'),
            dtype=np.int64,
        )
    return info


def classify_sites(genome_positions, starts, ends, margin=500):
    """Exactly mirror corrected-v3 check_peak_status on nonoverlapping peaks.

    Code 0 = peak, 1 = margin, 2 = eligible distal.
    Note original v3 includes a candidate exactly 500 bases before the
    next peak start in the margin. Preserve that boundary behavior.
    """
    p = np.asarray(genome_positions, dtype=np.int64)
    out = np.full(len(p), 2, dtype=np.uint8)
    if not len(starts) or not len(p):
        return out
    i = np.searchsorted(starts, p, side='right') - 1
    has_left = i >= 0
    inside = np.zeros(len(p), dtype=bool)
    inside[has_left] = p[has_left] < ends[i[has_left]]
    out[inside] = 0

    near_left = np.zeros(len(p), dtype=bool)
    candidate_left = has_left & ~inside
    near_left[candidate_left] = (
        p[candidate_left] < ends[i[candidate_left]] + margin
    )
    out[near_left] = 1

    next_i = i + 1
    candidate_right = (~inside) & (out == 2) & (next_i < len(starts))
    near_right = np.zeros(len(p), dtype=bool)
    near_right[candidate_right] = (
        p[candidate_right] >= starts[next_i[candidate_right]] - margin
    )
    out[near_right] = 1
    return out


def load_mature_csv():
    for p in (MATURE_TRAIN, MATURE_TEST):
        require_file(p)
    pool = pd.concat([
        pd.read_csv(p, dtype={'TranscriptID': str}, usecols=['TranscriptID', 'Position', 'Class'])
        for p in (MATURE_TRAIN, MATURE_TEST)
    ], ignore_index=True)
    pool = pool.drop_duplicates(['TranscriptID', 'Position', 'Class'])
    if set(pool['Class'].unique()) != {-1, 1}:
        raise RuntimeError(f'Unexpected mature CSV classes: {pool.Class.unique().tolist()}')
    if int(pool.Position.min()) < 1:
        raise RuntimeError('Input mature CSV must use 1-based Position')
    pool['Position'] = pool['Position'].astype(np.int64) - 1
    pool['Class'] = ((pool['Class'] + 1) // 2).astype(np.int8)
    conflict = pool.groupby(['TranscriptID', 'Position'])['Class'].nunique().gt(1).sum()
    if conflict:
        raise RuntimeError(f'Mature CSV has {conflict} conflicting transcript-sites')
    expected_sel = EXPECTED['peak_positive'] + EXPECTED['sampled_negative']
    if len(pool) != expected_sel:
        raise RuntimeError(f'Mature CSV rows={len(pool)}, expected {expected_sel}')
    selected = {}
    for (tid, lab), g in pool.groupby(['TranscriptID', 'Class'], sort=False):
        selected.setdefault(str(tid), {})[int(lab)] = np.sort(
            g['Position'].to_numpy(dtype=np.int64)
        )
    print(f'Mature CSV: {len(pool):,} rows; '
          f'positive={int(pool.Class.sum()):,}; '
          f'negative={int((pool.Class == 0).sum()):,}')
    return selected


def obtain_rndf():
    # %run -i reuses a previously restored Jupyter rndf, avoiding FASTA reloading.
    current = globals().get('rndf', None)
    if isinstance(current, pd.DataFrame) and 'seq' in current.columns and current.index.is_unique:
        print('Using already restored rndf from Jupyter memory')
        return current
    print('rndf not found in memory. Reconstructing it from GTF + FASTA...')
    sys.path.insert(0, '/root/autodl-tmp/DeepGm6A')
    from deepgm6a import (
        read_gtf, read_seq, get_mature_splice, get_mature_cds,
    )
    gtf_obj = read_gtf(str(GTF_FILE))
    seqs = read_seq(str(FASTA_FILE))
    sdf = get_mature_splice(gtf_obj, seqs, grp=['id', 'trans'], keepmax=False)
    ndf_obj = get_mature_cds(gtf_obj, sdf, grp=['id', 'trans'])
    result = ndf_obj.reset_index().set_index('trans')
    if not result.index.is_unique:
        raise RuntimeError('Duplicate transcript IDs in reconstructed rndf')
    return result


def safe_div(a, b):
    return np.divide(
        np.asarray(a, dtype=float), np.asarray(b, dtype=float),
        out=np.full(np.broadcast_shapes(np.shape(a), np.shape(b)), np.nan, dtype=float),
        where=np.asarray(b) != 0,
    )


def run():
    print('==== DeepGm6A v3: four-category positional audit ====')
    for path in (GTF_FILE, FWD_BED, REV_BED, MATURE_TRAIN, MATURE_TEST):
        require_file(path)
    if len(EXPECTED) != 5:
        raise AssertionError('Internal expected-count configuration invalid')
    r = obtain_rndf()
    if len(r) != 54013:
        raise RuntimeError(f'Unexpected rndf transcript count: {len(r)}, expected 54013')
    selected = load_mature_csv()
    exon_info = parse_gtf_exons(GTF_FILE, r.index)
    peaks = {
        '+': load_peaks(FWD_BED, '+'),
        '-': load_peaks(REV_BED, '-'),
    }
    empty = np.array([], dtype=np.int64)
    zeros = np.zeros(BINS, dtype=np.int64)
    totals_by_bin = {
        'all_DRACH': zeros.copy(),
        'peak_positive': zeros.copy(),
        'margin_excluded': zeros.copy(),
        'eligible_distal_negative': zeros.copy(),
        'sampled_negative': zeros.copy(),
    }
    inspected_selected_transcripts = set()
    for tid, row in tqdm(r.iterrows(), total=len(r), desc='Classifying mature transcripts'):
        tid = str(tid)
        text = row['seq']
        if not isinstance(text, str):
            raise RuntimeError(f'Transcript {tid} lacks string sequence')
        text = text.upper().replace('U', 'T')
        exon_row = exon_info[tid]
        exons = exon_row['exons']
        lengths = exons[:, 1] - exons[:, 0]
        cumulative = np.cumsum(lengths)
        if int(cumulative[-1]) != len(text):
            raise RuntimeError(
                f'Transcript length mismatch {tid}: '
                f'exons={int(cumulative[-1])}, rndf={len(text)}'
            )
        positions = np.fromiter(
            (m.start() + 2 for m in MOTIF.finditer(text)), dtype=np.int64
        )
        prior = selected.get(tid, {})
        pos_saved = prior.get(1, empty)
        neg_saved = prior.get(0, empty)
        if len(positions) == 0:
            if len(pos_saved) or len(neg_saved):
                raise RuntimeError(f'Mature CSV contains sites for motif-free transcript {tid}')
            continue
        b = np.minimum((positions * BINS // len(text)), BINS - 1)
        totals_by_bin['all_DRACH'] += np.bincount(b, minlength=BINS)
        exon_idx = np.searchsorted(cumulative, positions, side='right')
        before = np.zeros(len(positions), dtype=np.int64)
        nonzero = exon_idx > 0
        before[nonzero] = cumulative[exon_idx[nonzero] - 1]
        offset = positions - before
        if exon_row['strand'] == '+':
            genomic = exons[exon_idx, 0] + offset
        else:
            genomic = exons[exon_idx, 1] - 1 - offset
        chrom = exon_row['chrom']
        starts, ends = peaks[exon_row['strand']].get(chrom, (empty, empty))
        categories = classify_sites(genomic, starts, ends, MARGIN)
        masks = {0: categories == 0, 1: categories == 1, 2: categories == 2}
        for cat, name in ((0, 'peak_positive'), (1, 'margin_excluded'),
                          (2, 'eligible_distal_negative')):
            totals_by_bin[name] += np.bincount(b[masks[cat]], minlength=BINS)
        # Highest-integrity QC: every positive in v3 CSV must match peak labeling,
        # and every sampled negative must be a legitimate eligible distal site.
        pos_generated = positions[masks[0]]
        if not np.array_equal(pos_generated, pos_saved):
            only_gen = np.setdiff1d(pos_generated, pos_saved)
            only_csv = np.setdiff1d(pos_saved, pos_generated)
            raise RuntimeError(
                f'Peak-positive positions differ from actual mature CSV for {tid}. '
                f'Generated-only {only_gen[:8]}, CSV-only {only_csv[:8]}. '
                'Check exact BEDs, strand and slop/margin before proceeding.'
            )
        neg_generated = positions[masks[2]]
        invalid_neg = np.setdiff1d(neg_saved, neg_generated, assume_unique=True)
        if len(invalid_neg):
            raise RuntimeError(
                f'{tid}: {len(invalid_neg)} sampled negatives not classified distal; '
                f'example {invalid_neg[:8]}'
            )
        k = min(len(neg_generated), len(pos_generated) * NEG_PER_POS if len(pos_generated) else 1)
        if len(neg_saved) != k:
            raise RuntimeError(
                f'{tid}: sampled negatives={len(neg_saved)}; '
                f'expected {k} from v3 10x/1 rule'
            )
        if len(pos_saved) or len(neg_saved):
            inspected_selected_transcripts.add(tid)
        if len(neg_saved):
            b_selected = np.minimum(neg_saved * BINS // len(text), BINS - 1)
            totals_by_bin['sampled_negative'] += np.bincount(b_selected, minlength=BINS)

    missing_tids = set(selected) - inspected_selected_transcripts
    if missing_tids:
        raise RuntimeError(f'{len(missing_tids)} selected transcripts not inspected: {sorted(missing_tids)[:6]}')
    totals = {name: int(vals.sum()) for name, vals in totals_by_bin.items()}
    print('\n===== EXACT SOP QC =====')
    for name, expected in EXPECTED.items():
        got = totals[name]
        print(f'{name:28s} observed {got:>10,d} | expected {expected:>10,d} | '
              f'{"PASS" if got == expected else "FAIL"}')
        if got != expected:
            raise RuntimeError(f'Full-list audit count mismatch {name}: {got} != {expected}')
    assert totals['all_DRACH'] == (
        totals['peak_positive'] + totals['margin_excluded'] + totals['eligible_distal_negative']
    )
    assert totals['eligible_distal_negative'] >= totals['sampled_negative']

    out = pd.DataFrame({'position_bin': [f'{i/BINS:.2f}-{(i+1)/BINS:.2f}'
                                         for i in range(BINS)]})
    for name, array in totals_by_bin.items():
        out[name] = array
    out['distal_not_sampled'] = (
        out['eligible_distal_negative'] - out['sampled_negative']
    )
    assert (out['distal_not_sampled'] >= 0).all()
    assert (out['all_DRACH'] == out['peak_positive'] + out['margin_excluded']
            + out['sampled_negative'] + out['distal_not_sampled']).all()
    out['initial_positive_fraction'] = safe_div(out.peak_positive, out.all_DRACH)
    out['positive_fraction_after_margin'] = safe_div(
        out.peak_positive, out.peak_positive + out.eligible_distal_negative
    )
    out['positive_fraction_after_sampling'] = safe_div(
        out.peak_positive, out.peak_positive + out.sampled_negative
    )
    out['margin_fraction_of_non_positive'] = safe_div(
        out.margin_excluded, out.margin_excluded + out.eligible_distal_negative
    )
    out['negative_retention_after_sampling'] = safe_div(
        out.sampled_negative, out.eligible_distal_negative
    )
    out['total_non_positive_retention'] = safe_div(
        out.sampled_negative, out.margin_excluded + out.eligible_distal_negative
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table_path = OUTPUT_DIR / 'four_category_20bins.csv'
    out.to_csv(table_path, index=False, encoding='utf-8-sig')
    with open(OUTPUT_DIR / 'qc_summary.json', 'w', encoding='utf-8') as f:
        json.dump({
            'sop_validation': 'PASS', 'counts': totals,
            'bed_paths': {'forward': str(FWD_BED), 'reverse': str(REV_BED)},
            'mature_csv': [str(MATURE_TRAIN), str(MATURE_TEST)],
            'slop': SLOP, 'margin': MARGIN,
            'negatives_per_positive_max': NEG_PER_POS,
            'statistical_unit': 'transcript-DRACH occurrence, not unique genomic sites',
            'note': 'sampled_negative is a subset of eligible_distal_negative',
        }, f, ensure_ascii=False, indent=2)
    try:
        import matplotlib.pyplot as plt
        x = np.arange(BINS)
        fig, ax = plt.subplots(figsize=(12, 5.6))
        for col, label in [
            ('initial_positive_fraction', 'Before margin and negative sampling'),
            ('positive_fraction_after_margin', 'After margin exclusion'),
            ('positive_fraction_after_sampling', 'After negative sampling'),
        ]:
            ax.plot(x, out[col].to_numpy(), marker='o', label=label)
        ax.set_xticks(x)
        ax.set_xticklabels(out.position_bin, rotation=65, ha='right')
        ax.set_ylim(0, 1)
        ax.set_xlabel('Relative mature-transcript position (5 prime to 3 prime)')
        ax.set_ylabel('Peak-positive fraction among retained candidates')
        ax.set_title('Three-stage selection effect by transcript position')
        ax.grid(alpha=.2)
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / 'selection_three_stages.png', dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(12, 5.6))
        ax.plot(x, out.negative_retention_after_sampling, marker='o',
                label='Sampling retention among eligible distal negatives')
        ax.plot(x, out.total_non_positive_retention, marker='s',
                label='Overall retention among non-positive candidates')
        ax.set_xticks(x)
        ax.set_xticklabels(out.position_bin, rotation=65, ha='right')
        ax.set_ylim(0, 1)
        ax.set_xlabel('Relative mature-transcript position (5 prime to 3 prime)')
        ax.set_ylabel('Negative-candidate retention rate')
        ax.set_title('Margin-exclusion and sampling effects by position')
        ax.grid(alpha=.2)
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / 'negative_retention.png', dpi=200)
        plt.close(fig)
    except ImportError:
        print('matplotlib unavailable: CSV and QC JSON were saved; skipping PNG figures.')

    print('\n===== Four-category count + rates by relative transcript position =====')
    print(out.round(4).to_string(index=False))
    p = totals['peak_positive']
    m = totals['margin_excluded']
    n = totals['eligible_distal_negative']
    s = totals['sampled_negative']
    print('\n===== Global three-stage positive fractions =====')
    print(f'Before margin:       {p/(p+m+n):.4%}')
    print(f'After margin:        {p/(p+n):.4%}')
    print(f'After sampling:      {p/(p+s):.4%}')
    print(f'Eligible neg sampled: {s/n:.4%}')
    print(f'\nPASS. Saved tables and charts to: {OUTPUT_DIR}')
    print('Original mature CSVs and trained models were not modified.')
    return out


if __name__ == '__main__':
    four_category_audit = run()
