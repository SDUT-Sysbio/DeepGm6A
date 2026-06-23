import pandas as pd
from Bio import SeqIO
from Bio.Seq import Seq
import os
import re
import argparse
import sys

def build_strict_db(fasta_path, gtf_path, out_dir, db_name):
    print(f"1. Loading genome FASTA: {fasta_path}")
    try:
        genome = SeqIO.to_dict(SeqIO.parse(fasta_path, "fasta"))
    except ValueError as e:
        print(" Warning: Duplicate IDs found in FASTA file, trying to load in index mode...")
        genome = SeqIO.index(fasta_path, "fasta")

    genome_keys = list(genome.keys())
    print(f"   -> Detected {len(genome)} sequences. First 5 names: {genome_keys[:5]}")

    transcripts = {}
    print(f"2. Parsing GTF: {gtf_path}")
    
    skipped_chrom_mismatch = 0
    matched_lines = 0

    tid_pattern = re.compile(r'transcript_id\s+"?([^";]+)"?')
    gid_pattern = re.compile(r'gene_id\s+"?([^";]+)"?')

    with open(gtf_path) as f:
        for line_num, line in enumerate(f):
            if line.startswith("#"): continue
            if not line.strip(): continue 
            
            parts = line.strip().split("\t")
            if len(parts) < 9: continue 

            if parts[2] not in ["exon", "CDS"]: continue
            
            chrom = parts[0]
            
            if chrom not in genome:
                skipped_chrom_mismatch += 1
                if skipped_chrom_mismatch == 1:
                    print(f" [CRITICAL WARNING] Chromosome '{chrom}' in GTF not found in FASTA! (Check for possible 'chr' prefix discrepancies)")
                    print(f"   FASTA example: {genome_keys[0]} vs GTF example: {chrom}")
                continue

            start, end, strand = int(parts[3])-1, int(parts[4]), parts[6]
            attr = parts[8]

            try:
                tid_match = tid_pattern.search(attr)
                gid_match = gid_pattern.search(attr)
                
                if not tid_match or not gid_match:
                    continue
                    
                tid = tid_match.group(1)
                gid = gid_match.group(1)
            except Exception:
                continue
            
            matched_lines += 1

            if tid not in transcripts:
                transcripts[tid] = {'chrom': chrom, 'exons': [], 'cds_raw': [], 'strand': strand, 'gene_id': gid}
            
            if parts[2] == "exon":
                transcripts[tid]['exons'].append((start, end))
            else:
                transcripts[tid]['cds_raw'].append((start, end))

    print(f"   -> Parsing complete. Number of matched transcripts: {len(transcripts)}")
    if skipped_chrom_mismatch > 0:
        print(f" Warning: {skipped_chrom_mismatch} lines skipped due to chromosome name mismatch! Please ensure FASTA and GTF headers are consistent.")
    
    if len(transcripts) == 0:
        print(" Error: No transcripts extracted! Please check:")
        print("   1. Whether chromosome names correspond to each other (e.g., chr1 vs 1)")
        print("   2. Whether GTF format is standard (must contain transcript_id)")
        print("   3. Whether the input is in GFF3 format (DeepGm6A requires GTF format)")
        sys.exit(1)

    print(f"3. Generating sequences and saving database...")
    out_base = os.path.join(out_dir, db_name)
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    mature_data = []
    
    with open(out_base + ".fa", "w") as fa_out:
        for tid, info in transcripts.items():
            # 排序外显子
            exons = sorted(info['exons'], key=lambda x: x[0])
            if not exons: continue 

            genome_to_transcript = {}
            splice_set = set()
            current_offset = 0
            seq_fragments = []
            exon_ranges = []
            
            try:
                chrom_seq_obj = genome[info['chrom']].seq
            except KeyError:
                continue

            for s, e in exons:
                if e > len(chrom_seq_obj): continue 
                
                splice_set.add(current_offset)
                exon_ranges.append((s, e))
                seq_fragments.append(str(chrom_seq_obj[s:e]))
                for g_pos in range(s, e):
                    genome_to_transcript[g_pos] = current_offset + (g_pos - s)
                current_offset += (e - s)
            
            splice_set.add(current_offset)
            
            # B. 计算 CDS
            cds_set = set()
            t_len = current_offset
            
            if info['cds_raw']:
                all_cds_t_pos = []
                for cs, ce in info['cds_raw']:
                    for g_pos in range(cs, ce):
                        if g_pos in genome_to_transcript:
                            all_cds_t_pos.append(genome_to_transcript[g_pos])
                
                if all_cds_t_pos:
                    if info['strand'] == "+":
                        cds_set = {min(all_cds_t_pos), max(all_cds_t_pos)}
                    else:
                        flipped = [t_len - 1 - p for p in all_cds_t_pos]
                        cds_set = {min(flipped), max(flipped)}
            
            if not cds_set: cds_set = {0, 0}

            # C. 序列处理
            full_seq = "".join(seq_fragments)
            if info['strand'] == "-":
                full_seq = str(Seq(full_seq).reverse_complement())

            if len(full_seq) < 10: continue 

            fa_out.write(f">{tid}\n{full_seq}\n")
            
            mature_data.append({
                'index_id': tid,
                'id': info['gene_id'],
                'cds': cds_set,
                '0': info['chrom'],
                '6': info['strand'],
                'range': exon_ranges,
                'length': t_len,
                'splice': splice_set,
                'min': min([x[0] for x in exons]),
                'max': max([x[1] for x in exons]),
                'seq': full_seq.upper(),
                'emb': None
            })

    if not mature_data:
        print(" Error: Generated database is empty!")
        sys.exit(1)

    df = pd.DataFrame(mature_data).set_index('index_id')
    df.to_pickle(out_base + ".df")
    print(f" Success! Contains {len(df)} transcripts.")
    print(f"   -> Database: {out_base}.df")
    print(f"   -> Sequence File: {out_base}.fa")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fasta", required=True, help="Genome FASTA file")
    parser.add_argument("--gtf", required=True, help="Annotation GTF file")
    parser.add_argument("--outdir", required=True, help="Output directory")
    parser.add_argument("--name", default="custom_db", help="Database name prefix")
    args = parser.parse_args()
    build_strict_db(args.fasta, args.gtf, args.outdir, args.name)