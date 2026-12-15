#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Experiment 3 & 4 helper (zero-BLAST-dependency edition):
1) Populates the real amino-acid ('aa') column into an OOF CSV first, so
   `deeprabgtpsite_analysis_toolkit.py motif` can run immediately.
2) Reconstructs the exact 5-fold outer CV split from run_nested_cv_benchmark.py
   and computes cross-fold max local / global sequence identity using:
   - `blastp` (if available on PATH), OR
   - Biopython `PairwiseAligner` with BLOSUM62 (exact C-accelerated global + local), OR
   - Pure-Python `difflib.SequenceMatcher` fallback (zero external deps).
"""

import argparse
import os
import shutil
import subprocess
import tempfile
from difflib import SequenceMatcher
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


def read_fasta_dir(fasta_dirs):
    """Read all .fasta/.fa files from directories (supports single or multi-FASTA)."""
    seqs = {}
    for d in fasta_dirs:
        if not os.path.isdir(d):
            continue
        for fname in sorted(os.listdir(d)):
            if not (fname.endswith(".fasta") or fname.endswith(".fa")):
                continue
            fpath = os.path.join(d, fname)
            default_id = os.path.splitext(fname)[0]
            cur_id = None
            buf = []
            with open(fpath, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    if line.startswith(">"):
                        if cur_id is not None and buf:
                            seqs[cur_id] = "".join(buf)
                        header = line[1:].split()[0]
                        parts = header.split("|")
                        cur_id = parts[1] if len(parts) >= 2 else header
                        buf = []
                    else:
                        buf.append(line)
            if cur_id is not None and buf:
                seqs[cur_id] = "".join(buf)
            elif buf:
                seqs[default_id] = "".join(buf)
            if default_id not in seqs and cur_id in seqs:
                seqs[default_id] = seqs[cur_id]
    return seqs


def load_protein_list(embed_dirs, label_dirs, file_ext):
    """Exact same protein ordering and length extraction as run_nested_cv_benchmark.py."""
    proteins = []
    seen = set()
    for e_dir, l_dir in zip(embed_dirs, label_dirs):
        for fname in sorted(os.listdir(e_dir)):
            if not fname.endswith(file_ext):
                continue
            pid = os.path.splitext(fname)[0]
            if pid in seen:
                continue
            lpath = os.path.join(l_dir, pid + ".label")
            if not os.path.exists(lpath):
                continue
            with open(lpath, "r", encoding="utf-8") as f:
                lbl_str = f.readline().strip()
            seen.add(pid)
            proteins.append({"id": pid, "length": len(lbl_str)})
    return proteins


def write_fasta(records, path):
    with open(path, "w", encoding="utf-8") as f:
        for pid, seq in records:
            f.write(f">{pid}\n{seq}\n")


def run_blast_fold(test_records, train_records):
    with tempfile.TemporaryDirectory() as tmpdir:
        q_fa = os.path.join(tmpdir, "query.fasta")
        s_fa = os.path.join(tmpdir, "subject.fasta")
        out_tsv = os.path.join(tmpdir, "blast.tsv")
        write_fasta(test_records, q_fa)
        write_fasta(train_records, s_fa)

        cmd = [
            "blastp",
            "-query", q_fa,
            "-subject", s_fa,
            "-outfmt", "6 qseqid sseqid pident length qlen slen evalue bitscore",
            "-out", out_tsv,
        ]
        subprocess.run(cmd, check=True)

        best = {}
        if os.path.exists(out_tsv) and os.path.getsize(out_tsv) > 0:
            with open(out_tsv, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split("\t")
                    if len(parts) < 8:
                        continue
                    qid, sid = parts[0], parts[1]
                    pident = float(parts[2])
                    aln_len = int(parts[3])
                    qlen = int(parts[4])
                    slen = int(parts[5])
                    evalue = float(parts[6])
                    if evalue > 1e-3 or aln_len < 20:
                        continue
                    global_id = pident * (aln_len / float(max(qlen, slen)))
                    cur = best.get(qid, {
                        "closest_train_id": "NONE",
                        "max_local_identity": 0.0,
                        "max_global_identity": 0.0,
                        "aln_len": 0,
                    })
                    if pident > cur["max_local_identity"]:
                        cur["max_local_identity"] = pident
                        cur["closest_train_id"] = sid
                        cur["aln_len"] = aln_len
                    if global_id > cur["max_global_identity"]:
                        cur["max_global_identity"] = global_id
                    best[qid] = cur
        return best


def _biopython_identity(aln, seq_a, seq_b):
    """Compute exact (identical_matches, aligned_columns) from a Biopython Alignment."""
    coords = aln.coordinates
    matches = 0
    aln_cols = 0
    for k in range(coords.shape[1] - 1):
        a0, a1 = int(coords[0, k]), int(coords[0, k + 1])
        b0, b1 = int(coords[1, k]), int(coords[1, k + 1])
        len_a, len_b = a1 - a0, b1 - b0
        if len_a > 0 and len_b > 0:
            seg_a = seq_a[a0:a1]
            seg_b = seq_b[b0:b1]
            matches += sum(1 for ca, cb in zip(seg_a, seg_b) if ca == cb)
            aln_cols += len_a
        else:
            aln_cols += max(len_a, len_b)
    return matches, aln_cols


def run_biopython_fold(test_records, train_records):
    from Bio.Align import PairwiseAligner, substitution_matrices

    blosum62 = substitution_matrices.load("BLOSUM62")
    valid_aa = set(blosum62.alphabet)

    def clean(s):
        return "".join(c if c in valid_aa else "X" for c in s.upper())

    aln_global = PairwiseAligner()
    aln_global.mode = "global"
    aln_global.substitution_matrix = blosum62
    aln_global.open_gap_score = -10.0
    aln_global.extend_gap_score = -0.5

    aln_local = PairwiseAligner()
    aln_local.mode = "local"
    aln_local.substitution_matrix = blosum62
    aln_local.open_gap_score = -10.0
    aln_local.extend_gap_score = -0.5

    train_clean = [(sid, clean(s)) for sid, s in train_records]
    best = {}
    for qid, qseq_raw in test_records:
        qseq = clean(qseq_raw)
        max_loc, max_glob = 0.0, 0.0
        best_sid, best_aln_len = "NONE", 0
        for sid, sseq in train_clean:
            # Local alignment (Smith-Waterman BLOSUM62)
            loc_res = next(iter(aln_local.align(qseq, sseq)))
            m_loc, c_loc = _biopython_identity(loc_res, qseq, sseq)
            loc_id = (100.0 * m_loc / c_loc) if c_loc >= 20 else 0.0

            # Global alignment (Needleman-Wunsch BLOSUM62)
            glob_res = next(iter(aln_global.align(qseq, sseq)))
            m_glob, _ = _biopython_identity(glob_res, qseq, sseq)
            glob_id = 100.0 * m_glob / float(max(len(qseq), len(sseq)))

            if loc_id > max_loc:
                max_loc = loc_id
                best_sid = sid
                best_aln_len = c_loc
            if glob_id > max_glob:
                max_glob = glob_id

        best[qid] = {
            "closest_train_id": best_sid,
            "max_local_identity": max_loc,
            "max_global_identity": max_glob,
            "aln_len": best_aln_len,
        }
    return best


def run_difflib_fold(test_records, train_records):
    """Pure-Python fallback when neither blastp nor Biopython is installed."""
    best = {}
    for qid, qseq in test_records:
        max_loc, max_glob = 0.0, 0.0
        best_sid, best_aln_len = "NONE", 0
        for sid, sseq in train_records:
            sm = SequenceMatcher(None, qseq, sseq, autojunk=False)
            blocks = sm.get_matching_blocks()
            total_matches = sum(b.size for b in blocks)
            glob_id = 100.0 * total_matches / float(max(len(qseq), len(sseq)))
            # Approximate local identity over span of non-trivial matching blocks
            non_empty = [b for b in blocks if b.size >= 3]
            if non_empty:
                q_span = (non_empty[-1].a + non_empty[-1].size) - non_empty[0].a
                s_span = (non_empty[-1].b + non_empty[-1].size) - non_empty[0].b
                span = max(q_span, s_span, 1)
                loc_matches = sum(b.size for b in non_empty)
                loc_id = (100.0 * loc_matches / span) if span >= 20 else 0.0
            else:
                loc_id, span = 0.0, 0

            if loc_id > max_loc:
                max_loc = loc_id
                best_sid = sid
                best_aln_len = span
            if glob_id > max_glob:
                max_glob = glob_id

        best[qid] = {
            "closest_train_id": best_sid,
            "max_local_identity": max_loc,
            "max_global_identity": max_glob,
            "aln_len": best_aln_len,
        }
    return best


def detect_backend():
    if shutil.which("blastp") is not None:
        return "blastp"
    try:
        from Bio.Align import PairwiseAligner, substitution_matrices  # noqa: F401
        return "biopython"
    except ImportError:
        return "difflib"


def fill_oof_aa(oof_csv, seqs, out_csv):
    df = pd.read_csv(oof_csv)
    aa_list = []
    missing = set()
    for pid, pos in zip(df["protein"], df["position"]):
        seq = seqs.get(pid)
        if seq is None or pos < 1 or pos > len(seq):
            aa_list.append("X")
            missing.add(pid)
        else:
            aa_list.append(seq[pos - 1])
    df["aa"] = aa_list
    df.to_csv(out_csv, index=False)
    print(f"Saved OOF CSV with real AA sequence: {out_csv}")
    if missing:
        print(f"  [Warning] Missing FASTA for {len(missing)} proteins: {sorted(missing)[:10]}")


def main():
    parser = argparse.ArgumentParser(description="5-fold cross-fold identity audit & OOF AA filler.")
    parser.add_argument("--embed_dirs", nargs="+", required=True)
    parser.add_argument("--label_dirs", nargs="+", required=True)
    parser.add_argument("--fasta_dirs", nargs="+", required=True)
    parser.add_argument("--file_ext", type=str, default=".prottrans")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--out_csv", type=str, default="csv_rewrite/cross_fold_identity_audit.csv")
    parser.add_argument("--fill_oof_csv", type=str, default="",
                        help="Optional OOF CSV to populate real AA column for motif analysis.")
    args = parser.parse_args()

    seqs = read_fasta_dir(args.fasta_dirs)
    proteins = load_protein_list(args.embed_dirs, args.label_dirs, args.file_ext)
    print(f"Loaded {len(proteins)} proteins from embed/label dirs; {len(seqs)} FASTA sequences found.")

    # Populate OOF AA first so motif script can run immediately
    if args.fill_oof_csv:
        base, ext = os.path.splitext(args.fill_oof_csv)
        out_oof = f"{base}_with_aa{ext}"
        fill_oof_aa(args.fill_oof_csv, seqs, out_oof)

    backend = detect_backend()
    print(f"Using sequence alignment backend: {backend}")

    strat_labels = np.asarray([0 if p["length"] <= 250 else 1 for p in proteins], dtype=np.int32)
    outer_cv = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)
    outer_splits = list(outer_cv.split(np.zeros(len(proteins)), strat_labels))

    rows = []
    fold_summaries = []
    for fold_idx, (train_idx, test_idx) in enumerate(outer_splits, start=1):
        train_recs = [(proteins[i]["id"], seqs[proteins[i]["id"]]) for i in train_idx if proteins[i]["id"] in seqs]
        test_recs = [(proteins[i]["id"], seqs[proteins[i]["id"]]) for i in test_idx if proteins[i]["id"] in seqs]

        if backend == "blastp":
            best = run_blast_fold(test_recs, train_recs)
        elif backend == "biopython":
            best = run_biopython_fold(test_recs, train_recs)
        else:
            best = run_difflib_fold(test_recs, train_recs)

        local_ids, global_ids = [], []
        for pid, seq in test_recs:
            info = best.get(pid, {
                "closest_train_id": "NONE",
                "max_local_identity": 0.0,
                "max_global_identity": 0.0,
                "aln_len": 0,
            })
            local_ids.append(info["max_local_identity"])
            global_ids.append(info["max_global_identity"])
            rows.append({
                "fold": fold_idx,
                "protein": pid,
                "length": len(seq),
                "closest_train_id": info["closest_train_id"],
                "max_local_identity": round(info["max_local_identity"], 2),
                "max_global_identity": round(info["max_global_identity"], 2),
                "aln_len": info["aln_len"],
            })

        fold_summaries.append({
            "Fold": fold_idx,
            "N_test": len(test_recs),
            "Local_median(%)": f"{np.median(local_ids):.2f}",
            "Local_max(%)": f"{np.max(local_ids):.2f}",
            "Local_gt40%": int(np.sum(np.array(local_ids) > 40.0)),
            "Global_median(%)": f"{np.median(global_ids):.2f}",
            "Global_max(%)": f"{np.max(global_ids):.2f}",
            "Global_gt40%": int(np.sum(np.array(global_ids) > 40.0)),
        })
        print(f"  Finished Fold {fold_idx}/{args.folds}")

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    res_df = pd.DataFrame(rows)
    res_df.to_csv(args.out_csv, index=False)

    print("\n=== Cross-Fold Sequence Identity Summary (All 131 Proteins) ===")
    print(pd.DataFrame(fold_summaries).to_string(index=False))
    print(
        f"\nOverall (N={len(res_df)}): "
        f"Local median={res_df['max_local_identity'].median():.2f}%, "
        f"max={res_df['max_local_identity'].max():.2f}%, "
        f">40% count={(res_df['max_local_identity'] > 40.0).sum()}; "
        f"Global median={res_df['max_global_identity'].median():.2f}%, "
        f"max={res_df['max_global_identity'].max():.2f}%, "
        f">40% count={(res_df['max_global_identity'] > 40.0).sum()}"
    )
    print(f"Saved per-protein audit table: {args.out_csv}")


if __name__ == "__main__":
    main()