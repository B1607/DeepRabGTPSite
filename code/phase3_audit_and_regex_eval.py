#!/usr/bin/env python3
"""
Phase 3: Unified 131-protein OOF Evaluation:
  1. Mg2+-only residue masking impact
  2. G-box Regex Baseline vs. Model (overall & Table 5 motif-stratified)
  3. Granularity (Range vs. Per-residue) x Evidence-Code Stratified Recall
  4. Sequence-length Stratified Per-Protein MCC

Usage (ProtT5 Shallow MLP):
    python phase3_audit_and_regex_eval.py \
        --oof oof_scores/mlp_oof_scores.csv \
        --fasta all_131.fasta \
        --audit_res phase1_audit/audit_residue_labels.csv \
        --threshold 0.4148 \
        --outdir phase3_results_prott5
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import SeqIO
from sklearn.metrics import (
    average_precision_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def load_fasta_dict(fasta_path: Path) -> dict[str, str]:
    seqs = {}
    for rec in SeqIO.parse(fasta_path, "fasta"):
        parts = rec.id.split("|")
        acc = (parts[1] if len(parts) >= 2 else parts[0]).split("-")[0]
        seqs[acc] = str(rec.seq)
    return seqs


def annotate_gbox_motifs(seq: str) -> dict[int, str]:
    """
    對單條 GTPase 序列以標準 G-box regex 標註（1-indexed position -> motif class）。
    以 G1 (P-loop) 為錨點限制下游 G2/G3/G4/G5 的合理距離，避免在 >500 aa 多 domain 蛋白中亂匹配。
    """
    pos_to_motif = {}
    L = len(seq)

    # G1 / P-loop: GxxxxGK[ST]
    g1_matches = list(re.finditer(r"G.{4}GK[ST]", seq))
    if not g1_matches:
        return pos_to_motif

    for m1 in g1_matches:
        s1, e1 = m1.start(), m1.end()  # 0-indexed [s1, e1)
        for p in range(s1 + 1, e1 + 1):
            pos_to_motif[p] = "G1_Ploop"

        # G3 / DxxG: 通常在 G1 結尾後 25–75 aa
        g3_start_win = min(L, e1 + 20)
        g3_end_win = min(L, e1 + 85)
        g3_pos = None
        m3 = re.search(r"D.{2}G", seq[g3_start_win:g3_end_win])
        if m3:
            s3 = g3_start_win + m3.start()
            e3 = g3_start_win + m3.end()
            g3_pos = s3
            for p in range(s3 + 1, e3 + 1):
                pos_to_motif.setdefault(p, "G3_DxxG")

            # G2 / Switch I: 位於 G1 與 G3 之間（典型在 G1 結尾後 10–30 aa，核心為保守 Thr）
            sw1_start = min(L, e1 + 8)
            sw1_end = min(s3, e1 + 32)
            # 找 Switch I 區域內最接近 G1+16..24 的 Thr（或以範圍標記）
            thr_candidates = [i for i in range(sw1_start, sw1_end) if seq[i] == "T"]
            if thr_candidates:
                # 取最靠近典型距離 (e1 + 17) 的 Thr 作為 Switch I Thr，前後 ±3 標為 Switch I other
                best_t = min(thr_candidates, key=lambda i: abs(i - (e1 + 17)))
                pos_to_motif.setdefault(best_t + 1, "G2_SwitchI_Thr")
                for p in range(max(sw1_start, best_t - 4) + 1, min(sw1_end, best_t + 3) + 1):
                    if p != best_t + 1:
                        pos_to_motif.setdefault(p, "G2_SwitchI_other")

            # G4 / [NT]KxD: 通常在 G3 後 40–90 aa
            g4_start_win = min(L, e3 + 35)
            g4_end_win = min(L, e3 + 95)
            m4 = re.search(r"[NT]K.D", seq[g4_start_win:g4_end_win])
            if m4:
                s4 = g4_start_win + m4.start()
                e4 = g4_start_win + m4.end()
                for p in range(s4 + 1, e4 + 1):
                    pos_to_motif.setdefault(p, "G4_NKxD")

                # G5 / [ST]A[KL]: 通常在 G4 後 15–50 aa
                g5_start_win = min(L, e4 + 12)
                g5_end_win = min(L, e4 + 55)
                m5 = re.search(r"[ST]A[KL]", seq[g5_start_win:g5_end_win])
                if m5:
                    s5 = g5_start_win + m5.start()
                    e5 = g5_start_win + m5.end()
                    for p in range(s5 + 1, e5 + 1):
                        pos_to_motif.setdefault(p, "G5_SAK")

    return pos_to_motif


def eval_binary(y_true, y_score, threshold):
    y_pred = (y_score >= threshold).astype(int)
    return {
        "n_res": len(y_true),
        "n_pos": int(y_true.sum()),
        "AUROC": roc_auc_score(y_true, y_score),
        "AUPRC": average_precision_score(y_true, y_score),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--oof", required=True, help="OOF CSV (protein,position,aa,score,label)")
    parser.add_argument("--fasta", required=True, help="all_131.fasta")
    parser.add_argument("--audit_res", required=True, help="phase1_audit/audit_residue_labels.csv")
    parser.add_argument("--threshold", type=float, default=0.5, help="Decision threshold")
    parser.add_argument("--outdir", default="phase3_results")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.oof)
    df["protein"] = df["protein"].astype(str).str.split("-").str[0]
    df["pred"] = (df["score"] >= args.threshold).astype(int)

    seqs = load_fasta_dict(Path(args.fasta))
    audit = pd.read_csv(args.audit_res)
    audit = audit.rename(columns={"accession": "protein"})

    # 合併 UniProt 審計欄位（粒度、證據碼、Mg2+_only）
    df = df.merge(
        audit[
            [
                "protein",
                "position",
                "ligand_category",
                "is_range_annotation",
                "evidence_class",
                "protein_granularity",
            ]
        ],
        on=["protein", "position"],
        how="left",
    )

    # 1. Mg2+-only 審計
    print("\n================ [1] Mg2+-only Residue Impact ================")
    m_all = eval_binary(df["label"].values, df["score"].values, args.threshold)
    mg2_mask = df["ligand_category"] == "Mg2+_only"
    df_nomg = df[~mg2_mask]
    m_nomg = eval_binary(df_nomg["label"].values, df_nomg["score"].values, args.threshold)
    print(f"All residues     : AUROC={m_all['AUROC']:.4f}, AUPRC={m_all['AUPRC']:.4f}, MCC={m_all['MCC']:.4f} (n={m_all['n_res']})")
    print(f"Mask Mg2+-only   : AUROC={m_nomg['AUROC']:.4f}, AUPRC={m_nomg['AUPRC']:.4f}, MCC={m_nomg['MCC']:.4f} (n={m_nomg['n_res']}, masked={mg2_mask.sum()})")
    if mg2_mask.sum() > 0:
        mg_df = df[mg2_mask]
        print(
            f"Mg2+-only stats  : n={len(mg_df)}, mean_score={mg_df['score'].mean():.4f}, "
            f"predicted_pos={(mg_df['pred']==1).sum()}/{len(mg_df)} ({100*(mg_df['pred']==1).mean():.1f}%)"
        )

    # 2. G-box Regex Baseline & Motif 分層
    motif_col = []
    regex_pred_col = []
    # 只把 G1, G3, G4, G5（標準可由 regex 定義之核心 motif）算作 regex positive
    regex_core_motifs = {"G1_Ploop", "G3_DxxG", "G4_NKxD", "G5_SAK"}
    motif_maps = {acc: annotate_gbox_motifs(seq) for acc, seq in seqs.items()}

    for prot, pos in zip(df["protein"], df["position"]):
        m = motif_maps.get(prot, {}).get(int(pos), "Outside_Gboxes")
        motif_col.append(m)
        regex_pred_col.append(1 if m in regex_core_motifs else 0)

    df["motif_class"] = motif_col
    df["regex_pred"] = regex_pred_col

    print("\n================ [2] G-box Regex Baseline vs. Model (All 131 Proteins) ================")
    r_mcc = matthews_corrcoef(df["label"], df["regex_pred"])
    r_rec = recall_score(df["label"], df["regex_pred"])
    r_pre = precision_score(df["label"], df["regex_pred"])
    print(f"G-box Regex Overall : Recall={r_rec:.4f}, Precision={r_pre:.4f}, MCC={r_mcc:.4f}")
    print(f"Model Overall       : Recall={m_all['Recall']:.4f}, Precision={m_all['Precision']:.4f}, MCC={m_all['MCC']:.4f}")

    pos_df = df[df["label"] == 1].copy()
    motif_order = [
        "G1_Ploop",
        "G2_SwitchI_Thr",
        "G2_SwitchI_other",
        "G3_DxxG",
        "G4_NKxD",
        "G5_SAK",
        "Outside_Gboxes",
    ]
    t5_rows = []
    for mc in motif_order:
        sub = pos_df[pos_df["motif_class"] == mc]
        if len(sub) == 0:
            continue
        t5_rows.append(
            {
                "Motif_Class": mc,
                "Annotated_Positives": len(sub),
                "Model_Recall": round(sub["pred"].mean(), 4),
                "Model_Mean_Score": round(sub["score"].mean(), 4),
                "Regex_Recall": round(sub["regex_pred"].mean(), 4),
            }
        )
    t5_df = pd.DataFrame(t5_rows)
    t5_df.to_csv(outdir / "table5_motif_vs_regex_131.csv", index=False)
    print("\n--- Table 5 (131-protein OOF): Motif-Stratified Recall vs. G-box Regex ---")
    print(t5_df.to_string(index=False))

    # 3. 標註粒度 x 證據碼 雙軸分層 Recall
    print("\n================ [3] Granularity & Evidence-Code Stratified Recall ================")
    matched_pos = pos_df[pos_df["is_range_annotation"].notna()].copy()
    gran_summary = (
        matched_pos.groupby("is_range_annotation")
        .agg(
            n_pos=("label", "count"),
            model_recall=("pred", "mean"),
            mean_score=("score", "mean"),
            regex_recall=("regex_pred", "mean"),
        )
        .reset_index()
    )
    gran_summary["granularity_type"] = gran_summary["is_range_annotation"].map(
        {True: "Range_based", False: "Per_residue"}
    )
    print("\nBy Residue Annotation Granularity:")
    print(gran_summary[["granularity_type", "n_pos", "model_recall", "mean_score", "regex_recall"]].to_string(index=False))

    eco_summary = (
        matched_pos.groupby("evidence_class")
        .agg(
            n_pos=("label", "count"),
            model_recall=("pred", "mean"),
            mean_score=("score", "mean"),
            regex_recall=("regex_pred", "mean"),
        )
        .reset_index()
    )
    print("\nBy Evidence Class:")
    print(eco_summary.to_string(index=False))

    # Switch I 專項：看 Range vs Per-residue 的 recall 落差
    sw1_pos = matched_pos[matched_pos["motif_class"].isin(["G2_SwitchI_Thr", "G2_SwitchI_other"])]
    if len(sw1_pos) > 0:
        sw1_tab = (
            sw1_pos.groupby(["motif_class", "is_range_annotation"])
            .agg(n_pos=("label", "count"), model_recall=("pred", "mean"), mean_score=("score", "mean"))
            .reset_index()
        )
        print("\nSwitch I Breakdown by Granularity (Range vs. Per-residue):")
        print(sw1_tab.to_string(index=False))
        sw1_tab.to_csv(outdir / "switch1_granularity_breakdown.csv", index=False)

    gran_summary.to_csv(outdir / "granularity_stratified_recall.csv", index=False)
    eco_summary.to_csv(outdir / "evidence_stratified_recall.csv", index=False)

    # 4. 按序列長度分層的 Per-Protein MCC
    print("\n================ [4] Length-Stratified Per-Protein MCC ================")
    pp_rows = []
    for prot, g in df.groupby("protein"):
        seq_len = len(seqs.get(prot, "")) or len(g)
        mcc = matthews_corrcoef(g["label"], g["pred"]) if g["label"].sum() > 0 else np.nan
        rec = recall_score(g["label"], g["pred"], zero_division=0) if g["label"].sum() > 0 else np.nan
        auprc = average_precision_score(g["label"], g["score"]) if g["label"].sum() > 0 else np.nan
        if seq_len <= 250:
            bin_name = "<=250 aa"
        elif seq_len <= 500:
            bin_name = "251-500 aa"
        else:
            bin_name = ">500 aa"
        pp_rows.append(
            {
                "protein": prot,
                "length": seq_len,
                "length_bin": bin_name,
                "n_pos": int(g["label"].sum()),
                "MCC": mcc,
                "Recall": rec,
                "AUPRC": auprc,
            }
        )
    pp_df = pd.DataFrame(pp_rows)
    pp_df.to_csv(outdir / "per_protein_length_metrics.csv", index=False)

    for b in ["<=250 aa", "251-500 aa", ">500 aa"]:
        sub = pp_df[pp_df["length_bin"] == b]["MCC"].dropna()
        q25, med, q75 = np.percentile(sub, [25, 50, 75])
        print(f"{b:10s} (n={len(sub):3d}): median MCC={med:.4f}, IQR=[{q25:.4f}, {q75:.4f}], mean={sub.mean():.4f} ± {sub.std():.4f}")


if __name__ == "__main__":
    main()