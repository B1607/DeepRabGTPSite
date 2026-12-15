import os
from pathlib import Path
import numpy as np
import pandas as pd
from phase3_audit_and_regex_eval import load_fasta_dict, annotate_gbox_motifs

# =============================================================================
# 1. 設定：檔案路徑與論文 Table 4 決策門檻
# =============================================================================
FASTA_PATH = Path("all_131.fasta")
N_BOOT = 1000
SEED = 42

MODELS = {
    "DeepRabGTPSite (2,048)": ("./oof_scores_full_bs1024/mcnn_full_oof_scores.csv", 0.4718),
    "Shallow MLP (w=0)":      ("./oof_scores/mlp_oof_scores.csv", 0.4148),
    "Compact MCNN (64)":      ("./oof_scores/mcnn_compact_oof_scores.csv", 0.5674),
    "bindEmbed21DL (@0.50)":  ("./baselines/bindembed21_small_oof_scores.csv", 0.50),
}

NON_CANONICAL_SET = {"Outside_Gboxes", "G2_SwitchI_other", "G5_SAK"}
REGEX_CORE_SET = {"G1_Ploop", "G3_DxxG", "G4_NKxD", "G5_SAK"}

# =============================================================================
# 2. 讀取主模型與 FASTA，建立與 Table 5 完全一致的 motif 標註
# =============================================================================
seqs = load_fasta_dict(FASTA_PATH)
motif_maps = {acc: annotate_gbox_motifs(seq) for acc, seq in seqs.items()}

def load_oof(path: str, thr: float) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["protein"] = df["protein"].astype(str).str.split("-").str[0]
    df = df.sort_values(["protein", "position"]).reset_index(drop=True)
    df["pred"] = (df["score"] >= thr).astype(int)
    return df

base_name = "DeepRabGTPSite (2,048)"
base_df = load_oof(*MODELS[base_name])

# 標註每個殘基的 motif_class
base_df["motif_class"] = [
    motif_maps.get(p, {}).get(int(pos), "Outside_Gboxes")
    for p, pos in zip(base_df["protein"], base_df["position"])
]

# 合併其他模型的二值預測
merged = base_df[["protein", "position", "label", "motif_class"]].copy()
merged[base_name] = base_df["pred"].values
merged["G-box Regex"] = base_df["motif_class"].isin(REGEX_CORE_SET).astype(int)

for name, (path, thr) in MODELS.items():
    if name == base_name:
        continue
    if not os.path.exists(path):
        print(f"[警告] 找不到 {path}，略過 {name}")
        continue
    df_m = load_oof(path, thr)
    assert len(df_m) == len(merged), f"{name} 列數不符"
    assert np.array_equal(df_m["protein"].values, merged["protein"].values), f"{name} protein 順序不符"
    assert np.array_equal(df_m["position"].values, merged["position"].values), f"{name} position 順序不符"
    merged[name] = df_m["pred"].values

# =============================================================================
# 3. 篩選 Non-canonical 正樣本並核對分母 (應為 n = 827)
# =============================================================================
pos_df = merged[merged["label"] == 1].copy()
nc_df = pos_df[pos_df["motif_class"].isin(NON_CANONICAL_SET)].copy()

print("=== Non-canonical 分層分母核對 ===")
print(nc_df["motif_class"].value_counts().to_string())
print(f"總計 Non-canonical 正樣本數: {len(nc_df)} (涵蓋 {nc_df['protein'].nunique()} 條蛋白 / 全部 {merged['protein'].nunique()} 條蛋白)\n")

# =============================================================================
# 4. 預先按 131 條蛋白彙整每個模型的 TP 與分母，加速 1,000 次 Cluster Bootstrap
# =============================================================================
all_proteins = sorted(merged["protein"].unique())
prot_to_idx = {p: i for i, p in enumerate(all_proteins)}
n_prot = len(all_proteins)

comp_names = [c for c in ["Shallow MLP (w=0)", "Compact MCNN (64)", "bindEmbed21DL (@0.50)", "G-box Regex"] if c in merged.columns]
all_eval_names = [base_name] + comp_names

# 每條蛋白在 non-canonical 分層的陽性總數 (denom) 與各模型 TP 數
denom_per_prot = np.zeros(n_prot, dtype=np.int64)
tp_per_prot = {m: np.zeros(n_prot, dtype=np.int64) for m in all_eval_names}

for p, g in nc_df.groupby("protein"):
    idx = prot_to_idx[p]
    denom_per_prot[idx] = len(g)
    for m in all_eval_names:
        tp_per_prot[m][idx] = int(g[m].sum())

# 印出點估計
print("=== Non-canonical (n = 827) 召回率點估計 ===")
obs_recall = {}
for m in all_eval_names:
    tp_sum = int(tp_per_prot[m].sum())
    rec = tp_sum / len(nc_df)
    obs_recall[m] = rec
    diff_res = tp_sum - int(tp_per_prot[base_name].sum())
    print(f"  {m:24s}: {tp_sum:3d}/{len(nc_df)} = {rec*100:6.2f}%  (vs DeepRabGTPSite: {diff_res:+d} residues)")

# =============================================================================
# 5. Protein-level Cluster Bootstrap (1,000 replicates across 131 proteins)
# =============================================================================
rng = np.random.default_rng(SEED)
boot_indices = rng.integers(0, n_prot, size=(N_BOOT, n_prot))

boot_denom = denom_per_prot[boot_indices].sum(axis=1)
boot_rec = {
    m: tp_per_prot[m][boot_indices].sum(axis=1) / boot_denom
    for m in all_eval_names
}

print(f"\n=== Paired Protein-Level Cluster Bootstrap ({N_BOOT} replicates, Δ = DeepRabGTPSite - Comparator) ===")
rows = []
for c in comp_names:
    obs_delta = obs_recall[base_name] - obs_recall[c]
    deltas = boot_rec[base_name] - boot_rec[c]
    ci_lo, ci_hi = np.percentile(deltas, [2.5, 97.5])
    # 雙尾 bootstrap p-value
    p_two_sided = 2.0 * min(np.mean(deltas <= 0.0), np.mean(deltas >= 0.0))
    p_str = "< 0.001" if p_two_sided < 0.001 else f"{p_two_sided:.4f}"
    rows.append({
        "Comparator": c,
        "Obs_Recall": f"{obs_recall[c]*100:.2f}%",
        "ΔRecall (pp)": f"{obs_delta*100:+.2f}",
        "95% CI (pp)": f"[{ci_lo*100:+.2f}, {ci_hi*100:+.2f}]",
        "p-value": p_str,
    })

res_df = pd.DataFrame(rows)
print(res_df.to_string(index=False))
res_df.to_csv("exp2_noncanonical_bootstrap.csv", index=False, encoding="utf-8-sig")
print("\n已輸出至：exp2_noncanonical_bootstrap.csv")
