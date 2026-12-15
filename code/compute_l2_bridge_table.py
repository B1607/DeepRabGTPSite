import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, matthews_corrcoef, f1_score, confusion_matrix

SEEDS = [42, 43, 44, 45, 46]
THR = 0.4718

def eval_metrics(y_true, y_prob, thr):
    y_pred = (y_prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "AUROC": roc_auc_score(y_true, y_prob),
        "AUPRC": average_precision_score(y_true, y_prob),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Sens": tp / (tp + fn),
        "Spec": tn / (tn + fp),
        "Acc": (tp + tn) / (tp + tn + fp + fn),
    }

dfs = {}
for s in SEEDS:
    p = f"./oof_scores_full_bs1024_s{s}/mcnn_full_oof_scores.csv"
    if not os.path.exists(p):
        print(f"[警告] 找不到 {p}")
        continue
    df = pd.read_csv(p).sort_values(["protein", "position"]).reset_index(drop=True)
    dfs[s] = df

# L2: Per-seed pooled OOF
l2_list = []
probs = []
base_y = None
for s, df in dfs.items():
    y = df["label"].values
    p = df["score"].values
    if base_y is None:
        base_y = y
    else:
        assert np.array_equal(base_y, y), f"Seed {s} label 順序不符"
    probs.append(p)
    m = eval_metrics(y, p, THR)
    m["seed"] = s
    l2_list.append(m)

l2_df = pd.DataFrame(l2_list)
print("=== DeepRabGTPSite (bs1024) 各 Seed Pooled OOF (L2) ===")
print(l2_df[["seed", "AUROC", "AUPRC", "MCC", "Sens", "Spec", "Acc"]].to_string(index=False, float_format="%.4f"))

print("\n=== L2 Summary (5-seed mean ± SD) ===")
for k in ["AUROC", "AUPRC", "MCC", "Sens", "Spec", "Acc"]:
    print(f"  {k:5s}: {l2_df[k].mean():.4f} ± {l2_df[k].std(ddof=1):.4f}")

# L3: 5-seed Ensemble pooled OOF
ens_prob = np.mean(np.vstack(probs), axis=0)
m_l3 = eval_metrics(base_y, ens_prob, THR)
print("\n=== L3 Summary (5-seed Mean Ensemble, threshold=0.4718) ===")
for k in ["AUROC", "AUPRC", "MCC", "F1", "Sens", "Spec", "Acc"]:
    print(f"  {k:5s}: {m_l3[k]:.4f}")

# 驗證 oof_scores_full_bs1024/mcnn_full_oof_scores.csv 是否就是 5-seed 平均
ens_file = "./oof_scores_full_bs1024/mcnn_full_oof_scores.csv"
if os.path.exists(ens_file):
    df_ens = pd.read_csv(ens_file).sort_values(["protein", "position"]).reset_index(drop=True)
    max_diff = np.max(np.abs(df_ens["score"].values - ens_prob))
    print(f"\n[驗證] 與 {ens_file} 的最大分數誤差: {max_diff:.2e}")
