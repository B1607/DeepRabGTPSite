#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Experiment 2: External Case Study Inference using 5-fold Ensemble of
DeepRabGTPSite (2,048-filter MCNN, Table-2-aligned weights).
Works for O76742 (Drosophila Rab7), P51149 (Human RAB7A), and P51159 (Human RAB27A).
Outputs a per-residue CSV directly compatible with `deeprabgtpsite_analysis_toolkit.py pocket`.
"""

import argparse
import glob
import math
import os
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from tensorflow.keras import layers, models, regularizers


def read_single_fasta(path):
    seq = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith(">"):
                continue
            seq.append(line)
    return "".join(seq)


def load_embedding(path):
    if path.endswith(".npy"):
        data = np.load(path)
        if data.ndim == 3 and data.shape[0] == 1:
            data = np.squeeze(data, axis=0)
    else:
        data = np.loadtxt(path)
    return data.astype(np.float32)


def build_mcnn_1d_full(maxseq=15, num_feature=1024, window_sizes=(4, 6, 8, 10),
                       num_filters=2048, num_hidden=1000, l2_reg=1e-3):
    inp = layers.Input(shape=(maxseq, num_feature))
    branches = []
    for ws in window_sizes:
        conv = layers.Conv1D(
            filters=num_filters,
            kernel_size=ws,
            activation="relu",
            padding="valid",
            bias_initializer=tf.constant_initializer(0.1),
            kernel_initializer=tf.keras.initializers.GlorotUniform(),
            kernel_regularizer=None,
        )(inp)
        pooled = layers.GlobalMaxPooling1D()(conv)
        branches.append(pooled)

    x = layers.Concatenate(axis=-1)(branches)
    x = layers.Dense(
        num_hidden,
        activation="relu",
        bias_initializer=tf.constant_initializer(0.1),
        kernel_initializer=tf.keras.initializers.GlorotUniform(),
        kernel_regularizer=None,
    )(x)
    out = layers.Dense(
        1,
        activation="sigmoid",
        dtype="float32",
        kernel_regularizer=regularizers.l2(l2_reg),
    )(x)
    return models.Model(inp, out)


def make_windows(emb, window=7):
    L = window * 2 + 1
    pad = np.pad(emb, ((window, window), (0, 0)), mode="constant", constant_values=0.0)
    n = emb.shape[0]
    X = np.empty((n, L, emb.shape[1]), dtype=np.float32)
    for i in range(n):
        X[i] = pad[i:i + L]
    return X


def main():
    parser = argparse.ArgumentParser(description="5-fold ensemble inference for external case studies.")
    parser.add_argument("--protein_id", type=str, required=True, help="e.g., O76742, P51149, P51159")
    parser.add_argument("--embed", type=str, required=True, help="Path to .prottrans or .npy embedding")
    parser.add_argument("--fasta", type=str, required=True, help="Path to protein .fasta file")
    parser.add_argument("--label", type=str, default="", help="Optional .label file (0/1 string) for metrics")
    parser.add_argument("--weights_dir", type=str, default="saved_weights_full_bs1024",
                        help="Directory containing mcnn_full_seed*_fold*.weights.h5")
    parser.add_argument("--threshold", type=float, default=0.4718, help="Inner-validation decision threshold")
    parser.add_argument("--window", type=int, default=7)
    parser.add_argument("--out_csv", type=str, required=True)
    args = parser.parse_args()

    emb = load_embedding(args.embed)
    seq = read_single_fasta(args.fasta)
    if emb.shape[0] != len(seq):
        raise ValueError(f"Length mismatch: embedding={emb.shape[0]} vs fasta={len(seq)}")

    weight_files = sorted(glob.glob(os.path.join(args.weights_dir, "*.weights.h5")))
    if not weight_files:
        raise FileNotFoundError(f"No .weights.h5 files found in {args.weights_dir}")
    print(f"Loaded {len(weight_files)} fold checkpoints from {args.weights_dir}")

    X = make_windows(emb, window=args.window)
    model = build_mcnn_1d_full(maxseq=args.window * 2 + 1, num_feature=emb.shape[1])

    fold_preds = []
    for wf in weight_files:
        model.load_weights(wf)
        p = model.predict(X, batch_size=64, verbose=0).ravel()
        fold_preds.append(p)

    mean_score = np.mean(fold_preds, axis=0)
    pred_bin = (mean_score >= args.threshold).astype(int)

    labels = np.zeros(len(seq), dtype=int)
    has_label = False
    if args.label and os.path.exists(args.label):
        with open(args.label, "r", encoding="utf-8") as f:
            lbl_str = f.readline().strip()
        labels = np.asarray([int(c) for c in lbl_str], dtype=int)
        if len(labels) != len(seq):
            raise ValueError(f"Label length ({len(labels)}) != sequence length ({len(seq)})")
        has_label = True

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    df = pd.DataFrame({
        "protein": args.protein_id,
        "position": np.arange(1, len(seq) + 1),
        "aa": list(seq),
        "score": np.round(mean_score, 6),
        "label": labels,
        "pred": pred_bin,
    })
    df.to_csv(args.out_csv, index=False)

    pos_pred = df.loc[df["pred"] == 1, "position"].tolist()
    print(f"\n=== Case Study: {args.protein_id} (len={len(seq)}, thresh={args.threshold}) ===")
    print(f"Predicted GTP-binding residues (n={len(pos_pred)}): {pos_pred}")

    if has_label:
        tn, fp, fn, tp = confusion_matrix(labels, pred_bin, labels=[0, 1]).ravel()
        sens = tp / (tp + fn) if (tp + fn) else 0.0
        spec = tn / (tn + fp) if (tn + fp) else 0.0
        acc = (tp + tn) / len(labels)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        denom = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
        mcc = (tp * tn - fp * fn) / math.sqrt(denom) if denom > 0 else 0.0
        auroc = roc_auc_score(labels, mean_score) if len(np.unique(labels)) > 1 else np.nan
        auprc = average_precision_score(labels, mean_score) if len(np.unique(labels)) > 1 else np.nan
        print(f"TP={tp}, FP={fp}, TN={tn}, FN={fn}")
        print(
            f"Sens={sens:.4f}, Spec={spec:.4f}, Acc={acc:.4f}, "
            f"Prec={prec:.4f}, F1={f1:.4f}, MCC={mcc:.4f}, "
            f"AUROC={auroc:.4f}, AUPRC={auprc:.4f}"
        )
        fn_pos = df.loc[(df["label"] == 1) & (df["pred"] == 0), "position"].tolist()
        fp_pos = df.loc[(df["label"] == 0) & (df["pred"] == 1), "position"].tolist()
        print(f"Missed (FN) positions: {fn_pos}")
        print(f"Extra  (FP) positions: {fp_pos}")

    print(f"Saved predictions: {args.out_csv}")


if __name__ == "__main__":
    main()