#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
DeepRabGTPSite 5-fold CV benchmark (Fair Full-MCNN / Table-2-aligned edition)
- Protein-level outer stratified 5-fold CV across fixed random seeds
- Single 20% protein-level inner validation split per outer fold (early stopping + threshold)
- Supports Gradient Accumulation (--grad_accum_steps) so 2,048-filter MCNN can run at
  effective batch size 128 or 1024 without OOM
- Supports Table-2-aligned regularization (--mcnn_l2_mode output_only --mcnn_dropout 0.0)
- Optional checkpoint saving (--save_models_dir) for external case studies (P51149, P51159)
- Automatically saves out-of-fold per-residue CSVs for pairedboot
- Automatically exports a clean Table CSV with all 6 metrics (including Accuracy):
    Classifier | Trainable params | Sensitivity | Specificity | Accuracy | MCC | AUROC | AUPRC
"""

import argparse
import gc
import inspect
import math
import os
import random
import time
import warnings

import numpy as np
import pandas as pd
import tensorflow as tf

from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import layers, models, regularizers


# ---------------------------------------------------------------------
# GPU configuration
# ---------------------------------------------------------------------
gpus = tf.config.list_physical_devices("GPU")
for gpu in gpus:
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except Exception as exc:
        warnings.warn(f"Could not set GPU memory growth: {exc}")

try:
    from tensorflow.keras import mixed_precision
    if gpus:
        mixed_precision.set_global_policy("mixed_float16")
except Exception as exc:
    warnings.warn(f"Mixed precision was not enabled: {exc}")


# ---------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------
def set_all_seeds(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


# ---------------------------------------------------------------------
# Gradient accumulation helper (works on both Keras 2 & Keras 3)
# ---------------------------------------------------------------------
def _adam_supports_grad_accum() -> bool:
    try:
        sig = inspect.signature(tf.keras.optimizers.Adam.__init__)
        return "gradient_accumulation_steps" in sig.parameters
    except Exception:
        return False


class GradAccumModel(tf.keras.Model):
    """TF 2.x / Keras 2 fallback for gradient accumulation with mixed_float16 support."""

    def __init__(self, inputs, outputs, accum_steps=1, **kwargs):
        super().__init__(inputs=inputs, outputs=outputs, **kwargs)
        self.accum_steps = int(accum_steps)
        self._accum_step = tf.Variable(0, dtype=tf.int64, trainable=False)
        self._accum_grads = None

    def _init_accum_grads(self):
        if self._accum_grads is None:
            self._accum_grads = [
                tf.Variable(tf.zeros_like(v, dtype=tf.float32), trainable=False)
                for v in self.trainable_variables
            ]

    def train_step(self, data):
        x, y = data
        self._init_accum_grads()

        with tf.GradientTape() as tape:
            y_pred = self(x, training=True)
            loss = self.compiled_loss(y, y_pred, regularization_losses=self.losses)
            if hasattr(self.optimizer, "get_scaled_loss"):
                scaled_loss = self.optimizer.get_scaled_loss(loss)
            else:
                scaled_loss = loss

        grads = tape.gradient(scaled_loss, self.trainable_variables)
        if hasattr(self.optimizer, "get_unscaled_gradients"):
            grads = self.optimizer.get_unscaled_gradients(grads)

        for acc_g, g in zip(self._accum_grads, grads):
            if g is not None:
                acc_g.assign_add(tf.cast(g, tf.float32))

        self._accum_step.assign_add(1)

        def _apply():
            mean_grads = [
                acc_g / tf.cast(self.accum_steps, tf.float32)
                for acc_g in self._accum_grads
            ]
            self.optimizer.apply_gradients(zip(mean_grads, self.trainable_variables))
            for acc_g in self._accum_grads:
                acc_g.assign(tf.zeros_like(acc_g))
            self._accum_step.assign(0)

        tf.cond(
            tf.equal(self._accum_step % self.accum_steps, 0),
            _apply,
            lambda: None,
        )

        self.compiled_metrics.update_state(y, y_pred)
        return {m.name: m.result() for m in self.metrics}


def make_adam_optimizer(lr: float, grad_accum_steps: int):
    if grad_accum_steps > 1 and _adam_supports_grad_accum():
        return tf.keras.optimizers.Adam(
            learning_rate=lr,
            gradient_accumulation_steps=grad_accum_steps,
        )
    return tf.keras.optimizers.Adam(learning_rate=lr)


# ---------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------
def load_single_embedding(path: str) -> np.ndarray:
    if path.endswith(".npy"):
        data = np.load(path)
        if data.ndim == 3 and data.shape[0] == 1:
            data = np.squeeze(data, axis=0)
    else:
        data = np.loadtxt(path)

    if data.ndim != 2:
        raise ValueError(f"Embedding must be 2D [length, features]: {path}; got {data.shape}")
    return data.astype(np.float32)


def load_single_label(path: str) -> np.ndarray:
    with open(path, "r", encoding="utf-8") as f:
        line = f.readline().strip()

    labels = np.asarray([int(x) for x in line], dtype=np.int32)
    if not np.isin(labels, [0, 1]).all():
        raise ValueError(f"Labels must be binary (0/1): {path}")
    return labels


def load_all_proteins(embed_dirs, label_dirs, file_ext):
    if len(embed_dirs) != len(label_dirs):
        raise ValueError("--embed_dirs and --label_dirs must contain the same number of directories.")

    proteins = []
    seen = set()

    for e_dir, l_dir in zip(embed_dirs, label_dirs):
        if not os.path.isdir(e_dir):
            raise FileNotFoundError(f"Embedding directory not found: {e_dir}")
        if not os.path.isdir(l_dir):
            raise FileNotFoundError(f"Label directory not found: {l_dir}")

        for fname in sorted(os.listdir(e_dir)):
            if not fname.endswith(file_ext):
                continue

            pid = os.path.splitext(fname)[0]
            if pid in seen:
                warnings.warn(f"Duplicate protein ID skipped: {pid}")
                continue

            label_path = os.path.join(l_dir, pid + ".label")
            if not os.path.exists(label_path):
                warnings.warn(f"Label not found for {pid}: {label_path}")
                continue

            emb = load_single_embedding(os.path.join(e_dir, fname))
            lbl = load_single_label(label_path)

            if emb.shape[0] != lbl.shape[0]:
                warnings.warn(
                    f"Length mismatch for {pid}: embedding={emb.shape[0]}, "
                    f"label={lbl.shape[0]}; skipped."
                )
                continue

            seen.add(pid)
            proteins.append({
                "id": pid,
                "emb": emb,
                "label": lbl,
                "length": int(emb.shape[0]),
            })

    if not proteins:
        raise RuntimeError("No valid protein/embedding/label pairs were loaded.")

    feature_dims = {p["emb"].shape[1] for p in proteins}
    if len(feature_dims) != 1:
        raise ValueError(f"Inconsistent embedding dimensions: {feature_dims}")

    print(
        f"Loaded {len(proteins)} unique proteins; "
        f"total residues = {sum(p['length'] for p in proteins)}; "
        f"embedding dimension = {next(iter(feature_dims))}"
    )
    return proteins


# ---------------------------------------------------------------------
# Fold-specific embedding normalization
# Fit ONLY on training proteins; transform train/validation/test.
# Padding is added later, so padded positions remain exactly zero.
# ---------------------------------------------------------------------
def normalize_protein_splits(train_prots, val_prots, test_prots, enabled=True):
    if not enabled:
        return train_prots, val_prots, test_prots, None

    scaler = StandardScaler()
    train_matrix = np.concatenate([p["emb"] for p in train_prots], axis=0)
    scaler.fit(train_matrix)

    def transform_split(proteins):
        transformed = []
        for p in proteins:
            q = dict(p)
            q["emb"] = scaler.transform(p["emb"]).astype(np.float32)
            transformed.append(q)
        return transformed

    return (
        transform_split(train_prots),
        transform_split(val_prots),
        transform_split(test_prots),
        scaler,
    )


# ---------------------------------------------------------------------
# Feature construction
# ---------------------------------------------------------------------
def build_center_features(proteins):
    """Center-residue PLM embedding (w=0) for logistic regression and MLP."""
    X = np.concatenate([p["emb"] for p in proteins], axis=0)
    y = np.concatenate([p["label"] for p in proteins], axis=0)
    return X.astype(np.float32), y.astype(np.int32)


def build_window_mean_features(proteins, window_size):
    """R3 (b): Mean-pooled (2w+1)-residue window embedding [N_res, D]."""
    L = window_size * 2 + 1
    xs, ys = [], []
    for p in proteins:
        pad = np.pad(
            p["emb"],
            ((window_size, window_size), (0, 0)),
            mode="constant",
            constant_values=0.0,
        )
        csum = np.vstack([
            np.zeros((1, pad.shape[1]), dtype=np.float32),
            np.cumsum(pad, axis=0, dtype=np.float32),
        ])
        win_mean = (csum[L:] - csum[:-L]) / float(L)
        xs.append(win_mean.astype(np.float32))
        ys.append(p["label"].astype(np.int32))
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


class WindowedSequence(tf.keras.utils.Sequence):
    """On-the-fly residue-centered windows to reduce memory usage."""

    def __init__(self, proteins, window_size, batch_size=128,
                 shuffle=True, seed=42, mode="conv1d"):
        super().__init__()
        self.window_size = int(window_size)
        self.L = self.window_size * 2 + 1
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.mode = mode
        self.rng = np.random.default_rng(seed)

        self.padded_embs = []
        self.index_map = []
        labels = []

        for p_idx, p in enumerate(proteins):
            pad_emb = np.pad(
                p["emb"],
                ((self.window_size, self.window_size), (0, 0)),
                mode="constant",
                constant_values=0.0,
            )
            self.padded_embs.append(pad_emb)
            for residue_idx in range(p["length"]):
                self.index_map.append((p_idx, residue_idx))
            labels.append(p["label"])

        self.index_map = np.asarray(self.index_map, dtype=np.int32)
        self.labels = np.concatenate(labels).astype(np.float32)
        self.num_feat = proteins[0]["emb"].shape[1]
        self.order = np.arange(len(self.labels))

        if self.shuffle:
            self.rng.shuffle(self.order)

    def __len__(self):
        return int(np.ceil(len(self.labels) / self.batch_size))

    def __getitem__(self, idx):
        batch_indices = self.order[
            idx * self.batch_size:(idx + 1) * self.batch_size
        ]
        batch_size = len(batch_indices)

        X_batch = np.empty(
            (batch_size, self.L, self.num_feat),
            dtype=np.float32,
        )
        y_batch = self.labels[batch_indices]

        for k, flat_idx in enumerate(batch_indices):
            protein_idx, residue_idx = self.index_map[flat_idx]
            X_batch[k] = self.padded_embs[protein_idx][
                residue_idx:residue_idx + self.L
            ]

        if self.mode == "flat":
            X_batch = X_batch.reshape((batch_size, self.L * self.num_feat))

        return X_batch, y_batch

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.order)


# ---------------------------------------------------------------------
# Metric formulas
# ---------------------------------------------------------------------
def calculate_binary_metrics_from_counts(tp, fp, tn, fn):
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (fp + tn) if (fp + tn) > 0 else 0.0

    total = tp + fp + tn + fn
    acc = (tp + tn) / total if total > 0 else 0.0

    mcc_denominator_product = (
        (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    )
    if (
        (tp + fp) > 0
        and (fp + tn) > 0
        and (tp + fn) > 0
        and (tn + fn) > 0
        and mcc_denominator_product > 0
    ):
        mcc = (tp * tn - fp * fn) / math.sqrt(mcc_denominator_product)
    else:
        mcc = 0.0

    f1_denominator = 2 * tp + fp + fn
    f1 = (2 * tp / f1_denominator) if f1_denominator > 0 else 0.0

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return {
        "Sensitivity": sens,
        "Specificity": spec,
        "Accuracy": acc,
        "MCC": mcc,
        "F1": f1,
        "Precision": prec,
        "Recall": recall,
    }


def compute_metrics(y_true, y_score, y_pred):
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.int32)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    result = calculate_binary_metrics_from_counts(tp, fp, tn, fn)

    if len(np.unique(y_true)) > 1:
        result["AUROC"] = roc_auc_score(y_true, y_score)
        result["AUPRC"] = average_precision_score(y_true, y_score)
    else:
        result["AUROC"] = np.nan
        result["AUPRC"] = np.nan

    return result


# ---------------------------------------------------------------------
# Threshold selection (validation fold only)
# ---------------------------------------------------------------------
def find_best_threshold(y_true, y_score, mode="f1"):
    thresholds = np.linspace(0.05, 0.95, 181)
    best_threshold = 0.5
    best_value = -np.inf

    for threshold in thresholds:
        y_pred = (np.asarray(y_score) >= threshold).astype(np.int32)
        tn, fp, fn, tp = confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).ravel()

        values = calculate_binary_metrics_from_counts(tp, fp, tn, fn)

        if mode == "mcc":
            value = values["MCC"]
        elif mode == "f1":
            value = values["F1"]
        elif mode == "gmean":
            value = math.sqrt(values["Sensitivity"] * values["Specificity"])
        else:
            raise ValueError(f"Unsupported threshold mode: {mode}")

        if (
            value > best_value
            or (
                np.isclose(value, best_value)
                and abs(threshold - 0.5) < abs(best_threshold - 0.5)
            )
        ):
            best_value = value
            best_threshold = float(threshold)

    return best_threshold


# ---------------------------------------------------------------------
# Protein-cluster bootstrap
# ---------------------------------------------------------------------
def protein_cluster_bootstrap_ci(seed_records, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    aurocs, auprcs, mccs, precs = [], [], [], []

    usable_seeds = [records for records in seed_records if len(records) >= 2]
    if not usable_seeds:
        return {
            "AUROC": (np.nan, np.nan),
            "AUPRC": (np.nan, np.nan),
            "MCC": (np.nan, np.nan),
            "Precision": (np.nan, np.nan),
        }

    for _ in range(n_boot):
        records = usable_seeds[rng.integers(0, len(usable_seeds))]
        n_proteins = len(records)
        sampled_idx = rng.integers(0, n_proteins, size=n_proteins)

        y_true = np.concatenate([records[i]["y_true"] for i in sampled_idx])
        y_score = np.concatenate([records[i]["y_score"] for i in sampled_idx])
        y_pred = np.concatenate([records[i]["y_pred"] for i in sampled_idx])

        if len(np.unique(y_true)) < 2:
            continue

        m = compute_metrics(y_true, y_score, y_pred)
        aurocs.append(m["AUROC"])
        auprcs.append(m["AUPRC"])
        mccs.append(m["MCC"])
        precs.append(m["Precision"])

    def ci(values):
        if not values:
            return (np.nan, np.nan)
        return tuple(np.percentile(values, [2.5, 97.5]))

    return {
        "AUROC": ci(aurocs),
        "AUPRC": ci(auprcs),
        "MCC": ci(mccs),
        "Precision": ci(precs),
    }


# ---------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------
def build_shallow_mlp(input_dim, hidden_units=128, dropout=0.3, l2_reg=1e-3, lr=1e-3):
    inp = layers.Input(shape=(input_dim,))
    x = layers.Dense(
        hidden_units,
        activation="relu",
        kernel_regularizer=regularizers.l2(l2_reg),
    )(inp)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(
        1,
        activation="sigmoid",
        dtype="float32",
        kernel_regularizer=regularizers.l2(l2_reg),
    )(x)

    model = models.Model(inp, out)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.AUC(curve="ROC", name="auc"),
            tf.keras.metrics.AUC(curve="PR", name="prc"),
        ],
    )
    return model


def build_mcnn_1d(maxseq, num_feature, window_sizes, num_filters,
                  num_hidden, dropout, l2_reg, l2_mode="output_only",
                  lr=1e-3, grad_accum_steps=1):
    """Mathematically equivalent to Conv2D((1, ws)) + MaxPooling2D((1, L-ws+1)).

    l2_mode:
      - "output_only": matches Table 2 MCNN_npy.py (only output layer uses L2;
        avoids crushing 66.9M conv/dense weights with a 36x larger L2 penalty).
      - "all": applies L2 to every Conv1D, Dense, and output layer (original Table 3).
    """
    conv_reg = regularizers.l2(l2_reg) if (l2_mode == "all" and l2_reg > 0) else None
    dense_reg = regularizers.l2(l2_reg) if (l2_mode == "all" and l2_reg > 0) else None
    out_reg = regularizers.l2(l2_reg) if l2_reg > 0 else None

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
            kernel_regularizer=conv_reg,
        )(inp)
        pooled = layers.GlobalMaxPooling1D()(conv)
        branches.append(pooled)

    x = layers.Concatenate(axis=-1)(branches)

    if dropout > 0:
        x = layers.Dropout(dropout)(x)

    x = layers.Dense(
        num_hidden,
        activation="relu",
        bias_initializer=tf.constant_initializer(0.1),
        kernel_initializer=tf.keras.initializers.GlorotUniform(),
        kernel_regularizer=dense_reg,
    )(x)

    out = layers.Dense(
        1,
        activation="sigmoid",
        dtype="float32",
        kernel_regularizer=out_reg,
    )(x)

    use_custom_accum = grad_accum_steps > 1 and not _adam_supports_grad_accum()
    if use_custom_accum:
        model = GradAccumModel(inp, out, accum_steps=grad_accum_steps)
    else:
        model = models.Model(inp, out)

    optimizer = make_adam_optimizer(lr=lr, grad_accum_steps=grad_accum_steps)
    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.AUC(curve="ROC", name="auc"),
            tf.keras.metrics.AUC(curve="PR", name="prc"),
        ],
    )
    return model


# ---------------------------------------------------------------------
# Training and prediction
# ---------------------------------------------------------------------
def train_and_predict(model_name, train_prots, val_prots, test_prots,
                      args, seed, save_model_path=None):
    set_all_seeds(seed)
    start_time = time.perf_counter()

    train_prots, val_prots, test_prots, scaler = normalize_protein_splits(
        train_prots,
        val_prots,
        test_prots,
        enabled=not args.no_embedding_scaling,
    )

    es_monitor = f"val_{args.es_monitor}"

    if model_name in ("logreg", "mlp", "mlp_w7_mean"):
        if model_name == "mlp_w7_mean":
            X_train, y_train = build_window_mean_features(train_prots, args.window)
            X_val, y_val = build_window_mean_features(val_prots, args.window)
            X_test, _ = build_window_mean_features(test_prots, args.window)
        else:
            X_train, y_train = build_center_features(train_prots)
            X_val, y_val = build_center_features(val_prots)
            X_test, _ = build_center_features(test_prots)

        if model_name == "logreg":
            clf = LogisticRegression(
                max_iter=1000,
                C=1.0,
                random_state=seed,
            )
            clf.fit(X_train, y_train)
            trainable_params = int(clf.coef_.size + clf.intercept_.size)
            val_scores = clf.predict_proba(X_val)[:, 1]

            inference_start = time.perf_counter()
            test_scores = clf.predict_proba(X_test)[:, 1]
            inference_time = time.perf_counter() - inference_start
        else:
            model = build_shallow_mlp(
                X_train.shape[1],
                hidden_units=128,
                dropout=0.3,
                l2_reg=1e-3,
                lr=args.lr,
            )
            trainable_params = int(model.count_params())
            early_stopping = tf.keras.callbacks.EarlyStopping(
                monitor=es_monitor,
                mode="max",
                patience=args.patience,
                restore_best_weights=True,
            )
            model.fit(
                X_train,
                y_train,
                validation_data=(X_val, y_val),
                epochs=args.epochs,
                batch_size=args.batch_size,
                callbacks=[early_stopping],
                verbose=0,
            )
            val_scores = model.predict(
                X_val, batch_size=args.batch_size, verbose=0
            ).ravel()

            inference_start = time.perf_counter()
            test_scores = model.predict(
                X_test, batch_size=args.batch_size, verbose=0
            ).ravel()
            inference_time = time.perf_counter() - inference_start
            del model
            tf.keras.backend.clear_session()

    elif model_name == "mlp_w7_flat":
        train_sequence = WindowedSequence(
            train_prots, args.window, args.batch_size,
            shuffle=True, seed=seed, mode="flat",
        )
        val_sequence = WindowedSequence(
            val_prots, args.window, args.batch_size,
            shuffle=False, seed=seed, mode="flat",
        )
        test_sequence = WindowedSequence(
            test_prots, args.window, args.batch_size,
            shuffle=False, seed=seed, mode="flat",
        )
        y_val = val_sequence.labels.astype(np.int32)
        input_dim = (args.window * 2 + 1) * train_prots[0]["emb"].shape[1]

        model = build_shallow_mlp(
            input_dim,
            hidden_units=128,
            dropout=0.3,
            l2_reg=1e-3,
            lr=args.lr,
        )
        trainable_params = int(model.count_params())
        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor=es_monitor,
            mode="max",
            patience=args.patience,
            restore_best_weights=True,
        )
        model.fit(
            train_sequence,
            validation_data=val_sequence,
            epochs=args.epochs,
            callbacks=[early_stopping],
            verbose=0,
        )
        val_scores = model.predict(val_sequence, verbose=0).ravel()

        inference_start = time.perf_counter()
        test_scores = model.predict(test_sequence, verbose=0).ravel()
        inference_time = time.perf_counter() - inference_start
        del model
        tf.keras.backend.clear_session()

    elif model_name in ("mcnn_compact", "mcnn_full"):
        train_sequence = WindowedSequence(
            train_prots, args.window, args.batch_size,
            shuffle=True, seed=seed, mode="conv1d",
        )
        val_sequence = WindowedSequence(
            val_prots, args.window, args.batch_size,
            shuffle=False, seed=seed, mode="conv1d",
        )
        test_sequence = WindowedSequence(
            test_prots, args.window, args.batch_size,
            shuffle=False, seed=seed, mode="conv1d",
        )

        y_val = val_sequence.labels.astype(np.int32)
        maxseq = args.window * 2 + 1
        num_features = train_prots[0]["emb"].shape[1]

        if model_name == "mcnn_compact":
            num_filters = 64
            num_hidden = args.compact_hidden
            dropout = 0.3
            l2_mode = "all"
            accum_steps = 1
        else:
            num_filters = 2048
            num_hidden = 1000
            dropout = args.mcnn_dropout
            l2_mode = args.mcnn_l2_mode
            accum_steps = args.grad_accum_steps

        model = build_mcnn_1d(
            maxseq=maxseq,
            num_feature=num_features,
            window_sizes=[4, 6, 8, 10],
            num_filters=num_filters,
            num_hidden=num_hidden,
            dropout=dropout,
            l2_reg=args.mcnn_l2,
            l2_mode=l2_mode,
            lr=args.lr,
            grad_accum_steps=accum_steps,
        )
        trainable_params = int(model.count_params())

        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor=es_monitor,
            mode="max",
            patience=args.patience,
            restore_best_weights=True,
        )
        model.fit(
            train_sequence,
            validation_data=val_sequence,
            epochs=args.epochs,
            callbacks=[early_stopping],
            verbose=0,
        )
        val_scores = model.predict(val_sequence, verbose=0).ravel()

        inference_start = time.perf_counter()
        test_scores = model.predict(test_sequence, verbose=0).ravel()
        inference_time = time.perf_counter() - inference_start

        if save_model_path is not None:
            os.makedirs(os.path.dirname(save_model_path), exist_ok=True)
            model.save_weights(save_model_path)
            if scaler is not None:
                np.savez(
                    save_model_path + ".scaler.npz",
                    mean=scaler.mean_,
                    scale=scaler.scale_,
                )

        del model
        tf.keras.backend.clear_session()

    else:
        raise ValueError(f"Unknown model: {model_name}")

    best_threshold = find_best_threshold(
        y_val,
        val_scores,
        mode=args.thresh_mode,
    )

    total_time = time.perf_counter() - start_time
    gc.collect()

    return test_scores, best_threshold, inference_time, total_time, trainable_params


# ---------------------------------------------------------------------
# Save OOF predictions for pairedboot
# ---------------------------------------------------------------------
def save_oof_csv(oof_dir, model_name, seed_protein_records):
    os.makedirs(oof_dir, exist_ok=True)
    by_prot = {}
    for records in seed_protein_records:
        for rec in records:
            pid = rec["id"]
            if pid not in by_prot:
                by_prot[pid] = {
                    "y_true": rec["y_true"],
                    "scores_list": [rec["y_score"]],
                }
            else:
                by_prot[pid]["scores_list"].append(rec["y_score"])

    rows = []
    for pid in sorted(by_prot.keys()):
        y_true = by_prot[pid]["y_true"]
        mean_score = np.mean(by_prot[pid]["scores_list"], axis=0)
        for pos_idx, (sc, lb) in enumerate(zip(mean_score, y_true), start=1):
            rows.append({
                "protein": pid,
                "position": pos_idx,
                "aa": "X",
                "score": f"{float(sc):.6f}",
                "label": int(lb),
            })

    out_path = os.path.join(oof_dir, f"{model_name}_oof_scores.csv")
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"  -> Saved OOF scores for pairedboot: {out_path}")


# ---------------------------------------------------------------------
# Display name mapping for clean summary table
# ---------------------------------------------------------------------
MODEL_DISPLAY_NAMES = {
    "logreg": "Logistic regression (linear probe)",
    "mlp": "Shallow MLP (128 units, w=0)",
    "mlp_w7_mean": "Shallow MLP (128 units, w=7 mean)",
    "mlp_w7_flat": "Shallow MLP (128 units, w=7 flat)",
    "mcnn_compact": "Compact MCNN (64 filters)",
    "mcnn_full": "DeepRabGTPSite MCNN (2,048 filters)",
}


# ---------------------------------------------------------------------
# Main 5-fold CV
# ---------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="5-fold CV benchmark for DeepRabGTPSite classifiers."
    )
    parser.add_argument(
        "--embed_dirs", nargs="+", required=True,
        help="Directories containing per-protein embeddings."
    )
    parser.add_argument(
        "--label_dirs", nargs="+", required=True,
        help="Corresponding directories containing .label files."
    )
    parser.add_argument(
        "--file_ext", type=str, default=".prottrans",
        help="Embedding extension (.prottrans / .npy / .esm)."
    )
    parser.add_argument(
        "--window", type=int, default=7,
        help="Half-window size; 7 means 15-residue input window."
    )
    parser.add_argument(
        "--models", nargs="+",
        default=["mcnn_full"],
        choices=[
            "logreg", "mlp", "mlp_w7_mean", "mlp_w7_flat",
            "mcnn_compact", "mcnn_full",
        ],
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int,
        default=[42, 43, 44, 45, 46],
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=16,
                        help="Micro-batch size per GPU step.")
    parser.add_argument("--grad_accum_steps", type=int, default=8,
                        help="Gradient accumulation steps for mcnn_full "
                             "(effective batch = batch_size * grad_accum_steps).")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Adam learning rate.")
    parser.add_argument("--patience", type=int, default=6,
                        help="EarlyStopping patience on inner validation.")
    parser.add_argument("--es_monitor", type=str, default="auc",
                        choices=["auc", "prc"],
                        help="Inner validation metric for EarlyStopping (default: auc).")
    parser.add_argument("--mcnn_dropout", type=float, default=0.0,
                        help="Dropout rate for mcnn_full (0.0 matches Table 2 MCNN_npy.py).")
    parser.add_argument("--mcnn_l2", type=float, default=1e-3,
                        help="L2 regularization strength for MCNN.")
    parser.add_argument("--mcnn_l2_mode", type=str, default="output_only",
                        choices=["output_only", "all"],
                        help="'output_only' matches Table 2 MCNN_npy.py (recommended for 2,048 filters); "
                             "'all' applies L2 to every layer.")
    parser.add_argument(
        "--compact_hidden", type=int, default=128,
        help="Dense hidden units for mcnn_compact."
    )
    parser.add_argument(
        "--thresh_mode", type=str, default="f1",
        choices=["mcc", "f1", "gmean"],
        help="Validation threshold objective (default: f1)."
    )
    parser.add_argument(
        "--no_embedding_scaling", action="store_true",
        help="Disable train-fold-fitted StandardScaler (matches raw embeddings in Table 2)."
    )
    parser.add_argument(
        "--save_models_dir", type=str, default="",
        help="If set, save outer-fold weights for the first seed (for P51149/P51159 inference)."
    )
    parser.add_argument(
        "--oof_dir", type=str, default="oof_scores_v2",
        help="Directory to save per-residue OOF prediction CSVs for pairedboot."
    )
    parser.add_argument(
        "--out_csv", type=str, default="cv_ProtT5_mcnn_full_fair.csv",
        help="Full summary CSV (includes SD, 95% CI, threshold, inference time)."
    )
    args = parser.parse_args()

    print(
        f"Config: models={args.models}, micro_bs={args.batch_size}, "
        f"grad_accum={args.grad_accum_steps} "
        f"(eff_bs={args.batch_size * args.grad_accum_steps}), "
        f"mcnn_l2_mode={args.mcnn_l2_mode}, mcnn_dropout={args.mcnn_dropout}, "
        f"es_monitor=val_{args.es_monitor}, scaling={not args.no_embedding_scaling}"
    )

    proteins = load_all_proteins(
        args.embed_dirs, args.label_dirs, args.file_ext
    )

    if len(proteins) < args.folds:
        raise ValueError("Number of proteins must be at least the number of folds.")

    strat_labels = np.asarray([
        0 if p["length"] <= 250 else 1 for p in proteins
    ], dtype=np.int32)

    outer_cv = StratifiedKFold(
        n_splits=args.folds,
        shuffle=True,
        random_state=42,
    )
    outer_splits = list(outer_cv.split(np.zeros(len(proteins)), strat_labels))

    print("\n=== Outer-fold composition ===")
    for fold_idx, (_, test_idx) in enumerate(outer_splits, start=1):
        fold_proteins = [proteins[i] for i in test_idx]
        n_residues = sum(p["length"] for p in fold_proteins)
        n_positive = sum(int(np.sum(p["label"] == 1)) for p in fold_proteins)
        positive_pct = 100.0 * n_positive / n_residues if n_residues else 0.0
        print(
            f"Fold {fold_idx}: proteins={len(fold_proteins)}, "
            f"residues={n_residues}, positive={n_positive} "
            f"({positive_pct:.3f}%)"
        )

    all_summary = []
    table6_rows = []
    paired_per_protein = {}

    for model_name in args.models:
        print(f"\n================ Model: {model_name} ================")

        seed_metrics = []
        seed_protein_records = []
        inference_times_per_protein = []
        model_trainable_params = None

        for seed_idx, seed in enumerate(args.seeds):
            oof_y_true = []
            oof_y_score = []
            oof_y_pred = []
            protein_records = []
            fold_thresholds = []

            for fold_idx, (trainval_idx, test_idx) in enumerate(outer_splits):
                trainval_strata = strat_labels[trainval_idx]

                inner_splitter = StratifiedShuffleSplit(
                    n_splits=1,
                    test_size=0.2,
                    random_state=seed + fold_idx,
                )
                train_sub_idx, val_sub_idx = next(
                    inner_splitter.split(
                        np.zeros(len(trainval_idx)),
                        trainval_strata,
                    )
                )

                train_prots = [proteins[trainval_idx[i]] for i in train_sub_idx]
                val_prots = [proteins[trainval_idx[i]] for i in val_sub_idx]
                test_prots = [proteins[i] for i in test_idx]

                save_model_path = None
                if args.save_models_dir and seed_idx == 0:
                    save_model_path = os.path.join(
                        args.save_models_dir,
                        f"{model_name}_seed{seed}_fold{fold_idx + 1}.weights.h5",
                    )

                test_scores, threshold, inference_time, _, trainable_params = train_and_predict(
                    model_name,
                    train_prots,
                    val_prots,
                    test_prots,
                    args,
                    seed=seed + fold_idx * 100,
                    save_model_path=save_model_path,
                )
                model_trainable_params = trainable_params

                fold_thresholds.append(threshold)
                inference_times_per_protein.append(
                    inference_time / max(len(test_prots), 1)
                )

                offset = 0
                for protein in test_prots:
                    n_residues = protein["length"]
                    protein_scores = test_scores[offset:offset + n_residues]
                    protein_true = protein["label"].astype(np.int32)
                    protein_pred = (protein_scores >= threshold).astype(np.int32)
                    offset += n_residues

                    oof_y_true.append(protein_true)
                    oof_y_score.append(protein_scores)
                    oof_y_pred.append(protein_pred)

                    protein_records.append({
                        "id": protein["id"],
                        "y_true": protein_true,
                        "y_score": protein_scores,
                        "y_pred": protein_pred,
                        "threshold": threshold,
                    })

                if offset != len(test_scores):
                    raise RuntimeError(
                        f"Prediction/residue length mismatch in fold {fold_idx + 1}: "
                        f"consumed {offset}, received {len(test_scores)}."
                    )

            y_true_all = np.concatenate(oof_y_true)
            y_score_all = np.concatenate(oof_y_score)
            y_pred_all = np.concatenate(oof_y_pred)

            m = compute_metrics(y_true_all, y_score_all, y_pred_all)
            m["Mean_Fold_Threshold"] = float(np.mean(fold_thresholds))
            seed_metrics.append(m)
            seed_protein_records.append(protein_records)

            print(
                f"  Seed {seed}: "
                f"AUROC={m['AUROC']:.4f}, "
                f"AUPRC={m['AUPRC']:.4f}, "
                f"MCC={m['MCC']:.4f}, "
                f"Acc={m['Accuracy']:.4f}, "
                f"F1={m['F1']:.4f}, "
                f"mean fold threshold={np.mean(fold_thresholds):.4f}"
            )

        if args.oof_dir:
            save_oof_csv(args.oof_dir, model_name, seed_protein_records)

        metrics_df = pd.DataFrame(seed_metrics)
        bootstrap_ci = protein_cluster_bootstrap_ci(
            seed_protein_records,
            n_boot=1000,
            seed=42,
        )

        first_seed_records = seed_protein_records[0]
        per_protein_auprc = []
        per_protein_mcc = []
        for record in first_seed_records:
            yt, ys, yp = record["y_true"], record["y_score"], record["y_pred"]
            if len(np.unique(yt)) > 1:
                per_protein_auprc.append(average_precision_score(yt, ys))
            tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
            per_protein_mcc.append(
                calculate_binary_metrics_from_counts(tp, fp, tn, fn)["MCC"]
            )

        paired_per_protein[model_name] = {
            "AUPRC": np.asarray(per_protein_auprc, dtype=float),
            "MCC": np.asarray(per_protein_mcc, dtype=float),
        }

        ddof = 1 if len(seed_metrics) > 1 else 0
        row = {
            "Model": model_name,
            "Trainable_params": model_trainable_params,
            "Pooled_Sensitivity_mean": metrics_df["Sensitivity"].mean(),
            "Pooled_Specificity_mean": metrics_df["Specificity"].mean(),
            "Pooled_Accuracy_mean": metrics_df["Accuracy"].mean(),
            "Pooled_MCC_mean": metrics_df["MCC"].mean(),
            "Pooled_MCC_sd": metrics_df["MCC"].std(ddof=ddof),
            "Bootstrap_95CI_MCC": f"[{bootstrap_ci['MCC'][0]:.4f}, {bootstrap_ci['MCC'][1]:.4f}]",
            "Pooled_AUROC_mean": metrics_df["AUROC"].mean(),
            "Pooled_AUROC_sd": metrics_df["AUROC"].std(ddof=ddof),
            "Bootstrap_95CI_AUROC": f"[{bootstrap_ci['AUROC'][0]:.4f}, {bootstrap_ci['AUROC'][1]:.4f}]",
            "Pooled_AUPRC_mean": metrics_df["AUPRC"].mean(),
            "Pooled_AUPRC_sd": metrics_df["AUPRC"].std(ddof=ddof),
            "Bootstrap_95CI_AUPRC": f"[{bootstrap_ci['AUPRC'][0]:.4f}, {bootstrap_ci['AUPRC'][1]:.4f}]",
            "Pooled_Precision_mean": metrics_df["Precision"].mean(),
            "Bootstrap_95CI_Precision": f"[{bootstrap_ci['Precision'][0]:.4f}, {bootstrap_ci['Precision'][1]:.4f}]",
            "Pooled_F1_mean": metrics_df["F1"].mean(),
            "Mean_Fold_Threshold": metrics_df["Mean_Fold_Threshold"].mean(),
            "Inf_sec_per_protein": float(np.mean(inference_times_per_protein)),
        }
        all_summary.append(row)

        table6_rows.append({
            "Classifier": MODEL_DISPLAY_NAMES.get(model_name, model_name),
            "Trainable params": f"{model_trainable_params:,}",
            "Sensitivity": f"{row['Pooled_Sensitivity_mean']:.4f}",
            "Specificity": f"{row['Pooled_Specificity_mean']:.4f}",
            "Accuracy": f"{row['Pooled_Accuracy_mean']:.4f}",
            "MCC": f"{row['Pooled_MCC_mean']:.4f} ± {row['Pooled_MCC_sd']:.4f}",
            "AUROC": f"{row['Pooled_AUROC_mean']:.4f} ± {row['Pooled_AUROC_sd']:.4f}",
            "AUPRC": f"{row['Pooled_AUPRC_mean']:.4f} ± {row['Pooled_AUPRC_sd']:.4f}",
        })

    summary_df = pd.DataFrame(all_summary)
    summary_df.to_csv(args.out_csv, index=False)

    table6_csv = os.path.splitext(args.out_csv)[0] + "_table6_clean.csv"
    table6_df = pd.DataFrame(table6_rows)
    table6_df.to_csv(table6_csv, index=False)

    print(f"\n=== Saved full summary: {args.out_csv} ===")
    print(f"=== Saved clean Table 6: {table6_csv} ===")
    print(table6_df.to_string(index=False))

    if len(args.models) >= 2:
        print(
            "\n=== Exploratory paired Wilcoxon tests "
            "(per-protein AUPRC / MCC; first seed only) ==="
        )
        for i in range(len(args.models)):
            for j in range(i + 1, len(args.models)):
                model_a = args.models[i]
                model_b = args.models[j]
                for metric_name in ("AUPRC", "MCC"):
                    a = paired_per_protein[model_a][metric_name]
                    b = paired_per_protein[model_b][metric_name]
                    n = min(len(a), len(b))
                    if n < 2:
                        continue
                    try:
                        _, p_value = wilcoxon(a[:n], b[:n])
                        print(f"{model_a} vs {model_b}: {metric_name} p={p_value:.4e}")
                    except ValueError as exc:
                        print(f"{model_a} vs {model_b}: {metric_name} Wilcoxon unavailable: {exc}")


if __name__ == "__main__":
    main()