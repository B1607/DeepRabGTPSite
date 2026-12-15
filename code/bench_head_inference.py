import os
import sys
import json
import time
import subprocess
from pathlib import Path
import numpy as np
from Bio import SeqIO

FASTA_PATH = Path("all_131.fasta")

MODELS = [
    ("Logistic Regression (ProtT5)", "logreg", 1024, 0, 0, 0, False),
    ("Shallow MLP (ProtT5, w=0)",    "mlp",    1024, 0, 0, 128, False),
    ("Compact MCNN (ProtT5, 64)",    "mcnn",   1024, 7, 64, 128, False),
    ("DeepRabGTPSite (ProtT5, 2048)","mcnn",   1024, 7, 2048, 1000, True),
    ("Shallow MLP (ESM-2 3B, w=0)",  "mlp",    2560, 0, 0, 128, False),
]


def run_single_model(name, arch, dim, w, filters, dense_units, use_fp16):
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    gpus = tf.config.list_physical_devices("GPU")
    for g in gpus:
        tf.config.experimental.set_memory_growth(g, True)

    if use_fp16:
        keras.mixed_precision.set_global_policy("mixed_float16")

    # 讀取 131 條真實序列長度
    lengths = [len(rec.seq) for rec in SeqIO.parse(FASTA_PATH, "fasta")]
    total_res = sum(lengths)

    # 建立與論文 Table 3 完全一致的架構
    if arch == "logreg":
        inp = keras.Input(shape=(dim,), dtype="float32")
        out = layers.Dense(1, activation="sigmoid", dtype="float32")(inp)
    elif arch == "mlp":
        inp = keras.Input(shape=(dim,), dtype="float32")
        x = layers.Dense(dense_units, activation="relu")(inp)
        out = layers.Dense(1, activation="sigmoid", dtype="float32")(x)
    elif arch == "mcnn":
        L = 2 * w + 1
        inp = keras.Input(shape=(L, dim, 1), dtype="float32")
        branches = []
        for k in (4, 6, 8, 10):
            c = layers.Conv2D(filters, kernel_size=(k, dim), strides=1, padding="valid", activation="relu")(inp)
            p = layers.GlobalMaxPooling2D()(c)
            branches.append(p)
        x = layers.Concatenate()(branches)
        x = layers.Dense(dense_units, activation="relu")(x)
        out = layers.Dense(1, activation="sigmoid", dtype="float32")(x)
    model = keras.Model(inp, out)
    n_params = int(model.count_params())

    # 預先產生固定形狀的隨機 embedding（只計時模型推論 + 滑動視窗組裝）
    rng = np.random.default_rng(42)
    max_len = max(lengths)
    dummy_pool = rng.standard_normal((max_len, dim)).astype(np.float32)

    def make_input(seq_len):
        emb = dummy_pool[:seq_len]
        if arch in ("logreg", "mlp"):
            return emb
        # 組裝 (seq_len, 2w+1, dim, 1)
        pad = np.pad(emb, ((w, w), (0, 0)), mode="constant")
        win = np.lib.stride_tricks.sliding_window_view(pad, 2 * w + 1, axis=0)
        win = np.transpose(win, (0, 2, 1))[:, :, :, None]
        return np.ascontiguousarray(win)

    # Warm-up（讓 cuDNN / XLA 完成初始化，不計入時間）
    _ = model.predict(make_input(256), batch_size=256, verbose=0)

    if gpus:
        tf.config.experimental.reset_memory_stats("GPU:0")

    t0 = time.perf_counter()
    for L_seq in lengths:
        x_in = make_input(L_seq)
        _ = model.predict(x_in, batch_size=256, verbose=0)
    t1 = time.perf_counter()

    peak_mb = 0.0
    if gpus:
        mem = tf.config.experimental.get_memory_info("GPU:0")
        peak_mb = mem["peak"] / (1024 ** 2)

    total_s = t1 - t0
    res = {
        "Model": name,
        "Params": n_params,
        "Total_131_s": round(total_s, 3),
        "ms_per_protein": round(total_s / len(lengths) * 1000, 2),
        "ms_per_1k_res": round(total_s / total_res * 1e6, 2),
        "Peak_VRAM_MB": round(peak_mb, 1),
    }
    print("JSON_RESULT:" + json.dumps(res))


def main():
    if len(sys.argv) == 2 and sys.argv[1].startswith("--idx="):
        idx = int(sys.argv[1].split("=")[1])
        run_single_model(*MODELS[idx])
        return

    import pandas as pd
    rows = []
    for i, m in enumerate(MODELS):
        print(f"Benchmarking [{i+1}/{len(MODELS)}]: {m[0]} ...", flush=True)
        proc = subprocess.run(
            [sys.executable, __file__, f"--idx={i}"],
            capture_output=True, text=True
        )
        line = [l for l in proc.stdout.splitlines() if l.startswith("JSON_RESULT:")]
        if not line:
            print(f"  [錯誤] {m[0]} 失敗：\n{proc.stderr[-800:]}")
            continue
        rows.append(json.loads(line[-1].replace("JSON_RESULT:", "")))

    df = pd.DataFrame(rows)
    print("\n=== Part A: 分類頭推論成本（131 條蛋白，57,294 殘基，batch_size=256）===")
    print(df.to_string(index=False))
    df.to_csv("exp5_head_inference_cost.csv", index=False, encoding="utf-8-sig")
    print("\n已輸出至：exp5_head_inference_cost.csv")


if __name__ == "__main__":
    main()
