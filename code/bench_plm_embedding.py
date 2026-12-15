import sys
import json
import time
import subprocess
from pathlib import Path
import torch
from Bio import SeqIO

FASTA_PATH = Path("all_131.fasta")

ENCODERS = [
    ("ProtT5-XL-U50 (1,024-d, fp16)", "prott5", "Rostlab/prot_t5_xl_half_uniref50-enc"),
    ("ESM-2 3B (2,560-d, fp16)",      "esm2",   "facebook/esm2_t36_3B_UR50D"),
]


def run_encoder(name, kind, model_id):
    from transformers import AutoTokenizer, AutoModel, T5Tokenizer, T5EncoderModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seqs = [str(rec.seq) for rec in SeqIO.parse(FASTA_PATH, "fasta")]
    total_res = sum(len(s) for s in seqs)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    t_load0 = time.perf_counter()
    if kind == "prott5":
        tokenizer = T5Tokenizer.from_pretrained(model_id, do_lower_case=False)
        model = T5EncoderModel.from_pretrained(model_id, torch_dtype=torch.float16).to(device)
        prep = lambda s: " ".join(list(s.replace("U", "X").replace("Z", "X").replace("O", "X").replace("B", "X")))
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModel.from_pretrained(model_id, torch_dtype=torch.float16).to(device)
        prep = lambda s: s
    model.eval()
    t_load1 = time.perf_counter()

    # Warm-up
    with torch.no_grad():
        inp = tokenizer(prep(seqs[0]), return_tensors="pt").to(device)
        _ = model(**inp).last_hidden_state
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    with torch.no_grad():
        for s in seqs:
            inp = tokenizer(prep(s), return_tensors="pt").to(device)
            _ = model(**inp).last_hidden_state
    torch.cuda.synchronize()
    t1 = time.perf_counter()

    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    total_s = t1 - t0
    res = {
        "Encoder": name,
        "Load_s": round(t_load1 - t_load0, 2),
        "Total_131_s": round(total_s, 2),
        "ms_per_protein": round(total_s / len(seqs) * 1000, 1),
        "ms_per_1k_res": round(total_s / total_res * 1e6, 1),
        "Peak_VRAM_GB": round(peak_gb, 2),
    }
    print("JSON_RESULT:" + json.dumps(res))


def main():
    if len(sys.argv) == 2 and sys.argv[1].startswith("--idx="):
        idx = int(sys.argv[1].split("=")[1])
        run_encoder(*ENCODERS[idx])
        return

    import pandas as pd
    rows = []
    for i, e in enumerate(ENCODERS):
        print(f"Benchmarking [{i+1}/{len(ENCODERS)}]: {e[0]} ...", flush=True)
        proc = subprocess.run(
            [sys.executable, __file__, f"--idx={i}"],
            capture_output=True, text=True
        )
        line = [l for l in proc.stdout.splitlines() if l.startswith("JSON_RESULT:")]
        if not line:
            print(f"  [錯誤] {e[0]} 失敗：\n{proc.stderr[-800:]}")
            continue
        rows.append(json.loads(line[-1].replace("JSON_RESULT:", "")))

    df = pd.DataFrame(rows)
    print("\n=== Part B: PLM Embedding 萃取成本（131 條蛋白，57,294 殘基，fp16）===")
    print(df.to_string(index=False))
    df.to_csv("exp5_plm_embedding_cost.csv", index=False, encoding="utf-8-sig")
    print("\n已輸出至：exp5_plm_embedding_cost.csv")


if __name__ == "__main__":
    main()
