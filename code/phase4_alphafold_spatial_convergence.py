#!/usr/bin/env python3
import argparse
import time
from collections import deque
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon


def fetch_afdb_pdb(acc: str, cache_dir: Path, sleep_sec: float = 0.15) -> Path | None:
    pdb_path = cache_dir / f"{acc}.pdb"
    if pdb_path.exists() and pdb_path.stat().st_size > 1000:
        return pdb_path

    api_url = f"https://alphafold.ebi.ac.uk/api/prediction/{acc}"
    try:
        r = requests.get(api_url, timeout=20)
        if r.status_code != 200:
            return None
        entries = r.json()
        if not entries:
            return None
        pdb_url = entries[0].get("pdbUrl")
        if not pdb_url:
            return None
        r_pdb = requests.get(pdb_url, timeout=30)
        if r_pdb.status_code != 200:
            return None
        pdb_path.write_bytes(r_pdb.content)
        time.sleep(sleep_sec)
        return pdb_path
    except Exception:
        return None


def parse_pdb_cb_plddt(pdb_path: Path) -> tuple[dict[int, np.ndarray], dict[int, float]]:
    """讀取每個殘基的 Cβ 座標（Gly 或無 Cβ 則用 Cα）以及 AlphaFold pLDDT (B-factor)。"""
    ca_coords = {}
    cb_coords = {}
    plddt = {}
    with open(pdb_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.startswith("ATOM  "):
                continue
            atom_name = line[12:16].strip()
            if atom_name not in ("CA", "CB"):
                continue
            altloc = line[16]
            if altloc not in (" ", "A"):
                continue
            resseq = int(line[22:26])
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            bfac = float(line[60:66])
            if atom_name == "CA":
                ca_coords[resseq] = np.array([x, y, z], dtype=np.float64)
                plddt[resseq] = bfac
            elif atom_name == "CB":
                cb_coords[resseq] = np.array([x, y, z], dtype=np.float64)

    coords = {}
    for resseq, ca in ca_coords.items():
        coords[resseq] = cb_coords.get(resseq, ca)
    return coords, plddt


def largest_component_fraction(coords_arr: np.ndarray, cutoff: float = 8.0) -> float:
    n = len(coords_arr)
    if n == 0:
        return np.nan
    if n == 1:
        return 1.0
    diff = coords_arr[:, None, :] - coords_arr[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    adj = dist <= cutoff
    visited = np.zeros(n, dtype=bool)
    best = 0
    for i in range(n):
        if visited[i]:
            continue
        q = deque([i])
        visited[i] = True
        cnt = 0
        while q:
            u = q.popleft()
            cnt += 1
            for v in np.where(adj[u] & (~visited))[0]:
                visited[v] = True
                q.append(v)
        if cnt > best:
            best = cnt
    return best / n


def radius_of_gyration(coords_arr: np.ndarray) -> float:
    if len(coords_arr) == 0:
        return np.nan
    center = coords_arr.mean(axis=0, keepdims=True)
    return float(np.sqrt(np.mean(np.sum((coords_arr - center) ** 2, axis=1))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--oof", required=True, help="OOF CSV (e.g. oof_scores/mlp_oof_scores.csv)")
    parser.add_argument("--threshold", type=float, default=0.4148)
    parser.add_argument("--cutoff", type=float, default=8.0)
    parser.add_argument("--cache_dir", default="afdb_cache")
    parser.add_argument("--outdir", default="phase4_spatial_prott5")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.oof)
    df["protein"] = df["protein"].astype(str).str.split("-").str[0]
    df["pred"] = (df["score"] >= args.threshold).astype(int)

    proteins = sorted(df["protein"].unique())
    print(f"Downloading / loading AlphaFold DB structures for {len(proteins)} proteins...")

    prot_rows = []
    fp_dists_all = []
    tp_plddt_all = []
    fn_plddt_all = []
    fp_plddt_all = []
    missing_afdb = []

    for idx, acc in enumerate(proteins, 1):
        pdb_path = fetch_afdb_pdb(acc, cache_dir)
        if pdb_path is None:
            missing_afdb.append(acc)
            continue

        coords, plddt = parse_pdb_cb_plddt(pdb_path)
        g = df[df["protein"] == acc]

        # 只取座標存在的殘基
        true_pos = [int(p) for p in g[g["label"] == 1]["position"] if int(p) in coords]
        pred_pos = [int(p) for p in g[g["pred"] == 1]["position"] if int(p) in coords]
        tp_pos = sorted(set(true_pos) & set(pred_pos))
        fn_pos = sorted(set(true_pos) - set(pred_pos))
        fp_pos = sorted(set(pred_pos) - set(true_pos))

        if len(true_pos) == 0:
            continue

        true_xyz = np.array([coords[p] for p in true_pos])
        pred_xyz = np.array([coords[p] for p in pred_pos]) if pred_pos else np.empty((0, 3))

        cont_true = largest_component_fraction(true_xyz, args.cutoff)
        cont_pred = largest_component_fraction(pred_xyz, args.cutoff)
        rg_true = radius_of_gyration(true_xyz)
        rg_pred = radius_of_gyration(pred_xyz)

        # FP error locality
        n_fp_prox = 0
        n_fp_distal = 0
        prot_fp_dists = []
        for p in fp_pos:
            d = float(np.min(np.linalg.norm(true_xyz - coords[p], axis=1)))
            prot_fp_dists.append(d)
            fp_dists_all.append(d)
            if d <= args.cutoff:
                n_fp_prox += 1
            else:
                n_fp_distal += 1

        for p in tp_pos:
            tp_plddt_all.append(plddt[p])
        for p in fn_pos:
            fn_plddt_all.append(plddt[p])
        for p in fp_pos:
            fp_plddt_all.append(plddt[p])

        prot_rows.append({
            "protein": acc,
            "n_true_pos": len(true_pos),
            "n_pred_pos": len(pred_pos),
            "n_tp": len(tp_pos),
            "n_fn": len(fn_pos),
            "n_fp": len(fp_pos),
            "contiguity_true": cont_true,
            "contiguity_pred": cont_pred,
            "rg_true": rg_true,
            "rg_pred": rg_pred,
            "rg_diff": rg_pred - rg_true if not np.isnan(rg_pred) else np.nan,
            "n_fp_proximal": n_fp_prox,
            "n_fp_distal": n_fp_distal,
            "fp_proximal_frac": (n_fp_prox / len(fp_pos)) if fp_pos else np.nan,
            "fp_median_dist": float(np.median(prot_fp_dists)) if prot_fp_dists else np.nan,
        })

        if idx % 25 == 0 or idx == len(proteins):
            print(f"Processed {idx}/{len(proteins)} proteins (AFDB matched so far: {len(prot_rows)})...")

    res_df = pd.DataFrame(prot_rows)
    res_df.to_csv(outdir / "spatial_convergence_per_protein.csv", index=False)

    print("\n================ AFDB 131-PROTEIN SPATIAL CONVERGENCE SUMMARY ================")
    print(f"AFDB structures analyzed: {len(res_df)}/{len(proteins)} (missing: {len(missing_afdb)})")
    if missing_afdb:
        print(f"Missing AFDB accessions: {', '.join(missing_afdb)}")

    # (i) Contiguity
    c_pred = res_df["contiguity_pred"].dropna()
    c_true = res_df["contiguity_true"].dropna()
    print(f"\n(i) Spatial Contiguity (8 A largest component fraction):")
    print(f"  Predicted positives (n={len(c_pred)}): median={c_pred.median():.4f}, IQR=[{c_pred.quantile(0.25):.4f}, {c_pred.quantile(0.75):.4f}], mean={c_pred.mean():.4f} ± {c_pred.std():.4f}, ==1.0 count={(c_pred==1.0).sum()}/{len(c_pred)} ({100*(c_pred==1.0).mean():.1f}%)")
    print(f"  Curated positives   (n={len(c_true)}): median={c_true.median():.4f}, IQR=[{c_true.quantile(0.25):.4f}, {c_true.quantile(0.75):.4f}], mean={c_true.mean():.4f} ± {c_true.std():.4f}, ==1.0 count={(c_true==1.0).sum()}/{len(c_true)} ({100*(c_true==1.0).mean():.1f}%)")

    # (ii) Compactness (Rg)
    rg_sub = res_df[["rg_true", "rg_pred"]].dropna()
    r_sp, p_sp = spearmanr(rg_sub["rg_true"], rg_sub["rg_pred"])
    _, p_wil = wilcoxon(rg_sub["rg_true"], rg_sub["rg_pred"])
    print(f"\n(ii) Compactness (Radius of Gyration, Rg in A, n={len(rg_sub)}):")
    print(f"  Curated Rg  : median={rg_sub['rg_true'].median():.2f} A, IQR=[{rg_sub['rg_true'].quantile(0.25):.2f}, {rg_sub['rg_true'].quantile(0.75):.2f}]")
    print(f"  Predicted Rg: median={rg_sub['rg_pred'].median():.2f} A, IQR=[{rg_sub['rg_pred'].quantile(0.25):.2f}, {rg_sub['rg_pred'].quantile(0.75):.2f}]")
    print(f"  Paired diff (Pred - Curated): median={(rg_sub['rg_pred']-rg_sub['rg_true']).median():.2f} A, Spearman r={r_sp:.4f} (p={p_sp:.2e}), Wilcoxon p={p_wil:.2e}")

    # (iii) Error locality & pLDDT
    fp_arr = np.array(fp_dists_all)
    n_prox = int((fp_arr <= args.cutoff).sum())
    n_dist = int((fp_arr > args.cutoff).sum())
    zero_distal_prots = int((res_df["n_fp_distal"] == 0).sum())
    print(f"\n(iii) Error Locality (Pooled FPs, n={len(fp_arr)}):")
    print(f"  Site-proximal (<= {args.cutoff} A): {n_prox}/{len(fp_arr)} ({100*n_prox/len(fp_arr):.1f}%)")
    print(f"  Distal        (>  {args.cutoff} A): {n_dist}/{len(fp_arr)} ({100*n_dist/len(fp_arr):.1f}%)")
    print(f"  FP distance to nearest curated positive: median={np.median(fp_arr):.2f} A, IQR=[{np.percentile(fp_arr,25):.2f}, {np.percentile(fp_arr,75):.2f}]")
    print(f"  Proteins with ZERO distal FPs: {zero_distal_prots}/{len(res_df)} ({100*zero_distal_prots/len(res_df):.1f}%)")

    tp_p, fn_p, fp_p = np.array(tp_plddt_all), np.array(fn_plddt_all), np.array(fp_plddt_all)
    _, p_mwu = mannwhitneyu(tp_p, fn_p, alternative="two-sided")
    print(f"\n(iv) AlphaFold pLDDT Scores:")
    print(f"  TP (n={len(tp_p)}): median={np.median(tp_p):.2f}, mean={tp_p.mean():.2f} ± {tp_p.std():.2f}")
    print(f"  FN (n={len(fn_p)}): median={np.median(fn_p):.2f}, mean={fn_p.mean():.2f} ± {fn_p.std():.2f}")
    print(f"  FP (n={len(fp_p)}): median={np.median(fp_p):.2f}, mean={fp_p.mean():.2f} ± {fp_p.std():.2f}")
    print(f"  TP vs. FN Mann-Whitney U p={p_mwu:.2e}")
    print("==============================================================================")

    # 畫 3-panel 論文級分布圖
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), dpi=300)

    # Panel A: Contiguity
    axes[0].hist(c_pred, bins=15, range=(0, 1), color="#2b6cb0", alpha=0.85, edgecolor="white")
    axes[0].set_title("(A) Spatial Contiguity (8 Å Cutoff)")
    axes[0].set_xlabel("Fraction in Largest Connected Component")
    axes[0].set_ylabel("Number of Proteins")

    # Panel B: Rg scatter
    axes[1].scatter(rg_sub["rg_true"], rg_sub["rg_pred"], alpha=0.7, color="#2f855a", edgecolors="white", s=35)
    lim_max = max(rg_sub["rg_true"].max(), rg_sub["rg_pred"].max()) * 1.05
    axes[1].plot([0, lim_max], [0, lim_max], "k--", lw=1, alpha=0.6)
    axes[1].set_title(f"(B) Pocket Compactness ($r_s$ = {r_sp:.3f})")
    axes[1].set_xlabel("Curated Positive $R_g$ (Å)")
    axes[1].set_ylabel("Predicted Positive $R_g$ (Å)")

    # Panel C: FP distance distribution
    axes[2].hist(np.clip(fp_arr, 0, 30), bins=25, color="#c53030", alpha=0.8, edgecolor="white")
    axes[2].axvline(args.cutoff, color="black", linestyle="--", lw=1.2, label=f"8 Å ({100*n_prox/len(fp_arr):.1f}% proximal)")
    axes[2].set_title("(C) False-Positive Distance to Pocket")
    axes[2].set_xlabel("Distance to Nearest Curated Positive (Å, clipped at 30)")
    axes[2].set_ylabel("Number of False Positives")
    axes[2].legend(frameon=False, fontsize=8)

    plt.tight_layout()
    fig.savefig(outdir / "spatial_convergence_131.png", dpi=300)
    print(f"Saved figure to {outdir / 'spatial_convergence_131.png'}")


if __name__ == "__main__":
    main()
