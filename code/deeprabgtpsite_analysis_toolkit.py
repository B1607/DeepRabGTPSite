#!/usr/bin/env python3
"""
DeepRabGTPSite revision toolkit
================================
Four analyses that need NO new sequences, for the revision of
"DeepRabGTPSite: Protein Language Model Embeddings and Multi-Window
Convolutional Networks for Predicting GTP-Binding Residues".

  pocket       (iv in the revised Figure 3) Do the predicted residues form ONE
               contiguous site in 3D?  Largest connected component at an 8 A
               Cb-Cb cutoff, radius of gyration, distance to the bound
               nucleotide, site-proximal vs distal false positives, and the
               prediction score vs AlphaFold pLDDT relationship.

  motif        Motif-stratified recall (P-loop/G1, Switch I/G2, G3, G4, G5)
               pooled over a prediction file.  Turns the single Drosophila
               Rab7 observation into a result over the whole evaluation set.

  identity     Per-protein performance vs identity to the nearest training
               sequence, from a BLAST tabular file.  The substitute for an
               external test set when no new data can be collected.

  pairedboot   Protein-level cluster bootstrap of the DIFFERENCE between two
               models (dAUPRC, dMCC) with a 95% CI.  Replaces the comparison
               of two overlapping marginal CIs in Table 6.

Dependencies: numpy, scipy, scikit-learn (no Biopython; PDB and mmCIF are
parsed here).  Python 3.9+.

Usage
-----
  python deeprabgtpsite_analysis_toolkit.py pocket \
      --structure AF-O76742-F1-model_v4.pdb \
      --pred      rab7_predictions.csv \
      --ligand-structure 1VG1.pdb --ligand-resname GNP

  python deeprabgtpsite_analysis_toolkit.py motif     --pred eval_predictions.csv
  python deeprabgtpsite_analysis_toolkit.py identity  --blast eval_vs_train.tsv --perprotein perprotein_metrics.csv
  python deeprabgtpsite_analysis_toolkit.py pairedboot --a mlp_scores.csv --b mcnn_scores.csv

Prediction CSV format (one row per residue):
    protein,position,aa,score,label
      position : 1-based index in the sequence AND the author_seq_id in the
                 structure (check this holds for your files)
      score    : predicted probability of the positive class
      label    : 1 = curated GTP-binding residue, 0 = other
"""

import argparse
import csv
import gzip
import re
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, matthews_corrcoef

# --------------------------------------------------------------------------
# structure parsing (PDB and mmCIF, ATOM/HETATM only)
# --------------------------------------------------------------------------

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M",
}


def _open(path):
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path, "r")


def parse_structure(path, chain=None):
    """Return (residues, hetatms).

    residues : dict  resseq -> {'aa', 'atoms': [(name, xyz, bfac)]}
    hetatms  : dict  (resname, resseq) -> [xyz, ...]
    """
    residues, hetatms = {}, defaultdict(list)
    is_cif = path.endswith(".cif") or path.endswith(".cif.gz")

    with _open(path) as fh:
        if is_cif:
            cols, in_loop, rows = [], False, []
            for line in fh:
                s = line.strip()
                if s.startswith("_atom_site."):
                    cols.append(s.split(".", 1)[1]); in_loop = True; continue
                if in_loop:
                    if s.startswith("#") or s == "":
                        in_loop = False; continue
                    rows.append(s.split())
            idx = {c: i for i, c in enumerate(cols)}
            need = ["group_PDB", "label_atom_id", "label_comp_id",
                    "auth_seq_id", "Cartn_x", "Cartn_y", "Cartn_z"]
            if any(n not in idx for n in need):
                sys.exit("mmCIF is missing required _atom_site fields.")
            ch_key = "auth_asym_id" if "auth_asym_id" in idx else None
            bk = "B_iso_or_equiv" if "B_iso_or_equiv" in idx else None
            for r in rows:
                if ch_key and chain and r[idx[ch_key]] != chain:
                    continue
                group, aname = r[idx["group_PDB"]], r[idx["label_atom_id"]].strip('"')
                rname = r[idx["label_comp_id"]]
                try:
                    xyz = np.array([float(r[idx["Cartn_x"]]),
                                    float(r[idx["Cartn_y"]]),
                                    float(r[idx["Cartn_z"]])])
                except ValueError:
                    continue
                bfac = float(r[idx[bk]]) if bk and r[idx[bk]] not in (".", "?") else 0.0
                if group == "ATOM" or rname == "MSE":
                    try:
                        seq = int(r[idx["auth_seq_id"]])
                    except ValueError:
                        continue
                    res = residues.setdefault(seq, {"aa": THREE_TO_ONE.get(rname, "X"),
                                                    "atoms": []})
                    res["atoms"].append((aname, xyz, bfac))
                else:
                    hetatms[(rname, r[idx["auth_seq_id"]])].append(xyz)
        else:
            for line in fh:
                rec = line[:6].strip()
                if rec not in ("ATOM", "HETATM"):
                    continue
                if chain and line[21] != chain:
                    continue
                aname, rname = line[12:16].strip(), line[17:20].strip()
                try:
                    xyz = np.array([float(line[30:38]), float(line[38:46]),
                                    float(line[46:54])])
                    bfac = float(line[60:66]) if line[60:66].strip() else 0.0
                except ValueError:
                    continue
                if rec == "ATOM" or rname == "MSE":
                    try:
                        seq = int(line[22:26])
                    except ValueError:
                        continue
                    res = residues.setdefault(seq, {"aa": THREE_TO_ONE.get(rname, "X"),
                                                    "atoms": []})
                    res["atoms"].append((aname, xyz, bfac))
                else:
                    hetatms[(rname, line[22:26].strip())].append(xyz)
    return residues, hetatms


def repr_atom(res):
    """Cb, or Ca for glycine / when Cb is absent."""
    names = {a[0]: a[1] for a in res["atoms"]}
    return names.get("CB", names.get("CA"))


def mean_plddt(res):
    vals = [a[2] for a in res["atoms"]]
    return float(np.mean(vals)) if vals else float("nan")


# --------------------------------------------------------------------------
# prediction file
# --------------------------------------------------------------------------

def read_pred(path):
    rows = []
    with open(path) as fh:
        for r in csv.DictReader(fh):
            rows.append({
                "protein": r.get("protein", "protein"),
                "position": int(r["position"]),
                "aa": r.get("aa", "X"),
                "score": float(r["score"]),
                "label": int(r["label"]),
            })
    if not rows:
        sys.exit(f"{path} contains no rows.")
    return rows


def call_positives(rows, threshold):
    return {r["position"] for r in rows if r["score"] >= threshold}


# --------------------------------------------------------------------------
# pocket
# --------------------------------------------------------------------------

def largest_component(positions, coords, cutoff):
    """Fraction of `positions` in the largest connected component, plus sizes."""
    pos = [p for p in positions if p in coords]
    if not pos:
        return 0.0, []
    xyz = np.array([coords[p] for p in pos])
    d = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    adj = d <= cutoff
    seen, comps = set(), []
    for i in range(len(pos)):
        if i in seen:
            continue
        stack, comp = [i], []
        seen.add(i)
        while stack:
            k = stack.pop()
            comp.append(pos[k])
            for j in np.nonzero(adj[k])[0]:
                if j not in seen:
                    seen.add(int(j)); stack.append(int(j))
        comps.append(sorted(comp))
    comps.sort(key=len, reverse=True)
    return len(comps[0]) / len(pos), comps


def radius_of_gyration(positions, coords):
    xyz = np.array([coords[p] for p in positions if p in coords])
    if len(xyz) < 2:
        return float("nan")
    return float(np.sqrt(((xyz - xyz.mean(0)) ** 2).sum(1).mean()))


def cmd_pocket(args):
    rows = read_pred(args.pred)
    residues, _ = parse_structure(args.structure, args.chain)
    coords = {p: repr_atom(r) for p, r in residues.items() if repr_atom(r) is not None}

    pred_pos = call_positives(rows, args.threshold)
    true_pos = {r["position"] for r in rows if r["label"] == 1}
    tp, fp, fn = pred_pos & true_pos, pred_pos - true_pos, true_pos - pred_pos

    missing = sorted(pred_pos - set(coords))
    if missing:
        print(f"[warn] {len(missing)} predicted positions absent from the structure "
              f"(numbering offset?): {missing[:10]}")

    frac_pred, comps = largest_component(pred_pos, coords, args.cutoff)
    frac_true, _ = largest_component(true_pos, coords, args.cutoff)

    print("\n=== Spatial organization of the predicted residues ===")
    print(f"  threshold                      {args.threshold}")
    print(f"  TP / FP / FN                   {len(tp)} / {len(fp)} / {len(fn)}")
    print(f"  LCC fraction, predicted @{args.cutoff:g} A  {frac_pred:.3f}  "
          f"(component sizes: {[len(c) for c in comps]})")
    print(f"  LCC fraction, curated   @{args.cutoff:g} A  {frac_true:.3f}")
    print(f"  Rg predicted / curated         {radius_of_gyration(pred_pos, coords):.2f} A"
          f" / {radius_of_gyration(true_pos, coords):.2f} A")

    # false positives: near the curated site, or elsewhere?
    if fp and true_pos:
        tx = np.array([coords[p] for p in true_pos if p in coords])
        near = [p for p in fp if p in coords
                and np.linalg.norm(tx - coords[p], axis=1).min() <= args.cutoff]
        print(f"  site-proximal FP (<= {args.cutoff:g} A)      {len(near)} / {len(fp)}"
              f"  -> distal FP: {sorted(set(fp) - set(near))}")

    # distance of the false negatives to the curated site
    if fn and true_pos:
        for p in sorted(fn):
            if p not in coords:
                continue
            others = np.array([coords[q] for q in true_pos if q in coords and q != p])
            d = np.linalg.norm(others - coords[p], axis=1).min()
            print(f"    FN {p:>4} {residues[p]['aa']}  nearest curated residue {d:5.2f} A"
                  f"   pLDDT {mean_plddt(residues[p]):5.1f}")

    # distance to the bound nucleotide
    if args.ligand_structure:
        lres, lhet = parse_structure(args.ligand_structure, args.ligand_chain)
        keys = [k for k in lhet if k[0] == args.ligand_resname]
        if not keys:
            print(f"[warn] ligand {args.ligand_resname} not found in {args.ligand_structure}; "
                  f"HETATMs present: {sorted({k[0] for k in lhet})}")
        else:
            lig = np.array(lhet[keys[0]])
            lcoords = {p: repr_atom(r) for p, r in lres.items() if repr_atom(r) is not None}
            dd = {p: float(np.linalg.norm(lig - c, axis=1).min())
                  for p, c in lcoords.items()}
            near = [p for p in pred_pos if p in dd and dd[p] <= args.ligand_cutoff]
            vals = [dd[p] for p in pred_pos if p in dd]
            print(f"\n=== Proximity to the bound nucleotide ({args.ligand_resname}) ===")
            print(f"  predicted within {args.ligand_cutoff:g} A   {len(near)} / {len(vals)}"
                  f"  ({100*len(near)/max(len(vals),1):.1f}%)")
            print(f"  mean minimum distance      {np.mean(vals):.2f} A"
                  if vals else "  no overlap in numbering")
            print("  NOTE: holo and model numbering must agree; superpose first if not.")

    # pLDDT
    pl = [(mean_plddt(residues[r["position"]]), r["score"])
          for r in rows if r["position"] in residues]
    pl = [(a, b) for a, b in pl if np.isfinite(a)]
    if pl and max(a for a, _ in pl) <= 100.0:
        rho, p = spearmanr([a for a, _ in pl], [b for _, b in pl])
        print(f"\n=== pLDDT vs prediction score ===\n  Spearman rho = {rho:.3f} (p = {p:.3g})")
        tp_pl = [mean_plddt(residues[p]) for p in tp if p in residues]
        fn_pl = [mean_plddt(residues[p]) for p in fn if p in residues]
        if tp_pl and fn_pl:
            print(f"  mean pLDDT  TP {np.mean(tp_pl):.1f}   FN {np.mean(fn_pl):.1f}")


# --------------------------------------------------------------------------
# motif-stratified recall
# --------------------------------------------------------------------------
# Regexes for the Ras-superfamily G boxes. G2 (the Switch I threonine) has no
# usable consensus, so it is taken as the first T/S in a window after the
# P-loop; check the assignment per protein before reporting.
G_BOXES = [
    ("G1 / P-loop", r"G.{4}GK[ST]"),
    ("G3 / DxxG",   r"[WFY]D[TSVA]AG[QE]"),
    ("G4 / NKxD",   r"[NT]K.D"),
    ("G5 / SAK",    r"[SC]A[KL]"),
]


def annotate_motifs(seq):
    """position (1-based) -> motif name."""
    out = {}
    for name, pat in G_BOXES:
        for m in re.finditer(pat, seq):
            for i in range(m.start(), m.end()):
                out.setdefault(i + 1, name)
    ploop = re.search(G_BOXES[0][1], seq)
    if ploop:
        lo, hi = ploop.end() + 4, min(ploop.end() + 28, len(seq))
        w = seq[lo:hi]
        t = w.find("T")
        if t >= 0:
            out.setdefault(lo + t + 1, "G2 / Switch I T")
    return out


def cmd_motif(args):
    rows = read_pred(args.pred)
    by_prot = defaultdict(list)
    for r in rows:
        by_prot[r["protein"]].append(r)

    tally = defaultdict(lambda: {"n": 0, "hit": 0, "scores": []})
    for prot, rs in by_prot.items():
        rs.sort(key=lambda r: r["position"])
        seq = "".join(r["aa"] for r in rs)
        if len(seq) != max(r["position"] for r in rs):
            print(f"[warn] {prot}: positions are not a contiguous 1..N run; "
                  f"motif offsets may be wrong.")
        motifs = annotate_motifs(seq)
        for r in rs:
            if r["label"] != 1:
                continue
            key = motifs.get(r["position"], "outside annotated G boxes")
            tally[key]["n"] += 1
            tally[key]["hit"] += int(r["score"] >= args.threshold)
            tally[key]["scores"].append(r["score"])

    print(f"\n=== Motif-stratified recall over {len(by_prot)} proteins "
          f"(threshold {args.threshold}) ===")
    print(f"{'motif':<26}{'positives':>10}{'recall':>9}{'mean score':>12}")
    order = [n for n, _ in G_BOXES] + ["G2 / Switch I T", "outside annotated G boxes"]
    for key in sorted(tally, key=lambda k: order.index(k) if k in order else 99):
        t = tally[key]
        print(f"{key:<26}{t['n']:>10}{t['hit']/t['n']:>9.3f}{np.mean(t['scores']):>12.3f}")
    print("\nPaste this as Table 8. A high P-loop/G4 recall next to a low G5 and "
          "Switch I recall is the quantitative form of the motif-memorization caveat.")


# --------------------------------------------------------------------------
# identity stratification
# --------------------------------------------------------------------------

def cmd_identity(args):
    """BLAST tabular (-outfmt 6): query, subject, pident, ... (query = evaluation
    protein, subject = training protein; run blastp against a training-only DB)."""
    best = {}
    with open(args.blast) as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            f = line.split("\t")
            q, s, pid = f[0], f[1], float(f[2])
            if q == s:
                continue
            if pid > best.get(q, (0.0,))[0]:
                best[q] = (pid, s)

    perf = {}
    with open(args.perprotein) as fh:
        for r in csv.DictReader(fh):
            perf[r["protein"]] = float(r[args.metric])

    pairs = [(best[p][0], perf[p], p, best[p][1]) for p in perf if p in best]
    if len(pairs) < 3:
        sys.exit("Fewer than three proteins matched between the two files.")
    pairs.sort()
    x = np.array([p[0] for p in pairs]); y = np.array([p[1] for p in pairs])
    rho, pv = spearmanr(x, y)

    print(f"\n=== {args.metric} vs identity to the nearest training sequence ===")
    print(f"{'protein':<14}{'nearest':<14}{'identity %':>11}{args.metric:>12}")
    for pid, m, prot, sub in pairs:
        print(f"{prot:<14}{sub:<14}{pid:>11.1f}{m:>12.3f}")
    print(f"\n  Spearman rho = {rho:.3f} (p = {pv:.3g}), n = {len(pairs)}")
    for lo, hi in [(0, 40), (40, 60), (60, 80), (80, 101)]:
        sel = y[(x >= lo) & (x < hi)]
        if len(sel):
            print(f"  identity {lo:>3}-{hi:<3}%  n = {len(sel):<3}  "
                  f"mean {args.metric} = {sel.mean():.3f}")
    print("\n  A flat profile argues against homology-driven performance; a declining "
          "one bounds the claim and is still worth reporting.")


# --------------------------------------------------------------------------
# paired protein-level cluster bootstrap
# --------------------------------------------------------------------------

def cmd_pairedboot(args):
    a, b = read_pred(args.a), read_pred(args.b)
    ka = {(r["protein"], r["position"]): r for r in a}
    kb = {(r["protein"], r["position"]): r for r in b}
    keys = sorted(set(ka) & set(kb))
    if not keys:
        sys.exit("The two files share no (protein, position) key.")
    if len(keys) < len(ka):
        print(f"[warn] using the {len(keys)} residues the two files share.")

    by_prot = defaultdict(list)
    for k in keys:
        by_prot[k[0]].append(k)
    prots = sorted(by_prot)

    def stats(sel_keys):
        y = np.array([ka[k]["label"] for k in sel_keys])
        if y.sum() == 0 or y.sum() == len(y):
            return None
        sa = np.array([ka[k]["score"] for k in sel_keys])
        sb = np.array([kb[k]["score"] for k in sel_keys])
        return (average_precision_score(y, sa) - average_precision_score(y, sb),
                matthews_corrcoef(y, sa >= args.threshold_a)
                - matthews_corrcoef(y, sb >= args.threshold_b))

    point = stats(keys)
    rng = np.random.default_rng(args.seed)
    da, dm = [], []
    for _ in range(args.n):
        draw = rng.choice(len(prots), len(prots), replace=True)
        sel = [k for i in draw for k in by_prot[prots[i]]]
        s = stats(sel)
        if s:
            da.append(s[0]); dm.append(s[1])

    print(f"\n=== Paired protein-level cluster bootstrap, {len(da)} replicates ===")
    print(f"  A = {args.a}\n  B = {args.b}\n  {len(prots)} proteins, {len(keys)} residues")
    for name, obs, arr in (("dAUPRC (A - B)", point[0], np.array(da)),
                           ("dMCC   (A - B)", point[1], np.array(dm))):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        pv = 2 * min((arr <= 0).mean(), (arr >= 0).mean())
        print(f"  {name}  {obs:+.4f}   95% CI [{lo:+.4f}, {hi:+.4f}]   "
              f"bootstrap p = {pv:.3f}   {'excludes 0' if lo*hi > 0 else 'includes 0'}")
    print("\n  Report this instead of comparing the two models' separate CIs: two "
          "overlapping marginal CIs do not mean the difference is not significant, "
          "and a difference this small needs the paired statistic either way.")


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("pocket", help="spatial organization of the predictions")
    p.add_argument("--structure", required=True, help="AlphaFold or PDB model (.pdb/.cif)")
    p.add_argument("--pred", required=True)
    p.add_argument("--chain", default=None)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--cutoff", type=float, default=8.0, help="Cb-Cb contact cutoff (A)")
    p.add_argument("--ligand-structure", default=None, help="nucleotide-bound complex")
    p.add_argument("--ligand-chain", default=None)
    p.add_argument("--ligand-resname", default="GNP", help="GTP, GNP, GSP, GDP ...")
    p.add_argument("--ligand-cutoff", type=float, default=4.5)
    p.set_defaults(func=cmd_pocket)

    p = sub.add_parser("motif", help="motif-stratified recall")
    p.add_argument("--pred", required=True)
    p.add_argument("--threshold", type=float, default=0.5)
    p.set_defaults(func=cmd_motif)

    p = sub.add_parser("identity", help="performance vs nearest-training identity")
    p.add_argument("--blast", required=True, help="blastp -outfmt 6 against a training-only DB")
    p.add_argument("--perprotein", required=True, help="csv: protein,<metric>")
    p.add_argument("--metric", default="recall")
    p.set_defaults(func=cmd_identity)

    p = sub.add_parser("pairedboot", help="paired cluster bootstrap of A - B")
    p.add_argument("--a", required=True, help="model A per-residue scores")
    p.add_argument("--b", required=True, help="model B per-residue scores")
    p.add_argument("--threshold-a", type=float, default=0.4148, help="inner-fold threshold, A")
    p.add_argument("--threshold-b", type=float, default=0.5674, help="inner-fold threshold, B")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_pairedboot)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
