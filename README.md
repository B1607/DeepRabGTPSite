# DeepRabGTPSite: Sequence-Based Prediction and Annotation Audit of GTP-Binding Residues in Vesicle-Trafficking GTPases Using ProtT5 and Multi-Window CNNs

Wei-En Jhang<sup>1※</sup>, Sin-Siang Wei<sup>1※</sup>, Yu-Han Weng<sup>1†</sup>, Yi-Ting Chung<sup>1†</sup>, Yu-Yen Ou<sup>1,2\*</sup>

<sup>1</sup> Department of Computer Science and Engineering, Yuan Ze University, Chung-Li, 32003, Taiwan\
<sup>2</sup> Master Program in Biomedical Informatics, Yuan Ze University, Chung-Li, 32003, Taiwan\
<sup>\*</sup> Corresponding author: `yien@saturn.yzu.edu.tw`

| [🎇 Abstract](#abstract) | [📃 Dataset](#dataset) | [📊 Results](#results) | [📁 Repository](#repository) | [💾 Requirements](#requirements) | [📚 License](#license) |
| :---: | :---: | :---: | :---: | :---: | :---: |

---

## 🎇 Abstract <a name="abstract"></a>

**DeepRabGTPSite** is a sequence-based predictor of GTP-binding residues that pairs frozen **ProtT5** (`Rostlab/prot_t5_xl_half_uniref50-enc`, 1,024-d) residue embeddings with a deployed **2,048-filter multi-window convolutional neural network** (kernel lengths 4, 6, 8, and 10 over a 15-residue window `w = 7`, 1,000-unit ReLU dense layer, and a single sigmoid output unit; `66,922,449` trainable parameters). Across 131 vesicle-trafficking GTPases clustered at 40% global sequence identity (CD-HIT; 57,294 residues, 2,261 curated positives, 3.95% prevalence), leak-free protein-level 5-fold, 5-seed cross-validation with inner-validation thresholding (`0.4718`) achieved the highest mean AUROC (**0.9915**), MCC (**0.8451**, lowest SD `0.0062`), and accuracy (**0.9881**) among ProtT5 classifiers, significantly outperforming logistic regression (`p < 0.001`) while performing statistically comparably to lightweight nonlinear ProtT5 baselines (`p > 0.11`).

Auditing live UniProtKB records (December 2026) revealed that **96.5%** of GTP-binding labels are computationally propagated and **79.4%** are range-based rather than per-residue structural contacts. Across 130 AlphaFold DB structures, **121/130 (93.1%)** predicted sets converged onto a single 8 Å 3D binding pocket (**79.6%** of false positives within 8 Å), and all three unseen external targets—*Drosophila* Rab7 (`O76742`), human RAB7A (`P51149`), and human RAB27A (`P51159`)—converged onto a single 3D pocket with zero distal false positives.

DeepRabGTPSite provides candidate residue-level GTP-binding annotations from sequence alone to support structural mapping, mutagenesis prioritization, and pocket annotation across Rab and vesicle-trafficking GTPases. Predictions do not separate GTP from GDP binding within the same orthosteric pocket and do not establish functional modulation direction, compound selectivity, or therapeutic efficacy.

![image](figure/workflow.png) 

---

## 📃 Dataset & Provenance Audit <a name="dataset"></a>

Sequences and UniProtKB `BINDING` ("GTP") annotations were retrieved via Ras-superfamily and vesicle-trafficking GO terms (1,086 entries) and clustered with CD-HIT v4.8.1 (`-c 0.4 -n 2 -G 1 -aL 0.0 -aS 0.0`), retaining **131 sequences** totaling **57,294 residues** (2,261 GTP-binding positives, 3.95% prevalence; mean 437.4 aa, median 260.0 aa, range 163–1,500 aa; including multi-domain trafficking GTPases and one viral entry, `Q5UQ27`). Cross-fold BLOSUM62 auditing confirmed a global identity median of **33.77%** (max `48.88%`) and a conserved G-domain local identity median of **40.00%** (max `75.68%`).

### (a) Redundancy Filtering (Table 1a)

| Dataset | Retrieved Sequences | After CD-HIT (Global Identity < 40%) |
| :--- | :---: | :---: |
| Vesicle-Trafficking-Related GTPases | 1,086 | 131 |

### (b) Exploratory Single-Split Partition (Table 1b; Configuration Scan Only)

| Subset | Protein Sequences | GTP-Binding Residues | Non-Binding Residues |
| :--- | :---: | :---: | :---: |
| Training Set | 104 | 1,815 | 44,815 |
| Evaluation Set\* | 27 | 446 | 10,218 |
| **Total** | **131** | **2,261** | **55,033** |

*\*The 104/27 split was used exclusively for the exploratory configuration scan (Table 2; anchor `ProtT5, w = 7, 2,048 filters`: AUROC `0.9951`, Sens `0.9798`, Spec `0.9684`, Acc `0.9689`, MCC `0.7378`, AUPRC `0.8583`). All inferential benchmarks and model comparisons use leak-free protein-level 5-fold, 5-seed cross-validation across all 131 sequences.*

---

## 🧠 Model Architecture
![image](figure/architecture.png)

---

## 📊 Key Results <a name="results"></a>

### 5-Fold, 5-Seed Protein-Level Cross-Validation (Frozen ProtT5, 1,024-d; Table 3a)

| Classifier | Params | Sens. | Spec. | Acc. | MCC (SD) | AUROC (SD) | AUPRC (SD) |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 1,025 | 0.8263 | 0.9898 | 0.9833 | 0.7883 (0.0052) | 0.9859 (0.0006) | 0.8339 (0.0067) |
| Shallow MLP (`w = 0`) | 131,329 | 0.8559 | 0.9934 | 0.9880 | 0.8430 (0.0087) | 0.9895 (0.0007) | 0.8851 (0.0104) |
| Compact MCNN (`64`, `w = 7`) | 1,868,289 | 0.8437 | 0.9934 | 0.9875 | 0.8358 (0.0083) | 0.9902 (0.0016) | 0.8690 (0.0071) |
| **DeepRabGTPSite (`2,048`, `w = 7`)** | **66,922,449** | **0.8653** | **0.9931** | **0.9881** | **0.8451 (0.0062)** | **0.9915 (0.0014)** | **0.8743 (0.0090)** |

### Unified 131-Protein Out-of-Fold (OOF) Comparison (Table 4)

| Method | N | AUROC (95% CI) | AUPRC (95% CI) | MCC (95% CI) | F1 | Rec. | Prec. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| G-box Regex | 131 | — | — | 0.7210 \[0.687, 0.752\] | 0.7248 | 0.6448 | 0.8275 |
| GPSite (ATP, `@0.50`) | 130 | 0.9358 \[0.926, 0.946\] | 0.5356 \[0.510, 0.561\] | 0.5151 \[0.494, 0.536\] | 0.5332 | 0.5165 | 0.5511 |
| bindEmbed21DL (`@0.50`) | 131 | 0.9435 \[0.929, 0.956\] | 0.5662 \[0.536, 0.596\] | 0.5694 \[0.547, 0.589\] | 0.5806 | 0.5215 | 0.6550 |
| Logistic Regression (ProtT5, `@0.3478`) | 131 | 0.9866 \[0.979, 0.992\] | 0.8607 \[0.820, 0.897\] | 0.8070 \[0.780, 0.831\] | 0.8141 | 0.8540 | 0.7777 |
| **DeepRabGTPSite (`2,048`, `@0.4718`)** | **131** | **0.9918 \[0.985, 0.996\]** | **0.8908 \[0.848, 0.930\]** | **0.8507 \[0.820, 0.879\]** | **0.8566** | **0.8691** | **0.8444** |
| Compact MCNN (`64`, `@0.5674`) | 131 | 0.9933 \[0.989, 0.997\] | 0.8878 \[0.844, 0.928\] | 0.8482 \[0.816, 0.878\] | 0.8539 | 0.8403 | 0.8680 |
| DeepRabGTPSite ∪ Regex | 131 | — | — | 0.8410 \[0.812, 0.869\] | 0.8466 | 0.8863 | 0.8104 |
| Shallow MLP (ProtT5, `@0.4148`) | 131 | 0.9913 \[0.985, 0.996\] | 0.9053 \[0.872, 0.935\] | 0.8520 \[0.821, 0.881\] | 0.8578 | 0.8633 | 0.8524 |
| Shallow MLP (ESM-2 3B, `@0.4578`) | 131 | 0.9937 \[0.990, 0.996\] | 0.9042 \[0.864, 0.939\] | 0.8555 \[0.822, 0.886\] | 0.8612 | 0.8629 | 0.8595 |

*Deployed DeepRabGTPSite achieves OOF Accuracy = **0.9885** and Specificity = **0.9934** (`ΔAUPRC = +0.0301`, `ΔMCC = +0.0437` vs. Logistic Regression, `p < 0.001`; `p > 0.11` vs. Shallow MLP and Compact MCNN).*

### Unseen External Case Studies (`@0.4718`)

* ***Drosophila*** **Rab7 (`O76742`)**: Acc `0.9662`, AUROC `0.9936`, AUPRC `0.9626`, MCC `0.8388` (19 TP, 0 FP, `LCC = 1.000`).
* **Human RAB7A (`P51149`, PDB per-residue labels)**: Acc `0.9372`, AUROC `0.9780`, AUPRC `0.8146`, MCC `0.5946` (11 TP, 7/7 site-proximal FPs ≤ 8 Å, `LCC = 1.000`).
* **Human RAB27A (`P51159`)**: Acc `0.9819`, AUROC `1.0000`, AUPRC `1.0000`, MCC `0.8909` (17 TP, 0 FP, `LCC = 1.000`).

---

## 📁 Repository Structure <a name="repository"></a>

```text
DeepRabGTPSite/
├── figure/
│   ├── workflow.png                          # Benchmark & 5-fold CV provenance-audit workflow (Figure 3)
│   └── architecture.png                      # DeepRabGTPSite single-sigmoid ProtT5-MCNN architecture (Figure 2)
├── data/
│   ├── all_131.fasta                         # 131 CD-HIT (<40% global identity) GTPase sequences
│   ├── splits/                               # UniProt accession list & 5-fold, 5-seed split assignments
│   ├── fasta/                                # Exploratory 104/27 single-split FASTA files (Table 1b & Table 2)
│   └── get_ProtTrans.py                      # Frozen ProtT5 embedding extraction
├── dataset/
│   └── get_dataset.py                        # UniProtKB retrieval & label preparation
├── audit/
│   ├── audit_cross_fold_identity.py          # Cross-fold BLOSUM62 global & local identity audit
│   ├── phase1_audit/                         # Live UniProtKB provenance, granularity & Mg2+-only audit tables
│   └── phase3_results_mcnn_full/             # Motif-, granularity- & evidence-stratified recall (Table 5)
├── code/
│   ├── MCNN_npy.py                           # Exploratory single-split MCNN script (Table 2)
│   ├── run_nested_cv_benchmark.py            # Leak-free 5-fold, 5-seed CV & inner-val F1-max thresholding
│   ├── deeprabgtpsite_analysis_toolkit.py    # Paired protein-level cluster bootstrap & OOF metrics
│   ├── phase3_audit_and_regex_eval.py        # Table 5 stratification, G-box regex & 33-site Mg2+ masking
│   ├── phase4_alphafold_spatial_convergence.py # 130-protein AlphaFold 3D pocket convergence (Figure 6)
│   └── infer_case_studies_full_mcnn.py       # 5-fold ensemble inference on O76742, P51149, P51159 (Figure 5)
├── weights/
│   └── deeprabgtpsite_2048_5fold/            # Trained 5-fold DeepRabGTPSite (2,048-filter) model weights
└── outputs/
    ├── oof_scores_full_bs1024/               # Per-residue 5-seed OOF predictions for DeepRabGTPSite
    ├── oof_scores/                           # Per-residue OOF predictions for matched baselines
    └── phase4_spatial_mcnn_full/             # 130-protein 3D pocket convergence outputs
```

---

## 💾 Requirements <a name="requirements"></a>

Tested on **Python 3.12.7** with an NVIDIA GeForce RTX 4060 Ti (16 GB VRAM). *(Confirm `python -c "import tensorflow as tf; print(tf.__version__)"` in your environment so the version matches the manuscript.)*

```bash
h5py==3.15.0
tqdm==4.67.1
numpy==2.3.3
scikit-learn==1.7.2
tensorflow==2.19.0
```

Pre-trained PLM checkpoints are publicly available from their original repositories (`Rostlab/prot_t5_xl_half_uniref50-enc`, `facebook/esm2_t33_650M_UR50D`, `facebook/esm2_t36_3B_UR50D`, and `bert-base`).

---

## 📚 License <a name="license"></a>

Licensed under the Academic Free License version 3.0.
