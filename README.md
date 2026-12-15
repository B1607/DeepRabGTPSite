# DeepRabGTPSite: Sequence-Based Prediction and Annotation Audit of GTP-Binding Residues in Vesicle-Trafficking GTPases Using ProtT5 and Multi-Window CNNs

Wei-En Jhang&lt;sup&gt;1※&lt;/sup&gt;, Sin-Siang Wei&lt;sup&gt;1※&lt;/sup&gt;, Yu-Han Weng&lt;sup&gt;1†&lt;/sup&gt;, Yi-Ting Chung&lt;sup&gt;1†&lt;/sup&gt;, Yu-Yen Ou&lt;sup&gt;1,2\*&lt;/sup&gt;

&lt;sup&gt;1&lt;/sup&gt; Department of Computer Science and Engineering, Yuan Ze University, Chung-Li, 32003, Taiwan\
&lt;sup&gt;2&lt;/sup&gt; Master Program in Biomedical Informatics, Yuan Ze University, Chung-Li, 32003, Taiwan\
&lt;sup&gt;\*&lt;/sup&gt; Corresponding author: `yien@saturn.yzu.edu.tw`

| [🎇 Abstract](#abstract) | [📃 Dataset](#dataset) | [📊 Results](#results) | [📁 Repository](#repository) | [💾 Requirements](#requirements) | [📚 License](#license) |
| :---: | :---: | :---: | :---: | :---: | :---: |

---

## 🎇 Abstract &lt;a name=&quot;abstract&quot;&gt;&lt;/a&gt;

**DeepRabGTPSite** is a sequence-based predictor of GTP-binding residues that pairs frozen **ProtT5** (`Rostlab/prot_t5_xl_half_uniref50-enc`, 1,024-d) residue embeddings with a deployed **2,048-filter multi-window convolutional neural network** (kernel lengths 4, 6, 8, and 10 over a 15-residue window `w = 7`, 1,000-unit ReLU dense layer, and a single sigmoid output unit; `66,922,449` trainable parameters). Across 131 vesicle-trafficking GTPases clustered at 40% global sequence identity (CD-HIT; 57,294 residues, 2,261 curated positives, 3.95% prevalence), leak-free protein-level 5-fold, 5-seed cross-validation with inner-validation thresholding (`0.4718`) achieved the highest mean AUROC (**0.9915**), MCC (**0.8451**, lowest SD `0.0062`), and accuracy (**0.9881**) among ProtT5 classifiers, significantly outperforming logistic regression (`p < 0.001`) while performing statistically comparably to lightweight nonlinear ProtT5 baselines (`p > 0.11`).

Auditing live UniProtKB records (December 2026) revealed that **96.5%** of GTP-binding labels are computationally propagated and **79.4%** are range-based rather than per-residue structural contacts. Across 130 AlphaFold DB structures, **121/130 (93.1%)** predicted sets converged onto a single 8 Å 3D binding pocket (**79.6%** of false positives within 8 Å), and all three unseen external targets—*Drosophila* Rab7 (`O76742`), human RAB7A (`P51149`), and human RAB27A (`P51159`)—converged onto a single 3D pocket with zero distal false positives.

DeepRabGTPSite provides candidate residue-level GTP-binding annotations from sequence alone to support structural mapping, mutagenesis prioritization, and pocket annotation across Rab and vesicle-trafficking GTPases. Predictions do not separate GTP from GDP binding within the same orthosteric pocket and do not establish functional modulation direction, compound selectivity, or therapeutic efficacy.

![image](figure/workflow.png) 

---

## 📃 Dataset & Provenance Audit &lt;a name=&quot;dataset&quot;&gt;&lt;/a&gt;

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

## 📊 Key Results &lt;a name=&quot;results&quot;&gt;&lt;/a&gt;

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

## 📁 Repository Structure &lt;a name=&quot;repository&quot;&gt;&lt;/a&gt;

```text
DeepRabGTPSite/
├── figure/
│   ├── workflow.png                          # 研究流程與 5-fold 交叉驗證稽核流程圖（Figure 3）
│   └── architecture.png                      # DeepRabGTPSite 單一 Sigmoid 輸出之 ProtT5-MCNN 架構圖（Figure 2）
├── data/
│   ├── all_131.fasta                         # CD-HIT（全域序列相似度 < 40%）過濾後之 131 條 GTPase 序列
│   ├── fasta/                                # 探索性 104/27 單次切分資料夾（train/、test/ 序列與殘基標籤，對應 Table 1b & Table 2）
│   └── get_ProtTrans.py                      # 凍結權重 ProtT5 殘基嵌入特徵抽取腳本
├── dataset/
│   └── get_dataset.py                        # UniProtKB 資料擷取與 GTP 結合位點標籤整理腳本
├── audit/
│   ├── audit_cross_fold_identity.py          # 跨 fold BLOSUM62 全域與局部序列相似度稽核腳本
│   ├── phase1_audit/                         # 即時 UniProtKB 標註來源、顆粒度與 Mg2+ 稽核表
│   │   ├── audit_protein_summary.csv         # 131 個蛋白層級之標註來源與稽核摘要
│   │   └── audit_residue_labels.csv          # 57,294 個殘基層級之證據代碼、區間/單點顆粒度與 Mg2+ 標記
│   └── phase3_results_mcnn_full/             # Table 5 分層召回率與正規表示式評估結果表
│       ├── table5_motif_vs_regex_131.csv     # G1–G5 保守 motif 與 G-box regex 召回率比較（Table 5）
│       ├── evidence_stratified_recall.csv    # 依證據來源（實驗驗證 vs. 計算推論）分層之召回率
│       └── granularity_stratified_recall.csv # 依標註顆粒度（單殘基 vs. 區間）分層之召回率
├── code/
│   ├── import_test.py                        # 套件與執行環境匯入測試腳本
│   ├── MCNN_npy.py                           # 探索性 104/27 單次切分 MCNN 訓練腳本（Table 2）
│   ├── run_nested_cv_benchmark.py            # 無洩漏 5-fold、5-seed 交叉驗證與內層驗證集 F1-max 閾值挑選（Table 3a）
│   ├── deeprabgtpsite_analysis_toolkit.py    # 131 蛋白 OOF 指標計算與配對蛋白層級 cluster bootstrap 統計檢定（Table 4）
│   ├── phase3_audit_and_regex_eval.py        # Table 5 分層評估、G-box regex 與 33 個 Mg2+ 位點遮罩分析
│   ├── phase4_alphafold_spatial_convergence.py # 130 個 AlphaFold DB 結構之 3D 結合口袋收斂分析（Figure 6）
│   └── infer_case_studies_full_mcnn.py       # 3 個未見外部測試目標（O76742、P51149、P51159）之 5-fold 集成推論（Figure 5）
├── LICENSE.txt                               # Academic Free License v3.0 授權條款
└── README.md                                 # 專案說明文件
```

---

## 💾 Requirements &lt;a name=&quot;requirements&quot;&gt;&lt;/a&gt;

Tested on **Python 3.12.7** with an NVIDIA GeForce RTX 4060 Ti (16 GB VRAM).

```bash
h5py==3.15.0
tqdm==4.67.1
numpy==2.3.3
scikit-learn==1.7.2
tensorflow==2.19.0
```

Pre-trained PLM checkpoints are publicly available from their original repositories (`Rostlab/prot_t5_xl_half_uniref50-enc`, `facebook/esm2_t33_650M_UR50D`, `facebook/esm2_t36_3B_UR50D`, and `bert-base`).

---

## 📚 License &lt;a name=&quot;license&quot;&gt;&lt;/a&gt;

Licensed under the Academic Free License version 3.0.
