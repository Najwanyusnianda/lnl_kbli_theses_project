# Product Requirements Document (PRD)
## Robust KBLI Text Classification with Learning from Noisy Labels (LNL)
### Tesis Magister Kecerdasan Buatan — Universitas Syiah Kuala

---

> **Versi:** 1.0  
> **Tanggal:** Mei 2026  
> **Scope:** Implementasi Eksperimen Arsitektur & Pelatihan Model (Bab III)  
> **Runtime Target:** Kaggle Notebooks (NVIDIA Tesla P100/T4 · 16GB VRAM)  
> **Environment Lokal:** Persiapan data, manajemen script, analisis hasil

---

## 1. RINGKASAN PROYEK

### 1.1 Latar Belakang

Penelitian ini mengembangkan kerangka kerja klasifikasi teks pendek yang **robust terhadap label noise** untuk memetakan deskripsi tekstual aktivitas ekonomi Sakernas ke kode KBLI 2020 5-digit (1.789 kelas). Tantangan utama adalah: (1) skala kelas ekstrem, (2) imbalance rasio 45.705:1, dan (3) ambiguitas semantik antar-kelas.

### 1.2 Hipotesis Penelitian

Integrasi **Co-Teaching dual-network** dengan **soft label berbasis prototipe KBLI** akan menghasilkan performa lebih baik dibanding metode baseline standar dan LNL tanpa pengetahuan domain.

### 1.3 Output Utama Proyek

| Output | Deskripsi |
|--------|-----------|
| Pipeline preprocessing | Script untuk Sakernas raw → clean dataset |
| Noise analysis | Profil tipologi noise + peta transisi |
| Domain knowledge | Vektor prototipe KBLI + distribusi soft label |
| Model terlatih | Checkpoint 3 konfigurasi model eksperimen |
| Laporan evaluasi | Hasil Macro-F1, Akurasi, Top-k per level hierarki |

---

## 2. ARSITEKTUR SISTEM & PEMBAGIAN TANGGUNG JAWAB

### 2.1 Arsitektur Dua-Lapisan (Lokal + Kaggle)

```
┌─────────────────────────────────────────────────────────────────┐
│  LOCAL MACHINE (Persiapan & Manajemen)                          │
│                                                                  │
│  ┌──────────────┐  ┌──────────────┐  ┌───────────────────────┐ │
│  │  Data Prep   │  │  Config Mgmt │  │  Result Analysis      │ │
│  │  Notebook    │  │  YAML/JSON   │  │  Aggregation          │ │
│  └──────┬───────┘  └──────┬───────┘  └──────────┬────────────┘ │
└─────────┼─────────────────┼────────────────────────┼────────────┘
          │                 │                          │
          ▼                 ▼                          ▲
┌─────────────────────────────────────────────────────────────────┐
│  KAGGLE (Eksekusi Komputasi Intensif)                           │
│                                                                  │
│  [EXP-01]       [EXP-02]       [EXP-03]       [EXP-04]        │
│  Noise Analysis │ Domain Know. │ Baseline Std  │ LNL Baseline  │
│  (standalone)   │ (standalone) │ (standalone)  │ (standalone)  │
│                 │              │               │               │
│  [EXP-05]       [EXP-06]       [EXP-07]                       │
│  Proposed Model │ Augmentation │ Evaluation    │               │
│  (standalone)   │ Variants     │ (standalone)  │               │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 Prinsip Desain

- **Setiap script Kaggle bersifat INDEPENDENT** — tidak ada dependency runtime antar notebook
- Data intermediate di-share melalui **Kaggle Datasets** (di-upload sekali, di-reference semua experiment)
- Konfigurasi hyperparameter di-hardcode dalam setiap script (tidak ada external config file)
- Setiap notebook menghasilkan **output artifacts** yang tersimpan di Kaggle output

---

## 3. STRUKTUR DIREKTORI PROYEK

```
kbli-lnl-classification/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/                              # DATA (LOKAL — tidak di-commit ke git)
│   ├── raw/
│   │   ├── sakernas_2023.csv
│   │   ├── sakernas_2024.csv
│   │   └── kbli_codebook_final.csv    # Codebook KBLI 2020
│   ├── processed/
│   │   ├── train_preliminary_500c_100s.csv   # Sudah ada
│   │   ├── val_preliminary_500c_100s.csv     # Sudah ada
│   │   ├── test_preliminary_500c_100s.csv    # Sudah ada
│   │   ├── train_full.csv             # Hasil preprocessing lengkap
│   │   ├── val_full.csv
│   │   └── test_gold.csv              # Test set yang sudah dikurasi manual
│   └── domain_knowledge/
│       ├── kbli_hierarchy.json        # Struktur hierarki 5 level KBLI
│       ├── kbli_enriched.json         # KBLI setelah pengayaan
│       └── prototype_vectors.npy      # Prototipe per kelas (output EXP-02)
│
├── notebooks/                         # LOKAL — Eksplorasi & Persiapan
│   ├── 00_eda_sakernas.ipynb          # EDA dataset Sakernas
│   ├── 01_preprocessing_pipeline.ipynb
│   ├── 02_kbli_hierarchy_extraction.ipynb
│   └── 99_result_aggregation.ipynb    # Agregasi hasil dari semua eksperimen
│
├── kaggle_experiments/                # KAGGLE SCRIPTS — masing-masing independent
│   ├── exp01_noise_analysis/
│   │   └── exp01_noise_analysis.ipynb
│   ├── exp02_domain_knowledge/
│   │   └── exp02_domain_knowledge_construction.ipynb
│   ├── exp03_baseline_standard/
│   │   └── exp03_baseline_standard.ipynb
│   ├── exp04_lnl_baseline/
│   │   └── exp04_lnl_coteaching_baseline.ipynb
│   ├── exp05_proposed_model/
│   │   └── exp05_proposed_kbli_soft_label.ipynb
│   ├── exp06_augmentation_variants/
│   │   └── exp06_augmentation_matrix.ipynb
│   └── exp07_evaluation/
│       └── exp07_hierarchical_evaluation.ipynb
│
├── src/                               # SOURCE CODE (untuk referensi & dokumentasi)
│   ├── data/
│   │   ├── preprocessing.py
│   │   └── dataset.py
│   ├── models/
│   │   ├── indobert_classifier.py
│   │   ├── dual_network.py
│   │   └── loss_functions.py
│   ├── noise_analysis/
│   │   ├── semantic_consistency.py
│   │   └── model_consensus.py
│   ├── domain_knowledge/
│   │   ├── kbli_enrichment.py
│   │   ├── prototype_construction.py
│   │   └── soft_label_builder.py
│   └── evaluation/
│       ├── metrics.py
│       └── hierarchical_eval.py
│
├── configs/
│   ├── hyperparameters.yaml           # Referensi konfigurasi
│   └── experiment_matrix.yaml         # Matriks eksperimen
│
└── results/                           # Hasil didownload dari Kaggle
    ├── exp01_noise_profile/
    ├── exp02_prototypes/
    ├── exp03_baseline/
    ├── exp04_lnl_baseline/
    ├── exp05_proposed/
    ├── exp06_augmentation/
    └── exp07_evaluation/
```

---

## 4. SPESIFIKASI DATA

### 4.1 Dataset yang Tersedia (Preliminary)

| File | Deskripsi |
|------|-----------|
| `train_preliminary_500c_100s.csv` | 500 kelas × maks 100 sampel (training) |
| `val_preliminary_500c_100s.csv` | Validation set subset yang sama |
| `test_preliminary_500c_100s.csv` | Test set subset yang sama |
| `kbli_codebook_final.csv` | Codebook KBLI 2020 (kode, judul, deskripsi) |

### 4.2 Schema Data

**Dataset Sakernas (input model):**
```
teks_gabungan  : str   → "[R13A].[R13B].[R13C]" (setelah preprocessing)
kode_kbli      : str   → 5-digit KBLI code (target label)
```

**KBLI Codebook (domain knowledge):**
```
kode           : str   → kode KBLI (1-5 digit)
level          : int   → 1=Kategori, 2=Golongan Pokok, 3=Golongan,
                         4=Subgolongan, 5=Kelompok
judul          : str   → judul resmi
deskripsi      : str   → deskripsi naratif
parent_kode    : str   → kode parent untuk hierarki
```

### 4.3 Kaggle Dataset Strategy

```
Kaggle Dataset: "kbli-lnl-data" (di-upload sekali)
├── processed/
│   ├── train_preliminary_500c_100s.csv
│   ├── val_preliminary_500c_100s.csv
│   ├── test_preliminary_500c_100s.csv
│   └── kbli_codebook_final.csv
└── domain_knowledge/          (diisi setelah EXP-02 selesai)
    ├── kbli_enriched.json
    └── prototype_vectors.npy
```

---

## 5. SPESIFIKASI EKSPERIMEN KAGGLE

---

### EXP-01: Analisis Karakteristik dan Pola Noise

**File:** `kaggle_experiments/exp01_noise_analysis/exp01_noise_analysis.ipynb`

**Tujuan:** Menghasilkan profil tipologi noise, peta transisi, dan ukuran reliabilitas.

**Input:**
- `train_preliminary_500c_100s.csv`
- `kbli_codebook_final.csv`

**Output Artifacts:**
```
/kaggle/working/
├── noise_profile.csv           → label per sampel: {Clean, Factual Noise, Ambiguous Noise}
├── semantic_margin_scores.npy  → nilai margin similarity tiap sampel
├── gmm_loss_scores.npy         → nilai loss rata-rata dari 2 model
├── noise_transition_matrix.csv → peta transisi Factual Noise
├── kl_divergence_scores.npy    → skor KL Divergence antar model
└── noise_analysis_report.json  → statistik ringkasan
```

**Struktur Notebook (Sections):**

```
[SECTION 1] SETUP & IMPORTS
- Install: sentence-transformers, scikit-learn, torch, transformers
- Import: pandas, numpy, torch, sentence_transformers, sklearn

[SECTION 2] LOAD DATA
- Load train CSV + KBLI codebook
- Validasi kolom: teks_gabungan, kode_kbli

[SECTION 3] ANALISIS KONSISTENSI SEMANTIK (Sub-bab 3.3.1)
- Load model: BAAI/bge-m3
- Encode semua deskripsi KBLI → codebook vectors C
- Encode semua sampel training → sample vectors x_i
- Hitung cosine similarity matrix (samples × classes)
- Hitung margin: Δ_i = sim_top1(x_i, C) - sim_top2(x_i, C)
- Tetapkan threshold adaptif: persentil ke-25 dari distribusi Δ
- Klasifikasi: Δ_i < threshold → AMBIGU, else → TEGAS

[SECTION 4] ANALISIS KONSENSUS MODEL (Sub-bab 3.3.2)
- Load IndoBERT: indobenchmark/indobert-base-p1
- Latih Model A (seed=42) dan Model B (seed=123) secara independen
  - Epoch: 3 (minimal untuk estimasi loss)
  - Batch: 32, LR: 2e-5
- Hitung loss per sampel dari kedua model
- Hitung: l̄_i = (1/2) * (l_i^A + l_i^B)
- Fit GMM 2-komponen pada distribusi l̄_i
- Klasifikasi: p(clean | l̄_i) > 0.5 → Kandidat Bersih
- Hitung Symmetric KL Divergence antar output kedua model

[SECTION 5] ATURAN KEPUTUSAN KATEGORISASI (Sub-bab 3.3.3)
- Matriks:
  | Margin Tinggi + Kandidat Bersih  → Data Bersih
  | Margin Tinggi + Kandidat Noise   → Factual Noise
  | Margin Rendah + Kandidat Bersih  → Ambiguous-but-Consistent
  | Margin Rendah + Kandidat Noise   → Ambiguous-and-Suspect
- Simpan kolom kategori ke noise_profile.csv

[SECTION 6] KONSTRUKSI PETA TRANSISI NOISE
- Filter sampel Factual Noise
- Crossref: kode_asli vs kode_prediksi_konsensus
- Buat confusion-like transition matrix

[SECTION 7] STATISTIK & SIMPAN OUTPUT
- Print distribusi kategori noise
- Simpan semua output ke /kaggle/working/
- Simpan noise_analysis_report.json
```

**Konfigurasi Tetap:**
```python
CONFIG = {
    "embedding_model": "BAAI/bge-m3",
    "indobert_model": "indobenchmark/indobert-base-p1",
    "ambiguity_threshold_percentile": 25,
    "gmm_clean_threshold": 0.5,
    "seed_a": 42,
    "seed_b": 123,
    "warmup_epochs": 3,
    "batch_size": 32,
    "lr": 2e-5,
    "max_seq_len": 128,
}
```

---

### EXP-02: Konstruksi Pengetahuan Domain

**File:** `kaggle_experiments/exp02_domain_knowledge/exp02_domain_knowledge_construction.ipynb`

**Tujuan:** Membangun vektor prototipe per kelas KBLI dan distribusi soft label.

**Input:**
- `kbli_codebook_final.csv`

**Output Artifacts:**
```
/kaggle/working/
├── kbli_enriched.json          → KBLI dengan teks yang diperkaya
├── prototype_matrix.npy        → shape: (N_classes, embedding_dim)
├── prototype_labels.json       → mapping index → kode_kbli
└── soft_label_temperature.json → nilai temperature parameter τ
```

**Struktur Notebook (Sections):**

```
[SECTION 1] SETUP & IMPORTS

[SECTION 2] LOAD & PARSING HIERARKI KBLI
- Load kbli_codebook_final.csv
- Bangun struktur hierarki: kode → {judul, deskripsi, parent, level}
- Filter: hanya kode level-5 (5-digit) sebagai target kelas

[SECTION 3] PENGAYAAN REPRESENTASI LABEL (Sub-bab 3.4.2)
- Jalur 1 — Pengayaan Korpus:
  Gabungkan: [judul_level5] + [deskripsi_level5] +
             [judul_parent_L4] + [judul_parent_L3] +
             [kategori_L1]
  → teks_enriched_corpus per kelas
  
- Jalur 2 — Pengayaan LLM (Claude API / Gemini):
  Prompt template:
  """
  Kode KBLI: {kode}
  Judul: {judul}
  Deskripsi resmi: {deskripsi}
  Konteks hierarki: {parent_context}
  
  Berikan 5 contoh kalimat deskripsi pekerjaan yang termasuk 
  dalam kode KBLI ini, dalam bahasa Indonesia sehari-hari.
  """
  → teks_enriched_llm per kelas
  
- Gabungkan Jalur 1 dan Jalur 2 → teks_enriched_final

[SECTION 4] KONSTRUKSI VEKTOR PROTOTIPE (Sub-bab 3.4.3)
- Load model: BAAI/bge-m3
- Encode teks_enriched_final per kelas → prototype_vectors
- Shape output: (N_kelas_level5, 768)
- Normalisasi L2 setiap vektor prototipe

[SECTION 5] KONSTRUKSI DISTRIBUSI SOFT LABEL (Sub-bab 3.4.4)
- Untuk setiap sampel x_i (training set):
  1. Encode x_i → vektor dokumen
  2. Hitung cosine similarity dengan semua prototype: sim_i ∈ ℝ^{N_kelas}
  3. Temperature-scaled softmax: y_soft_i = softmax(sim_i / τ)
- Pilih τ optimal via grid search: τ ∈ [0.05, 0.1, 0.3, 0.5, 1.0]
  Kriteria: distribusi tidak terlalu tajam, tidak terlalu datar
  (entropy target: 2-5 bits dari distribusi rata-rata)

[SECTION 6] VALIDASI
- Sample 10 kelas, tampilkan top-5 kelas berdasarkan soft label
- Verifikasi konsistensi hierarki (kelas parent harus dekat secara semantik)

[SECTION 7] SIMPAN OUTPUT
```

**Konfigurasi Tetap:**
```python
CONFIG = {
    "embedding_model": "BAAI/bge-m3",
    "temperature_tau": 0.1,          # akan dicari via grid search
    "temperature_grid": [0.05, 0.1, 0.3, 0.5, 1.0],
    "normalize_prototypes": True,
    "llm_examples_per_class": 5,     # dari pengayaan LLM
    "batch_size_encoding": 64,
}
```

---

### EXP-03: Baseline Standar (IndoBERT Fine-tuning Standar)

**File:** `kaggle_experiments/exp03_baseline_standard/exp03_baseline_standard.ipynb`

**Tujuan:** Menentukan batas bawah performa (lower bound) tanpa mekanisme robust.

**Input:**
- `train_preliminary_500c_100s.csv`
- `val_preliminary_500c_100s.csv`
- `test_preliminary_500c_100s.csv`

**Output Artifacts:**
```
/kaggle/working/
├── baseline_std_checkpoint/        → model checkpoint terbaik
├── baseline_std_train_log.csv      → loss & val_macro_f1 per epoch
├── baseline_std_predictions.csv    → prediksi pada test set
└── baseline_std_results.json       → macro_f1, accuracy, top3, top5
```

**Struktur Notebook (Sections):**

```
[SECTION 1] SETUP & INSTALL
pip install transformers torch scikit-learn

[SECTION 2] KONFIGURASI (semua di satu cell)
CONFIG = {
    "model_name": "indobenchmark/indobert-base-p1",
    "num_classes": None,             # diisi otomatis dari data
    "lr_backbone": 2e-5,
    "lr_head": 1e-2,
    "batch_size": 32,
    "max_seq_len": 128,
    "epochs": 10,
    "warmup_steps": 100,
    "weight_decay": 1e-2,
    "dropout": 0.1,
    "seed": 42,
    "save_path": "/kaggle/working/baseline_std_checkpoint",
}

[SECTION 3] DATA LOADING & DATASET CLASS
- Load CSV, encode label → integer
- Implementasi KBLIDataset (torch Dataset)
- DataLoader: train/val/test

[SECTION 4] MODEL DEFINITION
class IndoBERTClassifier(nn.Module):
    - backbone: AutoModel (IndoBERT)
    - dropout: nn.Dropout(p=0.1)
    - classifier: nn.Linear(768, num_classes)
    - forward(): return logits

[SECTION 5] TRAINING LOOP
- Optimizer: AdamW, differential LR (backbone vs head)
- Scheduler: linear warmup
- Loss: CrossEntropy
- Tracking: train_loss, val_macro_f1 per epoch
- Early stopping: patience=3 based on val_macro_f1
- Save best checkpoint

[SECTION 6] EVALUATION ON TEST SET
- Load best checkpoint
- Compute: Macro-F1, Accuracy, Top-3 Acc, Top-5 Acc
- Compute per-level hierarki (project 5-digit predictions)

[SECTION 7] SIMPAN SEMUA OUTPUT
```

**Konfigurasi Tetap:**
```python
# Sesuai Tabel 3.8 thesis
lr_backbone = 2e-5
lr_head     = 1e-2
batch_size  = 32
max_seq_len = 128
weight_decay= 1e-2
dropout     = 0.1
epochs      = 10    # Full training (bukan warmup)
```

---

### EXP-04: LNL Baseline (Co-Teaching tanpa Domain Knowledge)

**File:** `kaggle_experiments/exp04_lnl_baseline/exp04_lnl_coteaching_baseline.ipynb`

**Tujuan:** Mengisolasi dampak seleksi sampel Co-Teaching, tanpa integrasi pengetahuan domain.

**Input:**
- `train_preliminary_500c_100s.csv`
- `val_preliminary_500c_100s.csv`
- `test_preliminary_500c_100s.csv`
- `noise_profile.csv` (output EXP-01) — untuk estimasi noise rate `τ_noise`

**Output Artifacts:**
```
/kaggle/working/
├── lnl_baseline_checkpoint_A/      → checkpoint Network A
├── lnl_baseline_checkpoint_B/      → checkpoint Network B
├── lnl_baseline_train_log.csv
├── lnl_baseline_predictions.csv
└── lnl_baseline_results.json
```

**Struktur Notebook (Sections):**

```
[SECTION 1] SETUP & KONFIGURASI
CONFIG = {
    ...hyperparameter sama dengan EXP-03...
    "epoch_warmup": 2,               # Sesuai Tabel 3.8
    "noise_rate": 0.XX,              # Diisi dari hasil EXP-01
    "seed_A": 42,
    "seed_B": 123,
}

[SECTION 2] DATA LOADING

[SECTION 3] DUAL NETWORK DEFINITION
- Network A & B: IndoBERTClassifier (inisialisasi berbeda via seed)

[SECTION 4] TAHAP 1 — WARM-UP (Sub-bab 3.5.2)
- Train Network A dan B secara INDEPENDEN (tanpa co-teaching)
- Loss: CrossEntropy standar pada SELURUH data training
- Durasi: epoch_warmup (2 epoch)

[SECTION 5] TAHAP 2 — CO-TEACHING TRAINING (Sub-bab 3.5.3, Komponen 1 only)
Untuk setiap epoch t:
  # Network A selects clean samples for B
  loss_A = CrossEntropy(Network_A, all_train_samples)
  sorted_A = argsort(loss_A)
  clean_set_A = sorted_A[:int(len * (1 - noise_rate))]   # top d% loss terendah
  
  # Network B selects clean samples for A
  loss_B = CrossEntropy(Network_B, all_train_samples)
  sorted_B = argsort(loss_B)
  clean_set_B = sorted_B[:int(len * (1 - noise_rate))]
  
  # Cross-update (Co-teaching):
  # A diupdate dengan clean_set dari B
  update_network(Network_A, clean_set_B, loss=CrossEntropy)
  # B diupdate dengan clean_set dari A
  update_network(Network_B, clean_set_A, loss=CrossEntropy)
  
  # Evaluasi: rata-rata prediksi A dan B pada val set

[SECTION 6] INFERENCE & EVALUATION
- Ensemble prediksi A + B (average softmax)
- Compute semua metrik

[SECTION 7] SIMPAN OUTPUT
```

---

### EXP-05: Model yang Diusulkan (Co-Teaching + KBLI Domain Knowledge)

**File:** `kaggle_experiments/exp05_proposed_model/exp05_proposed_kbli_soft_label.ipynb`

**Tujuan:** Validasi kontribusi integrasi pengetahuan domain KBLI.

**Input:**
- `train_preliminary_500c_100s.csv`
- `val_preliminary_500c_100s.csv`
- `test_preliminary_500c_100s.csv`
- `prototype_matrix.npy` (output EXP-02)
- `prototype_labels.json` (output EXP-02)
- `noise_profile.csv` (output EXP-01)

**Output Artifacts:**
```
/kaggle/working/
├── proposed_checkpoint_A/
├── proposed_checkpoint_B/
├── proposed_train_log.csv
├── proposed_predictions.csv
└── proposed_results.json
```

**Struktur Notebook (Sections):**

```
[SECTION 1] SETUP & KONFIGURASI
CONFIG = {
    ...hyperparameter sama...
    "alpha": 0.3,                    # Sesuai Tabel 3.8 (bobot loss)
    "temperature_tau": 0.1,          # Dari EXP-02
    "epoch_warmup": 2,
    "noise_rate": 0.XX,              # Dari EXP-01
    "prototype_path": "/kaggle/input/kbli-lnl-data/prototype_matrix.npy",
}

[SECTION 2] LOAD PROTOTYPE & SOFT LABEL BUILDER
- Load prototype_matrix.npy
- Implementasi build_soft_label(sample_embedding, prototypes, tau):
    sim = cosine_similarity(sample_embedding, prototypes)  # (N_kelas,)
    soft = softmax(sim / tau)
    return soft  # distribusi y_soft

[SECTION 3] DATA LOADING

[SECTION 4] DUAL NETWORK DEFINITION (sama dengan EXP-04)

[SECTION 5] TAHAP 1 — WARM-UP (sama dengan EXP-04)

[SECTION 6] TAHAP 2 — ROBUST TRAINING (Full 3 Komponen)

  ## Komponen 1: Seleksi Sampel (Co-Teaching)
  (sama dengan EXP-04)
  → Menghasilkan: clean_set_A, clean_set_B, noisy_set_A, noisy_set_B

  ## Komponen 2: Koreksi Label (LDL dengan KBLI Prototypes)
  Untuk setiap sampel dalam noisy_set:
    x_emb = embedding_model.encode(x_text)
    y_soft = build_soft_label(x_emb, prototype_matrix, tau)
    # y_soft = distribusi soft label berbasis domain KBLI

  ## Komponen 3: Robust Loss Function
  # Pada clean set → CrossEntropy dengan hard label
  L_CE = CrossEntropyLoss(Network(clean_set), y_hard)
  
  # Pada noisy/hard set → KL Divergence dengan soft label KBLI
  L_KL = KLDivergenceLoss(Network(noisy_set), y_soft)
  
  # Total loss (Persamaan 3.3)
  L_total = alpha * L_CE + (1 - alpha) * L_KL
  
  update_network(Network_A, L_total_from_B_selection)
  update_network(Network_B, L_total_from_A_selection)

[SECTION 7] INFERENCE & EVALUATION

[SECTION 8] ANALISIS ABLATION (opsional)
- Training log: proporsi clean vs noisy set per epoch
- Distribusi soft label untuk sampel Ambiguous Noise

[SECTION 9] SIMPAN OUTPUT
```

**Implementasi Kritis — Robust Loss:**
```python
def robust_loss(logits, y_hard, y_soft, alpha=0.3):
    """
    logits: (B, N_classes) — output model
    y_hard: (B,) — integer labels untuk clean set
    y_soft: (B, N_classes) — soft label dari prototipe KBLI
    alpha: bobot CE loss
    """
    # CE Loss untuk clean samples
    ce_loss = F.cross_entropy(logits, y_hard)
    
    # KL Loss untuk noisy samples
    log_prob = F.log_softmax(logits, dim=-1)
    kl_loss = F.kl_div(log_prob, y_soft, reduction='batchmean')
    
    return alpha * ce_loss + (1 - alpha) * kl_loss
```

---

### EXP-06: Skenario Augmentasi Data

**File:** `kaggle_experiments/exp06_augmentation_variants/exp06_augmentation_matrix.ipynb`

**Tujuan:** Mengevaluasi kontribusi augmentasi data secara independen dan sinergis dengan arsitektur robust.

**Input:**
- Semua input dari EXP-03 s.d. EXP-05
- Dataset yang telah di-augmentasi

**Skenario Eksperimen (Matriks 3×2):**

| Kode | Arsitektur | Augmentasi | Tujuan |
|------|-----------|------------|--------|
| E03-NoAug | Baseline Std | ✗ | Sudah di EXP-03 |
| E03-Aug | Baseline Std | ✓ | Augmentasi saja |
| E04-NoAug | LNL Baseline | ✗ | Sudah di EXP-04 |
| E04-Aug | LNL Baseline | ✓ | Robust + Aug |
| E05-NoAug | Proposed | ✗ | Sudah di EXP-05 |
| E05-Aug | Proposed | ✓ | Full: Robust + Domain + Aug |

**Teknik Augmentasi yang Diimplementasikan:**
```python
AUGMENTATION_METHODS = [
    "synonym_replacement",  # Sinonim Bahasa Indonesia (IndoNLU vocab)
    "random_swap",          # Acak posisi kata
    "back_translation",     # Indonesia → English → Indonesia
    "random_deletion",      # Hapus kata acak (p=0.1)
]
# Hanya 1-2 teknik terbaik yang digunakan (ditentukan via val set)
```

**Output:**
```
/kaggle/working/
├── aug_results_matrix.csv          → semua hasil dalam satu tabel
└── aug_impact_analysis.json        → analisis dampak augmentasi
```

---

### EXP-07: Evaluasi Komprehensif & Analisis Hierarki

**File:** `kaggle_experiments/exp07_evaluation/exp07_hierarchical_evaluation.ipynb`

**Tujuan:** Evaluasi akhir semua model + analisis hierarki + analisis error pattern.

**Input:**
- Semua file `*_predictions.csv` dari EXP-03, 04, 05, 06
- `test_preliminary_500c_100s.csv`
- `kbli_codebook_final.csv` (untuk proyeksi hierarki)

**Output Artifacts:**
```
/kaggle/working/
├── final_comparison_table.csv      → Tabel perbandingan semua model
├── hierarchical_results.csv        → Hasil per level L1-L5
├── error_analysis.csv              → Kategorisasi kesalahan
└── final_report.json               → Ringkasan semua metrik
```

**Struktur Notebook (Sections):**

```
[SECTION 1] LOAD SEMUA PREDIKSI

[SECTION 2] METRIK EVALUASI UTAMA (Sub-bab 3.6.3)
Untuk setiap model:
  - Macro-F1 (metrik utama)
  - Accuracy keseluruhan
  - Top-3 Accuracy
  - Top-5 Accuracy

[SECTION 3] EVALUASI HIERARKI (Sub-bab 3.6.4)
Proyeksikan prediksi 5-digit ke level yang lebih tinggi:
  L5: kode 5-digit (target asli)
  L4: kode[:4] → Subgolongan
  L3: kode[:3] → Golongan
  L2: kode[:2] → Golongan Pokok
  L1: kategori huruf (lookup dari hierarki)

Hitung Macro-F1 dan Accuracy per level untuk setiap model.

[SECTION 4] ANALISIS POLA KESALAHAN (Sub-bab 3.6.4)
Klasifikasikan kesalahan model terbaik:
  - Kesalahan lintas sektor: salah pada Level 1 (fundamental)
  - Kesalahan batas hierarki: benar L4, salah L5 (ambiguitas spesifik)
  - Buat confusion analysis untuk top-20 pasangan kelas yang sering salah

[SECTION 5] VISUALISASI
- Bar chart: Macro-F1 semua model
- Line chart: F1 per level hierarki (L1→L5)
- Heatmap: pola kesalahan top-N kelas

[SECTION 6] RINGKASAN & SIMPAN
```

**Fungsi Proyeksi Hierarki:**
```python
def project_to_level(kode_5digit, level, kbli_hierarchy):
    """
    level=5: return kode apa adanya
    level=4: return kode[:4]
    level=3: return kode[:3]
    level=2: return kode[:2]
    level=1: lookup kategori huruf dari hierarchy dict
    """
```

---

## 6. KONFIGURASI HYPERPARAMETER GLOBAL

Sesuai Tabel 3.8 Thesis (berlaku untuk semua eksperimen, kecuali disebutkan lain):

```yaml
# configs/hyperparameters.yaml
model:
  backbone: "indobenchmark/indobert-base-p1"
  embedding_model: "BAAI/bge-m3"
  max_seq_len: 128
  dropout: 0.1

training:
  lr_backbone: 2.0e-5
  lr_head: 1.0e-2
  batch_size: 32
  weight_decay: 1.0e-2
  epoch_warmup: 2
  epochs_total: 10
  early_stopping_patience: 3

co_teaching:
  seed_A: 42
  seed_B: 123

loss:
  alpha: 0.3                  # Bobot CE loss (Persamaan 3.3)
  temperature_tau: 0.1        # Temperature scaling soft label

evaluation:
  metrics: [macro_f1, accuracy, top3_accuracy, top5_accuracy]
  hierarchy_levels: [1, 2, 3, 4, 5]
```

---

## 7. MATRIKS EKSPERIMEN

```yaml
# configs/experiment_matrix.yaml
experiments:
  - id: EXP-01
    name: "Noise Analysis"
    kaggle_notebook: "exp01_noise_analysis.ipynb"
    dependencies: []
    outputs: ["noise_profile.csv", "prototype_vectors.npy(indirect)"]
    runtime_estimate: "2-3 jam"
    gpu_required: true

  - id: EXP-02
    name: "Domain Knowledge Construction"
    kaggle_notebook: "exp02_domain_knowledge_construction.ipynb"
    dependencies: []
    outputs: ["prototype_matrix.npy", "kbli_enriched.json"]
    runtime_estimate: "1-2 jam"
    gpu_required: true

  - id: EXP-03
    name: "Baseline Standard"
    kaggle_notebook: "exp03_baseline_standard.ipynb"
    dependencies: []
    outputs: ["baseline_std_predictions.csv", "baseline_std_results.json"]
    runtime_estimate: "3-4 jam"
    gpu_required: true

  - id: EXP-04
    name: "LNL Baseline (Co-Teaching)"
    kaggle_notebook: "exp04_lnl_coteaching_baseline.ipynb"
    dependencies: ["EXP-01"]           # butuh noise_rate dari EXP-01
    outputs: ["lnl_baseline_predictions.csv"]
    runtime_estimate: "5-7 jam"
    gpu_required: true

  - id: EXP-05
    name: "Proposed Model"
    kaggle_notebook: "exp05_proposed_kbli_soft_label.ipynb"
    dependencies: ["EXP-01", "EXP-02"] # butuh noise_rate + prototypes
    outputs: ["proposed_predictions.csv"]
    runtime_estimate: "6-8 jam"
    gpu_required: true

  - id: EXP-06
    name: "Augmentation Variants"
    kaggle_notebook: "exp06_augmentation_matrix.ipynb"
    dependencies: ["EXP-03", "EXP-04", "EXP-05"]
    outputs: ["aug_results_matrix.csv"]
    runtime_estimate: "12-15 jam (3 model × 2 kondisi)"
    gpu_required: true

  - id: EXP-07
    name: "Hierarchical Evaluation"
    kaggle_notebook: "exp07_hierarchical_evaluation.ipynb"
    dependencies: ["EXP-03", "EXP-04", "EXP-05", "EXP-06"]
    outputs: ["final_comparison_table.csv", "hierarchical_results.csv"]
    runtime_estimate: "< 1 jam"
    gpu_required: false

execution_order:
  parallel_group_1: [EXP-01, EXP-02, EXP-03]  # bisa jalan bersamaan
  sequential_after_g1: [EXP-04, EXP-05]         # butuh output EXP-01 & 02
  sequential_after_g2: [EXP-06]
  final: [EXP-07]
```

---

## 8. PANDUAN PENGGUNAAN KAGGLE

### 8.1 Setup Kaggle Dataset

```bash
# Upload data sekali ke Kaggle
kaggle datasets create -p data/processed/ \
  --title "kbli-lnl-data" \
  --id username/kbli-lnl-data

# Setelah EXP-02 selesai, update dataset dengan prototypes
kaggle datasets version -p data/domain_knowledge/ \
  --id username/kbli-lnl-data \
  -m "Add prototype vectors from EXP-02"
```

### 8.2 Template Header Setiap Kaggle Notebook

```python
# ============================================================
# EXP-0X: [NAMA EKSPERIMEN]
# Tesis: Robust KBLI Classification with LNL
# Dataset: /kaggle/input/kbli-lnl-data/
# Output: /kaggle/working/
# GPU: P100/T4 16GB | RAM: ~30GB
# Estimated runtime: X jam
# Dependencies: [list EXP sebelumnya yang dibutuhkan]
# ============================================================

import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import f1_score, accuracy_score
from sklearn.preprocessing import LabelEncoder

# Reproducibility
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# Paths
DATA_DIR = "/kaggle/input/kbli-lnl-data"
OUTPUT_DIR = "/kaggle/working"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
```

### 8.3 Alur Kerja Harian

```
Hari 1: EXP-01, EXP-02, EXP-03 (jalankan paralel di 3 Kaggle session)
         ↓
Hari 2: Update Kaggle Dataset dengan output EXP-01 & 02
         Jalankan EXP-04 dan EXP-05
         ↓
Hari 3: Jalankan EXP-06 (paling lama)
         ↓
Hari 4: Download semua output → EXP-07 di lokal
         Analisis hasil di notebook 99_result_aggregation.ipynb
```

---

## 9. METRIK EVALUASI & KRITERIA KEBERHASILAN

### 9.1 Metrik Utama

```python
def compute_all_metrics(y_true, y_pred, y_probs):
    results = {}
    
    # Metrik utama
    results['macro_f1'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
    results['accuracy'] = accuracy_score(y_true, y_pred)
    
    # Top-k accuracy
    results['top3_accuracy'] = top_k_accuracy(y_true, y_probs, k=3)
    results['top5_accuracy'] = top_k_accuracy(y_true, y_probs, k=5)
    
    return results
```

### 9.2 Kriteria Keberhasilan

| Perbandingan | Ekspektasi |
|-------------|-----------|
| EXP-05 vs EXP-03 | Macro-F1 EXP-05 > EXP-03 (proposed > baseline std) |
| EXP-05 vs EXP-04 | Macro-F1 EXP-05 > EXP-04 (domain knowledge memberi nilai tambah) |
| EXP-04 vs EXP-03 | Macro-F1 EXP-04 > EXP-03 (co-teaching robust terhadap noise) |
| Hierarki L1-L4 | Performa degrades gracefully L5→L1 (bukan drop drastis) |

### 9.3 Format Output JSON Standar

```json
{
  "experiment_id": "EXP-05",
  "model_name": "Proposed-KBLI-SoftLabel",
  "dataset": "preliminary_500c_100s",
  "metrics": {
    "macro_f1": 0.0,
    "accuracy": 0.0,
    "top3_accuracy": 0.0,
    "top5_accuracy": 0.0
  },
  "hierarchical_metrics": {
    "L1": {"macro_f1": 0.0, "accuracy": 0.0},
    "L2": {"macro_f1": 0.0, "accuracy": 0.0},
    "L3": {"macro_f1": 0.0, "accuracy": 0.0},
    "L4": {"macro_f1": 0.0, "accuracy": 0.0},
    "L5": {"macro_f1": 0.0, "accuracy": 0.0}
  },
  "training_config": {},
  "runtime_minutes": 0,
  "timestamp": "2026-05-XX"
}
```

---

## 10. DEPENDENCIES & ENVIRONMENT

### 10.1 requirements.txt (Lokal)
```
torch>=2.0.0
transformers>=4.38.0
sentence-transformers>=2.7.0
scikit-learn>=1.4.0
pandas>=2.0.0
numpy>=1.26.0
matplotlib>=3.8.0
seaborn>=0.13.0
tqdm>=4.66.0
pyyaml>=6.0
kaggle>=1.6.0
```

### 10.2 Kaggle Notebook Install Cell (Jalankan Pertama)
```python
import subprocess
packages = [
    "transformers==4.38.0",
    "sentence-transformers==2.7.0",
    "scikit-learn",
]
for pkg in packages:
    subprocess.run(["pip", "install", "-q", pkg], check=True)
print("✅ Install selesai")
```

---

## 11. RISIKO & MITIGASI

| Risiko | Dampak | Mitigasi |
|--------|--------|----------|
| Kaggle session timeout (9 jam) | Eksperimen tidak selesai | Simpan checkpoint setiap 2 epoch |
| GPU OOM pada batch besar | Training crash | Gradient accumulation, batch=16 |
| Pengayaan LLM mahal (EXP-02) | Budget API habis | Cache hasil LLM, gunakan Gemini Free tier |
| Prototype vectors tidak stabil | Soft label tidak bermakna | Validasi cosine similarity antar kelas sibling |
| Dataset preliminary terlalu kecil | Hasil tidak representatif | Flag eksperimen sebagai "preliminary" di report |

---

## 12. CHECKLIST SEBELUM SUBMIT TESIS

- [ ] EXP-01: Profil noise terdokumentasi dengan statistik lengkap
- [ ] EXP-02: Prototype vectors tervalidasi (cosine sim antar kelas masuk akal)
- [ ] EXP-03: Baseline standard training log tersimpan
- [ ] EXP-04: Co-Teaching loss curves menunjukkan konvergensi
- [ ] EXP-05: Ablation analysis: dampak setiap komponen terdokumentasi
- [ ] EXP-06: Matriks augmentasi lengkap (6 konfigurasi)
- [ ] EXP-07: Tabel perbandingan final siap masuk BAB IV
- [ ] Semua random seed terdokumentasi untuk reproduktibilitas
- [ ] Semua checkpoint tersimpan di Kaggle output (tidak hilang setelah session)

---

*PRD ini adalah dokumen hidup — update sesuai perkembangan penelitian.*
