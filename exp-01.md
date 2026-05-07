Tentu, berikut adalah penjelasan detail mengenai **EXP-01 — Noise Analysis** berdasarkan rancangan dalam dokumen Product Requirements Document (PRD).

---

# 🔬 Detail Eksperimen: EXP-01 — Noise Analysis

Eksperimen ini adalah fondasi paling krusial dalam seluruh pipeline proyek. Tujuannya bukan untuk melatih model akhir, melainkan untuk **mendongkrak (profiling) dan memetakan karakteristik *label noise*** yang ada di dalam dataset training Sakernas. 

Dataset real-world sering kali memiliki label yang salah. Pada EXP-01 ini, kita ingin memisahkan mana data yang benar-benar bersih, mana yang salah secara fatal (*Factual Noise*), dan mana yang salah akibat kelas KBLI-nya sendiri yang terlalu mirip (*Ambiguous Noise*).

### 🎯 Tujuan Utama
Menghasilkan **Profil Tipologi Noise** (`noise_profile.csv`) untuk setiap baris data di *training set*. Hasil dari profiling ini (terutama persentase noise atau `noise_rate`) akan menjadi input mutlak bagi eksperimen utama (EXP-04 dan EXP-05) untuk menentukan seberapa banyak data yang perlu disaring (*filtered out*) selama proses *Co-Teaching*.

---

## 🛠️ Metodologi (Dua Jalur Analisis)

Eksperimen ini menggunakan kombinasi dua metode independen untuk menilai sebuah sampel:

### 1. Analisis Konsistensi Semantik (Jalur Teks)
Tujuan jalur ini adalah menilai apakah deskripsi pekerjaan (*teks_gabungan*) secara bahasa memang sangat mirip dengan deskripsi resmi kelas KBLI-nya.

*   **Model yang Digunakan:** `BAAI/bge-m3` (Model *embedding* multabahasa).
*   **Proses:**
    1. Model akan mengubah semua teks deskripsi kelas KBLI (dari *codebook*) menjadi vektor (vektor referensi).
    2. Model mengubah teks sampel pekerjaan (dari *training set*) menjadi vektor.
    3. Dihitung *Cosine Similarity* antara sampel pekerjaan dengan seluruh kelas KBLI.
    4. Dihitung **Margin (Δ)**: Jarak kesamaan antara kelas KBLI teratas (Top-1) dengan kelas teratas kedua (Top-2).
*   **Logika Keputusan:** 
    *   Jika Margin besar, berarti secara bahasa pekerjaan tersebut sangat jelas masuk ke satu kelas tertentu (Sebut saja: **TEGAS**). 
    *   Jika Margin kecil (berada di persentil 25 terbawah), berarti teks pekerjaan tersebut rancu dan mirip dengan lebih dari 1 kelas (Sebut saja: **AMBIGU**).

### 2. Analisis Konsensus Model (Jalur Loss Training)
Tujuan jalur ini adalah melihat *behaviour* / perilaku sampel saat dilatih menggunakan *Neural Network*. Menurut literatur (fenomena *memorization*), model *deep learning* cenderung akan menghasilkan *loss* yang besar untuk data yang labelnya salah (noise), karena data tersebut bertolak belakang dengan pola mayoritas.

*   **Model yang Digunakan:** `indobenchmark/indobert-base-p1`
*   **Proses:**
    1. Kita membuat dua model IndoBERT yang identik tapi diinisialisasi berbeda (Seed 42 dan Seed 123).
    2. Kedua model dilatih selama 3 Epoch secara independen.
    3. Untuk setiap sampel, kita catat besaran nilai *Cross-Entropy Loss*-nya dari Model A dan Model B, kemudian dirata-ratakan ($\bar{l}_i$).
    4. Kita gunakan algoritma **GMM (Gaussian Mixture Model) 2-Komponen** untuk memisahkan distribusi *loss* rata-rata tersebut ke dalam dua kelompok.
*   **Logika Keputusan:**
    *   Masuk klaster GMM dengan rata-rata loss kecil -> **KANDIDAT BERSIH** (Model mudah belajar).
    *   Masuk klaster GMM dengan rata-rata loss besar -> **KANDIDAT NOISE** (Model kesulitan belajar).

---

## 🚦 Aturan Keputusan (Decision Matrix 2x2)

Setelah mendapatkan hasil dari kedua jalur di atas (Semantik dan Loss), EXP-01 akan menggabungkannya dalam sebuah matriks untuk melabeli setiap baris data menjadi 4 tipologi:

| Margin Semantik (Teks) | Konsensus Loss (Model) | 🏷️ Kategori Final (Tipologi Noise) | Penjelasan |
| :--- | :--- | :--- | :--- |
| **TEGAS** | **KANDIDAT BERSIH** | ✅ **Clean Data** | Teks sangat spesifik dan model dengan mudah memprediksinya dengan benar. |
| **TEGAS** | **KANDIDAT NOISE** | ❌ **Factual Noise** | Secara bahasa sangat jelas merujuk ke profesi tertentu, tapi label yang tercatat di sistem berbeda secara fundamental. (Kesalahan murni *human error* saat entri). |
| **AMBIGU** | **KANDIDAT BERSIH** | ⚠️ **Ambiguous-but-Consistent** | Teksnya rancu/bisa masuk banyak kelas, tapi *coder* manusia kebetulan konsisten memasukannya ke kelas tersebut sehingga model tetap bisa membedakannya. |
| **AMBIGU** | **KANDIDAT NOISE** | ⚠️ **Ambiguous-and-Suspect** | Teksnya rancu dan labelnya membuat model bingung. Kemungkinan besar disebabkan batas antar kelas KBLI yang abu-abu. |

---

## 📦 Output Artifacts

Setelah script Kaggle selesai berjalan, eksperimen ini akan menghasilkan artifak berikut di folder `/kaggle/working/`:

1.  `noise_profile.csv` — Berisi ID sampel dan Kategori Finalnya. (Akan langsung dipanggil di EXP-04 & 05).
2.  `semantic_margin_scores.npy` — Data mentah skor *margin* tiap sampel.
3.  `gmm_loss_scores.npy` — Data mentah *loss* tiap sampel.
4.  `noise_transition_matrix.csv` — Analisis khusus untuk melihat data *Factual Noise* ini aslinya masuk ke kode apa dan malah salah dilabeli ke kode apa (Confusion Matrix dari *Noise*).
5.  `noise_analysis_report.json` — Laporan statistik (Berapa persen data yang bersih, berapa persen yang *Factual Noise*, dll). **Nilai persentase total *Noise* di sini akan menjadi `noise_rate` untuk algoritma Co-Teaching.**