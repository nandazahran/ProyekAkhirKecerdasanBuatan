# Ringkasan Tambahan Hasil Eksperimen & Bahan Laporan Akhir — Topik 6 (KOM1327)

**Proyek Akhir Kecerdasan Buatan (KOM1327) — Kelompok 29, Ilmu Komputer IPB University**  
**Topik 6:** Analisis Keputusan Evaluasi Kendaraan Menggunakan KNN dan Decision Tree  
**Sifat Dokumen:** Ringkasan tambahan komprehensif (mencakup alur optimisasi bertahap 6 eksperimen) sebagai bahan bantu penyusunan laporan akhir dan presentasi tim  
**Tanggal:** 9 Desember 2026 (Batas akhir pengumpulan: Sabtu, 12 Desember 2026 pukul 23.59 WIB)

---

## Paket Artefak Siap Pakai

Seluruh angka dalam dokumen ini diekstrak langsung dari log 6 eksperimen terverifikasi (bukan disalin manual). Seluruh grafik sudah tersedia dalam bentuk gambar jadi (tanpa perlu menjalankan skrip Python):

- **Laporan Siap Baca (Grafik Sudah Terpasang di Dalam Dokumen):**
  - `ringkasan-hasil-dan-bahan-laporan.pdf` & `ringkasan-hasil-dan-bahan-laporan.html` — Laporan utama ini (lengkap 6 tahap optimisasi) dalam format PDF siap cetak dan HTML mandiri offline.
  - `ringkasan-kode-dan-model-terbaru.pdf` / `.html` / `.md` — Ringkasan terpisah yang fokus hanya pada arsitektur kode dan model final terbaru.
- **Grafik Siap Tempel untuk Laporan & Slide (`figures/`, format PNG 300 DPI siap tempel Word/Docs/Canva/PowerPoint, PDF vektor, & SVG):**
  - `figures/critical_thinking_flow.png` / `.pdf` / `.svg` — Diagram alur *critical thinking* step-by-step Kelompok 29 lintas 6 tahap eksperimen
  - `figures/eda_categorical.png` / `.pdf` / `.svg` — Distribusi kelas target (imbalance 18,6x) & bukti penurunan CV saat `doors`/`lug_boot` dibuang
  - `figures/eda_conditional_heatmap.png` / `.pdf` / `.svg` — Heatmap probabilitas bersyarat $P(\text{class}\mid x_j)$ seluruh 21 nilai kategori & peringkat IG/Cramér's V
  - `figures/cv_sweeps.png` / `.pdf` / `.svg` — Kurva 5-Fold CV KNN vs `k` dan Decision Tree vs `max_depth` (dilengkapi garis `Train F1` DT untuk analisis underfitting/overfitting)
  - `figures/confusion_matrices.png` / `.pdf` / `.svg` — Matriks konfusi ternormalisasi per baris (recall) untuk 3 model utama
  - `figures/dt_pruning_frontier.png` / `.pdf` / `.svg` — Frontier Pareto tradeoff CV Macro-F1 vs jumlah daun pohon
  - `figures/resampling_ablation.png` / `.pdf` / `.svg` — Perbandingan 5-Fold CV & Test Macro-F1 lintas strategi resampling (`none`, `balanced`, `ROS`, `SMOTEN`, `RUS`)
  - `figures/feature_importance_shap_lime.png` / `.pdf` / `.svg` — Perbandingan global `DT Gini MDI` vs `SHAP` vs `LIME`, heatmap SHAP per-kelas, dan penjelasan lokal `Test#33`
- **Data Tabel Terstruktur (`data/` — siap buka di Excel/Google Sheets):**
  - `data/experiment_summary.csv` — Ringkasan metrik 5 eksperimen pengembangan model (CV, Test, parity, ties, jumlah daun)
  - `data/knn_cv_all.csv` — Seluruh 84 baris hasil 5-Fold Stratified CV KNN (mean ± SD)
  - `data/dt_cv_all.csv` — Seluruh 42 baris hasil 5-Fold Stratified CV Decision Tree (Train & CV)
  - `data/dt_pruning_all.csv` — 12 baris kurva tradeoff pruning (`ccp_alpha` & `min_samples_leaf`)
  - `data/confusion_matrices.json` — Matriks konfusi 4x4 data uji untuk 3 model utama
  - `data/disagreement_samples.csv` — 13 sampel uji dengan prediksi berbeda KNN vs Decision Tree
  - `data/eda_categorical_summary.json` — Hasil EDA pra-training lengkap (produk Kartesian, Cramér's V antar-fitur=0, asosiasi target, $P(\text{class}\mid x_j)$, feature-drop CV)
  - `data/feature_drop_cv.csv` — 6 baris hasil ablasi pembuangan fitur (`all_6`, `drop_doors`, `drop_doors_lug_boot`) pada 5-Fold CV
  - `data/resampling_cv_all.csv` — 9 baris ablasi penanganan imbalance ketat dalam 5-Fold CV & hold-out test (`none`, `class_weight_balanced`, `ros`, `smoten`, `rus`)
  - `data/feature_importance_comparison.csv` — Perbandingan global 7 metode feature importance (`DT Gini MDI`, `SHAP DT/KNN`, `LIME DT/KNN`, `Permutation F1 DT/KNN`)
  - `data/shap_lime_details.json` — Detail lengkap SHAP per-kelas, matriks korelasi Spearman, dan penjelasan lokal SHAP/LIME 5 sampel disagreement
- **6 Notebook Google Colab Mandiri (disimpan & diunggah terpisah bersama repositori kode, otomatis unduh `car.data` + cek SHA-256, nol kebocoran data uji):**
  1. `01_baseline_knn_dt_colab.ipynb` — Eksperimen 1: Baseline (`k=5`, `max_depth=5`, Gini)
  2. `02_proposal_sweep_colab.ipynb` — Eksperimen 2: Proposal Sweep (`k=[1..15]` x 3 encoding KNN, `max_depth=[2..None]` x 2 encoding DT)
  3. `03_lit_guided_vdm_entropy_colab.ipynb` — Eksperimen 3: Lit-Guided (`ordinal_scaled`, VDM `q=2`, Gini vs Entropy)
  4. `04_r2a_dist_weighted_vdm_pruning_colab.ipynb` — Eksperimen 4 (R2A): VDM berbobot jarak (`1/d`, `1/d^2`) & pruning DT (`ccp_alpha`, `min_samples_leaf`)
  5. `05_r2b_ig_weighted_vdm_balanced_dt_colab.ipynb` — Eksperimen 5 (R2B): VDM `q=1` (Manhattan), bobot IG, & `class_weight="balanced"` DT
  6. `06_eda_resampling_shap_lime_colab.ipynb` — Eksperimen 6 (R3): EDA Kategorikal Pra-Training + Feature-Drop CV, Ablasi Resampling Ketat 5-Fold CV, & Perbandingan Feature Importance (DT Gini MDI vs SHAP vs LIME)

---

## 1. Ringkasan Eksekutif & Jawaban Pertanyaan Penelitian Proposal

Hasil rangkaian 6 eksperimen menjawab keempat pertanyaan penelitian Proposal Kelompok 29 sekaligus seluruh masukan evaluasi *progress report* secara tuntas:

1. **RQ1 — Seberapa baik KNN dan Decision Tree pada UCI Car Evaluation (diukur dengan macro-F1)?**
   - **Decision Tree (`ordinal`, Gini, `max_depth=None`, kedalaman aktual `12`, `73` daun)** menjadi model terbaik secara keseluruhan dengan **5-Fold CV Macro-F1 `0.9573 ± 0.0334`** (CV Accuracy `0.9834`) dan **Test Macro-F1 `0.9565`** (Test Accuracy `0.9769`, kelas `vgood` sempurna `1.0000` dan `good` `0.8889`).
   - **KNN Mandiri** pada grid Proposal standar (`ordinal + Euclidean`, `k=7`) mencapai **CV Macro-F1 `0.8596 ± 0.0507`** dan **Test Macro-F1 `0.8252`** (Test Accuracy `0.9509`), tertinggal jauh pada kelas minoritas `good` (`recall = 0.4286`). Dengan perbaikan jarak berbasis literatur — **Value Difference Metric (VDM) $q=1$ (Manhattan) + bobot jarak $1/d$ pada `k=9`** (Wilson & Martinez, 1997) — kinerja KNN melonjak ke **CV Macro-F1 `0.9343 ± 0.0442`**, **Test Accuracy `0.9682`**, dan **Test Macro-F1 `0.9192`**, mempersempit selisih terhadap Decision Tree dari `0.1313` menjadi hanya `0.0373`.
2. **RQ2 — Bagaimana encoding (`one-hot`, `ordinal`, `Hamming`) dan nilai `k` memengaruhi KNN?**
   - **Pengaruh encoding jauh lebih besar daripada nilai `k`:** `one-hot + Euclidean` (tanpa `drop="first"`) dan `Hamming` terbukti **identik secara matematis** ($d_{\text{Euclidean}}(\text{one-hot}) = \sqrt{12 \, d_{\text{Hamming}}}$) pada seluruh $k \in \{1..15\}$ dengan puncak CV hanya `0.7190` (`k=9`). Encoding `ordinal` berurutan melonjakkan CV ke `0.8596` (`k=7`), normalisasi rentang `[0, 1]` menaikkan puncak ke `0.8679 ± 0.0249` (`k=5`, variansi turun lebih dari separuh), dan VDM menembus `0.9180` (`L2 uniform`) hingga `0.9343` (`L1 + 1/d`, `k=9`) sekaligus menghilangkan seluruh *distance ties* (`297` menjadi `0`).
   - Nilai `k` terlalu kecil (`k=1`) sensitif terhadap batas lokal, sedangkan `k` terlalu besar (`k=15`) menenggelamkan kelas minoritas `good`/`vgood` (4% data) oleh mayoritas `unacc` (70%).
3. **RQ3 — Bagaimana `max_depth` memengaruhi Decision Tree, dan atribut apa penentu utamanya?**
   - Pada `max_depth = 2..5`, pohon mengalami *underfitting* berat (CV Macro-F1 `0.3605..0.6139`; pada `d=5` kelas `good` memiliki `F1 = 0.0000` karena pohon terlalu dangkal untuk membelah syarat `lug_boot` dan `doors`). Pelepasan kedalaman ke `d=6` (`0.8105`), `d=8` (`0.9020`), hingga `d=None` (`0.9573`, kedalaman aktual `12`) menghilangkan *underfitting* tanpa memicu *overfitting* karena dataset dibangkitkan dari aturan hierarkis deterministik DEX (Bohanec et al., 2013; Zupan et al., 1999).
   - **Perbandingan Feature Importance (Eksperimen 6 / R3):** seluruh 4 metode berbasis penjelasan (**DT SHAP**, **KNN SHAP**, **DT LIME**, **KNN LIME**) sepakat **100%** (Spearman $\rho = 1.0000$) dengan urutan **`safety > persons > buying > maint > lug_boot > doors`** (identik dengan Information Gain & Cramér's V). Sebaliknya, **`DecisionTree.feature_importances_` (Gini MDI)** berbeda ($\rho = 0.7714$: `persons > safety > maint > lug_boot > buying > doors`) karena MDI mengakumulasi penurunan impurity latih lintas 73 daun dalam. Meski `doors` paling kecil secara global, **semua 6 fitur wajib dipertahankan**: membuang `doors` menjatuhkan CV Macro-F1 DT sebesar `-0.1288` dan KNN `-0.1033`.
4. **RQ4 — Pada sampel atau kelas mana kedua model berbeda atau salah, dan mengapa?**
   - Kesalahan terbesar terjadi pada perbatasan kelas minoritas **`good` (14 sampel uji)** dan **`vgood` (13 sampel uji)** serta kasus tepi `acc` vs `unacc` yang memerlukan kombinasi 4–5 atribut sekaligus (khususnya `lug_boot` dan `doors`). Jumlah sampel berbeda antara KNN dan Decision Tree menyusut drastis dari `52/346` (Baseline) menjadi `20/346` (Proposal Sweep) dan hanya `12/346` (VDM-L1 KNN vs DT terbaik), dan penyebab mekanistiknya terkonfirmasi oleh penjelasan lokal **SHAP & LIME** (Bagian 4.6 & Bagian 5).

---

## 1.5 Alur *Critical Thinking* Step-by-Step Pemecahan Masalah

Rangkaian penelitian Kelompok 29 dirancang bukan sebagai uji coba acak, melainkan sebagai siklus berpikir kritis berurutan (*diagnosis masalah* lalu *hipotesis berbasis literatur* lalu *verifikasi terkontrol anti-leakage*):

![Alur critical thinking step-by-step Kelompok 29 lintas 6 tahap eksperimen](figures/critical_thinking_flow.svg "Gambar 1. Alur critical thinking step-by-step Kelompok 29 dari audit & EDA kategorikal pra-training hingga validasi R3 (feature-drop, resampling CV, dan SHAP/LIME). Setiap tahap dipicu oleh diagnosis terukur dari tahap sebelumnya.")

| Tahap | Pertanyaan / Masalah Terdiagnosis | Keputusan & Hipotesis | Bukti Terukur |
| --- | --- | --- | --- |
| **1. Audit & EDA Kategorikal** | Dataset 100% kategorikal dengan ketimpangan `18,62x` (`70,0%` vs `3,8%`); plot numerik (scatterplot/boxplot) tidak cocok dan korelasi antar-X = `0`. | Gunakan Stratified 80:20, 5-Fold Stratified CV, metrik `macro-F1`, heatmap $P(\text{class}\mid x_j)$, dan uji *feature-drop* (tidak langsung membuang `doors`). | Produk Kartesian `1.728/1.728` terverifikasi; `safety=low` 100% `unacc`; membuang `doors` merusak CV `-12,9 pp` (DT) / `-10,3 pp` (KNN). |
| **2. Baseline (`k=5`, `d=5`)** | Seberapa baik konfigurasi awal? Ternyata DT `d=5` underfit berat (`good` F1 `0,000`) dan KNN punya `297` *distance ties*. | Lakukan sweep `max_depth` sampai penuh (`None`) dan sweep `k` × 3 encoding (`ordinal`, `onehot`, `hamming`). | Baseline DT Test F1 `0.5807` (Acc `0.8526` menipu!); KNN Test F1 `0.7551` (`52` beda). |
| **3. Proposal Sweep** | Mengapa `one-hot` & `Hamming` identik (`0.7190`), dan mengapa KNN `ordinal k=7` (`0.8252`) masih kalah jauh dari DT penuh (`0.9565`)? | Buktikan aljabar $d_{\text{OH}} = \sqrt{12 d_{\text{Ham}}}$; diagnosis bias skala 4-level vs 3-level & *boundary ties* (`266`). | DT `d=None` melonjak ke Test F1 `0.9565`; celah terhadap KNN masih `0.1313`. |
| **4. Lit-Guided (VDM & Entropy)** | Bisakah metrik jarak kategorikal berbasis literatur (Wilson & Martinez, 1997) menghilangkan ties dan mengangkat kelas minoritas KNN? | Uji `ordinal_scaled [0,1]`, VDM `q=2` (fit ketat per fold), dan bandingkan `Entropy` vs `Gini` pada DT. | VDM menghapus seluruh ties (`297` menjadi `0`, paritas `1.0000`) dan mengangkat KNN Test F1 `0.8252` menjadi `0.9192`. |
| **5. R2A & R2B (Tuning & Pruning)** | Pada sampel gagal VDM, tetangga terdekat kalah voting mayoritas; pohon penuh punya `73` daun; kelas minoritas hanya 4%. | Uji bobot jarak `1/d`, `1/d^2`, VDM-L1, bobot IG, pruning Pareto (`ccp_alpha` vs `min_leaf`), dan `class_weight="balanced"`. | VDM-L1 + `1/d` (`k=9`) tembus CV `0.9343` (Test Acc `0.9682`); `ccp_alpha=0.002` pangkas daun jadi `37.6`; bobot IG gagal karena *double-weighting*. |
| **6. R3 (Validasi Masukan Progrep)** | Perlukah membuang fitur IG kecil, melakukan resampling imbalance, dan apakah SHAP/LIME sepakat dengan `DT.feature_importances_`? | Uji 5-Fold CV *feature-drop*, ablasi resampling (`ROS`/`SMOTEN`/`RUS`) ketat dalam fold CV, serta `SHAP` & `LIME` penuh (`n=346`). | Seluruh 6 fitur wajib dipertahankan; **tanpa resampling menang** di DT & KNN; SHAP/LIME sepakat 100% ($\rho=1.00$) sementara DT Gini MDI berbeda ($\rho=0.77$). |

---

## 2. Audit Data, EDA Kategorikal Pra-Training, dan Protokol Validasi

### 2.1 Hasil Audit & Kebersihan Dataset UCI Car Evaluation

- **Sumber & integritas:** `car.data` (UCI Machine Learning Repository, ID 19), diverifikasi SHA-256 `b703a9ac69f11e64ce8c223c0a40de4d2e9d769f7fb20be5f8f2e8a619893d83`. Ejaan kategori mengikuti `car.data` (`vhigh`, `5more`), bukan `car.names`.
- **Dimensi & kebersihan:** `1.728` baris, `6` fitur kategorikal, `0` nilai hilang (*missing values*), `0` baris duplikat (kombinasi penuh Cartesian $4 \times 4 \times 4 \times 3 \times 3 \times 3 = 1.728$). Karena data sudah bersih sempurna sejak audit, tahap *cleaning* terverifikasi tanpa penghapusan baris maupun imputasi.
- **Aturan domain terverifikasi:** seluruh `576` baris dengan `safety = low` berkelas `unacc` (`100%`), seluruh `576` baris dengan `persons = 2` berkelas `unacc` (`100%`), dan seluruh `65` baris `vgood` hanya muncul pada `safety = high` (`100%`).

| Kelas | Total (`n=1.728`) | Proporsi | Train 80% (`n=1.382`) | Test 20% (`n=346`) |
| --- | ---: | ---: | ---: | ---: |
| `unacc` | 1.210 | 70,02% | 968 | 242 |
| `acc` | 384 | 22,22% | 307 | 77 |
| `good` | 69 | 3,99% | 55 | 14 |
| `vgood` | 65 | 3,76% | 52 | 13 |

### 2.2 Exploratory Data Analysis (EDA) Kategorikal Pra-Training & Bukti Retensi Fitur

Sebagai jawaban eksplisit atas masukan *progress report* mengenai EDA setelah *cleaning* sebelum *training*:

1. **Mengapa scatterplot, boxplot, dan correlation heatmap antar-fitur X tidak tepat:** keenam fitur bersifat kategorikal/ordinal diskrit, dan audit Eksperimen 6 (`data/eda_categorical_summary.json`) membuktikan dataset ini adalah **produk Kartesian penuh (`1.728/1.728` kombinasi unik)** dengan distribusi marginal seragam sempurna (`432` per kategori untuk fitur 4-level; `576` per kategori untuk fitur 3-level) serta **maksimum Cramér's V antar-pasangan fitur $(X_i, X_j)$ tepat `0.000000`**. Heatmap korelasi antar-fitur X hanya akan berupa matriks identitas tanpa informasi.
2. **EDA yang sah untuk data kategorikal:** (a) distribusi ketimpangan kelas target (`18,62x`), (b) heatmap probabilitas bersyarat $P(\text{class}\mid x_j)$ seluruh 21 nilai kategori, dan (c) uji asosiasi fitur terhadap target (Cramér's V, uji $\chi^2$, dan Information Gain) yang dilanjutkan **verifikasi ablasi *feature-drop* 5-Fold CV**.

![Distribusi kelas target dan ablasi pembuangan fitur pada 5-Fold CV](figures/eda_categorical.svg "Gambar 2. (a) Distribusi 4 kelas UCI Car Evaluation (n=1.728) menunjukkan ketimpangan ekstrem 18,62x (unacc 70,0% vs vgood 3,8%), membenarkan pemilihan macro-F1 dan Stratified CV. (b) Bukti empiris 5-Fold CV (data latih n=1.382): membuang doors (meski tidak signifikan univariat p=0,320) menjatuhkan CV Macro-F1 Decision Tree -0,1288 dan KNN -0,1033; membuang doors + lug_boot menjatuhkannya -0,3477 dan -0,3268.")

![Heatmap probabilitas bersyarat P(class|fitur) dan asosiasi fitur terhadap target](figures/eda_conditional_heatmap.svg "Gambar 3. (a) Heatmap probabilitas bersyarat P(class | nilai fitur) pada dataset bersih penuh (n=1.728) untuk seluruh 21 kategori pada 6 atribut; terlihat jelas safety=low dan persons=2 100% unacc, sedangkan vgood hanya muncul saat safety=high dan lug_boot != small. (b) Asosiasi univariat tiap fitur terhadap target menggunakan Cramér's V dan Information Gain (bit).")

| Fitur | Cramér's V (`n=1.728`) | $\chi^2$ `p-value` | IG (`bit`, full) | IG Ternormalisasi (train) | Keputusan Seleksi Fitur |
| --- | ---: | ---: | ---: | ---: | --- |
| `safety` | **0.3724** | `2.39e-100` | 0.2622 | 2.3138 | **Pertahankan** — penentu utama #1 (root split) |
| `persons` | **0.3278** | `4.04e-77` | 0.2197 | 1.8907 | **Pertahankan** — penentu utama #2 (level 2) |
| `buying` | 0.1911 | `5.93e-36` | 0.0964 | 0.8436 | **Pertahankan** — penentu harga & kelas `good`/`vgood` |
| `maint` | 0.1661 | `2.55e-26` | 0.0737 | 0.6814 | **Pertahankan** — penentu biaya & kelas `good` |
| `lug_boot` | 0.1242 | `1.03e-09` | 0.0300 | 0.2414 | **Pertahankan** — syarat kritis kelas `vgood` (`small` = 0% `vgood`) |
| `doors` | 0.0448 | `3.20e-01` (ns) | 0.0045 | 0.0291 | **WAJIB Pertahankan** — fitur interaksi kondisional (lihat bukti *drop* di bawah) |

**Temuan kritis retensi fitur (`data/feature_drop_cv.csv`):** Jika hanya melihat uji univariat ($\chi^2$ `p = 0.320`, Cramér's V `0.0448`), seorang analis yang gegabah akan membuang `doors`. Namun ablasi 5-Fold Stratified CV membuktikan **tidak ada satu pun parameter yang boleh dibuang**:

| Model | Subset Fitur | CV Macro-F1 (mean ± SD) | $\Delta$ F1 vs All-6 | CV Accuracy | CV Recall `good` / `vgood` |
| --- | --- | ---: | ---: | ---: | :---: |
| Decision Tree (`ordinal`, Gini, `d=None`) | `all_6` (6 fitur) | **0.9573 ± 0.0334** | `+0.0000` | 0.9834 | `0.8909` / `0.9600` |
| Decision Tree | `drop_doors` (5 fitur) | 0.8285 ± 0.0390 | **-0.1288 ± 0.0144** | 0.9334 | `0.6909` / `0.7127` |
| Decision Tree | `drop_doors_lug_boot` (4 fitur) | 0.6096 ± 0.0410 | **-0.3477 ± 0.0271** | 0.8661 | `0.2727` / `0.4436` |
| KNN (`VDM-L1 + 1/d`, `k=9`) | `all_6` (6 fitur) | **0.9343 ± 0.0442** | `+0.0000` | 0.9638 | `0.9091` / `0.9818` |
| KNN | `drop_doors` (5 fitur) | 0.8310 ± 0.0491 | **-0.1033 ± 0.0323** | 0.9341 | `0.6909` / `0.7327` |
| KNN | `drop_doors_lug_boot` (4 fitur) | 0.6075 ± 0.0407 | **-0.3268 ± 0.0362** | 0.8654 | `0.2909` / `0.4255` |

Penyebabnya bersifat struktural: secara marginal, sinyal `doors` tertutup oleh dominasi `safety=low` dan `persons=2` (yang selalu `unacc`), padahal di dalam sub-ruang mobil layak (`safety >= med` dan `persons >= 4`), `doors` menjadi pemisah batas penentu antara `acc`, `good`, dan `vgood`.

### 2.3 Protokol Validasi Anti-Leakage

- **Pembagian tunggal:** Stratified split 80:20 (`SEED = 42`), identik untuk seluruh 6 eksperimen KNN dan Decision Tree.
- **Seleksi hiperparameter & ablasi ketat di data latih:** seluruh pemilihan encoding, `k`, `max_depth`, kriteria split, `ccp_alpha`, `min_samples_leaf`, `class_weight`, *feature-drop*, dan *resampling* menggunakan **5-Fold Stratified CV pada `1.382` data latih** dengan metrik utama **macro-F1**. Semua transformasi (encoder, scaler `[0, 1]`, tabel probabilitas VDM, bobot IG, serta resampler ROS/SMOTEN/RUS) di-`fit` ulang hanya di dalam tiap fold latih sehingga bebas *data leakage*.
- **Evaluasi data uji:** `346` sampel uji hanya dipakai untuk evaluasi hold-out akhir dan analisis interpretabilitas (SHAP/LIME/disagreement).

### 2.4 Justifikasi Representasi & Bukti Ekuivalensi One-Hot vs Hamming

Lima representasi diuji secara bertahap:
1. **`one-hot` (`drop=None`, 21 dimensi) + Euclidean:** tiap kategori menjadi vektor ortogonal biner. Pemakaian `drop=None` wajib dipertahankan agar jarak antarkategori tetap simetris (memakai `drop="first"` mendistorsi jarak kategori referensi menjadi `1` sementara antarkategori lain $\sqrt{2}$).
2. **`raw_cat` (6 dimensi) + Hamming:** proporsi atribut yang berbeda, $d_{\text{Hamming}}(x, y) = \frac{1}{6}\sum_{j=1}^{6}\mathbf{1}[x_j \neq y_j]$.
   - **Fakta matematis terverifikasi:** jika dua kendaraan berbeda pada $m$ dari 6 atribut, tiap atribut berbeda menyumbang $(1-0)^2 + (0-1)^2 = 2$ pada kuadrat Euclidean vektor one-hot, sehingga:
     $$d_{\text{Euclidean}}(\phi_{\text{OH}}(x), \phi_{\text{OH}}(y)) = \sqrt{2m} = \sqrt{12 \, d_{\text{Hamming}}(x, y)}.$$
     Karena $\sqrt{12 \, d}$ monoton naik sempurna, urutan tetangga keduanya identik (terverifikasi selisih `0` di seluruh $k \in \{1..15\}$, sejalan dengan Prasath et al., 2019).
3. **`ordinal` berurutan (6 dimensi) + Euclidean:** memetakan urutan alami tiap atribut (`buying`/`maint`: `low=0 < med=1 < high=2 < vhigh=3`; `doors`: `2=0 < 3=1 < 4=2 < 5more=3`; `persons`: `2=0 < 4=1 < more=2`; `lug_boot`: `small=0 < med=1 < big=2`; `safety`: `low=0 < med=1 < high=2`).
4. **`ordinal_scaled` `[0, 1]` (6 dimensi) + Euclidean:** menormalisasi tiap atribut dengan rentang data latih $(\max - \min)$ sesuai `rn_diff` pada Wilson & Martinez (1997, Eq. 5–6), agar atribut 4-level (`0..3`, selisih kuadrat maks `9`) tidak otomatis berbobot $2,25\times$ lebih besar dari atribut 3-level (`0..2`, selisih kuadrat maks `4`, seperti `safety` dan `persons`).
5. **Value Difference Metric / VDM (24 dimensi, `q=2` Euclidean & `q=1` Manhattan):** memetakan tiap nilai kategori $x_a$ ke vektor probabilitas kelas bersyarat $[P(c \mid x_a)]_{c=1}^{4}$ yang diestimasi ketat pada fold latih (Wilson & Martinez, 1997, Eq. 8–10). Contoh pada data latih untuk `safety`:
   - `safety = low` $\mapsto [1.0000,\ 0.0000,\ 0.0000,\ 0.0000]$
   - `safety = med` $\mapsto [0.6236,\ 0.3085,\ 0.0678,\ 0.0000]$
   - `safety = high` $\mapsto [0.4739,\ 0.3609,\ 0.0522,\ 0.1130]$

---

## 3. Implementasi Mandiri, Paritas KNN, dan Peragaan Manual Gini & Entropy

### 3.1 KNN Mandiri (`ScratchKNN`) & Uji Paritas vs `KNeighborsClassifier`

`ScratchKNN` diimplementasikan murni dengan NumPy (penghitungan matriks jarak `euclidean`/`manhattan`/`hamming`, pemilihan $k$ tetangga dengan `np.argsort(..., kind="mergesort")` agar urutan seri deterministik, `predict` & `predict_proba` berbobot `uniform`, `1/d`, dan `1/d^2` dengan aturan *exact-match* `d=0` selaras scikit-learn).

Hasil uji paritas terhadap `KNeighborsClassifier(algorithm="brute")`:
- **Seluruh sampel tanpa jarak seri (*non-tie*): `0` perbedaan (`100%` cocok) pada seluruh eksperimen** (termasuk `predict_proba` dengan galat $< 10^{-12}$ pada R3).
- **Sampel dengan *distance tie* di batas tetangga ke-$k$:** pada ruang diskrit (`ordinal` `k=5`: `297/346` sampel uji mengalami *boundary tie*; `ordinal` `k=7`: `266/346`; `onehot`/`hamming`: `346/346`), perbedaan kecil paritas (`97,40%`–`98,84%` di lokal `sklearn 1.9.1`, `99,71%` di Colab `sklearn 1.6.1`) muncul murni karena `argpartition` internal scikit-learn memecah seri jarak secara tidak stabil antar-versi.
- **Pada VDM:** karena jarak bernilai kontinu dari $P(c \mid x_a)$, jumlah *boundary ties* turun dari **`297` menjadi `0`**, menghasilkan paritas **`1.0000` (`0/346` beda)** di lokal maupun Colab.

### 3.2 Peragaan Perhitungan Manual Gini Impurity & Entropy (Root Node, Data Latih `N = 1.382`)

Data latih memiliki komposisi kelas: `unacc = 968`, `acc = 307`, `good = 55`, `vgood = 52` ($N = 1.382$).

**Langkah 1 — Impurity Parent Node:**
$$G(S) = 1 - \left[\left(\frac{968}{1382}\right)^2 + \left(\frac{307}{1382}\right)^2 + \left(\frac{55}{1382}\right)^2 + \left(\frac{52}{1382}\right)^2\right] = 1 - (0.490606 + 0.049347 + 0.001584 + 0.001416) = \mathbf{0.457045}$$

$$H(S) = -\sum_{c} p_c \log_2(p_c) = \mathbf{1.205103}\text{ bit}$$

**Langkah 2 — Kandidat Split 1: `safety <= 0.5` (`safety = low` vs `safety in {med, high}`):**
- **Cabang kiri ($S_L$, `safety = low`, $n_L = 465$):** `unacc = 465`, `acc = 0`, `good = 0`, `vgood = 0` (node murni):
  $$G(S_L) = 1 - \left(\frac{465}{465}\right)^2 = \mathbf{0.000000}, \qquad H(S_L) = \mathbf{0.000000}$$
- **Cabang kanan ($S_R$, `safety in {med, high}`, $n_R = 917$):** `unacc = 503`, `acc = 307`, `good = 55`, `vgood = 52`:
  $$G(S_R) = 1 - \left[\left(\frac{503}{917}\right)^2 + \left(\frac{307}{917}\right)^2 + \left(\frac{55}{917}\right)^2 + \left(\frac{52}{917}\right)^2\right] = \mathbf{0.580222}, \qquad H(S_R) = \mathbf{1.482009}$$
- **Impurity terbobot & penurunan impurity (*gain*):**
  $$G_{\text{split}}(\text{safety}) = \frac{465}{1382}(0) + \frac{917}{1382}(0.580222) = \mathbf{0.384995} \implies \Delta G = 0.457045 - 0.384995 = \mathbf{0.072050}$$
  $$H_{\text{split}}(\text{safety}) = \frac{917}{1382}(1.482009) = \mathbf{0.983359} \implies \text{IG} = 1.205103 - 0.983359 = \mathbf{0.221744}\text{ bit}$$

**Langkah 3 — Pembanding Kandidat Split 2: `persons <= 0.5` (`persons = 2` vs `persons in {4, more}`):**
- Cabang kiri ($n_L = 457$, seluruhnya `unacc`): $G(S_L) = 0.000000$.
- Cabang kanan ($n_R = 925$: `511 unacc, 307 acc, 55 good, 52 vgood`): $G(S_R) = 0.577970$, $H(S_R) = 1.476640$.
- $G_{\text{split}}(\text{persons}) = \frac{925}{1382}(0.577970) = 0.386847 \implies \Delta G = \mathbf{0.070198}$ (dan $\text{IG} = \mathbf{0.216759}$ bit).

**Kesimpulan verifikasi:** karena $\Delta G(\text{safety}) = 0.072050 > \Delta G(\text{persons}) = 0.070198$, `DecisionTreeClassifier` memilih `safety <= 0.50` sebagai root split. Perbandingan terhadap atribut internal `dt.tree_.impurity` menunjukkan galat mutlak maksimum **`1.11e-16`** (presisi mesin IEEE-754).

---

## 4. Hasil Lengkap 6 Eksperimen & Visualisasi

### 4.1 Progres Lintas 5 Eksperimen Pengembangan Model (`data/experiment_summary.csv`)

| Eksperimen | KNN Pemenang CV | KNN CV F1 | KNN Test F1 | KNN Test Acc | Parity / Ties | DT Pemenang CV | DT CV F1 | DT Test F1 | DT Test Acc | Daun | Beda KNN vs DT |
| --- | --- | ---: | ---: | ---: | :---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1. Baseline (`k=5`, `d=5`) | `ordinal k=5` | 0.8477 | 0.7551 | 0.9075 | 0.9740 / 297 | `ordinal d=5` | 0.6139 | 0.5807 | 0.8526 | 10 | 52 |
| 2. Proposal Sweep | `ordinal k=7` | 0.8596 | 0.8252 | 0.9509 | 0.9884 / 266 | `ordinal d=None` | **0.9573** | **0.9565** | **0.9769** | 73 | 20 |
| 3. Lit-Guided | `vdm_l2 k=5` | 0.9180 | **0.9192** | 0.9653 | **1.0000 / 0** | `gini d=None` | **0.9573** | **0.9565** | **0.9769** | 73 | 17 |
| 4. R2A (Dist + Prune) | `vdm_l2 1/d^2 k=7` | 0.9265 | 0.9102 | 0.9595 | **1.0000 / 0** | `alpha=0, ml=1` | **0.9573** | **0.9565** | **0.9769** | 73 | 13 |
| 5. R2B (L1/IG + Bal) | `vdm_l1 1/d k=9` | **0.9343** | **0.9192** | **0.9682** | **1.0000 / 0** | `unweighted d=None` | **0.9573** | **0.9565** | **0.9769** | 73 | 12 |

### 4.2 Kurva Sensitivitas Hiperparameter & Analisis Overfitting/Underfitting (5-Fold CV)

![Kurva 5-Fold CV Macro-F1 KNN dan Decision Tree beserta garis Train F1](figures/cv_sweeps.svg "Gambar 4. Rata-rata ± 1 SD 5-Fold Stratified CV Macro-F1 pada data latih (n=1.382, split tunggal SEED=42). (a) KNN terhadap nilai k pada 4 representasi kunci: One-hot/Hamming (identik, puncak 0.7190 di k=9), Ordinal (0.8596 di k=7), VDM L2 uniform (0.9180 di k=5), dan VDM L1 + 1/d (0.9343 di k=9). (b) Decision Tree terhadap max_depth (None diplot pada kedalaman aktual ~12), dilengkapi garis putus-putus Train Macro-F1 (Ordinal Gini): d<=5 underfit (Train 0.6113 vs CV 0.6139), sedangkan d=None (Train 1.0000 vs CV 0.9573, Test 0.9565) menggeneralisasi kuat tanpa overfitting berarti.")

Temuan tambahan di luar 4 kurva utama pada Gambar 4 (rincian lengkap di `data/knn_cv_all.csv` dan `data/dt_cv_all.csv`):
- **Normalisasi rentang ordinal `[0, 1]` (`ordinal_scaled`)** menaikkan CV KNN dari `0.8477 ± 0.0564` menjadi `0.8679 ± 0.0249` pada `k=5` (standar deviasi lintas fold turun lebih dari separuh) dan menaikkan `k=1` sebesar `+0.1000` (`0.6805` ke `0.7805`).
- **Pembobotan atribut berbasis *Information Gain* pada VDM justru menurunkan performa** (`ig_vdm_l2`: `0.9072`, `ig_vdm_l1`: `0.8735` vs `vdm_l1` tanpa IG: `0.9343`). Penyebabnya adalah *double-weighting*: VDM secara intrinsik sudah menghasilkan jarak besar pada atribut diskriminatif (`safety`, `persons`) dan jarak kecil pada atribut lemah (`doors`). Mengalikan bobot IG menekan `lug_boot` dan `doors` hingga hampir nol, padahal kedua atribut tersebut merupakan pemutus batas kelas minoritas `good` vs `vgood`.

### 4.3 Evaluasi Per Kelas & Matriks Konfusi Data Uji (`n = 346`)

![Matriks konfusi ternormalisasi per baris untuk 3 model utama pada data uji](figures/confusion_matrices.svg "Gambar 5. Matriks konfusi ternormalisasi per baris (recall) beserta jumlah sampel mentah dalam kurung pada data uji hold-out (n=346: unacc=242, acc=77, good=14, vgood=13; SEED=42). (a) KNN Proposal terbaik (Ordinal k=7, Macro-F1=0.8252): recall kelas good hanya 0.43 (6/14). (b) KNN Literatur terbaik (VDM L1 + 1/d k=9, Macro-F1=0.9192): recall good melonjak ke 0.79 (11/14) dan vgood mencapai 1.00 (13/13). (c) Decision Tree terbaik (Ordinal Gini penuh, Macro-F1=0.9565): kesalahan total hanya 8/346 sampel (good 12/14, vgood 13/13).")

| Kelas (`support`) | Baseline DT `d=5` (P / R / F1) | Proposal KNN `ord k=7` (P / R / F1) | Lit KNN `vdm_l1 k=9` (P / R / F1) | Best DT `gini d=None` (P / R / F1) |
| --- | :---: | :---: | :---: | :---: |
| `unacc` (242) | 0.9605 / 0.9050 / 0.9319 | 0.9718 / 0.9959 / 0.9837 | 0.9958 / 0.9793 / 0.9875 | 0.9837 / 0.9959 / 0.9897 |
| `acc` (77) | 0.6600 / 0.8571 / 0.7458 | 0.9000 / 0.9351 / 0.9172 | 0.9250 / 0.9610 / 0.9427 | 0.9600 / 0.9351 / 0.9474 |
| `good` (14) | 0.0000 / 0.0000 / **0.0000** | 1.0000 / 0.4286 / **0.6000** | 1.0000 / 0.7857 / **0.8800** | 0.9231 / 0.8571 / **0.8889** |
| `vgood` (13) | 0.5556 / 0.7692 / 0.6452 | 0.8333 / 0.7692 / 0.8000 | 0.7647 / 1.0000 / 0.8667 | 1.0000 / 1.0000 / **1.0000** |
| **Accuracy / Macro-F1** | **0.8526 / 0.5807** | **0.9509 / 0.8252** | **0.9682 / 0.9192** | **0.9769 / 0.9565** |

### 4.4 Interpretabilitas Pohon & Tradeoff Pruning (`data/dt_pruning_all.csv`)

![Frontier Pareto tradeoff CV Macro-F1 terhadap jumlah daun Decision Tree](figures/dt_pruning_frontier.svg "Gambar 6. Frontier Pareto antara interpretabilitas (rata-rata jumlah daun, lebih kecil lebih ringkas) dan 5-Fold CV Macro-F1 (±1 SD, data latih n=1.382) untuk cost-complexity pruning (ccp_alpha, 6 konfigurasi) melawan batas ukuran daun minimum (min_samples_leaf, 6 konfigurasi). Cost-complexity pruning mendominasi penuh: ccp_alpha=0.002 memangkas jumlah daun hampir separuh (70.4 menjadi 37.6) sambil mempertahankan CV Macro-F1 0.9337 ± 0.0095.")

Tiga level teratas pohon keputusan (`ordinal`, Gini) sangat mudah dibaca sebagai aturan IF-THEN langsung:
- `IF safety <= low THEN unacc` (langsung memisahkan `465/1.382` data latih secara murni, Gini `0.0000`).
- `ELSE IF persons <= 2 THEN unacc` (langsung memisahkan cabang tidak layak berkapasitas 2 orang).
- `ELSE` pohon memecah berdasarkan `buying` (`low/med` vs `high/vhigh`) dan `maint`, lalu `safety = high` dan `lug_boot` untuk membedakan `acc`, `good`, dan `vgood`.

Pohon penuh (`73` daun) meraih akurasi tertinggi karena merekonstruksi aturan DEX deterministik, sedangkan **`ccp_alpha = 0.002`** memberikan titik kompromi interpretabel terbaik (`37.6` daun, CV Macro-F1 `0.9337 ± 0.0095`). Sebaliknya, `min_samples_leaf >= 2` langsung menurunkan CV (`0.9150`) karena beberapa aturan batas kelas minoritas hanya diwakili 1 sampel pada fold latih.

### 4.5 Penanganan Ketimpangan Kelas & Ablasi Resampling Ketat dalam 5-Fold CV (Eksperimen 6 / R3)

Menjawab masukan *progress report* terkait *resampling* pada data *imbalanced*, Eksperimen 6 (`data/resampling_cv_all.csv`) menguji 5 strategi penanganan ketimpangan **secara ketat di dalam setiap fold latih 5-Fold Stratified CV** (validasi dan data uji tidak pernah disentuh resampler sehingga bebas kebocoran data):

![Perbandingan strategi penanganan imbalance pada 5-Fold CV dan data uji](figures/resampling_ablation.svg "Gambar 7. Perbandingan 5-Fold Stratified CV Macro-F1 (batang, mean ± 1 SD) dan Hold-out Test Macro-F1 (penanda berlian) lintas strategi penanganan ketimpangan kelas untuk (a) Decision Tree dan (b) KNN VDM-L1 + 1/d. Tanpa resampling (None) unggul konsisten di kedua model; SMOTEN dan RandomUnderSampler menurunkan kinerja secara tajam.")

| Model | Strategi | Rata-rata `N` Fold Latih | CV Macro-F1 (mean ± SD) | $\Delta$ CV vs `None` | Test Macro-F1 | Test Accuracy | Test Recall `good` / `vgood` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| Decision Tree (`gini d=None`) | **`none` (tanpa resampling)** | 1.105,6 | **0.9573 ± 0.0334** | `+0.0000` | **0.9565** | 0.9769 | `0.8571` / `1.0000` |
| Decision Tree | `ros` (RandomOverSampler) | 3.097,6 | 0.9497 ± 0.0230 | `-0.0076` | 0.9516 | 0.9827 | `0.8571` / `0.9231` |
| Decision Tree | `class_weight="balanced"` | 1.105,6 | 0.9443 ± 0.0284 | `-0.0130` | 0.9259 | 0.9769 | `0.8571` / `0.7692` |
| Decision Tree | `smoten` (SMOTE kategorikal) | 3.097,6 | 0.9370 ± 0.0292 | `-0.0203` | 0.8641 | 0.9653 | `0.6429` / `0.7692` |
| Decision Tree | `rus` (RandomUnderSampler) | 166,4 | 0.8362 ± 0.0448 | `-0.1211` | 0.8767 | 0.8844 | `0.9286` / `0.9231` |
| KNN (`vdm_l1 1/d k=9`) | **`none` (tanpa resampling)** | 1.105,6 | **0.9343 ± 0.0442** | `+0.0000` | **0.9192** | **0.9682** | `0.7857` / `1.0000` |
| KNN | `ros` (RandomOverSampler) | 3.097,6 | 0.9147 ± 0.0422 | `-0.0196` | 0.8940 | 0.9595 | `0.7143` / `1.0000` |
| KNN | `smoten` (SMOTE kategorikal) | 3.097,6 | 0.8396 ± 0.0301 | `-0.0947` | 0.7916 | 0.9046 | `0.6429` / `0.7692` |
| KNN | `rus` (RandomUnderSampler) | 166,4 | 0.7352 ± 0.0332 | `-0.1991` | 0.7339 | 0.8295 | `0.8571` / `1.0000` |

**Mengapa tidak menggunakan resampling pada UCI Car Evaluation adalah keputusan yang paling valid:**
1. **SMOTE kontinu tidak sah secara tipe data, dan bahkan `SMOTEN` (SMOTE kategorikal) merusak label:** pada produk Kartesian penuh di mana setiap kombinasi fitur unik sudah memiliki satu label pasti dari aturan pakar DEX, sintesis kombinasi baru kelas minoritas oleh `SMOTEN` menghasilkan kombinasi yang sejatinya berlabel `acc` atau `unacc`, sehingga menyuntikkan kontradiksi label (*label noise*) dan menjatuhkan Test Macro-F1 DT menjadi `0.8641` dan KNN menjadi `0.7916`.
2. **`RandomOverSampler` (duplikasi murni) mendistorsi voting KNN & VDM:** salinan identik kelas minoritas membanjiri jendela `k=9` tetangga serta mengubah prior $P(c\mid x_a)$ VDM, menurunkan CV KNN (`-0.0196`) dan DT (`-0.0076`).
3. **`RandomUnderSampler` menghapus batas keputusan unik:** memangkas fold latih dari `1.105,6` menjadi `166,4` baris (membuang ~85% data) merusak struktur ruang fitur, menjatuhkan CV DT `-0.1211` dan KNN `-0.1991`.
4. **Penanganan sah yang diterapkan:** Stratified 80:20 + 5-Fold Stratified CV + evaluasi metrik `macro-F1` + metrik jarak sadar-kelas VDM (yang menjaga validitas data asli tanpa data sintetis sekaligus meraih recall `vgood` `1.0000` pada kedua model).

### 4.6 Analisis Feature Importance: Decision Tree Gini MDI vs SHAP vs LIME (Eksperimen 6 / R3)

Menjawab masukan *progress report* untuk membandingkan `SHAP` dan `LIME` terhadap *feature importance* bawaan Decision Tree, Eksperimen 6 (`data/feature_importance_comparison.csv`, `data/shap_lime_details.json`) mengevaluasi seluruh **`346` sampel uji** menggunakan `DecisionTree.feature_importances_` (Gini MDI), **SHAP `TreeExplainer`** (DT), **SHAP `KernelExplainer`** (ScratchKNN via cache inferensi eksak 1.728-sel dengan `80` baris latar belakang *stratified* nyata dan seluruh `64` koalisi eksak $2^6$), **LIME `LimeTabularExplainer`** (`categorical_features=[0..5]`, `num_samples=500`) pada DT & KNN, serta **Permutation Importance** (drop Test Macro-F1, `30` repetisi):

![Perbandingan feature importance global, SHAP per-kelas, dan penjelasan lokal Test#33](figures/feature_importance_shap_lime.svg "Gambar 8. (a) Proporsi feature importance global ternormalisasi lintas 5 metode (DT Gini MDI, DT SHAP, KNN SHAP, DT LIME, KNN LIME) pada seluruh 346 sampel uji: seluruh 4 metode SHAP & LIME sepakat sempurna (Spearman rho=1.00), sementara DT Gini MDI berbeda (rho=0.77). (b) Heatmap proporsi DT SHAP per kelas menunjukkan buying & maint menyalip menjadi #1–#2 pada kelas good dan lug_boot hampir dua kali lipat pada vgood. (c) Penjelasan lokal SHAP pada Test#33 (doors=2, aktual acc): doors mendorong DT ke acc (+0.162) dan menolak vgood pada KNN (-0.114), namun kalah oleh buying/maint/safety pada KNN.")

| Metode | `safety` | `persons` | `buying` | `maint` | `lug_boot` | `doors` | Peringkat (Terpenting ke Terendah) | Spearman $\rho$ vs `DT Gini MDI` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| **`DT Gini MDI`** | 0.2383 | **0.2788** | 0.1209 | 0.1655 | 0.1322 | 0.0643 | `persons > safety > maint > lug_boot > buying > doors` | `1.0000` |
| **`DT SHAP`** (`TreeExplainer`) | **0.2734** | 0.2667 | 0.1721 | 0.1504 | 0.0937 | 0.0437 | `safety > persons > buying > maint > lug_boot > doors` | **0.7714** |
| **`KNN SHAP`** (`KernelExplainer`) | **0.2856** | 0.2632 | 0.1774 | 0.1558 | 0.0877 | 0.0303 | `safety > persons > buying > maint > lug_boot > doors` | **0.7714** |
| **`DT LIME`** (agregat `n=346`) | **0.3060** | 0.2924 | 0.1335 | 0.1224 | 0.0898 | 0.0559 | `safety > persons > buying > maint > lug_boot > doors` | **0.7714** |
| **`KNN LIME`** (agregat `n=346`) | **0.3091** | 0.2941 | 0.1341 | 0.1236 | 0.0858 | 0.0534 | `safety > persons > buying > maint > lug_boot > doors` | **0.7714** |
| `DT Permutation (F1)` | **0.2493** | 0.1637 | 0.2190 | 0.1700 | 0.1437 | 0.0544 | `safety > buying > maint > persons > lug_boot > doors` | `0.4286` |
| `KNN Permutation (F1)` | **0.2601** | 0.1600 | 0.2285 | 0.1817 | 0.1354 | 0.0344 | `safety > buying > maint > persons > lug_boot > doors` | `0.4286` |

**Kesimpulan tajam perbandingan SHAP & LIME terhadap Decision Tree:**
1. **Sama atau tidak?** **Keempat metode SHAP & LIME (`DT SHAP`, `KNN SHAP`, `DT LIME`, `KNN LIME`) sepakat 100% (Spearman $\rho = 1.0000$ lintas seluruh pasangan)** dengan urutan `safety > persons > buying > maint > lug_boot > doors` — identik dengan peringkat Information Gain dan Cramér's V. Sebaliknya, **`DT Gini MDI` berbeda ($\rho = 0.7714$)** karena menukar `persons` (`27,9%`) di atas `safety` (`23,8%`) serta `lug_boot` (`13,2%`) di atas `buying` (`12,1%`).
2. **Mengapa `DT Gini MDI` berbeda dari SHAP/LIME?** Gini MDI dihitung dari penurunan *impurity* data latih yang dijumlahkan di seluruh `73` daun: setelah `safety = low` langsung murni di root, `persons`, `maint`, dan `lug_boot` dipakai berulang kali di node-node dalam sehingga bobot MDI-nya membengkak. Sebaliknya, SHAP (Lundberg & Lee, 2017) dan LIME (Ribeiro et al., 2016) mengukur kontribusi marginal langsung terhadap probabilitas prediksi pada data uji tak terlihat.
3. **Fitur mana yang penting di kelas minoritas (SHAP per-kelas)?**
   - Pada `unacc` & `acc`, `safety` (`27,4%–30,4%`) dan `persons` (`28,5%–30,4%`) paling dominan.
   - Pada **`good`**, **`buying` (`24,4%` DT / `25,1%` KNN) dan `maint` (`24,6%` DT / `24,9%` KNN) menyalip `safety` dan `persons` menjadi fitur #1–#2!**
   - Pada **`vgood`**, kontribusi **`lug_boot` hampir dua kali lipat** (`8,5%` di `unacc` menjadi `14,6%` di `vgood` pada DT SHAP; `7,6%` menjadi `14,0%` pada KNN SHAP).
   - Digabung dengan bukti *feature-drop* Bagian 2.2, **semua 6 fitur berperan penting**: `safety` & `persons` adalah gerbang kelayakan global, `buying` & `maint` adalah penggerak utama `good`/`vgood`, sedangkan `lug_boot` & `doors` adalah penentu batas kondisional kelas minoritas.

---

## 5. Analisis Sampel Prediksi Berbeda (KNN vs Decision Tree) + Bukti Lokal SHAP & LIME

Tabel berikut merangkum 6 kasus kontras dari `data/disagreement_samples.csv` dan `data/shap_lime_details.json` (melebihi syarat minimum 3 sampel Panduan KOM1327):

| Sumber | ID Uji | Fitur (`buying, maint, doors, persons, lug_boot, safety`) | Aktual | Pred KNN | Pred DT | Diagnosis Penyebab Perbedaan (Aturan / Tetangga + SHAP/LIME Lokal) |
| --- | ---: | --- | :---: | :---: | :---: | --- |
| Baseline (`01`) | `#11` | `med, med, 4, 4, big, high` | `vgood` | `acc` (salah) | `vgood` (benar) | 5 tetangga `ordinal` berjarak seri `d=1.00` (2 `acc`, 2 `vgood`, 1 `unacc`); tie-break suara memilih `acc`. |
| Baseline (`01`) | `#12` | `low, low, 5more, more, small, high` | `good` | `good` (benar) | `vgood` (salah) | DT `max_depth=5` terlalu dangkal sehingga berhenti di `safety > 1.5` sebelum sempat memeriksa `lug_boot = small`. |
| Proposal (`02`) | `#76` | `low, high, 4, 4, med, high` | `vgood` | `acc` (salah) | `vgood` (benar) | Di ruang `ordinal k=7`, 5 dari 7 tetangga berjarak `d=1.00` adalah `acc` sehingga suara `vgood` (2 tetangga) kalah; DT mengikuti aturan eksak `buying<=low & maint=high & doors>=4 & safety=high`. |
| Final R2B/R3 (`05`/`06`) | `#33` | `med, med, 2, 4, med, high` | `acc` | `vgood` (salah, `0.55`) | `acc` (benar, `1.00`) | **SHAP lokal (Gambar 8c):** pada DT, `doors=2` menyumbang `+0.1619` mendorong kuat ke `acc`. Pada KNN, meski `doors=2` menolak `vgood` (`SHAP = -0.1142`, `LIME = -0.0170`), dorongan `maint (+0.1743)`, `buying (+0.1661)`, dan `safety (+0.1623)` mengalahkannya karena beda VDM `doors=2` kecil. |
| Final R2B/R3 (`05`/`06`) | `#59` | `med, high, 4, more, med, med` | `acc` | `acc` (benar, `0.61`) | `unacc` (salah, `1.00`) | Contoh **KNN benar & DT salah** pada DT penuh: cabang dalam DT (`depth=10`) memberi penalti berlebihan pada `maint=high` (`DT SHAP unacc = +0.2430`, `LIME = +0.0913`), sedangkan KNN didorong kuat oleh `persons=more` (`SHAP = +0.1737`, `LIME = +0.2202`) & `safety=med` (`SHAP = +0.0955`, `LIME = +0.1950`). |
| Final R2B/R3 (`05`/`06`) | `#112` | `med, med, 3, 4, med, high` | `acc` | `vgood` (salah, `0.87`) | `good` (salah, `1.00`) | Contoh **kedua model salah** di batas sempit 3 kelas (`acc`/`good`/`vgood`): DT memicu `good` lewat `persons (+0.2391)`, `lug_boot (+0.1731)`, & `doors (+0.1682)`, sedangkan KNN memicu `vgood` lewat `maint (+0.2449)` & `safety (+0.2288)` dengan `doors` hampir netral (`+0.0075`). |

---

## 6. Analisis Kesalahan, Keterbatasan, dan Aspek Etika

1. **Keterbatasan jarak pada atribut kategorikal (inti evaluasi Topik 6):**
   - **Geometri artifisial & skala tidak setara:** kode integer `ordinal` memaksa jarak seragam antartingkat dan memberi bobot kuadrat `2.25x` lebih besar pada atribut 4-level dibanding 3-level; sebaliknya `one-hot`/`Hamming` membuang urutan alami sehingga kehilangan informasi monotonisitas.
   - **Ledakan *distance ties*:** pada ruang kategorikal diskrit, jarak hanya mengambil segelintir nilai diskrit (mis. 7 nilai pada Hamming), menyebabkan `266–346` sampel uji memiliki jarak seri di batas $k$ dan membuat keluaran `KNeighborsClassifier` sensitif terhadap versi pustaka (`1.6.1` vs `1.9.1`). VDM menyelesaikan masalah ini secara tuntas (`0` ties, paritas `1.0000`), namun membutuhkan estimasi probabilitas bersyarat dari label latih.
   - **Sensitivitas voting pada batas tajam:** pada kasus aturan hierarkis diskrit (seperti syarat `doors=2` pada `Test#33`), satu perubahan atribut kritis langsung mengubah kelas tanpa transisi halus; KNN tetap voting dengan tetangga lintas batas, sehingga atribusi SHAP `doors` (`-0.1142`) kalah oleh akumulasi atribut lain.
2. **Keterbatasan sampel minoritas & ketimpangan kelas:** pada split 80:20, data uji hanya memuat `14` sampel `good` dan `13` sampel `vgood`. Satu kesalahan prediksi menggeser recall kelas tersebut sebesar `7,1–7,7` poin persentase. Oleh karena itu, perbandingan model wajib bertumpu pada **5-Fold CV Macro-F1 (mean ± SD)** dan didukung pembacaan matriks konfusi. Seperti dibuktikan di Bagian 4.5, *resampling* sintetis (`SMOTEN`) atau *undersampling* (`RUS`) justru merusak batas aturan deterministik dataset ini.
3. **Keterbatasan generalisasi & etika akademik:** UCI Car Evaluation adalah dataset sintetis-hierarkis (bebas noise) yang diturunkan dari sistem pakar DEX (1988/1997). Hasil evaluasi ini berlaku untuk pembelajaran akademik komparasi metode AI dan **tidak boleh dipakai sebagai rekomendasi pembelian atau penilaian keselamatan kendaraan nyata**.

---

## 7. Panduan Cepat Penyusunan Laporan Akhir & Slide Presentasi

### 7.1 Pemetaan ke Struktur Laporan Akhir (6–10 Halaman, Panduan Bagian 12)
1. **Latar Belakang & Tujuan (0,5–1 hal):** dari Proposal + penekanan perbedaan *instance-based* (jarak) vs *tree-based* (aturan) pada data kategorikal timpang.
2. **Formulasi Masalah, Audit Data & EDA Kategorikal (1,5 hal):** Bagan *critical thinking* (**Gambar 1**), tabel distribusi kelas, **Gambar 2 (`eda_categorical.pdf`)**, **Gambar 3 (`eda_conditional_heatmap.pdf`)**, bukti retensi 6 fitur (*drop `doors`* `-12,9 pp`), dan protokol anti-leakage.
3. **Metode & Justifikasi (1,5–2 hal):** mekanisme `ScratchKNN`, 5 representasi + bukti aljabar `one-hot == Hamming`, VDM (Wilson & Martinez, 1997), `DecisionTreeClassifier`, **kotak hitung manual Gini & Entropy** (Bagian 3.2), serta metode SHAP/LIME & desain ablasi resampling.
4. **Rancangan & Hasil Eksperimen (2,5–3 hal):** Tabel progres 5 eksperimen, **Gambar 4 (`cv_sweeps.pdf` dengan `Train F1`)**, **Gambar 5 (`confusion_matrices.pdf`)**, **Gambar 6 (`dt_pruning_frontier.pdf`)**, **Gambar 7 (`resampling_ablation.pdf`)** + justifikasi mengapa tanpa resampling paling valid, dan **Gambar 8 (`feature_importance_shap_lime.pdf`)** perbandingan SHAP/LIME vs DT Gini MDI.
5. **Analisis Kesalahan, Sampel Berbeda, Keterbatasan & Etika (1,5 hal):** Tabel 6 sampel beda lengkap dengan penjelasan lokal SHAP/LIME (Bagian 5), struktur aturan IF-THEN, serta etika akademik (Bagian 6).
6. **Kesimpulan & Referensi (0,5–1 hal):** rangkuman jawaban RQ1–RQ4 + daftar pustaka Bagian 9.

### 7.2 Rancangan Slide Presentasi (12 Slide — sesuai rentang 8–12 Slide Panduan)
- **Slide 1:** Judul, Anggota Kelompok 29, & Topik 6.
- **Slide 2:** Masalah, Pertanyaan Penelitian, & **Gambar 1 (`critical_thinking_flow.svg`)** alur *critical thinking* step-by-step.
- **Slide 3:** Audit & EDA Kategorikal Pra-Training — **Gambar 2 (`eda_categorical.svg`)** & **Gambar 3 (`eda_conditional_heatmap.svg`)** (bukti 18,6x imbalance & mengapa `doors` wajib dipertahankan).
- **Slide 4:** Metode KNN Mandiri (`ScratchKNN`) & 5 Representasi (bukti `one-hot == Hamming` + VDM nol-ties).
- **Slide 5:** Metode Decision Tree & Peragaan Hitung Manual Gini Root (`safety <= 0.5`, gain `0.07205`, error `1.11e-16`).
- **Slide 6:** **Gambar 4 (`cv_sweeps.svg`)** — Pengaruh `k`, encoding, `max_depth`, & analisis underfitting/overfitting (`Train F1` vs `5-Fold CV`).
- **Slide 7:** Tabel Progres 5 Eksperimen & Paritas vs `KNeighborsClassifier` (ties `297` menjadi `0`, paritas `1.0000`).
- **Slide 8:** **Gambar 5 (`confusion_matrices.svg`)** — Lonjakan recall kelas minoritas `good` & `vgood` pada test set.
- **Slide 9:** **Gambar 7 (`resampling_ablation.svg`)** — Bukti empiris 5-Fold CV mengapa tanpa resampling mengungguli ROS, `balanced`, SMOTEN, dan RUS.
- **Slide 10:** **Gambar 8 (`feature_importance_shap_lime.svg`)** — Perbandingan `DT Gini MDI` vs `SHAP` vs `LIME` ($\rho=0.77$ vs $1.00$), SHAP per-kelas, & lokal `Test#33`.
- **Slide 11:** **Gambar 6 (`dt_pruning_frontier.svg`)** & Kasus Kontras Disagreement (`#33`, `#59`, `#112`) + demo singkat Colab.
- **Slide 12:** Kesimpulan RQ1–RQ4, Keterbatasan, & Etika Akademik.

---

## 8. Ringkasan Artefak Teknis & Pengungkapan Penggunaan AI Generatif

**Ringkasan luaran teknis yang telah dibangun dan diverifikasi:**
- Struktur repositori reproduksibel (`uv`, Python 3.12, verifikasi checksum SHA-256 `car.data`, `SEED=42`) beserta modul inti (`src/data.py`, `src/knn.py`, `src/tree.py`, `src/analysis.py`, `run_experiment.py`, `tests/test_baseline.py`).
- Implementasi `ScratchKNN` dari nol (`predict` & `predict_proba` untuk Euclidean, Manhattan, Hamming; pembobotan `uniform`, `1/d`, `1/d^2`; pengurutan *mergesort* deterministik), uji paritas terhadap `KNeighborsClassifier`, serta verifikasi manual Gini & Entropy terhadap `DecisionTreeClassifier`.
- Rangkaian 6 eksperimen berurutan (Baseline, Proposal Sweep, Lit-Guided VDM/Scaled/Entropy, R2A Distance-Weighted/Pruning, R2B L1/IG/Balanced, dan R3 EDA Feature-Drop + Resampling 5-Fold CV + SHAP/LIME vs DT Gini MDI) dengan protokol anti-leakage teraudit.
- Enam notebook Google Colab mandiri (tanpa ketergantungan `/src`), 11 berkas data CSV/JSON hasil ekstraksi langsung dari log eksperimen, dan 8 grafik vektor siap publikasi (PDF/SVG).

**Draft pernyataan pengungkapan penggunaan AI generatif (Panduan Bagian 2 poin 5 & Bagian 12 poin 5):**
> Dalam pengerjaan proyek ini, asisten AI generatif dimanfaatkan sebagai alat bantu perancangan struktur kode, tinjauan literatur awal, pembuatan templat visualisasi, serta pemeriksaan reproduksibilitas dan pengujian otomatis. Seluruh rancangan eksperimen, kode algoritme KNN mandiri, perhitungan manual Gini/Entropy, analisis EDA/resampling/SHAP/LIME, eksekusi uji coba pada dataset UCI Car Evaluation, dan interpretasi hasil telah diverifikasi, dijalankan ulang (di lingkungan lokal dan Google Colab), serta dipahami oleh anggota kelompok.

---

## 9. Referensi Terverifikasi (Siap Pakai di Laporan)

1. Bohanec, M. (1997). *Car Evaluation* [Dataset]. UCI Machine Learning Repository. <https://archive.ics.uci.edu/dataset/19/car+evaluation>
2. Bohanec, M., Žnidaršič, M., Rajkovič, V., Bratko, I., & Zupan, B. (2013). DEX Methodology: Three Decades of Qualitative Multi-Attribute Modeling. *Informatica*, 37(1), 49–54. <https://openalex.org/W1527015519>
3. Zupan, B., Bohanec, M., Demšar, J., & Bratko, I. (1999). Learning by discovering concept hierarchies. *Artificial Intelligence*, 109(1–2), 211–242. <https://doi.org/10.1016/s0004-3702(99)00008-9>
4. Wilson, D. R., & Martinez, T. R. (1997). Improved Heterogeneous Distance Functions. *Journal of Artificial Intelligence Research*, 6, 1–34. <https://doi.org/10.1613/jair.346>
5. Boriah, S., Chandola, V., & Kumar, V. (2008). Similarity Measures for Categorical Data: A Comparative Evaluation. *Proceedings of the 2008 SIAM International Conference on Data Mining (SDM)*, 243–254. <https://doi.org/10.1137/1.9781611972788.22>
6. Prasath, V. B. S., Alfeilat, H. A. A., Hassanat, A. B. A., Lasassmeh, O., Tarawneh, A. S., Alhasanat, M. B., & Salman, H. S. E. (2019). Effects of Distance Measure Choice on KNN Classifier Performance — A Review. *Big Data* (arXiv:1708.04321). <https://www.alphaxiv.org/pdf/1708.04321?page=34>
7. Chen, R.-C., Dewi, C., Huang, S.-W., & Caraka, R. E. (2020). Selecting critical features for data classification based on machine learning methods. *Journal of Big Data*, 7, 52. <https://doi.org/10.1186/s40537-020-00327-4>
8. Pargent, F., Pfisterer, F., Thomas, J., & Bischl, B. (2022). Regularized target encoding outperforms traditional methods in supervised machine learning with high cardinality features. *Computational Statistics*, 37, 2671–2692 (arXiv:2104.00629). <https://www.alphaxiv.org/pdf/2104.00629?page=6>
9. Zhu, W., Qiu, R., & Fu, Y. (2024). Comparative Study on the Performance of Categorical Variable Encoders in Classification and Regression Tasks. arXiv:2401.09682. <https://www.alphaxiv.org/pdf/2401.09682?page=7>
10. Mantovani, R. G., Horváth, T., Rossi, A. L. D., Cerri, R., Barbon Junior, S., Vanschoren, J., & de Carvalho, A. C. P. L. F. (2024). Better trees: an empirical study on hyperparameter tuning of classification decision tree induction algorithms. *Data Mining and Knowledge Discovery*, 38(3), 1364–1416. <https://doi.org/10.1007/s10618-024-01002-5>
11. Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why Should I Trust You?": Explaining the Predictions of Any Classifier. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD '16)*, 1135–1144 (arXiv:1602.04938). <https://arxiv.org/abs/1602.04938>
12. Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *Advances in Neural Information Processing Systems (NeurIPS)*, 30 (arXiv:1705.07874). <https://arxiv.org/abs/1705.07874>
