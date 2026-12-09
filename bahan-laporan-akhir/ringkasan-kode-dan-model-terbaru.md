# Ringkasan Tambahan — Arsitektur Kode & Model Final Terbaru — Topik 6 (KOM1327)

**Proyek Akhir Kecerdasan Buatan (KOM1327) — Kelompok 29, Ilmu Komputer IPB University**  
**Topik 6:** Analisis Keputusan Evaluasi Kendaraan Menggunakan KNN dan Decision Tree  
**Sifat Dokumen:** Ringkasan tambahan terfokus yang menjelaskan **arsitektur kode terbaru, konfigurasi model final, dan hasil evaluasi/interpretabilitas akhir** (tanpa narasi sejarah optimisasi multi-ronde). Untuk riwayat lengkap 6 tahap optimisasi dari Baseline hingga model final beserta peragaan hitung manual Gini/Entropy, rujuk dokumen utama [`ringkasan-hasil-dan-bahan-laporan.md`](ringkasan-hasil-dan-bahan-laporan.md).  
**Tanggal:** 9 Desember 2026 (Batas akhir pengumpulan: Sabtu, 12 Desember 2026 pukul 23.59 WIB)

---

## 1. Ringkasan Eksekutif Model Final

Pipeline terbaru menggunakan dua model akhir pada dataset **UCI Car Evaluation** (`1.728` baris, `6` fitur kategorikal, `4` kelas, pembagian tunggal Stratified 80:20 `SEED=42` menghasilkan `1.382` data latih dan `346` data uji, validasi **5-Fold Stratified CV** dengan metrik utama **macro-F1**):

| Model Final | Representasi & Konfigurasi | 5-Fold CV Macro-F1 (mean ± SD) | CV Accuracy | Test Macro-F1 | Test Accuracy | Kesalahan Uji (`n=346`) | Catatan Verifikasi |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Decision Tree Final** | `ordinal`, `criterion="gini"`, `max_depth=None` (`depth=12`, `73` daun) | **0.9573 ± 0.0334** | **0.9834** | **0.9565** | **0.9769** | `8 / 346` | Verifikasi manual Gini root galat `1.11e-16` |
| **KNN Mandiri Final (`ScratchKNN`)** | **VDM** (24-dim, fit ketat per fold), jarak `manhattan` (`L1`), bobot `1/d`, `k=9` | **0.9343 ± 0.0442** | 0.9638 | **0.9192** | **0.9682** | `11 / 346` | Paritas `1.0000` vs `KNeighborsClassifier`, `0` *distance ties*, galat `predict_proba` $< 10^{-12}$ |

**Inti temuan dari pipeline terbaru:**
1. **Seluruh 6 fitur wajib dipertahankan:** meskipun `doors` tampak tidak signifikan secara univariat ($\chi^2$ `p = 0.320`, Cramér's V `0.0448`), membuang `doors` pada 5-Fold CV menjatuhkan CV Macro-F1 Decision Tree sebesar `-0.1288` dan KNN sebesar `-0.1033`.
2. **Tanpa resampling (`none`) paling valid secara empiris:** uji 5 strategi penanganan ketimpangan kelas ketat di dalam tiap fold CV membuktikan `none` mengungguli `RandomOverSampler`, `class_weight="balanced"`, `SMOTEN`, dan `RandomUnderSampler` pada kedua model.
3. **Konsensus interpretabilitas SHAP/LIME vs Gini MDI:** seluruh 4 metode berbasis penjelasan (**DT SHAP**, **KNN SHAP**, **DT LIME**, **KNN LIME**) sepakat **100%** (Spearman $\rho = 1.0000$) dengan peringkat `safety > persons > buying > maint > lug_boot > doors`, sedangkan **`DecisionTree.feature_importances_` (Gini MDI)** berbeda ($\rho = 0.7714$) karena mengakumulasi penurunan *impurity* latih di seluruh `73` daun dalam.
4. **Opsi pohon ringkas (jika diperlukan untuk interpretabilitas):** varian *cost-complexity pruning* `ccp_alpha=0.002` memangkas rata-rata daun dari `70.4` menjadi `37.6` dengan CV Macro-F1 `0.9337 ± 0.0095` (rincian di `data/dt_pruning_all.csv` dan `figures/dt_pruning_frontier.pdf`).

---

## 2. Arsitektur Kode Terbaru & Cara Kerja Tiap Modul

Kode terbaru tersusun secara modular untuk lingkungan lokal (`uv`, Python `3.12`) dan tersedia pula dalam versi notebook Google Colab mandiri tanpa folder `/src`.

### 2.1 Peta Modul Repositori Terbaru

| Berkas | Peran Utama | Fungsi / Kelas Inti |
| --- | --- | --- |
| `data/car.data` | Dataset mentah UCI Car Evaluation (`1.728` baris, `6` fitur + `class`) | Integritas dikunci SHA-256 `b703a9ac69f11e64ce8c223c0a40de4d2e9d769f7fb20be5f8f2e8a619893d83` |
| `src/data.py` | Pemuatan, audit kebersihan, split anti-leakage, dan encoding fitur | `load_dataset`, `audit_dataset`, `make_split`, `encode_features` (`ordinal`/`ordinal_scaled`/`onehot`/`raw_cat`), `fit_vdm_lookup`, `transform_ordinal_to_vdm`, `encode_vdm` |
| `src/knn.py` | Implementasi KNN dari nol (murni NumPy) + uji paritas | `pairwise_distances` (`euclidean`/`manhattan`/`hamming`), `vote_probabilities` (`uniform`/`distance`/`inv_dist_sq` dengan aturan *exact-match* `d=0`), `ScratchKNN` (`mergesort` deterministik), `check_knn_parity` |
| `src/tree.py` | Pelatihan Decision Tree, hitung manual impurity, dan jejak aturan | `gini_impurity`, `entropy_impurity`, `manual_impurity_split`, `train_decision_tree`, `verify_root_impurity`, `explain_tree_path` |
| `src/analysis.py` | Tiga modul analisis terbaru (EDA, resampling CV, SHAP/LIME) | `compute_categorical_eda`, `evaluate_feature_subsets_cv`, `evaluate_resampling_cv_and_test`, `build_memoized_knn_proba`, `compute_feature_importance_and_local_explanations` |
| `run_experiment.py` | Skrip orkestrasi utama 3 tahap (durasi ~83 detik di CPU lokal) | `main()` — menjalankan Tahap 1 (EDA + *feature-drop*), Tahap 2 (ablasi resampling CV + hold-out test), dan Tahap 3 (DT Gini MDI vs SHAP vs LIME + 5 kasus lokal) |
| `tests/test_baseline.py` | Pengujian otomatis kebenaran algoritme & anti-leakage | `test_distance_axioms_and_toy_knn`, `test_onehot_euclidean_equals_scaled_hamming`, `test_baseline_pipeline_checks`, `test_r3_analysis_checks` |
| `pyproject.toml` | Daftar dependensi terkunci (`uv.lock`) | `numpy`, `pandas`, `scikit-learn`, `scipy`, `imbalanced-learn`, `shap`, `lime` |

### 2.2 Padanan Notebook Google Colab Mandiri (Tanpa `/src`)

Untuk menjalankan langsung di browser tanpa konfigurasi lokal (berkas notebook diunggah terpisah bersama repositori kode tim):
- **Pipeline Analisis & Model Final Lengkap (17 sel, 7 grafik inline, otomatis unduh `car.data` + cek SHA-256):** `06_eda_resampling_shap_lime_colab.ipynb`
- **Pelatihan & Evaluasi Hold-out Model Final KNN VDM-L1 & Decision Tree (lengkap dengan confusion matrix & daftar *disagreement*):** `05_r2b_ig_weighted_vdm_balanced_dt_colab.ipynb`

### 2.3 Mekanisme Teknis Utama pada Kode Terbaru

1. **Representasi VDM Anti-Leakage (`src/data.py`):**
   - Untuk setiap atribut $a \in \{1..6\}$ dan nilai kategori $x_a$, fungsi `fit_vdm_lookup` menghitung vektor probabilitas kelas bersyarat $[P(c \mid x_a)]_{c=1}^{4}$ **hanya dari data latih fold aktif** (Wilson & Martinez, 1997).
   - Keenam atribut menghasilkan vektor kontinu berdimensi $6 \times 4 = 24$, misalnya pada data latih untuk `safety`: `low` $\mapsto [1.0000, 0.0000, 0.0000, 0.0000]$, `med` $\mapsto [0.6236, 0.3085, 0.0678, 0.0000]$, dan `high` $\mapsto [0.4739, 0.3609, 0.0522, 0.1130]$.
   - Karena jarak Manhattan ($L_1$) antarvektor probabilitas bernilai kontinu, *boundary ties* pada batas $k=9$ menjadi **`0`** (`paritas = 1.0000`).
2. **KNN Mandiri Berbobot Jarak (`src/knn.py`):**
   - `ScratchKNN(k=9, metric="manhattan", weights="distance")` menghitung jarak $L_1$ penuh, memilih 9 tetangga terdekat menggunakan `np.argsort(..., kind="mergesort")` agar urutan deterministik lintas mesin, dan memberi bobot $w_i = 1/d_i$ (jika ada jarak tepat nol $d_i = 0$, hanya tetangga *exact-match* yang diberi bobot seragam, selaras dengan perilaku `KNeighborsClassifier`).
   - Metode `predict_proba` telah diverifikasi cocok terhadap `KNeighborsClassifier(algorithm="brute")` dengan galat mutlak maksimum $< 10^{-12}$.
3. **Decision Tree & Verifikasi Root (`src/tree.py`):**
   - `train_decision_tree` melatih `DecisionTreeClassifier(criterion="gini", max_depth=None, random_state=42)` pada encoding `ordinal` berurutan (`low=0..vhigh=3`, `2=0..5more=3`, `2=0..more=2`, `small=0..big=2`, `low=0..high=2`).
   - Pohon memilih `safety <= 0.50` sebagai root split (cabang kiri `safety = low` langsung murni `465/465` kelas `unacc`, penurunan Gini $\Delta G = 0.072050$, galat verifikasi terhadap `dt.tree_.impurity` sebesar `1.11e-16`).
4. **Akselerasi Eksak SHAP untuk `ScratchKNN` (`src/analysis.py`):**
   - Karena ruang input UCI Car Evaluation berhingga tepat $4 \times 4 \times 4 \times 3 \times 3 \times 3 = 1.728$ kombinasi, `build_memoized_knn_proba` menghitung probabilitas `ScratchKNN` secara eksak untuk seluruh `1.728` sel sekali saja dan menyimpannya dalam tabel *lookup* (`galat = 0` hingga `< 1e-15` dibanding inferensi langsung).
   - Hasilnya, `shap.KernelExplainer` dapat mengevaluasi seluruh **`346` sampel uji** dengan `80` baris latar belakang nyata terstratifikasi dan seluruh $2^6 = 64$ koalisi fitur secara eksak dalam waktu kurang dari satu menit.

---

## 3. Tahap 1 — Audit Data, EDA Kategorikal Pra-Training, & Retensi Fitur

### 3.1 Audit Kebersihan & Sifat Produk Kartesian

Audit oleh `audit_dataset` dan `compute_categorical_eda` (`data/eda_categorical_summary.json`) memastikan:
- **Kebersihan:** `1.728` baris, `6` fitur kategorikal, `0` nilai hilang, `0` baris duplikat (ejaan asli `car.data`: `vhigh`, `5more`).
- **Struktur produk Kartesian penuh (`1.728 / 1.728` kombinasi unik):** seluruh distribusi marginal fitur seragam sempurna (`432` baris per kategori pada fitur 4-level; `576` baris per kategori pada fitur 3-level) dan **maksimum Cramér's V antar-pasangan fitur $(X_i, X_j)$ tepat `0.000000`**. Karena itu, scatterplot, boxplot, dan heatmap korelasi antar-fitur X tidak bermakna untuk dataset ini; EDA yang tepat adalah distribusi kelas target, heatmap probabilitas bersyarat $P(\text{class}\mid x_j)$, dan uji asosiasi fitur ke target.
- **Ketimpangan kelas (`18,62x`):** `unacc = 1.210 (70,02%)`, `acc = 384 (22,22%)`, `good = 69 (3,99%)`, `vgood = 65 (3,76%)`.

![Distribusi kelas target dan ablasi pembuangan fitur pada 5-Fold CV](figures/eda_categorical.svg "Gambar 1. (a) Distribusi 4 kelas UCI Car Evaluation (n=1.728, rasio 18,62x) yang mendasari pemakaian Stratified split/CV dan macro-F1. (b) Bukti empiris 5-Fold Stratified CV pada data latih (n=1.382): membuang doors menurunkan CV Macro-F1 DT sebesar 0,1288 dan KNN 0,1033; membuang doors + lug_boot menjatuhkannya 0,3477 (DT) dan 0,3268 (KNN).")

![Heatmap probabilitas bersyarat P(class|fitur) dan asosiasi fitur terhadap target](figures/eda_conditional_heatmap.svg "Gambar 2. (a) Probabilitas bersyarat P(class | nilai fitur) pada seluruh 21 kategori (n=1.728): safety=low dan persons=2 100% unacc, sedangkan vgood hanya muncul saat safety=high dan lug_boot != small. (b) Asosiasi univariat Cramér's V dan Information Gain tiap fitur terhadap target.")

### 3.2 Asosiasi Target & Bukti Empiris Retensi 6 Fitur (`data/feature_drop_cv.csv`)

| Fitur | Cramér's V (`n=1.728`) | $\chi^2$ `p-value` | IG (`bit`, full) | Keputusan |
| --- | ---: | ---: | ---: | --- |
| `safety` | **0.3724** | `2.39e-100` | 0.2622 | **Pertahankan** (gerbang kelayakan #1) |
| `persons` | **0.3278** | `4.04e-77` | 0.2197 | **Pertahankan** (gerbang kelayakan #2) |
| `buying` | 0.1911 | `5.93e-36` | 0.0964 | **Pertahankan** (penentu harga & `good`/`vgood`) |
| `maint` | 0.1661 | `2.55e-26` | 0.0737 | **Pertahankan** (penentu biaya & `good`) |
| `lug_boot` | 0.1242 | `1.03e-09` | 0.0300 | **Pertahankan** (syarat batas `vgood`) |
| `doors` | 0.0448 | `3.20e-01` (ns) | 0.0045 | **WAJIB Pertahankan** (fitur interaksi batas minoritas) |

| Model Final | Subset Fitur | CV Macro-F1 (mean ± SD) | $\Delta$ F1 vs All-6 | CV Accuracy | CV Recall `good` / `vgood` |
| --- | --- | ---: | ---: | ---: | :---: |
| Decision Tree (`gini d=None`) | `all_6` (6 fitur) | **0.9573 ± 0.0334** | `+0.0000` | 0.9834 | `0.8909` / `0.9600` |
| Decision Tree | `drop_doors` (5 fitur) | 0.8285 ± 0.0390 | **-0.1288 ± 0.0144** | 0.9334 | `0.6909` / `0.7127` |
| Decision Tree | `drop_doors_lug_boot` (4 fitur) | 0.6096 ± 0.0410 | **-0.3477 ± 0.0271** | 0.8661 | `0.2727` / `0.4436` |
| KNN (`vdm_l1 1/d k=9`) | `all_6` (6 fitur) | **0.9343 ± 0.0442** | `+0.0000` | 0.9638 | `0.9091` / `0.9818` |
| KNN | `drop_doors` (5 fitur) | 0.8310 ± 0.0491 | **-0.1033 ± 0.0323** | 0.9341 | `0.6909` / `0.7327` |
| KNN | `drop_doors_lug_boot` (4 fitur) | 0.6075 ± 0.0407 | **-0.3268 ± 0.0362** | 0.8654 | `0.2909` / `0.4255` |

---

## 4. Tahap 2 — Performa Hold-out Model Final & Validasi Resampling Imbalance

### 4.1 Evaluasi Per Kelas & Matriks Konfusi Data Uji (`n = 346`)

| Kelas (`support`) | KNN Final (`vdm_l1 1/d k=9`) — P / R / F1 | Decision Tree Final (`ordinal gini d=None`) — P / R / F1 |
| --- | :---: | :---: |
| `unacc` (242) | 0.9958 / 0.9793 / 0.9875 | 0.9837 / 0.9959 / 0.9897 |
| `acc` (77) | 0.9250 / 0.9610 / 0.9427 | 0.9600 / 0.9351 / 0.9474 |
| `good` (14) | 1.0000 / 0.7857 / 0.8800 | 0.9231 / 0.8571 / 0.8889 |
| `vgood` (13) | 0.7647 / 1.0000 / 0.8667 | 1.0000 / 1.0000 / **1.0000** |
| **Accuracy / Macro-F1** | **0.9682 / 0.9192** | **0.9769 / 0.9565** |

![Matriks konfusi ternormalisasi per baris pada data uji hold-out](figures/confusion_matrices.svg "Gambar 3. Matriks konfusi ternormalisasi per baris (recall) beserta jumlah sampel mentah pada data uji (n=346). Fokus model final pada panel (b) KNN VDM-L1 + 1/d k=9 (Macro-F1 0.9192, Akurasi 96.82%, recall vgood 1.00 dan good 0.79) serta panel (c) Decision Tree Gini penuh (Macro-F1 0.9565, Akurasi 97.69%, hanya 8/346 kesalahan); panel (a) menjadi acuan pembanding KNN ordinal k=7.")

### 4.2 Ablasi Resampling Imbalance Ketat di Dalam 5-Fold CV (`data/resampling_cv_all.csv`)

Setiap resampler (`ROS`, `SMOTEN`, `RUS`) hanya di-`fit` pada fold latih di dalam 5-Fold CV; fold validasi dan data uji tidak pernah disentuh resampler sehingga bebas *data leakage*.

![Perbandingan strategi penanganan imbalance pada 5-Fold CV dan data uji](figures/resampling_ablation.svg "Gambar 4. Perbandingan 5-Fold CV Macro-F1 (batang, mean ± 1 SD) dan Hold-out Test Macro-F1 (berlian) lintas strategi resampling pada (a) Decision Tree final dan (b) KNN final. Strategi tanpa resampling (None) unggul konsisten di kedua model.")

| Model Final | Strategi | Rata-rata `N` Fold Latih | CV Macro-F1 (mean ± SD) | $\Delta$ CV vs `None` | Test Macro-F1 | Test Accuracy | Test Recall `good` / `vgood` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| Decision Tree | **`none` (tanpa resampling)** | 1.105,6 | **0.9573 ± 0.0334** | `+0.0000` | **0.9565** | 0.9769 | `0.8571` / `1.0000` |
| Decision Tree | `ros` (RandomOverSampler) | 3.097,6 | 0.9497 ± 0.0230 | `-0.0076` | 0.9516 | 0.9827 | `0.8571` / `0.9231` |
| Decision Tree | `class_weight="balanced"` | 1.105,6 | 0.9443 ± 0.0284 | `-0.0130` | 0.9259 | 0.9769 | `0.8571` / `0.7692` |
| Decision Tree | `smoten` (SMOTE kategorikal) | 3.097,6 | 0.9370 ± 0.0292 | `-0.0203` | 0.8641 | 0.9653 | `0.6429` / `0.7692` |
| Decision Tree | `rus` (RandomUnderSampler) | 166,4 | 0.8362 ± 0.0448 | `-0.1211` | 0.8767 | 0.8844 | `0.9286` / `0.9231` |
| KNN | **`none` (tanpa resampling)** | 1.105,6 | **0.9343 ± 0.0442** | `+0.0000` | **0.9192** | **0.9682** | `0.7857` / `1.0000` |
| KNN | `ros` (RandomOverSampler) | 3.097,6 | 0.9147 ± 0.0422 | `-0.0196` | 0.8940 | 0.9595 | `0.7143` / `1.0000` |
| KNN | `smoten` (SMOTE kategorikal) | 3.097,6 | 0.8396 ± 0.0301 | `-0.0947` | 0.7916 | 0.9046 | `0.6429` / `0.7692` |
| KNN | `rus` (RandomUnderSampler) | 166,4 | 0.7352 ± 0.0332 | `-0.1991` | 0.7339 | 0.8295 | `0.8571` / `1.0000` |

**Alasan teknis mengapa tidak memakai resampling paling valid:**
- Pada produk Kartesian deterministik DEX (Bohanec et al., 2013), setiap kombinasi kategori sudah memiliki tepat satu label pasti. Sintesis kombinasi baru oleh `SMOTEN` menciptakan kontradiksi label (*label noise*), `ROS` mendistorsi voting `k=9` dan tabel probabilitas VDM, sedangkan `RUS` membuang ~85% data batas keputusan (`1.105,6` menjadi `166,4` baris).
- Penanganan ketimpangan yang tepat adalah **Stratified 80:20 + 5-Fold Stratified CV + evaluasi `macro-F1` + metrik jarak VDM**.

---

## 5. Tahap 3 — Interpretabilitas Global & Lokal (DT Gini MDI vs SHAP vs LIME)

### 5.1 Perbandingan Feature Importance Global (`n = 346` Uji, `data/feature_importance_comparison.csv`)

![Perbandingan global DT Gini MDI vs SHAP vs LIME, SHAP per-kelas, dan penjelasan lokal Test#33](figures/feature_importance_shap_lime.svg "Gambar 5. (a) Proporsi feature importance global lintas 5 metode: keempat metode SHAP & LIME sepakat sempurna (Spearman rho=1.00), sedangkan DT Gini MDI berbeda (rho=0.77). (b) Heatmap DT SHAP per kelas menunjukkan buying & maint menjadi #1–#2 pada kelas good dan lug_boot naik hampir dua kali lipat pada vgood. (c) Penjelasan lokal SHAP Test#33 (doors=2, aktual acc): doors mendorong DT ke acc (+0.162), sementara pada KNN sinyal tolak doors (-0.114) kalah oleh buying/maint/safety.")

| Metode | `safety` | `persons` | `buying` | `maint` | `lug_boot` | `doors` | Peringkat Fitur | Spearman $\rho$ vs `DT Gini MDI` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| **`DT Gini MDI`** | 0.2383 | **0.2788** | 0.1209 | 0.1655 | 0.1322 | 0.0643 | `persons > safety > maint > lug_boot > buying > doors` | `1.0000` |
| **`DT SHAP`** (`TreeExplainer`) | **0.2734** | 0.2667 | 0.1721 | 0.1504 | 0.0937 | 0.0437 | `safety > persons > buying > maint > lug_boot > doors` | **0.7714** |
| **`KNN SHAP`** (`KernelExplainer`) | **0.2856** | 0.2632 | 0.1774 | 0.1558 | 0.0877 | 0.0303 | `safety > persons > buying > maint > lug_boot > doors` | **0.7714** |
| **`DT LIME`** (`n=346`, `500` sampel) | **0.3060** | 0.2924 | 0.1335 | 0.1224 | 0.0898 | 0.0559 | `safety > persons > buying > maint > lug_boot > doors` | **0.7714** |
| **`KNN LIME`** (`n=346`, `500` sampel) | **0.3091** | 0.2941 | 0.1341 | 0.1236 | 0.0858 | 0.0534 | `safety > persons > buying > maint > lug_boot > doors` | **0.7714** |
| `DT Permutation (F1)` | **0.2493** | 0.1637 | 0.2190 | 0.1700 | 0.1437 | 0.0544 | `safety > buying > maint > persons > lug_boot > doors` | `0.4286` |
| `KNN Permutation (F1)` | **0.2601** | 0.1600 | 0.2285 | 0.1817 | 0.1354 | 0.0344 | `safety > buying > maint > persons > lug_boot > doors` | `0.4286` |

**Mengapa `DT Gini MDI` berbeda dari SHAP/LIME?**
- `DT Gini MDI` mengakumulasi penurunan *impurity* data latih di seluruh `73` daun: begitu `safety=low` tuntas murni di root, `persons`, `maint`, dan `lug_boot` dipakai berulang di node dalam sehingga bobot MDI-nya membesar.
- Sebaliknya, **SHAP** (Lundberg & Lee, 2017) dan **LIME** (Ribeiro et al., 2016) mengukur kontribusi marginal langsung terhadap probabilitas prediksi pada `346` sampel uji, dan sepakat penuh lintas kedua model ($\rho = 1.0000$).
- **Dinamika per kelas (SHAP):** `safety` & `persons` dominan di `unacc`/`acc`, namun pada **`good`** fitur **`buying` (`24,4%` DT / `25,1%` KNN) dan `maint` (`24,6%` / `24,9%`) naik menjadi #1–#2**, sedangkan pada **`vgood`** porsi **`lug_boot` hampir dua kali lipat** (`8,5%` menjadi `14,6%` DT; `7,6%` menjadi `14,0%` KNN).

### 5.2 Studi Kasus Lokal *Disagreement* Model Final (`12 / 346` Sampel Berbeda)

Dari `12` sampel uji yang diprediksi berbeda oleh KNN final dan Decision Tree final (`data/shap_lime_details.json`), empat kasus representatif memperlihatkan perilaku kedua paradigma secara kontras:

| ID Uji | Fitur (`buying, maint, doors, persons, lug_boot, safety`) | Aktual | Pred KNN (prob) | Pred DT (prob) | Penjelasan Lokal SHAP & LIME |
| ---: | --- | :---: | :---: | :---: | --- |
| `#33` | `med, med, 2, 4, med, high` | `acc` | `vgood` (`0.55`, salah) | `acc` (`1.00`, benar) | Pada DT, `doors=2` mendorong kuat ke `acc` (`SHAP = +0.1619`). Pada KNN, sinyal tolak `doors=2` terhadap `vgood` (`SHAP = -0.1142`, `LIME = -0.0170`) kalah oleh akumulasi `maint (+0.1743)`, `buying (+0.1661)`, dan `safety (+0.1623)`. |
| `#59` | `med, high, 4, more, med, med` | `acc` | `acc` (`0.61`, benar) | `unacc` (`1.00`, salah) | **Contoh KNN benar & DT salah:** cabang dalam DT memberi penalti berlebih pada `maint=high` (`SHAP unacc = +0.2430`, `LIME = +0.0913`), sedangkan KNN didorong kuat ke `acc` oleh `persons=more` (`SHAP = +0.1737`, `LIME = +0.2202`) & `safety=med` (`SHAP = +0.0955`, `LIME = +0.1950`). |
| `#112` | `med, med, 3, 4, med, high` | `acc` | `vgood` (`0.87`, salah) | `good` (`1.00`, salah) | **Contoh kedua model salah** di batas sempit 3 kelas: DT memicu `good` lewat `persons (+0.2391)`, `lug_boot (+0.1731)`, & `doors (+0.1682)`; KNN memicu `vgood` lewat `maint (+0.2449)` & `safety (+0.2288)` dengan `doors` hampir netral (`+0.0075`). |
| `#117` | `low, med, 3, 4, med, high` | `good` | `vgood` (`0.88`, salah) | `good` (`1.00`, benar) | DT menjaga syarat batas `doors=3` (`SHAP good = +0.1058`) bersama `persons (+0.2500)` & `buying (+0.1938)`; KNN tertarik tetangga `vgood` oleh `safety (+0.2430)` & `buying (+0.2127)` dengan `doors` lemah (`+0.0287`). |

---

## 6. Reproduksibilitas, Pengujian Otomatis, & Etika Akademik

### 6.1 Cara Menjalankan Ulang Kode Terbaru

- **Lingkungan lokal (`uv`, Python 3.12):**
  ```bash
  uv sync --locked
  uv run --locked python tests/test_baseline.py
  PYTHONUNBUFFERED=1 uv run --locked python run_experiment.py
  ```
- **Google Colab (tanpa instalasi lokal maupun `/src`):** buka langsung `06_eda_resampling_shap_lime_colab.ipynb` (dari repositori kode tim) dan jalankan *Run All* (`0` error; seluruh metrik kunci diverifikasi otomatis di sel terakhir).
- **Cakupan pengujian otomatis (`tests/test_baseline.py`):** memverifikasi aksioma metrik jarak, ekuivalensi `one-hot` vs `Hamming`, integritas `car.data` & VDM, sifat produk Kartesian (`max Cramér's V antar-X = 0.0`), paritas `ScratchKNN.predict_proba` vs `KNeighborsClassifier` (`< 1e-12`) & cache 1.728-sel (`< 1e-15`), serta keseimbangan eksak resampler.

### 6.2 Keterbatasan & Etika Akademik

- UCI Car Evaluation adalah dataset sintetis-hierarkis bebas *noise* dari sistem pakar DEX (1988/1997). Hasil evaluasi ini murni untuk pembelajaran akademik perbandingan algoritme AI dan **tidak boleh digunakan sebagai dasar rekomendasi pembelian atau penilaian keselamatan kendaraan nyata**.
- Pada split 80:20, kelas minoritas `good` (`14` sampel uji) dan `vgood` (`13` sampel uji) berukuran kecil sehingga satu kesalahan menggeser recall `7,1–7,7` poin persentase; evaluasi utama selalu bertumpu pada **5-Fold Stratified CV Macro-F1 (mean ± SD)**.

**Draft pernyataan pengungkapan penggunaan AI generatif (siap disalin ke laporan akhir):**
> Dalam pengerjaan proyek ini, asisten AI generatif dimanfaatkan sebagai alat bantu perancangan struktur kode, tinjauan literatur awal, pembuatan templat visualisasi, serta pemeriksaan reproduksibilitas dan pengujian otomatis. Seluruh rancangan eksperimen, kode algoritme KNN mandiri, perhitungan manual Gini/Entropy, analisis EDA/resampling/SHAP/LIME, eksekusi uji coba pada dataset UCI Car Evaluation, dan interpretasi hasil telah diverifikasi, dijalankan ulang (di lingkungan lokal dan Google Colab), serta dipahami oleh anggota kelompok.

---

## 7. Referensi Utama Pipeline Terbaru

1. Bohanec, M. (1997). *Car Evaluation* [Dataset]. UCI Machine Learning Repository. <https://archive.ics.uci.edu/dataset/19/car+evaluation>
2. Bohanec, M., Žnidaršič, M., Rajkovič, V., Bratko, I., & Zupan, B. (2013). DEX Methodology: Three Decades of Qualitative Multi-Attribute Modeling. *Informatica*, 37(1), 49–54. <https://openalex.org/W1527015519>
3. Wilson, D. R., & Martinez, T. R. (1997). Improved Heterogeneous Distance Functions. *Journal of Artificial Intelligence Research*, 6, 1–34. <https://doi.org/10.1613/jair.346>
4. Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why Should I Trust You?": Explaining the Predictions of Any Classifier. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD '16)*, 1135–1144 (arXiv:1602.04938). <https://arxiv.org/abs/1602.04938>
5. Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *Advances in Neural Information Processing Systems (NeurIPS)*, 30 (arXiv:1705.07874). <https://arxiv.org/abs/1705.07874>
6. Mantovani, R. G., Horváth, T., Rossi, A. L. D., Cerri, R., Barbon Junior, S., Vanschoren, J., & de Carvalho, A. C. P. L. F. (2024). Better trees: an empirical study on hyperparameter tuning of classification decision tree induction algorithms. *Data Mining and Knowledge Discovery*, 38(3), 1364–1416. <https://doi.org/10.1007/s10618-024-01002-5>
