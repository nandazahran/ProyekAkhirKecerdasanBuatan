# Ringkasan Hasil & Bahan Laporan Akhir (Berbasis 1 Notebook Final Tunggal) — Topik 6 (KOM1327)

**Proyek Akhir Kecerdasan Buatan (KOM1327) — Kelompok 29, Ilmu Komputer IPB University**  
**Topik 6:** Analisis Keputusan Evaluasi Kendaraan Menggunakan KNN dan Decision Tree  
**Basis Kode:** Satu notebook Google Colab mandiri utuh — **`FINAL_Topik6_KNN_DecisionTree_Colab.ipynb`** (tanpa folder `/src`, otomatis memasang dependensi, otomatis mengunduh `car.data` + cek SHA-256, dan bebas kebocoran data uji)  
**Tanggal:** 9 Desember 2026 (Batas akhir pengumpulan: Sabtu, 12 Desember 2026 pukul 23.59 WIB)

---

## Paket Bahan Siap Pakai

Seluruh angka, tabel, bukti matematis, dan grafik dalam dokumen ini bersumber langsung dari rangkaian eksperimen terverifikasi yang seluruhnya dapat dijalankan ulang **dalam satu berkas Google Colab tunggal (`FINAL_Topik6_KNN_DecisionTree_Colab.ipynb`)** tanpa perlu memasang proyek lokal maupun memisahkan folder `/src`:

- **Dokumen Ini (Siap Baca dengan Grafik Terpasang):**
  - `ringkasan-hasil-berbasis-notebook-final.pdf` & `ringkasan-hasil-berbasis-notebook-final.html` — Versi siap baca/cetak dan web mandiri offline (seluruh 8 grafik sudah terpasang langsung di dalam dokumen).
  - `ringkasan-hasil-berbasis-notebook-final.md` — Sumber teks Markdown bagi penyusun laporan Word/Google Docs/LaTeX.
- **Satu Notebook Final Tunggal (diunggah terpisah bersama kode tim):**
  - `FINAL_Topik6_KNN_DecisionTree_Colab.ipynb` — Menggabungkan seluruh alur kerja dalam 9 bagian terurut (**Bagian 0–8**, 19 sel, 8 grafik inline, verifikasi otomatis paritas 100% di akhir notebook).
- **8 Grafik Jadi Siap Tempel (`figures/`, tersedia lengkap dalam PNG 300 DPI siap tempel Word/Docs/Canva/PowerPoint, PDF vektor untuk LaTeX, & SVG):**
  - `figures/critical_thinking_flow.png` / `.pdf` / `.svg` — Diagram alur *critical thinking* step-by-step lintas 6 tahap eksperimen
  - `figures/eda_categorical.png` / `.pdf` / `.svg` — Distribusi 4 kelas target (imbalance 18,6x) & bukti penurunan CV saat `doors`/`lug_boot` dibuang
  - `figures/eda_conditional_heatmap.png` / `.pdf` / `.svg` — Heatmap probabilitas bersyarat $P(\text{class}\mid x_j)$ seluruh 21 kategori & peringkat IG/Cramér's V
  - `figures/cv_sweeps.png` / `.pdf` / `.svg` — Kurva 5-Fold CV KNN vs `k` dan Decision Tree vs `max_depth` beserta garis `Train F1` (underfitting/overfitting)
  - `figures/confusion_matrices.png` / `.pdf` / `.svg` — Matriks konfusi ternormalisasi per baris (recall) pada data uji (`n=346`)
  - `figures/dt_pruning_frontier.png` / `.pdf` / `.svg` — Frontier Pareto tradeoff CV Macro-F1 vs jumlah daun (`ccp_alpha` vs `min_samples_leaf`)
  - `figures/resampling_ablation.png` / `.pdf` / `.svg` — Perbandingan 5-Fold CV & Hold-out Test lintas strategi resampling (`none`, `balanced`, `ROS`, `SMOTEN`, `RUS`)
  - `figures/feature_importance_shap_lime.png` / `.pdf` / `.svg` — Perbandingan global `DT Gini MDI` vs `SHAP` vs `LIME`, heatmap SHAP per-kelas, dan penjelasan lokal `Test#33`
- **11 Tabel Data Terstruktur (`data/` — siap buka di Excel/Google Sheets):**
  - `data/experiment_summary.csv`, `data/knn_cv_all.csv`, `data/dt_cv_all.csv`, `data/dt_pruning_all.csv`, `data/confusion_matrices.json`, `data/disagreement_samples.csv`, `data/eda_categorical_summary.json`, `data/feature_drop_cv.csv`, `data/resampling_cv_all.csv`, `data/feature_importance_comparison.csv`, dan `data/shap_lime_details.json`.

---

## 1. Ringkasan Eksekutif & Jawaban Pertanyaan Penelitian (RQ1–RQ4)

Seluruh hasil dalam `FINAL_Topik6_KNN_DecisionTree_Colab.ipynb` menjawab empat pertanyaan penelitian Proposal Kelompok 29 sekaligus seluruh masukan evaluasi *progress report*:

1. **RQ1 — Seberapa baik KNN dan Decision Tree pada UCI Car Evaluation (diukur dengan macro-F1)?**
   - **Decision Tree (`ordinal`, Gini, `max_depth=None`, kedalaman aktual `12`, `73` daun)** menjadi model terbaik secara keseluruhan dengan **5-Fold CV Macro-F1 `0.9573 ± 0.0334`** (CV Accuracy `0.9834`) dan **Test Macro-F1 `0.9565`** (Test Accuracy `0.9769`, kelas `vgood` sempurna `1.0000` dan `good` `0.8889`).
   - **KNN Mandiri (`ScratchKNN`)** pada konfigurasi Proposal standar (`ordinal + Euclidean`, `k=7`) meraih **CV Macro-F1 `0.8596 ± 0.0507`** dan **Test Macro-F1 `0.8252`** (Test Accuracy `0.9509`), masih lemah pada kelas minoritas `good` (`recall = 0.4286`). Dengan metrik jarak kategorikal berbasis literatur — **Value Difference Metric (VDM) $q=1$ (Manhattan) + bobot jarak $1/d$ pada `k=9`** (Wilson & Martinez, 1997) — kinerja KNN melonjak ke **CV Macro-F1 `0.9343 ± 0.0442`**, **Test Accuracy `0.9682`**, dan **Test Macro-F1 `0.9192`**, mempersempit selisih terhadap Decision Tree dari `0.1313` menjadi hanya `0.0373`.
2. **RQ2 — Bagaimana encoding (`one-hot`, `ordinal`, `Hamming`) dan nilai `k` memengaruhi KNN?**
   - **Pengaruh representasi jauh lebih besar daripada nilai `k`:** `one-hot + Euclidean` (dengan `drop=None`) dan `Hamming` terbukti **identik secara matematis** ($d_{\text{Euclidean}}(\text{one-hot}) = \sqrt{12 \, d_{\text{Hamming}}}$) pada seluruh $k \in \{1..15\}$ dengan puncak CV hanya `0.7190` (`k=9`). Encoding `ordinal` berurutan melonjakkan CV ke `0.8596` (`k=7`), normalisasi rentang `[0, 1]` menaikkan puncak ke `0.8679 ± 0.0249` (`k=5`, standar deviasi turun lebih dari separuh), dan VDM menembus `0.9180` (`L2 uniform`) hingga `0.9343` (`L1 + 1/d`, `k=9`) sambil menghapus seluruh *distance ties* (`297` menjadi `0`).
   - Nilai `k` terlalu kecil (`k=1`) sensitif terhadap batas lokal, sedangkan `k` terlalu besar (`k=15`) menenggelamkan kelas minoritas `good`/`vgood` (~4% data) oleh mayoritas `unacc` (70%).
3. **RQ3 — Bagaimana `max_depth` memengaruhi Decision Tree, dan atribut apa penentu utamanya?**
   - Pada `max_depth = 2..5`, pohon mengalami *underfitting* berat (CV Macro-F1 `0.3605..0.6139`; pada `d=5`, kelas `good` memiliki `F1 = 0.0000` karena pohon terlalu dangkal untuk membelah syarat `lug_boot` dan `doors`). Pelepasan kedalaman ke `d=6` (`0.8105`), `d=8` (`0.9020`), hingga `d=None` (`0.9573`, kedalaman aktual `12`) menghilangkan *underfitting* tanpa memicu *overfitting* karena dataset dibangkitkan dari aturan hierarkis deterministik DEX (Bohanec et al., 2013; Zupan et al., 1999).
   - **Konsensus Feature Importance:** keempat metode berbasis penjelasan (**DT SHAP**, **KNN SHAP**, **DT LIME**, **KNN LIME**) sepakat **100%** (Spearman $\rho = 1.0000$) dengan urutan **`safety > persons > buying > maint > lug_boot > doors`** (identik dengan Information Gain & Cramér's V). Sebaliknya, **`DecisionTree.feature_importances_` (Gini MDI)** berbeda ($\rho = 0.7714$: `persons > safety > maint > lug_boot > buying > doors`) karena MDI mengakumulasi penurunan *impurity* latih di seluruh 73 daun dalam. Meski `doors` paling kecil secara global, **semua 6 fitur wajib dipertahankan**: membuang `doors` menjatuhkan CV Macro-F1 DT sebesar `-0.1288` dan KNN `-0.1033`.
4. **RQ4 — Pada sampel atau kelas mana kedua model berbeda atau salah, dan mengapa?**
   - Kesalahan terkonsentrasi pada perbatasan kelas minoritas **`good` (14 sampel uji)** dan **`vgood` (13 sampel uji)** serta kasus tepi `acc` vs `unacc` yang membutuhkan kombinasi 4–5 atribut sekaligus (terutama `lug_boot` dan `doors`). Jumlah prediksi berbeda antara KNN dan Decision Tree menyusut dari `52/346` (Baseline) menjadi `20/346` (Proposal) dan hanya `12/346` (Model Final), dan mekanismenya dibedah langsung melalui atribusi lokal **SHAP & LIME** (Bagian 5 & Bagian 6).

---

## 2. Peta Lengkap 1 Notebook Final Tunggal & Alur *Critical Thinking*

### 2.1 Struktur `FINAL_Topik6_KNN_DecisionTree_Colab.ipynb` (Tanpa `/src`)

Seluruh alur implementasi, pengujian otomatis, optimisasi, hingga interpretabilitas tersusun rapi dalam satu berkas notebook tunggal dengan batas anti-leakage tegas (**Bagian 1–5 hanya menyentuh data latih; data uji baru dibuka di Bagian 6–7**):

| Bagian di Notebook | Fungsi Utama di Dalam Notebook | Status Data Uji | Output & Verifikasi Kunci |
| --- | --- | :---: | --- |
| **Bagian 0** | Instalasi dependensi otomatis Colab (`shap`, `lime`, `imbalanced-learn`, `scipy`, `matplotlib`) | Tidak tersentuh | Lingkungan siap pakai di Google Colab |
| **Bagian 1** | Auto-download `car.data` + cek SHA-256, audit `1.728` baris, split Stratified 80:20 (`SEED=42`), implementasi inti `ScratchKNN` / VDM / Manual Gini-Entropy / cache 1.728-sel, & *self-check* pada irisan latih | **0 sentuhan** | `one-hot == sqrt(12*Hamming)` (`1e-12`), paritas `predict_proba < 1e-12`, cache `< 1e-15` |
| **Bagian 2** | EDA kategorikal pra-training (produk Kartesian, Cramér's V antar-X = `0`, heatmap $P(\text{class}\mid x_j)$) + uji 5-Fold CV *feature-drop* (`all_6`, `drop_doors`, `drop_doors_lug_boot`) | **0 sentuhan** | 3 grafik inline; bukti `drop_doors` menurunkan CV `-0.1288` (DT) & `-0.1033` (KNN) |
| **Bagian 3** | Peragaan hitung manual Gini Impurity & Entropy Root Node (`N=1.382`: `safety <= 0.50` vs `persons <= 0.50`) + verifikasi vs `dt.tree_.impurity` | **0 sentuhan** | $\Delta G = 0.072050$, $\text{IG} = 0.221744$ bit, galat mesin `1.11e-16` |
| **Bagian 4** | Seleksi model ketat 5-Fold Stratified CV: KNN sweep (`k=[1..15]` × 8 representasi/bobot), DT sweep (`max_depth=[2..None]` + `Train F1`), & kurva Pareto pruning (`ccp_alpha` vs `min_samples_leaf`) | **0 sentuhan** | Grafik 3-panel; pemenang CV: KNN `vdm_l1 1/d k=9` (`0.9343`), DT `ordinal Gini d=None` (`0.9573`), opsi ringkas `ccp_alpha=0.002` (`37.6` daun) |
| **Bagian 5** | Ablasi penanganan imbalance (*resampling*: `none`, `class_weight="balanced"`, `ROS`, `SMOTEN`, `RUS`) ketat di dalam tiap fold 5-Fold CV | **0 sentuhan** | Bukti 5-Fold CV: `none` unggul di DT (`0.9573`) & KNN (`0.9343`) |
| **Bagian 6** | Evaluasi hold-out akhir (`n=346`): tabel progres Baseline sampai Final, paritas & *ties*, `classification_report` per kelas, Matriks Konfusi 3-panel, konfirmasi hold-out resampling, & aturan 3 level teratas pohon | **Evaluasi akhir** | 2 grafik inline; DT Test F1 `0.9565` (Acc `97,69%`), KNN Test F1 `0.9192` (Acc `96,82%`, `0` ties, paritas `1.0000`) |
| **Bagian 7** | Interpretabilitas `DT Gini MDI` vs `SHAP` (DT & KNN) vs `LIME` (DT & KNN) + `Permutation F1` (`n=346`), korelasi Spearman, heatmap SHAP per kelas, & lokal 5 sampel *disagreement* | **Analisis akhir** | 2 grafik inline; Spearman SHAP/LIME `1.0000` vs DT Gini MDI `0.7714`; bedah lokal `Test#33`, `#59`, `#89`, `#112`, `#117` |
| **Bagian 8** | Verifikasi otomatis 18 `assert` paritas metrik kunci & ringkasan eksekutif | Ringkasan | Memastikan seluruh angka laporan 100% reproduksibel |

### 2.2 Alur *Critical Thinking* Step-by-Step Pemecahan Masalah

Rangkaian pengembangan model dalam notebook tunggal ini disusun sebagai siklus berpikir kritis berurutan (*diagnosis masalah* lalu *hipotesis berbasis literatur* lalu *verifikasi terkontrol anti-leakage*):

![Alur critical thinking step-by-step Kelompok 29 lintas 6 tahap eksperimen](figures/critical_thinking_flow.svg "Gambar 1. Alur critical thinking step-by-step dari audit & EDA kategorikal pra-training hingga validasi akhir (feature-drop, resampling CV, dan SHAP/LIME). Setiap peningkatan dipicu oleh diagnosis terukur dari tahap sebelumnya.")

| Tahap | Pertanyaan / Masalah Terdiagnosis | Keputusan & Hipotesis | Bukti Terukur |
| --- | --- | --- | --- |
| **1. Audit & EDA Kategorikal** | Dataset 100% kategorikal dengan ketimpangan `18,62x` (`70,0%` vs `3,8%`); plot numerik tidak cocok dan korelasi antar-X = `0`. | Gunakan Stratified 80:20, 5-Fold Stratified CV, metrik `macro-F1`, heatmap $P(\text{class}\mid x_j)$, dan uji *feature-drop*. | Produk Kartesian `1.728/1.728`; `safety=low` 100% `unacc`; membuang `doors` merusak CV `-12,9 pp` (DT) / `-10,3 pp` (KNN). |
| **2. Baseline (`k=5`, `d=5`)** | Seberapa baik konfigurasi awal? DT `d=5` underfit parah (`good` F1 `0,000`) dan KNN punya `297` *distance ties*. | Sweep `max_depth` sampai penuh (`None`) dan sweep `k` × 3 encoding (`ordinal`, `onehot`, `hamming`). | Baseline DT Test F1 `0.5807` (Acc `0.8526` menipu); KNN Test F1 `0.7551` (`52` beda). |
| **3. Proposal Sweep** | Mengapa `one-hot` & `Hamming` identik (`0.7190`), dan mengapa KNN `ordinal k=7` (`0.8252`) tertinggal dari DT penuh (`0.9565`)? | Buktikan aljabar $d_{\text{OH}} = \sqrt{12 d_{\text{Ham}}}$; diagnosis bias skala 4-level vs 3-level & *boundary ties* (`266`). | DT `d=None` melonjak ke Test F1 `0.9565`; celah terhadap KNN masih `0.1313`. |
| **4. Perbaikan Berbasis Literatur (VDM & Entropy)** | Bisakah metrik jarak kategorikal berbasis literatur (Wilson & Martinez, 1997) menghapus ties dan mengangkat kelas minoritas KNN? | Uji `ordinal_scaled [0,1]`, VDM `q=2` (fit ketat per fold), dan bandingkan `Entropy` vs `Gini` pada DT. | VDM menghapus seluruh ties (`297` menjadi `0`, paritas `1.0000`) dan mengangkat KNN Test F1 `0.8252` menjadi `0.9192`. |
| **5. Tuning Jarak & Pruning Pareto** | Tetangga terdekat kalah voting mayoritas; pohon penuh punya `73` daun; kelas minoritas hanya 4%. | Uji bobot jarak `1/d`, `1/d^2`, VDM-L1, bobot IG, pruning Pareto (`ccp_alpha` vs `min_leaf`), dan `class_weight="balanced"`. | VDM-L1 + `1/d` (`k=9`) tembus CV `0.9343` (Test Acc `0.9682`); `ccp_alpha=0.002` pangkas daun jadi `37.6`; bobot IG gagal (*double-weighting*). |
| **6. Validasi Final (Retensi Fitur, Resampling, SHAP/LIME)** | Perlukah membuang fitur IG kecil, melakukan resampling imbalance, dan apakah SHAP/LIME sepakat dengan `DT.feature_importances_`? | Uji 5-Fold CV *feature-drop*, ablasi resampling (`ROS`/`SMOTEN`/`RUS`) ketat dalam fold CV, serta `SHAP` & `LIME` penuh (`n=346`). | Seluruh 6 fitur wajib dipertahankan; **tanpa resampling menang** di DT & KNN; SHAP/LIME sepakat 100% ($\rho=1.00$) sementara DT Gini MDI berbeda ($\rho=0.77$). |

---

## 3. Audit Data, EDA Kategorikal Pra-Training, & Protokol Anti-Leakage

### 3.1 Audit Kebersihan Dataset UCI Car Evaluation (Notebook Bagian 1)

- **Sumber & integritas:** `car.data` (UCI Machine Learning Repository, ID 19), diunduh otomatis dan dikunci SHA-256 `b703a9ac69f11e64ce8c223c0a40de4d2e9d769f7fb20be5f8f2e8a619893d83` (ejaan asli `vhigh`, `5more`).
- **Kebersihan sempurna:** `1.728` baris, `6` fitur kategorikal, `0` nilai hilang, `0` baris duplikat (kombinasi penuh Cartesian $4 \times 4 \times 4 \times 3 \times 3 \times 3 = 1.728$). Tahap *cleaning* terverifikasi tanpa imputasi atau penghapusan baris.
- **Aturan domain terverifikasi:** seluruh `576` baris dengan `safety = low` berkelas `unacc` (`100%`), seluruh `576` baris dengan `persons = 2` berkelas `unacc` (`100%`), dan seluruh `65` baris `vgood` hanya muncul pada `safety = high` (`100%`).

| Kelas | Total (`n=1.728`) | Proporsi | Train 80% (`n=1.382`) | Test 20% (`n=346`) |
| --- | ---: | ---: | ---: | ---: |
| `unacc` | 1.210 | 70,02% | 968 | 242 |
| `acc` | 384 | 22,22% | 307 | 77 |
| `good` | 69 | 3,99% | 55 | 14 |
| `vgood` | 65 | 3,76% | 52 | 13 |

### 3.2 EDA Kategorikal Pra-Training & Bukti Retensi 6 Fitur (Notebook Bagian 2)

1. **Mengapa scatterplot, boxplot, dan correlation heatmap antar-fitur X tidak tepat:** seluruh fitur bersifat kategorikal diskrit, dan audit membuktikan dataset adalah **produk Kartesian penuh (`1.728/1.728`)** dengan marginal seragam (`432` per kategori untuk fitur 4-level; `576` per kategori untuk fitur 3-level) serta **maksimum Cramér's V antar-pasangan fitur $(X_i, X_j)$ tepat `0.000000`**.
2. **EDA kategorikal yang sah:** distribusi ketimpangan kelas target (`18,62x`), heatmap probabilitas bersyarat $P(\text{class}\mid x_j)$ seluruh 21 kategori, dan uji asosiasi fitur terhadap target (Cramér's V, uji $\chi^2$, Information Gain) yang dilanjutkan verifikasi **ablasi *feature-drop* 5-Fold CV**.

![Distribusi kelas target dan ablasi pembuangan fitur pada 5-Fold CV](figures/eda_categorical.svg "Gambar 2. (a) Distribusi 4 kelas UCI Car Evaluation (n=1.728) menunjukkan ketimpangan ekstrem 18,62x (unacc 70,0% vs vgood 3,8%), membenarkan pemilihan macro-F1 dan Stratified CV. (b) Bukti empiris 5-Fold CV (data latih n=1.382): membuang doors (meski tidak signifikan univariat p=0,320) menjatuhkan CV Macro-F1 Decision Tree -0,1288 dan KNN -0,1033; membuang doors + lug_boot menjatuhkannya -0,3477 dan -0,3268.")

![Heatmap probabilitas bersyarat P(class|fitur) dan asosiasi fitur terhadap target](figures/eda_conditional_heatmap.svg "Gambar 3. (a) Heatmap probabilitas bersyarat P(class | nilai fitur) pada dataset bersih penuh (n=1.728) untuk seluruh 21 kategori pada 6 atribut; safety=low dan persons=2 100% unacc, sedangkan vgood hanya muncul saat safety=high dan lug_boot != small. (b) Asosiasi univariat tiap fitur terhadap target menggunakan Cramér's V dan Information Gain (bit).")

| Fitur | Cramér's V (`n=1.728`) | $\chi^2$ `p-value` | IG (`bit`, full) | IG Ternormalisasi (train) | Keputusan Seleksi Fitur |
| --- | ---: | ---: | ---: | ---: | --- |
| `safety` | **0.3724** | `2.39e-100` | 0.2622 | 2.3138 | **Pertahankan** — penentu utama #1 (root split) |
| `persons` | **0.3278** | `4.04e-77` | 0.2197 | 1.8907 | **Pertahankan** — penentu utama #2 (level 2) |
| `buying` | 0.1911 | `5.93e-36` | 0.0964 | 0.8436 | **Pertahankan** — penentu harga & kelas `good`/`vgood` |
| `maint` | 0.1661 | `2.55e-26` | 0.0737 | 0.6814 | **Pertahankan** — penentu biaya & kelas `good` |
| `lug_boot` | 0.1242 | `1.03e-09` | 0.0300 | 0.2414 | **Pertahankan** — syarat kritis kelas `vgood` (`small` = 0% `vgood`) |
| `doors` | 0.0448 | `3.20e-01` (ns) | 0.0045 | 0.0291 | **WAJIB Pertahankan** — fitur interaksi kondisional batas minoritas |

| Model Final | Subset Fitur | CV Macro-F1 (mean ± SD) | $\Delta$ F1 vs All-6 | CV Accuracy | CV Recall `good` / `vgood` |
| --- | --- | ---: | ---: | ---: | :---: |
| Decision Tree (`ordinal`, Gini, `d=None`) | `all_6` (6 fitur) | **0.9573 ± 0.0334** | `+0.0000` | 0.9834 | `0.8909` / `0.9600` |
| Decision Tree | `drop_doors` (5 fitur) | 0.8285 ± 0.0390 | **-0.1288 ± 0.0144** | 0.9334 | `0.6909` / `0.7127` |
| Decision Tree | `drop_doors_lug_boot` (4 fitur) | 0.6096 ± 0.0410 | **-0.3477 ± 0.0271** | 0.8661 | `0.2727` / `0.4436` |
| KNN (`VDM-L1 + 1/d`, `k=9`) | `all_6` (6 fitur) | **0.9343 ± 0.0442** | `+0.0000` | 0.9638 | `0.9091` / `0.9818` |
| KNN | `drop_doors` (5 fitur) | 0.8310 ± 0.0491 | **-0.1033 ± 0.0323** | 0.9341 | `0.6909` / `0.7327` |
| KNN | `drop_doors_lug_boot` (4 fitur) | 0.6075 ± 0.0407 | **-0.3268 ± 0.0362** | 0.8654 | `0.2909` / `0.4255` |

### 3.3 Protokol Anti-Leakage & Justifikasi 5 Representasi Fitur

- **Pembagian tunggal & steril:** Stratified split 80:20 (`SEED = 42`). Seluruh transformasi (encoder, scaler `[0, 1]`, tabel probabilitas VDM, bobot IG, dan resampler) serta *self-check* di Bagian 1–5 hanya memakai data latih (`1.382` baris); `346` sampel uji hanya dipakai pada evaluasi hold-out akhir dan interpretabilitas di Bagian 6–7.
- **Lima representasi yang diuji di Bagian 4:**
  1. **`one-hot` (`drop=None`, 21 dim) + Euclidean** dan **`raw_cat` (6 dim) + Hamming:** jika dua mobil berbeda pada $m$ dari 6 atribut, tiap perbedaan menyumbang $(1-0)^2 + (0-1)^2 = 2$ pada kuadrat Euclidean vektor one-hot, sehingga:
     $$d_{\text{Euclidean}}(\phi_{\text{OH}}(x), \phi_{\text{OH}}(y)) = \sqrt{2m} = \sqrt{12 \, d_{\text{Hamming}}(x, y)}.$$
     Karena $\sqrt{12 \, d}$ monoton naik sempurna, urutan tetangga keduanya identik (terverifikasi selisih `0` di seluruh $k \in \{1..15\}$, selaras dengan Prasath et al., 2019). Pemakaian `drop=None` wajib dijaga agar jarak antarkategori tetap simetris.
  2. **`ordinal` (6 dim) + Euclidean:** memetakan urutan alami tiap atribut (`buying`/`maint`: `low=0..vhigh=3`, `doors`: `2=0..5more=3`, `persons`: `2=0..more=2`, `lug_boot`: `small=0..big=2`, `safety`: `low=0..high=2`).
  3. **`ordinal_scaled` `[0, 1]` (6 dim) + Euclidean:** menormalisasi rentang tiap atribut pada data latih (`rn_diff`, Wilson & Martinez, 1997) agar atribut 4-level tidak otomatis berbobot kuadrat $2,25\times$ lebih besar dari atribut 3-level (`safety`, `persons`).
  4. **Value Difference Metric / VDM (24 dim, `q=2` Euclidean & `q=1` Manhattan):** memetakan tiap nilai kategori $x_a$ ke vektor probabilitas kelas bersyarat $[P(c \mid x_a)]_{c=1}^{4}$ yang diestimasi ketat pada fold latih (Wilson & Martinez, 1997, Eq. 8–10). Contoh untuk `safety` pada data latih: `low` $\mapsto [1.0000,\ 0.0000,\ 0.0000,\ 0.0000]$, `med` $\mapsto [0.6236,\ 0.3085,\ 0.0678,\ 0.0000]$, dan `high` $\mapsto [0.4739,\ 0.3609,\ 0.0522,\ 0.1130]$.

---

## 4. Implementasi Mandiri (`ScratchKNN`) & Peragaan Manual Gini / Entropy

### 4.1 `ScratchKNN` & Uji Paritas vs `KNeighborsClassifier` (Notebook Bagian 1 & 6)

`ScratchKNN` diimplementasikan murni dengan NumPy (`euclidean`/`manhattan`/`hamming`, pemilihan $k$ tetangga dengan `np.argsort(..., kind="mergesort")` agar urutan seri deterministik lintas mesin, `predict` & `predict_proba` berbobot `uniform`, `1/d`, dan `1/d^2` dengan aturan *exact-match* `d=0` selaras scikit-learn):

- **Seluruh sampel *non-tie*:** `0` perbedaan (`100%` cocok) termasuk `predict_proba` dengan galat $< 10^{-12}$.
- **Sampel *distance tie* pada ruang diskrit:** `ordinal` `k=5` memiliki `297/346` *boundary ties* (`k=7`: `266/346`; `onehot`/`hamming`: `346/346`), memicu perbedaan kecil paritas (`97,40%`–`98,84%` di `sklearn 1.9.1`, `99,71%` di `sklearn 1.6.1`) murni akibat tie-breaking internal `argpartition` scikit-learn.
- **Pada VDM:** jarak kontinu dari $P(c \mid x_a)$ menurunkan *boundary ties* dari **`297` menjadi `0`**, menghasilkan paritas eksak **`1.0000` (`0/346` beda)**.

### 4.2 Peragaan Perhitungan Manual Gini Impurity & Entropy Root Node (Notebook Bagian 3, `N = 1.382`)

Komposisi data latih: `unacc = 968`, `acc = 307`, `good = 55`, `vgood = 52` ($N = 1.382$).

**Langkah 1 — Impurity Parent Node:**
$$G(S) = 1 - \left[\left(\frac{968}{1382}\right)^2 + \left(\frac{307}{1382}\right)^2 + \left(\frac{55}{1382}\right)^2 + \left(\frac{52}{1382}\right)^2\right] = 1 - (0.490606 + 0.049347 + 0.001584 + 0.001416) = \mathbf{0.457045}$$

$$H(S) = -\sum_{c} p_c \log_2(p_c) = \mathbf{1.205103}\text{ bit}$$

**Langkah 2 — Kandidat Split 1: `safety <= 0.50` (`safety = low` vs `safety in {med, high}`):**
- **Cabang kiri ($S_L$, `safety = low`, $n_L = 465$):** `unacc = 465`, lainnya `0` (murni):
  $$G(S_L) = 1 - \left(\frac{465}{465}\right)^2 = \mathbf{0.000000}, \qquad H(S_L) = \mathbf{0.000000}$$
- **Cabang kanan ($S_R$, `safety in {med, high}`, $n_R = 917$):** `503 unacc, 307 acc, 55 good, 52 vgood`:
  $$G(S_R) = 1 - \left[\left(\frac{503}{917}\right)^2 + \left(\frac{307}{917}\right)^2 + \left(\frac{55}{917}\right)^2 + \left(\frac{52}{917}\right)^2\right] = \mathbf{0.580222}, \qquad H(S_R) = \mathbf{1.482009}$$
- **Impurity terbobot & penurunan impurity (*gain*):**
  $$G_{\text{split}}(\text{safety}) = \frac{465}{1382}(0) + \frac{917}{1382}(0.580222) = \mathbf{0.384995} \implies \Delta G = 0.457045 - 0.384995 = \mathbf{0.072050}$$
  $$H_{\text{split}}(\text{safety}) = \frac{917}{1382}(1.482009) = \mathbf{0.983359} \implies \text{IG} = 1.205103 - 0.983359 = \mathbf{0.221744}\text{ bit}$$

**Langkah 3 — Pembanding Kandidat Split 2: `persons <= 0.50` (`persons = 2` vs `persons in {4, more}`):**
- Cabang kiri ($n_L = 457$, seluruhnya `unacc`): $G(S_L) = 0.000000$; cabang kanan ($n_R = 925$: `511/307/55/52`): $G(S_R) = 0.577970$, $H(S_R) = 1.476640$.
- $G_{\text{split}}(\text{persons}) = \frac{925}{1382}(0.577970) = 0.386847 \implies \Delta G = \mathbf{0.070198}$ ($\text{IG} = \mathbf{0.216759}$ bit).

**Kesimpulan verifikasi:** karena $\Delta G(\text{safety}) = 0.072050 > \Delta G(\text{persons}) = 0.070198$, `DecisionTreeClassifier` memilih `safety <= 0.50` sebagai root split. Perbandingan terhadap `dt.tree_.impurity` menghasilkan galat mutlak maksimum **`1.11e-16`** (presisi mesin IEEE-754).

---

## 5. Hasil Lengkap Optimisasi, Resampling, & Interpretabilitas (Notebook Bagian 4–7)

### 5.1 Progres Lintas 5 Tahap Pengembangan Model (Notebook Bagian 6)

| Tahap | KNN Pemenang CV | KNN CV F1 | KNN Test F1 | KNN Test Acc | Parity / Ties | DT Pemenang CV | DT CV F1 | DT Test F1 | DT Test Acc | Daun | Beda KNN vs DT |
| --- | --- | ---: | ---: | ---: | :---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1. Baseline (`k=5`, `d=5`) | `ordinal k=5` | 0.8477 | 0.7551 | 0.9075 | 0.9740 / 297 | `ordinal d=5` | 0.6139 | 0.5807 | 0.8526 | 10 | 52 |
| 2. Proposal Sweep | `ordinal k=7` | 0.8596 | 0.8252 | 0.9509 | 0.9884 / 266 | `ordinal d=None` | **0.9573** | **0.9565** | **0.9769** | 73 | 20 |
| 3. Lit-Guided (VDM L2) | `vdm_l2 k=5` | 0.9180 | **0.9192** | 0.9653 | **1.0000 / 0** | `gini d=None` | **0.9573** | **0.9565** | **0.9769** | 73 | 17 |
| 4. Dist-W VDM & Pruning | `vdm_l2 1/d^2 k=7` | 0.9265 | 0.9102 | 0.9595 | **1.0000 / 0** | `alpha=0, ml=1` | **0.9573** | **0.9565** | **0.9769** | 73 | 13 |
| 5. **FINAL (VDM-L1 + 1/d)** | `vdm_l1 1/d k=9` | **0.9343** | **0.9192** | **0.9682** | **1.0000 / 0** | `unweighted d=None` | **0.9573** | **0.9565** | **0.9769** | 73 | 12 |

### 5.2 Kurva Sensitivitas Hiperparameter & Analisis Overfitting/Underfitting (Notebook Bagian 4)

![Kurva 5-Fold CV Macro-F1 KNN dan Decision Tree beserta garis Train F1](figures/cv_sweeps.svg "Gambar 4. Rata-rata ± 1 SD 5-Fold Stratified CV Macro-F1 pada data latih (n=1.382, split tunggal SEED=42). (a) KNN terhadap nilai k pada 4 representasi kunci: One-hot/Hamming (identik, puncak 0.7190 di k=9), Ordinal (0.8596 di k=7), VDM L2 uniform (0.9180 di k=5), dan VDM L1 + 1/d (0.9343 di k=9). (b) Decision Tree terhadap max_depth (None di kedalaman aktual ~12), dilengkapi garis putus-putus Train Macro-F1 (Ordinal Gini): d<=5 underfit (Train 0.6113 vs CV 0.6139), sedangkan d=None (Train 1.0000 vs CV 0.9573, Test 0.9565) menggeneralisasi kuat tanpa overfitting berarti.")

Temuan tambahan dari kurva CV di Bagian 4 (rincian di `data/knn_cv_all.csv` & `data/dt_cv_all.csv`):
- **Normalisasi rentang `[0, 1]` (`ordinal_scaled`)** menaikkan CV KNN `k=5` dari `0.8477 ± 0.0564` menjadi `0.8679 ± 0.0249` (standar deviasi lintas fold turun lebih dari separuh).
- **Pembobotan atribut berbasis *Information Gain* pada VDM justru menurunkan performa** (`ig_vdm_l1`: `0.8735` vs `vdm_l1` tanpa IG: `0.9343`) akibat *double-weighting*: VDM secara intrinsik sudah memberi bobot besar pada `safety`/`persons`, sehingga perkalian IG menekan `lug_boot` dan `doors` hingga hampir nol dan merusak pemisah `good`/`vgood`.

### 5.3 Evaluasi Per Kelas & Matriks Konfusi Data Uji (Notebook Bagian 6, `n = 346`)

![Matriks konfusi ternormalisasi per baris untuk 3 model utama pada data uji](figures/confusion_matrices.svg "Gambar 5. Matriks konfusi ternormalisasi per baris (recall) beserta jumlah sampel mentah pada data uji hold-out (n=346: unacc=242, acc=77, good=14, vgood=13; SEED=42). (a) KNN Proposal terbaik (Ordinal k=7, Macro-F1=0.8252): recall good hanya 0.43 (6/14). (b) KNN Final (VDM L1 + 1/d k=9, Macro-F1=0.9192): recall good melonjak ke 0.79 (11/14) dan vgood 1.00 (13/13). (c) Decision Tree Final (Ordinal Gini penuh, Macro-F1=0.9565): total kesalahan hanya 8/346 sampel (good 12/14, vgood 13/13).")

| Kelas (`support`) | Baseline DT `d=5` (P / R / F1) | Proposal KNN `ord k=7` (P / R / F1) | Final KNN `vdm_l1 k=9` (P / R / F1) | Final DT `gini d=None` (P / R / F1) |
| --- | :---: | :---: | :---: | :---: |
| `unacc` (242) | 0.9605 / 0.9050 / 0.9319 | 0.9718 / 0.9959 / 0.9837 | 0.9958 / 0.9793 / 0.9875 | 0.9837 / 0.9959 / 0.9897 |
| `acc` (77) | 0.6600 / 0.8571 / 0.7458 | 0.9000 / 0.9351 / 0.9172 | 0.9250 / 0.9610 / 0.9427 | 0.9600 / 0.9351 / 0.9474 |
| `good` (14) | 0.0000 / 0.0000 / **0.0000** | 1.0000 / 0.4286 / **0.6000** | 1.0000 / 0.7857 / **0.8800** | 0.9231 / 0.8571 / **0.8889** |
| `vgood` (13) | 0.5556 / 0.7692 / 0.6452 | 0.8333 / 0.7692 / 0.8000 | 0.7647 / 1.0000 / 0.8667 | 1.0000 / 1.0000 / **1.0000** |
| **Accuracy / Macro-F1** | **0.8526 / 0.5807** | **0.9509 / 0.8252** | **0.9682 / 0.9192** | **0.9769 / 0.9565** |

### 5.4 Interpretabilitas Pohon & Tradeoff Pruning Pareto (Notebook Bagian 4 & 6)

![Frontier Pareto tradeoff CV Macro-F1 terhadap jumlah daun Decision Tree](figures/dt_pruning_frontier.svg "Gambar 6. Frontier Pareto antara interpretabilitas (rata-rata jumlah daun, lebih kecil lebih ringkas) dan 5-Fold CV Macro-F1 (±1 SD, data latih n=1.382) untuk cost-complexity pruning (ccp_alpha) melawan min_samples_leaf. ccp_alpha=0.002 memangkas jumlah daun hampir separuh (70.4 menjadi 37.6) sambil mempertahankan CV Macro-F1 0.9337 ± 0.0095.")

Tiga level teratas pohon keputusan final (`export_text` pada Bagian 6) dapat dibaca langsung sebagai aturan IF-THEN:
- `IF safety <= low THEN unacc` (langsung memisahkan `465/1.382` data latih secara murni, Gini `0.0000`).
- `ELSE IF persons <= 2 THEN unacc` (memisahkan cabang kapasitas 2 orang yang seluruhnya tidak layak).
- `ELSE` pohon memecah berdasarkan `buying` (`low/med` vs `high/vhigh`) dan `maint`, lalu `safety = high` dan `lug_boot` untuk membedakan `acc`, `good`, dan `vgood`.

Pohon penuh (`73` daun) unggul secara akurasi karena merekonstruksi aturan deterministik DEX, sedangkan **`ccp_alpha = 0.002`** memberikan varian ringkas paling seimbang (`37.6` daun, CV Macro-F1 `0.9337 ± 0.0095`).

### 5.5 Ablasi Penanganan Imbalance (*Resampling*) Ketat dalam 5-Fold CV (Notebook Bagian 5 & 6)

![Perbandingan strategi penanganan imbalance pada 5-Fold CV dan data uji](figures/resampling_ablation.svg "Gambar 7. Perbandingan 5-Fold Stratified CV Macro-F1 (batang, mean ± 1 SD) dan Hold-out Test Macro-F1 (berlian) lintas strategi penanganan ketimpangan kelas untuk (a) Decision Tree dan (b) KNN VDM-L1 + 1/d. Tanpa resampling (None) unggul konsisten di kedua model; SMOTEN dan RandomUnderSampler menjatuhkan performa secara tajam.")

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

**Alasan teknis mengapa tanpa resampling (`none`) paling valid pada UCI Car Evaluation:**
- SMOTE kontinu tidak sah pada fitur kategorikal, dan bahkan `SMOTEN` (SMOTE kategorikal) menyuntikkan **kontradiksi label (*label noise*)** karena setiap kombinasi unik di grid Kartesian DEX sudah memiliki satu label pasti; `ROS` membanjiri jendela `k=9` dan mendistorsi prior $P(c\mid x_a)$ VDM; sedangkan `RUS` membuang ~85% data batas keputusan (`1.105,6` menjadi `166,4` baris).
- Penanganan yang sah dan terbukti terbaik adalah **Stratified 80:20 + 5-Fold Stratified CV + metrik `macro-F1` + jarak sadar-kelas VDM**.

### 5.6 Feature Importance: `DT Gini MDI` vs `SHAP` vs `LIME` (Notebook Bagian 7, `n = 346`)

![Perbandingan feature importance global, SHAP per-kelas, dan penjelasan lokal Test#33](figures/feature_importance_shap_lime.svg "Gambar 8. (a) Proporsi feature importance global ternormalisasi lintas 5 metode pada seluruh 346 sampel uji: seluruh 4 metode SHAP & LIME sepakat sempurna (Spearman rho=1.00), sementara DT Gini MDI berbeda (rho=0.77). (b) Heatmap DT SHAP per kelas menunjukkan buying & maint menjadi #1–#2 pada kelas good dan lug_boot hampir dua kali lipat pada vgood. (c) Penjelasan lokal SHAP Test#33 (doors=2, aktual acc): doors mendorong DT ke acc (+0.162) dan menolak vgood pada KNN (-0.114), namun kalah oleh buying/maint/safety pada KNN.")

| Metode | `safety` | `persons` | `buying` | `maint` | `lug_boot` | `doors` | Peringkat (Terpenting ke Terendah) | Spearman $\rho$ vs `DT Gini MDI` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| **`DT Gini MDI`** | 0.2383 | **0.2788** | 0.1209 | 0.1655 | 0.1322 | 0.0643 | `persons > safety > maint > lug_boot > buying > doors` | `1.0000` |
| **`DT SHAP`** (`TreeExplainer`) | **0.2734** | 0.2667 | 0.1721 | 0.1504 | 0.0937 | 0.0437 | `safety > persons > buying > maint > lug_boot > doors` | **0.7714** |
| **`KNN SHAP`** (`KernelExplainer`) | **0.2856** | 0.2632 | 0.1774 | 0.1558 | 0.0877 | 0.0303 | `safety > persons > buying > maint > lug_boot > doors` | **0.7714** |
| **`DT LIME`** (`n=346`) | **0.3060** | 0.2924 | 0.1335 | 0.1224 | 0.0898 | 0.0559 | `safety > persons > buying > maint > lug_boot > doors` | **0.7714** |
| **`KNN LIME`** (`n=346`) | **0.3091** | 0.2941 | 0.1341 | 0.1236 | 0.0858 | 0.0534 | `safety > persons > buying > maint > lug_boot > doors` | **0.7714** |
| `DT Permutation (F1)` | **0.2493** | 0.1637 | 0.2190 | 0.1700 | 0.1437 | 0.0544 | `safety > buying > maint > persons > lug_boot > doors` | `0.4286` |
| `KNN Permutation (F1)` | **0.2601** | 0.1600 | 0.2285 | 0.1817 | 0.1354 | 0.0344 | `safety > buying > maint > persons > lug_boot > doors` | `0.4286` |

- **Mengapa `DT Gini MDI` berbeda dari SHAP/LIME ($\rho=0.7714$ vs $1.0000$)?** Gini MDI mengakumulasi penurunan *impurity* data latih di seluruh 73 daun (setelah `safety=low` tuntas murni di root, `persons`, `maint`, dan `lug_boot` dipakai berulang di cabang dalam), sedangkan SHAP (Lundberg & Lee, 2017) dan LIME (Ribeiro et al., 2016) mengukur kontribusi marginal langsung terhadap probabilitas prediksi data uji.
- **Peran tiap fitur per kelas (SHAP):** `safety` & `persons` mendominasi `unacc`/`acc`; pada **`good`**, **`buying` (`24,4%` DT / `25,1%` KNN) dan `maint` (`24,6%` / `24,9%`) menyalip menjadi #1–#2**; sedangkan pada **`vgood`**, share **`lug_boot` hampir dua kali lipat** (`8,5%` menjadi `14,6%` DT; `7,6%` menjadi `14,0%` KNN).

---

## 6. Analisis Sampel Prediksi Berbeda (KNN vs Decision Tree) + Bukti Lokal SHAP & LIME

Enam kasus kontras dari data uji (`data/disagreement_samples.csv` dan `data/shap_lime_details.json`, seluruh kasus final direproduksi langsung di Bagian 7 notebook tunggal):

| Tahap | ID Uji | Fitur (`buying, maint, doors, persons, lug_boot, safety`) | Aktual | Pred KNN | Pred DT | Diagnosis Penyebab Perbedaan (Aturan / Tetangga + SHAP/LIME Lokal) |
| --- | ---: | --- | :---: | :---: | :---: | --- |
| Baseline | `#11` | `med, med, 4, 4, big, high` | `vgood` | `acc` (salah) | `vgood` (benar) | 5 tetangga `ordinal` berjarak seri `d=1.00` (2 `acc`, 2 `vgood`, 1 `unacc`); tie-break suara memilih `acc`. |
| Baseline | `#12` | `low, low, 5more, more, small, high` | `good` | `good` (benar) | `vgood` (salah) | DT `max_depth=5` terlalu dangkal sehingga berhenti di `safety > 1.5` sebelum memeriksa `lug_boot = small`. |
| Proposal | `#76` | `low, high, 4, 4, med, high` | `vgood` | `acc` (salah) | `vgood` (benar) | Di ruang `ordinal k=7`, 5 dari 7 tetangga berjarak `d=1.00` adalah `acc` sehingga suara `vgood` (2 tetangga) kalah; DT mengikuti aturan eksak. |
| **Final** | `#33` | `med, med, 2, 4, med, high` | `acc` | `vgood` (salah, `0.55`) | `acc` (benar, `1.00`) | **SHAP lokal (Gambar 8c):** pada DT, `doors=2` mendorong kuat ke `acc` (`+0.1619`). Pada KNN, sinyal tolak `doors=2` (`SHAP = -0.1142`, `LIME = -0.0170`) kalah oleh `maint (+0.1743)`, `buying (+0.1661)`, & `safety (+0.1623)`. |
| **Final** | `#59` | `med, high, 4, more, med, med` | `acc` | `acc` (benar, `0.61`) | `unacc` (salah, `1.00`) | **KNN benar & DT salah:** cabang dalam DT memberi penalti berlebih pada `maint=high` (`DT SHAP unacc = +0.2430`, `LIME = +0.0913`), sedangkan KNN didorong kuat ke `acc` oleh `persons=more` (`SHAP = +0.1737`, `LIME = +0.2202`) & `safety=med` (`SHAP = +0.0955`, `LIME = +0.1950`). |
| **Final** | `#112` | `med, med, 3, 4, med, high` | `acc` | `vgood` (salah, `0.87`) | `good` (salah, `1.00`) | **Kedua model salah** di batas sempit 3 kelas: DT memicu `good` lewat `persons (+0.2391)`, `lug_boot (+0.1731)`, & `doors (+0.1682)`; KNN memicu `vgood` lewat `maint (+0.2449)` & `safety (+0.2288)` dengan `doors` hampir netral (`+0.0075`). |

---

## 7. Analisis Kesalahan, Keterbatasan, & Etika Akademik

1. **Keterbatasan jarak pada atribut kategorikal:** integer `ordinal` memaksa jarak seragam dan bias skala $2,25\times$ antara fitur 4-level vs 3-level; `one-hot`/`Hamming` membuang urutan alami dan menimbulkan `266–346` *boundary ties*. VDM menghapus seluruh *ties* (`0`, paritas `1.0000`), namun voting tetangga tetap sensitif pada batas tajam satu-atribut (seperti `doors=2` pada `Test#33`).
2. **Ukuran sampel minoritas pada data uji:** split 80:20 menyisakan `14` sampel `good` dan `13` sampel `vgood` (1 kesalahan menggeser recall `7,1–7,7` poin persentase); karena itu pemilihan model wajib bertumpu pada **5-Fold Stratified CV Macro-F1 (mean ± SD)**.
3. **Keterbatasan generalisasi & etika akademik:** UCI Car Evaluation adalah dataset sintetis-hierarkis bebas *noise* dari sistem pakar DEX (1988/1997). Hasil evaluasi ini murni untuk pembelajaran akademik perbandingan metode AI dan **tidak boleh digunakan sebagai rekomendasi pembelian atau penilaian keselamatan kendaraan nyata**.

---

## 8. Cara Reproduksi (1 Klik Google Colab), Kerangka Laporan & Slide, & Deklarasi AI

### 8.1 Cara Menjalankan Ulang (1 Berkas Google Colab Mandiri)

1. Unggah atau buka `FINAL_Topik6_KNN_DecisionTree_Colab.ipynb` di **Google Colab** (tanpa perlu mengunggah file lain atau folder `/src`).
2. Klik **Runtime > Run all**: Bagian 0 otomatis memasang pustaka yang belum tersedia, Bagian 1 otomatis mengunduh `car.data` dan memverifikasi SHA-256, dan Bagian 8 memverifikasi otomatis paritas 100% seluruh metrik laporan (waktu jalan total ~1,5–2 menit di CPU Colab standar).

### 8.2 Pemetaan ke Struktur Laporan Akhir (6–10 Halaman) & Rancangan 12 Slide

- **Laporan Akhir (6–10 hal):** (1) Latar Belakang & Tujuan (0,5–1 hal); (2) Formulasi Masalah, Audit & EDA Kategorikal + **Gambar 1–3** + bukti retensi 6 fitur (1,5 hal); (3) Metode `ScratchKNN`, 5 representasi + bukti aljabar `one-hot == Hamming`, VDM, `DecisionTree`, **kotak hitung manual Gini & Entropy**, SHAP/LIME & resampling (1,5–2 hal); (4) Hasil Eksperimen: Tabel progres + **Gambar 4–8** (2,5–3 hal); (5) Analisis 6 Sampel *Disagreement*, Keterbatasan & Etika (1,5 hal); (6) Kesimpulan RQ1–RQ4 & Referensi (0,5–1 hal).
- **Slide Presentasi (12 Slide):**
  - Slide 1: Judul, Kelompok 29, & Topik 6.
  - Slide 2: Masalah, RQ1–RQ4, & **Gambar 1 (`critical_thinking_flow`)**.
  - Slide 3: Audit & EDA Kategorikal Pra-Training — **Gambar 2** & **Gambar 3** (imbalance 18,6x & retensi `doors`).
  - Slide 4: Implementasi `ScratchKNN` & 5 Representasi (bukti `one-hot == Hamming` + VDM nol-ties).
  - Slide 5: Decision Tree & Hitung Manual Gini Root (`safety <= 0.50`, $\Delta G = 0.07205$, galat `1.11e-16`).
  - Slide 6: **Gambar 4 (`cv_sweeps`)** — Sensitivitas `k`, encoding, `max_depth`, & `Train F1` vs `5-Fold CV`.
  - Slide 7: Tabel Progres 5 Tahap & Paritas vs `KNeighborsClassifier` (`297` ties menjadi `0`, paritas `1.0000`).
  - Slide 8: **Gambar 5 (`confusion_matrices`)** — Lonjakan recall kelas minoritas `good` & `vgood`.
  - Slide 9: **Gambar 7 (`resampling_ablation`)** — Bukti 5-Fold CV mengapa tanpa resampling paling valid.
  - Slide 10: **Gambar 8 (`feature_importance_shap_lime`)** — `DT Gini MDI` vs `SHAP` vs `LIME` ($\rho=0.77$ vs $1.00$) & lokal `Test#33`.
  - Slide 11: **Gambar 6 (`dt_pruning_frontier`)**, Kasus *Disagreement* (`#33`, `#59`, `#112`), & demo 1 notebook Colab final.
  - Slide 12: Kesimpulan RQ1–RQ4, Keterbatasan, & Etika Akademik.

**Draft pernyataan pengungkapan penggunaan AI generatif (siap disalin ke laporan akhir):**
> Dalam pengerjaan proyek ini, asisten AI generatif dimanfaatkan sebagai alat bantu perancangan struktur kode, tinjauan literatur awal, pembuatan templat visualisasi, serta pemeriksaan reproduksibilitas dan pengujian otomatis. Seluruh rancangan eksperimen, kode algoritme KNN mandiri, perhitungan manual Gini/Entropy, analisis EDA/resampling/SHAP/LIME, eksekusi uji coba pada dataset UCI Car Evaluation, dan interpretasi hasil telah diverifikasi, dijalankan ulang melalui notebook Google Colab mandiri, serta dipahami oleh anggota kelompok.

---

## 9. Referensi Terverifikasi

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
