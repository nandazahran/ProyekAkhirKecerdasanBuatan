# Ringkasan Hasil Eksperimen & Bahan Laporan Akhir — Topik 6 (KOM1327)

**Kelompok 29 — Ilmu Komputer, IPB University**  
**Topik 6:** Analisis Keputusan Evaluasi Kendaraan Menggunakan KNN dan Decision Tree (UCI Car Evaluation)  
**Cakupan:** Rangkaian lengkap 6 tahap eksperimen (`01`–`06`) & kode modular (`src/`, `run_experiment.py`)

---

## 1. Ringkasan Eksekutif & Jawaban RQ1–RQ4

1. **RQ1 — Kinerja KNN vs Decision Tree (Macro-F1):**
   - **Decision Tree (`ordinal`, Gini, `max_depth=None`, kedalaman `12`, `73` daun)** unggul keseluruhan: **5-Fold CV Macro-F1 `0.9573 ± 0.0334`** (CV Acc `0.9834`) dan **Test Macro-F1 `0.9565`** (Test Acc `0.9769`; `vgood` `1.0000`, `good` `0.8889`).
   - **KNN Mandiri (`ScratchKNN`)** pada konfigurasi Proposal (`ordinal + Euclidean`, `k=7`) meraih CV `0.8596 ± 0.0507` / Test `0.8252` (`good` recall `0.4286`). Dengan **Value Difference Metric (VDM) $q=1$ (Manhattan) + bobot jarak $1/d$, `k=9`** (Wilson & Martinez, 1997), kinerja melonjak ke **CV Macro-F1 `0.9343 ± 0.0442`**, **Test Accuracy `0.9682`**, dan **Test Macro-F1 `0.9192`** (selisih terhadap DT menyusut dari `0.1313` menjadi `0.0373`).
2. **RQ2 — Pengaruh Encoding & Nilai `k` pada KNN:**
   - Representasi fitur lebih menentukan daripada `k`. `one-hot` (`drop=None`) + Euclidean dan `Hamming` identik secara matematis ($d_{\text{Euclidean}}(\text{one-hot}) = \sqrt{12 \, d_{\text{Hamming}}}$, puncak CV `0.7190` di `k=9`). Encoding `ordinal` naik ke `0.8596` (`k=7`), `ordinal_scaled [0,1]` ke `0.8679 ± 0.0249` (`k=5`), dan VDM ke `0.9180` (`L2`) hingga `0.9343` (`L1 + 1/d`, `k=9`) sekaligus menghapus *distance ties* (`297` menjadi `0`).
   - `k=1` sensitif pada batas lokal; `k=15` menenggelamkan kelas minoritas `good`/`vgood` (~4% data) oleh `unacc` (70%).
3. **RQ3 — Pengaruh `max_depth` & Atribut Penentu:**
   - Pada `max_depth = 2..5`, pohon *underfit* (CV `0.3605..0.6139`; pada `d=5`, kelas `good` F1 `0.0000`). Pelepasan ke `d=None` (`0.9573`, kedalaman `12`) menghilangkan *underfitting* tanpa *overfitting* karena aturan dataset bersifat deterministik (Bohanec et al., 2013).
   - Keempat metode **SHAP & LIME** (DT dan KNN) sepakat 100% (Spearman $\rho = 1.0000$): **`safety > persons > buying > maint > lug_boot > doors`**, sementara **`DT Gini MDI`** berbeda ($\rho = 0.7714$). Seluruh 6 fitur wajib dipertahankan: membuang `doors` menurunkan CV DT `-0.1288` dan KNN `-0.1033`.
4. **RQ4 — Pola Kesalahan & Perbedaan Prediksi:**
   - Kesalahan terkonsentrasi pada perbatasan `good` (`14` sampel uji), `vgood` (`13` sampel uji), dan tepi `acc`/`unacc` yang bergantung pada kombinasi `lug_boot` dan `doors`. Prediksi berbeda antara KNN dan DT menyusut dari `52/346` (Baseline) menjadi `20/346` (Proposal) dan `12/346` (Model Final).

---

## 2. Alur Eksperimen 6 Tahap

![Alur critical thinking step-by-step Kelompok 29 lintas 6 tahap eksperimen](figures/critical_thinking_flow.svg "Gambar 1. Alur pemecahan masalah bertahap dari audit & EDA kategorikal hingga validasi akhir (feature-drop, resampling CV, dan SHAP/LIME).")

| Tahap | Fokus Diagnosis | Eksperimen / Hipotesis | Hasil Kunci |
| --- | --- | --- | --- |
| **1. Audit & EDA** | Data kategorikal murni dengan ketimpangan `18,62x` (`70,0%` vs `3,8%`), Cramér's V antar-X = `0`. | Stratified 80:20, 5-Fold Stratified CV, `macro-F1`, heatmap $P(\text{class}\mid x_j)$, uji *feature-drop*. | Kartesian `1.728/1.728`; `safety=low` 100% `unacc`; buang `doors` turun `-12,9 pp` (DT) / `-10,3 pp` (KNN). |
| **2. Baseline (`01`)** | Evaluasi awal `k=5`, `d=5`. | Uji `ScratchKNN` vs `KNeighborsClassifier` & DT `d=5`. | DT `d=5` underfit (`good` F1 `0.000`, Test F1 `0.5807`); KNN Test F1 `0.7551` (`297` ties). |
| **3. Proposal Sweep (`02`)** | Pengaruh `k`, encoding (`one-hot`/`ordinal`/`Hamming`), dan `max_depth`. | Buktikan $d_{\text{OH}} = \sqrt{12 d_{\text{Ham}}}$; buka `max_depth=None`. | DT `d=None` melonjak ke Test F1 `0.9565`; KNN `ordinal k=7` tertahan di `0.8252` (`266` ties). |
| **4. Lit-Guided (`03`)** | Bias skala 4-level vs 3-level & *boundary ties* pada KNN; Gini vs Entropy pada DT. | Uji `ordinal_scaled [0,1]`, VDM `q=2`, & Entropy vs Gini. | VDM menghapus seluruh ties (`0`, paritas `1.0000`) & mengangkat KNN Test F1 ke `0.9192`. |
| **5. Tuning & Pruning (`04`–`05`)** | Voting tetangga seri jarak, ukuran pohon (`73` daun), & bobot kelas minoritas. | Uji bobot `1/d`, `1/d^2`, VDM-L1, bobot IG, `ccp_alpha`, & `class_weight="balanced"`. | VDM-L1 + `1/d` (`k=9`) tembus CV `0.9343` (Acc `96,82%`); `ccp_alpha=0.002` jadi `37.6` daun; IG gagal (*double-weighting*). |
| **6. Validasi Akhir (`06`)** | Retensi fitur, efektivitas resampling, & konsensus feature importance. | 5-Fold CV *feature-drop*, ablasi resampling CV, & `SHAP`/`LIME` (`n=346`). | 6 fitur wajib dipertahankan; tanpa resampling (`none`) unggul; SHAP/LIME $\rho=1.00$ vs MDI $\rho=0.77$. |

---

## 3. Audit Data, EDA Kategorikal, & Representasi Fitur

### 3.1 Audit & Protokol Validasi

- **Dataset:** UCI Car Evaluation (`car.data`, SHA-256 `b703a9ac69f11e64ce8c223c0a40de4d2e9d769f7fb20be5f8f2e8a619893d83`), `1.728` baris, `6` fitur kategorikal, `0` nilai hilang, `0` duplikat (produk Kartesian penuh $4 \times 4 \times 4 \times 3 \times 3 \times 3 = 1.728$, marginal seragam, Cramér's V antar-X = `0.000000`).
- **Aturan domain:** `safety=low` (`576` baris) dan `persons=2` (`576` baris) 100% `unacc`; seluruh `65` baris `vgood` berada pada `safety=high`.
- **Validasi:** Stratified 80:20 (`SEED=42`; Train `1.382`, Test `346`). Seluruh pemilihan parameter, encoder, scaler, lookup VDM, bobot IG, dan resampler di-`fit` ketat di dalam **5-Fold Stratified CV data latih** dengan metrik utama **macro-F1**.

| Kelas | Total (`n=1.728`) | Proporsi | Train 80% (`n=1.382`) | Test 20% (`n=346`) |
| --- | ---: | ---: | ---: | ---: |
| `unacc` | 1.210 | 70,02% | 968 | 242 |
| `acc` | 384 | 22,22% | 307 | 77 |
| `good` | 69 | 3,99% | 55 | 14 |
| `vgood` | 65 | 3,76% | 52 | 13 |

### 3.2 EDA Kategorikal & Uji Retensi 6 Fitur (`data/feature_drop_cv.csv`)

![Distribusi kelas target dan ablasi pembuangan fitur pada 5-Fold CV](figures/eda_categorical.svg "Gambar 2. (a) Ketimpangan 4 kelas target (rasio 18,62x). (b) Ablasi 5-Fold CV: membuang doors menurunkan CV Macro-F1 DT -0,1288 dan KNN -0,1033; membuang doors + lug_boot menurunkannya -0,3477 dan -0,3268.")

![Heatmap probabilitas bersyarat P(class|fitur) dan asosiasi fitur terhadap target](figures/eda_conditional_heatmap.svg "Gambar 3. (a) Probabilitas bersyarat P(class | nilai fitur) pada seluruh 21 kategori (n=1.728). (b) Asosiasi univariat Cramér's V dan Information Gain terhadap target.")

| Fitur | Cramér's V (`n=1.728`) | $\chi^2$ `p-value` | IG (`bit`, full) | IG Norm (train) | Peran Fitur |
| --- | ---: | ---: | ---: | ---: | --- |
| `safety` | **0.3724** | `2.39e-100` | 0.2622 | 2.3138 | Penentu utama #1 (root split) |
| `persons` | **0.3278** | `4.04e-77` | 0.2197 | 1.8907 | Penentu utama #2 (level 2) |
| `buying` | 0.1911 | `5.93e-36` | 0.0964 | 0.8436 | Penentu harga & kelas `good`/`vgood` |
| `maint` | 0.1661 | `2.55e-26` | 0.0737 | 0.6814 | Penentu biaya & kelas `good` |
| `lug_boot` | 0.1242 | `1.03e-09` | 0.0300 | 0.2414 | Syarat batas `vgood` (`small` = 0% `vgood`) |
| `doors` | 0.0448 | `3.20e-01` (ns) | 0.0045 | 0.0291 | Fitur interaksi pemisah batas minoritas (wajib dipertahankan) |

| Model | Subset Fitur | CV Macro-F1 (mean ± SD) | $\Delta$ F1 vs All-6 | CV Accuracy | CV Recall `good` / `vgood` |
| --- | --- | ---: | ---: | ---: | :---: |
| Decision Tree (`gini d=None`) | `all_6` (6 fitur) | **0.9573 ± 0.0334** | `+0.0000` | 0.9834 | `0.8909` / `0.9600` |
| Decision Tree | `drop_doors` (5 fitur) | 0.8285 ± 0.0390 | **-0.1288 ± 0.0144** | 0.9334 | `0.6909` / `0.7127` |
| Decision Tree | `drop_doors_lug_boot` (4 fitur) | 0.6096 ± 0.0410 | **-0.3477 ± 0.0271** | 0.8661 | `0.2727` / `0.4436` |
| KNN (`vdm_l1 1/d k=9`) | `all_6` (6 fitur) | **0.9343 ± 0.0442** | `+0.0000` | 0.9638 | `0.9091` / `0.9818` |
| KNN | `drop_doors` (5 fitur) | 0.8310 ± 0.0491 | **-0.1033 ± 0.0323** | 0.9341 | `0.6909` / `0.7327` |
| KNN | `drop_doors_lug_boot` (4 fitur) | 0.6075 ± 0.0407 | **-0.3268 ± 0.0362** | 0.8654 | `0.2909` / `0.4255` |

### 3.3 Representasi Fitur & Ekuivalensi One-Hot vs Hamming

1. **`one-hot` (`drop=None`, 21 dim) + Euclidean & `raw_cat` + Hamming:** setiap atribut yang berbeda menyumbang $(1-0)^2 + (0-1)^2 = 2$ pada kuadrat Euclidean one-hot, sehingga untuk $m$ atribut berbeda:
   $$d_{\text{Euclidean}}(\phi_{\text{OH}}(x), \phi_{\text{OH}}(y)) = \sqrt{2m} = \sqrt{12 \, d_{\text{Hamming}}(x, y)}.$$
   Urutan tetangga keduanya identik (selisih `0` di seluruh $k \in \{1..15\}$; Prasath et al., 2019).
2. **`ordinal` & `ordinal_scaled [0, 1]`:** memetakan urutan alami tiap atribut; penskalaan `[0, 1]` (`rn_diff`, Wilson & Martinez, 1997) menyetarakan bobot fitur 4-level vs 3-level.
3. **VDM (24 dim, $L_2$ & $L_1$):** memetakan kategori $x_a$ ke vektor probabilitas kelas bersyarat $[P(c \mid x_a)]_{c=1}^{4}$ pada data latih (contoh `safety`: `low` $\mapsto [1.0000,\ 0.0000,\ 0.0000,\ 0.0000]$, `med` $\mapsto [0.6236,\ 0.3085,\ 0.0678,\ 0.0000]$, `high` $\mapsto [0.4739,\ 0.3609,\ 0.0522,\ 0.1130]$).

---

## 4. Implementasi `ScratchKNN` & Perhitungan Manual Gini / Entropy

- **`ScratchKNN` (`src/knn.py`):** murni NumPy (`euclidean`/`manhattan`/`hamming`, `np.argsort(..., kind="mergesort")`, bobot `uniform`/`1/d`/`1/d^2`). Paritas pada sampel *non-tie* adalah `100%` (galat `predict_proba` $< 10^{-12}$). Pada ruang diskrit (`266–346` *boundary ties*), paritas `97,40%–98,84%` akibat tie-breaking internal `argpartition`; pada **VDM**, ties turun menjadi **`0`** dengan paritas **`1.0000`**.
- **Perhitungan Manual Gini & Entropy Root (`N = 1.382`: `968 unacc, 307 acc, 55 good, 52 vgood`):**
  $$G(S) = 1 - \left[\left(\frac{968}{1382}\right)^2 + \left(\frac{307}{1382}\right)^2 + \left(\frac{55}{1382}\right)^2 + \left(\frac{52}{1382}\right)^2\right] = \mathbf{0.457045}, \qquad H(S) = -\sum_{c} p_c \log_2(p_c) = \mathbf{1.205103}\text{ bit}$$
  - Split `safety <= 0.50`: kiri ($n_L = 465$, murni `unacc`, $G=0, H=0$), kanan ($n_R = 917$: `503/307/55/52`, $G=0.580222, H=1.482009$):
    $$G_{\text{split}}(\text{safety}) = \frac{917}{1382}(0.580222) = \mathbf{0.384995} \implies \Delta G = \mathbf{0.072050}$$
    $$H_{\text{split}}(\text{safety}) = \frac{917}{1382}(1.482009) = \mathbf{0.983359} \implies \text{IG} = \mathbf{0.221744}\text{ bit}$$
  - Pembanding `persons <= 0.50`: $n_L = 457$ (murni), $n_R = 925$ ($G = 0.577970$), menghasilkan $\Delta G = \mathbf{0.070198}$ ($\text{IG} = \mathbf{0.216759}$ bit). Karena $\Delta G(\text{safety}) > \Delta G(\text{persons})$, root split adalah `safety <= 0.50` (galat vs `dt.tree_.impurity` = **`1.11e-16`**).

---

## 5. Hasil 6 Eksperimen, Resampling, & Interpretabilitas

### 5.1 Progres Lintas 5 Eksperimen Model (`data/experiment_summary.csv`)

| Eksperimen | KNN Pemenang CV | KNN CV F1 | KNN Test F1 | KNN Test Acc | Parity / Ties | DT Pemenang CV | DT CV F1 | DT Test F1 | DT Test Acc | Daun | Beda KNN vs DT |
| --- | --- | ---: | ---: | ---: | :---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1. Baseline (`k=5`, `d=5`) | `ordinal k=5` | 0.8477 | 0.7551 | 0.9075 | 0.9740 / 297 | `ordinal d=5` | 0.6139 | 0.5807 | 0.8526 | 10 | 52 |
| 2. Proposal Sweep | `ordinal k=7` | 0.8596 | 0.8252 | 0.9509 | 0.9884 / 266 | `ordinal d=None` | **0.9573** | **0.9565** | **0.9769** | 73 | 20 |
| 3. Lit-Guided | `vdm_l2 k=5` | 0.9180 | **0.9192** | 0.9653 | **1.0000 / 0** | `gini d=None` | **0.9573** | **0.9565** | **0.9769** | 73 | 17 |
| 4. R2A (Dist + Prune) | `vdm_l2 1/d^2 k=7` | 0.9265 | 0.9102 | 0.9595 | **1.0000 / 0** | `alpha=0, ml=1` | **0.9573** | **0.9565** | **0.9769** | 73 | 13 |
| 5. R2B (L1/IG + Bal) | `vdm_l1 1/d k=9` | **0.9343** | **0.9192** | **0.9682** | **1.0000 / 0** | `unweighted d=None` | **0.9573** | **0.9565** | **0.9769** | 73 | 12 |

### 5.2 Kurva CV, Matriks Konfusi, & Pruning Pareto

![Kurva 5-Fold CV Macro-F1 KNN dan Decision Tree beserta garis Train F1](figures/cv_sweeps.svg "Gambar 4. 5-Fold CV Macro-F1 (mean ± 1 SD, n=1.382). (a) KNN lintas encoding dan k. (b) Decision Tree terhadap max_depth beserta garis Train F1.")

![Matriks konfusi ternormalisasi per baris untuk 3 model utama pada data uji](figures/confusion_matrices.svg "Gambar 5. Matriks konfusi ternormalisasi per baris (recall) pada data uji (n=346): Proposal KNN ordinal k=7, Final KNN VDM-L1 + 1/d k=9, dan Final DT ordinal Gini penuh.")

| Kelas (`support`) | Baseline DT `d=5` (P / R / F1) | Proposal KNN `ord k=7` (P / R / F1) | Final KNN `vdm_l1 k=9` (P / R / F1) | Final DT `gini d=None` (P / R / F1) |
| --- | :---: | :---: | :---: | :---: |
| `unacc` (242) | 0.9605 / 0.9050 / 0.9319 | 0.9718 / 0.9959 / 0.9837 | 0.9958 / 0.9793 / 0.9875 | 0.9837 / 0.9959 / 0.9897 |
| `acc` (77) | 0.6600 / 0.8571 / 0.7458 | 0.9000 / 0.9351 / 0.9172 | 0.9250 / 0.9610 / 0.9427 | 0.9600 / 0.9351 / 0.9474 |
| `good` (14) | 0.0000 / 0.0000 / **0.0000** | 1.0000 / 0.4286 / **0.6000** | 1.0000 / 0.7857 / **0.8800** | 0.9231 / 0.8571 / **0.8889** |
| `vgood` (13) | 0.5556 / 0.7692 / 0.6452 | 0.8333 / 0.7692 / 0.8000 | 0.7647 / 1.0000 / 0.8667 | 1.0000 / 1.0000 / **1.0000** |
| **Accuracy / Macro-F1** | **0.8526 / 0.5807** | **0.9509 / 0.8252** | **0.9682 / 0.9192** | **0.9769 / 0.9565** |

![Frontier Pareto tradeoff CV Macro-F1 terhadap jumlah daun Decision Tree](figures/dt_pruning_frontier.svg "Gambar 6. Frontier Pareto jumlah daun vs 5-Fold CV Macro-F1. ccp_alpha=0.002 memangkas daun dari 70.4 menjadi 37.6 dengan CV Macro-F1 0.9337 ± 0.0095.")

### 5.3 Ablasi Resampling & Perbandingan Feature Importance (`data/resampling_cv_all.csv`, `data/feature_importance_comparison.csv`)

![Perbandingan strategi penanganan imbalance pada 5-Fold CV dan data uji](figures/resampling_ablation.svg "Gambar 7. 5-Fold CV Macro-F1 (batang) dan Hold-out Test Macro-F1 (berlian) lintas strategi resampling. Tanpa resampling (None) unggul di kedua model.")

| Model | Strategi | `N` Fold Latih | CV Macro-F1 (mean ± SD) | $\Delta$ CV | Test Macro-F1 | Test Acc | Recall `good` / `vgood` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| Decision Tree | **`none`** | 1.105,6 | **0.9573 ± 0.0334** | `+0.0000` | **0.9565** | 0.9769 | `0.8571` / `1.0000` |
| Decision Tree | `ros` | 3.097,6 | 0.9497 ± 0.0230 | `-0.0076` | 0.9516 | 0.9827 | `0.8571` / `0.9231` |
| Decision Tree | `class_weight="balanced"` | 1.105,6 | 0.9443 ± 0.0284 | `-0.0130` | 0.9259 | 0.9769 | `0.8571` / `0.7692` |
| Decision Tree | `smoten` | 3.097,6 | 0.9370 ± 0.0292 | `-0.0203` | 0.8641 | 0.9653 | `0.6429` / `0.7692` |
| Decision Tree | `rus` | 166,4 | 0.8362 ± 0.0448 | `-0.1211` | 0.8767 | 0.8844 | `0.9286` / `0.9231` |
| KNN | **`none`** | 1.105,6 | **0.9343 ± 0.0442** | `+0.0000` | **0.9192** | **0.9682** | `0.7857` / `1.0000` |
| KNN | `ros` | 3.097,6 | 0.9147 ± 0.0422 | `-0.0196` | 0.8940 | 0.9595 | `0.7143` / `1.0000` |
| KNN | `smoten` | 3.097,6 | 0.8396 ± 0.0301 | `-0.0947` | 0.7916 | 0.9046 | `0.6429` / `0.7692` |
| KNN | `rus` | 166,4 | 0.7352 ± 0.0332 | `-0.1991` | 0.7339 | 0.8295 | `0.8571` / `1.0000` |

![Perbandingan feature importance global, SHAP per-kelas, dan penjelasan lokal Test#33](figures/feature_importance_shap_lime.svg "Gambar 8. (a) Global importance 5 metode (SHAP/LIME rho=1.00 vs DT Gini MDI rho=0.77). (b) Heatmap DT SHAP per kelas. (c) Atribusi lokal SHAP pada Test#33.")

| Metode | `safety` | `persons` | `buying` | `maint` | `lug_boot` | `doors` | Peringkat Fitur | Spearman $\rho$ vs MDI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| **`DT Gini MDI`** | 0.2383 | **0.2788** | 0.1209 | 0.1655 | 0.1322 | 0.0643 | `persons > safety > maint > lug_boot > buying > doors` | `1.0000` |
| **`DT SHAP`** (`TreeExplainer`) | **0.2734** | 0.2667 | 0.1721 | 0.1504 | 0.0937 | 0.0437 | `safety > persons > buying > maint > lug_boot > doors` | **0.7714** |
| **`KNN SHAP`** (`KernelExplainer`) | **0.2856** | 0.2632 | 0.1774 | 0.1558 | 0.0877 | 0.0303 | `safety > persons > buying > maint > lug_boot > doors` | **0.7714** |
| **`DT LIME`** (`n=346`) | **0.3060** | 0.2924 | 0.1335 | 0.1224 | 0.0898 | 0.0559 | `safety > persons > buying > maint > lug_boot > doors` | **0.7714** |
| **`KNN LIME`** (`n=346`) | **0.3091** | 0.2941 | 0.1341 | 0.1236 | 0.0858 | 0.0534 | `safety > persons > buying > maint > lug_boot > doors` | **0.7714** |
| `DT Permutation (F1)` | **0.2493** | 0.1637 | 0.2190 | 0.1700 | 0.1437 | 0.0544 | `safety > buying > maint > persons > lug_boot > doors` | `0.4286` |
| `KNN Permutation (F1)` | **0.2601** | 0.1600 | 0.2285 | 0.1817 | 0.1354 | 0.0344 | `safety > buying > maint > persons > lug_boot > doors` | `0.4286` |

---

## 6. Sampel Prediksi Berbeda, Keterbatasan, & Referensi

| Tahap | ID Uji | Fitur (`buying, maint, doors, persons, lug_boot, safety`) | Aktual | Pred KNN | Pred DT | Diagnosis (Aturan / Tetangga + SHAP/LIME) |
| --- | ---: | --- | :---: | :---: | :---: | --- |
| Baseline | `#11` | `med, med, 4, 4, big, high` | `vgood` | `acc` (salah) | `vgood` (benar) | 5 tetangga `ordinal` seri `d=1.00`; tie-break memilih `acc`. |
| Baseline | `#12` | `low, low, 5more, more, small, high` | `good` | `good` (benar) | `vgood` (salah) | DT `d=5` terlalu dangkal sebelum memeriksa `lug_boot=small`. |
| Proposal | `#76` | `low, high, 4, 4, med, high` | `vgood` | `acc` (salah) | `vgood` (benar) | 5/7 tetangga `ordinal` berjarak `d=1.00` adalah `acc`; DT memisah eksak. |
| Final | `#33` | `med, med, 2, 4, med, high` | `acc` | `vgood` (salah, `0.55`) | `acc` (benar, `1.00`) | DT: `doors=2` dorong `acc` (`+0.1619`). KNN: tolak `doors=2` (`-0.1142`) kalah oleh `maint/buying/safety`. |
| Final | `#59` | `med, high, 4, more, med, med` | `acc` | `acc` (benar, `0.61`) | `unacc` (salah, `1.00`) | **KNN benar, DT salah:** DT menghukum `maint=high` (`+0.2430`), KNN didorong `persons=more` & `safety=med`. |
| Final | `#112` | `med, med, 3, 4, med, high` | `acc` | `vgood` (salah, `0.87`) | `good` (salah, `1.00`) | **Keduanya salah** di batas sempit 3 kelas (`persons/lug_boot/doors` vs `maint/safety`). |

- **Keterbatasan & etika:** dataset sintetis bebas *noise* dari sistem pakar DEX (1988/1997); hasil hanya untuk pembelajaran akademik AI dan tidak boleh dipakai sebagai rekomendasi pembelian atau penilaian keselamatan kendaraan nyata.
- **Deklarasi AI generatif:** asisten AI generatif digunakan sebagai alat bantu perancangan struktur kode, tinjauan literatur awal, templat visualisasi, serta pengujian otomatis; seluruh kode inti, perhitungan manual, eksekusi, dan interpretasi diverifikasi serta dipahami oleh anggota kelompok.

### Referensi
1. Bohanec, M. (1997). *Car Evaluation* [Dataset]. UCI ML Repository. <https://archive.ics.uci.edu/dataset/19/car+evaluation>
2. Bohanec, M., Žnidaršič, M., Rajkovič, V., Bratko, I., & Zupan, B. (2013). DEX Methodology. *Informatica*, 37(1), 49–54. <https://openalex.org/W1527015519>
3. Zupan, B., Bohanec, M., Demšar, J., & Bratko, I. (1999). Learning by discovering concept hierarchies. *Artificial Intelligence*, 109(1–2), 211–242. <https://doi.org/10.1016/s0004-3702(99)00008-9>
4. Wilson, D. R., & Martinez, T. R. (1997). Improved Heterogeneous Distance Functions. *JAIR*, 6, 1–34. <https://doi.org/10.1613/jair.346>
5. Boriah, S., Chandola, V., & Kumar, V. (2008). Similarity Measures for Categorical Data. *SIAM SDM*, 243–254. <https://doi.org/10.1137/1.9781611972788.22>
6. Prasath, V. B. S., et al. (2019). Effects of Distance Measure Choice on KNN Classifier Performance. *Big Data* (arXiv:1708.04321). <https://www.alphaxiv.org/pdf/1708.04321?page=34>
7. Chen, R.-C., Dewi, C., Huang, S.-W., & Caraka, R. E. (2020). Selecting critical features for data classification. *Journal of Big Data*, 7, 52. <https://doi.org/10.1186/s40537-020-00327-4>
8. Pargent, F., et al. (2022). Regularized target encoding outperforms traditional methods. *Computational Statistics*, 37, 2671–2692. <https://www.alphaxiv.org/pdf/2104.00629?page=6>
9. Zhu, W., Qiu, R., & Fu, Y. (2024). Comparative Study on Categorical Variable Encoders. arXiv:2401.09682. <https://www.alphaxiv.org/pdf/2401.09682?page=7>
10. Mantovani, R. G., et al. (2024). Better trees: hyperparameter tuning of classification decision trees. *DMKD*, 38(3), 1364–1416. <https://doi.org/10.1007/s10618-024-01002-5>
11. Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why Should I Trust You?": Explaining the Predictions of Any Classifier. *ACM SIGKDD*, 1135–1144. <https://arxiv.org/abs/1602.04938>
12. Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS*, 30. <https://arxiv.org/abs/1705.07874>
