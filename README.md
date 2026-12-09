# KOM1327 — Proyek Akhir Topik 6: Evaluasi Kendaraan (KNN & Decision Tree)

**Analisis Keputusan Evaluasi Kendaraan Menggunakan K-Nearest Neighbors (Mandiri) dan Decision Tree pada Dataset UCI Car Evaluation**  
**Kelompok 29 — Program Studi Ilmu Komputer, IPB University**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nandazahran/ProyekAkhirKecerdasanBuatan/blob/main/notebooks/FINAL_Topik6_KNN_DecisionTree_Colab.ipynb)

Repositori ini memuat kode final lengkap (versi **1 notebook Google Colab final tunggal tanpa `/src`** maupun versi **modular Python**), seluruh notebook tiap tahap eksperimen (`01`–`06`), data tabel hasil terverifikasi, grafik siap laporan/slide (`PNG 300 DPI`, `PDF`, `SVG`), dan ringkasan bahan laporan akhir.

---

## Ringkasan Hasil Utama

Seluruh evaluasi menggunakan pembagian tunggal **Stratified 80:20 (`SEED = 42`)** (`1.382` data latih, `346` data uji) dan pemilihan model ketat pada **5-Fold Stratified CV data latih** dengan metrik utama **macro-F1** (bebas *data leakage*):

| Tahap | KNN (`ScratchKNN` Mandiri) | KNN CV F1 | KNN Test F1 | KNN Test Acc | Paritas / Ties | Decision Tree (`Gini`) | DT CV F1 | DT Test F1 | DT Test Acc | Daun | Beda KNN vs DT |
| --- | --- | ---: | ---: | ---: | :---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1. Baseline (`k=5`, `d=5`) | `ordinal k=5` | 0.8477 | 0.7551 | 0.9075 | 0.9740 / 297 | `ordinal d=5` | 0.6139 | 0.5807 | 0.8526 | 10 | 52 |
| 2. Proposal Sweep | `ordinal k=7` | 0.8596 | 0.8252 | 0.9509 | 0.9884 / 266 | `ordinal d=None` | **0.9573** | **0.9565** | **0.9769** | 73 | 20 |
| 3. Lit-Guided (VDM L2) | `vdm_l2 k=5` | 0.9180 | **0.9192** | 0.9653 | **1.0000 / 0** | `gini d=None` | **0.9573** | **0.9565** | **0.9769** | 73 | 17 |
| 4. Dist-W VDM & Pruning | `vdm_l2 1/d^2 k=7` | 0.9265 | 0.9102 | 0.9595 | **1.0000 / 0** | `alpha=0, ml=1` | **0.9573** | **0.9565** | **0.9769** | 73 | 13 |
| 5. **FINAL (VDM-L1 + 1/d)** | **`vdm_l1 1/d k=9`** | **0.9343** | **0.9192** | **0.9682** | **1.0000 / 0** | **`ordinal d=None`** | **0.9573** | **0.9565** | **0.9769** | 73 | 12 |

**Temuan Kunci Validasi Tambahan:**
- **Retensi 6 fitur (EDA Kategorikal + *Feature-Drop* 5-Fold CV):** dataset adalah produk Kartesian penuh (`1.728/1.728`, maksimum Cramér's V antar-fitur X = `0.000000`). Meski `doors` tidak signifikan secara univariat (`p = 0.320`), membuang `doors` menjatuhkan CV Macro-F1 Decision Tree sebesar `-0.1288` dan KNN `-0.1033`; semua 6 fitur wajib dipertahankan.
- **Ablasi *Resampling* Ketat dalam 5-Fold CV:** strategi tanpa resampling (`none`) unggul konsisten pada kedua model dibanding `RandomOverSampler`, `class_weight="balanced"`, `SMOTEN`, dan `RandomUnderSampler` karena dataset lahir dari aturan hierarkis deterministik DEX.
- **Interpretabilitas (`DT Gini MDI` vs `SHAP` vs `LIME`, `n = 346`):** keempat metode SHAP & LIME sepakat 100% (Spearman $\rho = 1.0000$: `safety > persons > buying > maint > lug_boot > doors`), sedangkan `DT Gini MDI` berbeda ($\rho = 0.7714$). Pada kelas `good`, `buying` & `maint` menjadi fitur #1–#2; pada `vgood`, kontribusi `lug_boot` hampir dua kali lipat.
- **Opsi Pohon Ringkas (Pruning Pareto):** `ccp_alpha = 0.002` memangkas rata-rata daun dari `70.4` menjadi `37.6` dengan CV Macro-F1 `0.9337 ± 0.0095`.

![Alur critical thinking step-by-step lintas 6 tahap eksperimen](bahan-laporan-akhir/figures/critical_thinking_flow.svg)

![Matriks konfusi ternormalisasi per baris pada data uji hold-out](bahan-laporan-akhir/figures/confusion_matrices.svg)

---

## Struktur Repositori

- **`notebooks/` — Notebook Google Colab Mandiri (tanpa ketergantungan `/src`):**
  - [`FINAL_Topik6_KNN_DecisionTree_Colab.ipynb`](notebooks/FINAL_Topik6_KNN_DecisionTree_Colab.ipynb) — **Notebook final tunggal utuh (Bagian 0–8)** yang menggabungkan seluruh alur: audit & *self-check* ketat di data latih, EDA & *feature-drop* CV, hitung manual Gini & Entropy root (galat `1.11e-16`), sweep CV KNN & DT + Pareto pruning, ablasi resampling CV, evaluasi hold-out + Matriks Konfusi + aturan pohon, serta `DT Gini MDI` vs `SHAP` vs `LIME` + 5 kasus *disagreement*.
  - `01_baseline_knn_dt_colab.ipynb` hingga `06_eda_resampling_shap_lime_colab.ipynb` — Arsip notebook mandiri terpisah per tahap eksperimen.
- **`bahan-laporan-akhir/` — Ringkasan Hasil, Grafik Jadi, & Tabel Data (Siap Pakai):**
  - **Laporan Berbasis 1 Notebook Final Tunggal:** [`ringkasan-hasil-berbasis-notebook-final.md`](bahan-laporan-akhir/ringkasan-hasil-berbasis-notebook-final.md) | [`PDF`](bahan-laporan-akhir/ringkasan-hasil-berbasis-notebook-final.pdf) | [`HTML`](bahan-laporan-akhir/ringkasan-hasil-berbasis-notebook-final.html)
  - **Laporan Komprehensif 6 Tahap Optimisasi:** [`ringkasan-hasil-dan-bahan-laporan.md`](bahan-laporan-akhir/ringkasan-hasil-dan-bahan-laporan.md) | [`PDF`](bahan-laporan-akhir/ringkasan-hasil-dan-bahan-laporan.pdf) | [`HTML`](bahan-laporan-akhir/ringkasan-hasil-dan-bahan-laporan.html)
  - **Ringkasan Khusus Kode & Model Final Terbaru:** [`ringkasan-kode-dan-model-terbaru.md`](bahan-laporan-akhir/ringkasan-kode-dan-model-terbaru.md) | [`PDF`](bahan-laporan-akhir/ringkasan-kode-dan-model-terbaru.pdf) | [`HTML`](bahan-laporan-akhir/ringkasan-kode-dan-model-terbaru.html)
  - `bahan-laporan-akhir/figures/` — 8 grafik publikasi dalam format **PNG 300 DPI** (Word/Docs/Canva/PowerPoint), **PDF vektor** (LaTeX), dan **SVG**.
  - `bahan-laporan-akhir/data/` — 11 berkas tabel terstruktur (`.csv` & `.json`).
- **`src/` & Skrip Lokal — Implementasi Modular Python (`uv`, Python 3.12):**
  - `data/car.data` — Dataset UCI Car Evaluation (`1.728` baris, SHA-256 diverifikasi otomatis).
  - `src/data.py` — Pemuatan data, audit integritas, split Stratified 80:20, encoding (`ordinal`, `ordinal_scaled`, `onehot`, `raw_cat`, `VDM`), dan bobot IG.
  - `src/knn.py` — Implementasi `ScratchKNN` dari nol (NumPy: Euclidean, Manhattan, Hamming; bobot `uniform`, `1/d`, `1/d^2`; *mergesort* deterministik) + uji paritas vs `KNeighborsClassifier`.
  - `src/tree.py` — Pelatihan `DecisionTreeClassifier`, perhitungan manual Gini & Entropy, verifikasi root split, dan ekstraksi jalur aturan IF-THEN.
  - `src/analysis.py` — EDA kategorikal + *feature-drop* 5-Fold CV, ablasi resampling dalam 5-Fold CV, cache inferensi eksak 1.728-sel, serta analisis `SHAP`, `LIME`, dan `Permutation Importance`.
  - `run_experiment.py` — Skrip orkestrasi lokal pipeline analisis final.
  - `tests/test_baseline.py` — Pengujian otomatis aksioma jarak, ekuivalensi `one-hot == Hamming`, paritas `ScratchKNN.predict_proba` (`< 1e-12`), cache 1.728-sel (`< 1e-15`), EDA produk Kartesian, dan resampler.

---

## Cara Menjalankan Ulang

### Opsi 1 — Google Colab (1 Klik, Tanpa Instalasi Lokal)
1. Buka [`notebooks/FINAL_Topik6_KNN_DecisionTree_Colab.ipynb`](https://colab.research.google.com/github/nandazahran/ProyekAkhirKecerdasanBuatan/blob/main/notebooks/FINAL_Topik6_KNN_DecisionTree_Colab.ipynb) di Google Colab.
2. Pilih **Runtime > Run all** (~1,5–2 menit di CPU standar; otomatis memasang dependensi, mengunduh `car.data` + cek SHA-256, dan menjalankan 18 `assert` verifikasi paritas akhir).

### Opsi 2 — Lingkungan Lokal (`uv`, Python 3.12)
```bash
# 1. Sinkronkan dependensi terkunci
uv sync --locked

# 2. Jalankan seluruh unit test & verifikasi paritas
uv run --locked python tests/test_baseline.py

# 3. Jalankan pipeline eksperimen lokal (menghasilkan keluaran di outputs/)
PYTHONUNBUFFERED=1 uv run --locked python run_experiment.py
```

---

## Sumber Dataset & Etika Akademik

- **Dataset:** Bohanec, M. (1997). *Car Evaluation* [Dataset]. UCI Machine Learning Repository. <https://archive.ics.uci.edu/dataset/19/car+evaluation>
- **Referensi Metode Utama:** Wilson & Martinez (1997, VDM); Bohanec et al. (2013, DEX); Ribeiro et al. (2016, LIME); Lundberg & Lee (2017, SHAP); Mantovani et al. (2024, Decision Tree tuning).
- **Catatan Etika:** UCI Car Evaluation adalah dataset sintetis-hierarkis bebas *noise* dari sistem pakar DEX (1988/1997). Hasil evaluasi ini murni untuk pembelajaran akademik perbandingan metode AI dan tidak boleh digunakan sebagai dasar rekomendasi pembelian atau penilaian keselamatan kendaraan nyata.
