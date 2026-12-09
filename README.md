# KOM1327 — Proyek Akhir Topik 6: Evaluasi Kendaraan (KNN & Decision Tree)

**Kelompok 29 — Ilmu Komputer, IPB University**  
Analisis komparatif **K-Nearest Neighbors (mandiri)** dan **Decision Tree** pada dataset **UCI Car Evaluation** (`1.728` baris, `6` fitur kategorikal, `4` kelas).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nandazahran/ProyekAkhirKecerdasanBuatan/blob/main/notebooks/FINAL_Topik6_KNN_DecisionTree_Colab.ipynb)

---

## Ringkasan Hasil

Pembagian Stratified 80:20 (`SEED = 42`; `1.382` latih, `346` uji) dan seleksi hiperparameter pada **5-Fold Stratified CV** dengan metrik utama **macro-F1**:

| Tahap | KNN (`ScratchKNN`) | KNN CV F1 | KNN Test F1 | KNN Test Acc | Paritas / Ties | Decision Tree (`Gini`) | DT CV F1 | DT Test F1 | DT Test Acc | Daun | Beda KNN vs DT |
| --- | --- | ---: | ---: | ---: | :---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1. Baseline (`k=5`, `d=5`) | `ordinal k=5` | 0.8477 | 0.7551 | 0.9075 | 0.9740 / 297 | `ordinal d=5` | 0.6139 | 0.5807 | 0.8526 | 10 | 52 |
| 2. Proposal Sweep | `ordinal k=7` | 0.8596 | 0.8252 | 0.9509 | 0.9884 / 266 | `ordinal d=None` | **0.9573** | **0.9565** | **0.9769** | 73 | 20 |
| 3. Lit-Guided (VDM L2) | `vdm_l2 k=5` | 0.9180 | **0.9192** | 0.9653 | **1.0000 / 0** | `gini d=None` | **0.9573** | **0.9565** | **0.9769** | 73 | 17 |
| 4. Dist-W VDM & Pruning | `vdm_l2 1/d^2 k=7` | 0.9265 | 0.9102 | 0.9595 | **1.0000 / 0** | `alpha=0, ml=1` | **0.9573** | **0.9565** | **0.9769** | 73 | 13 |
| 5. **FINAL (VDM-L1 + 1/d)** | **`vdm_l1 1/d k=9`** | **0.9343** | **0.9192** | **0.9682** | **1.0000 / 0** | **`ordinal d=None`** | **0.9573** | **0.9565** | **0.9769** | 73 | 12 |

- **Retensi 6 fitur:** produk Kartesian penuh (`1.728/1.728`, Cramér's V antar-X = `0.0000`). Membuang `doors` menurunkan CV Macro-F1 DT `-0.1288` dan KNN `-0.1033`.
- **Resampling:** tanpa resampling (`none`) unggul konsisten dibanding `ROS`, `class_weight="balanced"`, `SMOTEN`, dan `RUS`.
- **Interpretabilitas (`n = 346`):** SHAP & LIME (DT dan KNN) sepakat 100% ($\rho = 1.0000$: `safety > persons > buying > maint > lug_boot > doors`), sedangkan `DT Gini MDI` berbeda ($\rho = 0.7714$).
- **Pruning Pareto:** `ccp_alpha = 0.002` memangkas daun dari `70.4` menjadi `37.6` dengan CV Macro-F1 `0.9337 ± 0.0095`.

![Alur pemecahan masalah lintas 6 tahap eksperimen](bahan-laporan-akhir/figures/critical_thinking_flow.svg)

![Matriks konfusi ternormalisasi pada data uji hold-out](bahan-laporan-akhir/figures/confusion_matrices.svg)

---

## Struktur Repositori

- **`notebooks/`:**
  - [`FINAL_Topik6_KNN_DecisionTree_Colab.ipynb`](notebooks/FINAL_Topik6_KNN_DecisionTree_Colab.ipynb) — Notebook Colab final (Bagian 0–8: audit, EDA + *feature-drop*, manual Gini/Entropy, CV sweeps + pruning, ablasi resampling, hold-out + Matriks Konfusi, & SHAP/LIME).
  - `01_baseline_knn_dt_colab.ipynb` – `06_eda_resampling_shap_lime_colab.ipynb` — Arsip notebook tiap tahap eksperimen.
- **`bahan-laporan-akhir/`:**
  - Ringkasan laporan siap baca: [`ringkasan-hasil-berbasis-notebook-final.pdf`](bahan-laporan-akhir/ringkasan-hasil-berbasis-notebook-final.pdf) ([MD](bahan-laporan-akhir/ringkasan-hasil-berbasis-notebook-final.md) | [HTML](bahan-laporan-akhir/ringkasan-hasil-berbasis-notebook-final.html)), [`ringkasan-hasil-dan-bahan-laporan.pdf`](bahan-laporan-akhir/ringkasan-hasil-dan-bahan-laporan.pdf), dan [`ringkasan-kode-dan-model-terbaru.pdf`](bahan-laporan-akhir/ringkasan-kode-dan-model-terbaru.pdf).
  - `figures/` — 8 grafik dalam format `PNG` (300 DPI), `PDF`, dan `SVG`.
  - `data/` — 11 tabel hasil (`.csv` & `.json`).
- **`src/`, `data/car.data`, `run_experiment.py`, `tests/test_baseline.py`:** kode modular Python (`uv`, Python 3.12).

---

## Cara Menjalankan

- **Google Colab:** buka [`FINAL_Topik6_KNN_DecisionTree_Colab.ipynb`](https://colab.research.google.com/github/nandazahran/ProyekAkhirKecerdasanBuatan/blob/main/notebooks/FINAL_Topik6_KNN_DecisionTree_Colab.ipynb) lalu pilih **Runtime > Run all**.
- **Lokal (`uv`):**
  ```bash
  uv sync --locked
  uv run --locked python tests/test_baseline.py
  PYTHONUNBUFFERED=1 uv run --locked python run_experiment.py
  ```

---

## Dataset & Etika

Dataset: Bohanec, M. (1997). *Car Evaluation*, UCI ML Repository (<https://archive.ics.uci.edu/dataset/19/car+evaluation>). Dataset bersifat sintetis-hierarkis dari sistem pakar DEX; hasil evaluasi murni untuk pembelajaran akademik AI dan bukan rekomendasi pembelian atau penilaian keselamatan kendaraan nyata.
