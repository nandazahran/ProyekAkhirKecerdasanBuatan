# KOM1327 — Proyek Akhir Topik 6: Evaluasi Kendaraan (KNN & Decision Tree)

Kerangka proyek dan baseline awal Kelompok 29 (Program Studi Ilmu Komputer, IPB University) untuk membandingkan **K-Nearest Neighbors (mandiri)** dan **Decision Tree** pada dataset **UCI Car Evaluation**.

## Struktur Repositori

- `data/car.data` — Dataset mentah UCI Car Evaluation (1.728 baris, 6 fitur kategorikal, 4 kelas; SHA-256 diverifikasi otomatis).
- `src/data.py` — Loader + verifikasi checksum, audit integritas data, stratified split 80:20 (`SEED=42`), dan 3 representasi input (`ordinal`, `onehot`, `raw_cat`).
- `src/knn.py` — Implementasi `ScratchKNN` dari nol (Euclidean & Hamming, tie-breaking deterministik) dan verifikasi paritas terhadap `KNeighborsClassifier`.
- `src/tree.py` — Training `DecisionTreeClassifier`, perhitungan manual Gini impurity + verifikasi root split, dan ekstraksi jalur aturan IF-THEN.
- `run_experiment.py` — Pipeline baseline bertahap dan observable (5 tahap: audit, prepare, CV KNN + parity, CV Decision Tree + manual Gini, evaluasi test + sampel berbeda).
- `notebooks/01_baseline_knn_dt.ipynb` — Notebook walkthrough interaktif (Jupyter/Colab) yang memanggil fungsi dari `src/`.
- `tests/test_baseline.py` — Self-check fungsional (aksioma jarak, ekuivalensi one-hot Euclidean vs Hamming, paritas KNN, kecocokan manual Gini).

## Cara Menjalankan

```sh
# 1. Sinkronkan environment Python terkunci
uv sync

# 2. Jalankan self-check fungsional
uv run --locked python tests/test_baseline.py

# 3. Jalankan baseline lengkap (menghasilkan outputs/baseline_summary.json & disagreement_samples.csv)
uv run --locked python run_experiment.py
```

## Sumber Dataset

Car Evaluation [dataset]. UCI Machine Learning Repository: <https://archive.ics.uci.edu/dataset/19/car+evaluation>
