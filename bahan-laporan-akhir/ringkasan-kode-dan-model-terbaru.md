# Ringkasan Kode & Model Final Terbaru — Topik 6 (KOM1327)

**Kelompok 29 — Ilmu Komputer, IPB University**  
**Topik 6:** Analisis Keputusan Evaluasi Kendaraan Menggunakan KNN dan Decision Tree (UCI Car Evaluation)

---

## 1. Model Final & Hasil Utama

Dataset **UCI Car Evaluation** (`1.728` baris, `6` fitur kategorikal, `4` kelas; split Stratified 80:20 `SEED=42` menghasilkan `1.382` latih dan `346` uji; validasi **5-Fold Stratified CV** dengan metrik utama **macro-F1**):

| Model Final | Konfigurasi | 5-Fold CV Macro-F1 | CV Acc | Test Macro-F1 | Test Acc | Error Uji | Verifikasi |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Decision Tree Final** | `ordinal`, `gini`, `max_depth=None` (`depth=12`, `73` daun) | **0.9573 ± 0.0334** | **0.9834** | **0.9565** | **0.9769** | `8 / 346` | Root Gini galat `1.11e-16` |
| **KNN Mandiri Final** | **VDM** (24-dim), `manhattan` (`L1`), bobot `1/d`, `k=9` | **0.9343 ± 0.0442** | 0.9638 | **0.9192** | **0.9682** | `11 / 346` | Paritas `1.0000`, `0` ties, `proba` $< 10^{-12}$ |

- **Retensi 6 fitur:** membuang `doors` menurunkan CV Macro-F1 DT `-0.1288` dan KNN `-0.1033`.
- **Resampling:** strategi tanpa resampling (`none`) unggul konsisten dibanding `ROS`, `class_weight="balanced"`, `SMOTEN`, dan `RUS`.
- **Interpretabilitas:** SHAP & LIME (DT dan KNN) sepakat 100% ($\rho = 1.0000$: `safety > persons > buying > maint > lug_boot > doors`), sedangkan `DT Gini MDI` berbeda ($\rho = 0.7714$).
- **Opsi pohon ringkas:** `ccp_alpha=0.002` memangkas daun menjadi `37.6` dengan CV Macro-F1 `0.9337 ± 0.0095`.

---

## 2. Arsitektur Kode Final

| Berkas | Peran | Fungsi / Kelas Inti |
| --- | --- | --- |
| `data/car.data` | Dataset mentah (`1.728` baris, SHA-256 terverifikasi) | `buying, maint, doors, persons, lug_boot, safety, class` |
| `src/data.py` | Pemuatan, audit, split, & encoding | `load_dataset`, `audit_dataset`, `make_split`, `encode_features`, `fit_vdm_lookup`, `encode_vdm` |
| `src/knn.py` | KNN mandiri (NumPy) & uji paritas | `pairwise_distances`, `vote_probabilities`, `ScratchKNN`, `check_knn_parity` |
| `src/tree.py` | Decision Tree, hitung manual impurity, & jalur aturan | `gini_impurity`, `entropy_impurity`, `train_decision_tree`, `verify_root_impurity`, `explain_tree_path` |
| `src/analysis.py` | EDA kategorikal, ablasi resampling CV, & SHAP/LIME | `compute_categorical_eda`, `evaluate_feature_subsets_cv`, `evaluate_resampling_cv_and_test`, `build_memoized_knn_proba`, `compute_feature_importance_and_local_explanations` |
| `run_experiment.py` | Orkestrasi pipeline 3 tahap (~83 detik di CPU lokal) | `main()` |
| `tests/test_baseline.py` | Pengujian otomatis paritas, EDA, & resampler | `test_distance_axioms_and_toy_knn`, `test_onehot_euclidean_equals_scaled_hamming`, `test_baseline_pipeline_checks`, `test_r3_analysis_checks` |

**Inti mekanisme algoritme:**
1. **VDM (`src/data.py`):** memetakan kategori $x_a$ ke vektor $[P(c \mid x_a)]_{c=1}^{4}$ per fold latih (Wilson & Martinez, 1997), menghasilkan ruang 24-dimensi kontinu yang menghilangkan *boundary ties* (`0` ties).
2. **`ScratchKNN` (`src/knn.py`):** jarak $L_1$, pengurutan `mergesort` deterministik, bobot $w_i = 1/d_i$ (aturan exact-match `d=0`), paritas `predict_proba` $< 10^{-12}$ vs `KNeighborsClassifier`.
3. **Cache eksak 1.728-sel (`src/analysis.py`):** ruang input berhingga ($4 \times 4 \times 4 \times 3 \times 3 \times 3 = 1.728$) memungkinkan `shap.KernelExplainer` mengevaluasi seluruh `346` sampel uji dengan `80` latar belakang nyata dan $2^6 = 64$ koalisi eksak (`galat < 1e-15`).

---

## 3. EDA Kategorikal & Uji Retensi Fitur

Produk Kartesian penuh (`1.728/1.728`), marginal seragam, Cramér's V antar-fitur X = `0.000000`, ketimpangan kelas `18,62x` (`unacc` 70,02% vs `vgood` 3,76%).

![Distribusi kelas target dan ablasi pembuangan fitur pada 5-Fold CV](figures/eda_categorical.svg "Gambar 1. (a) Distribusi 4 kelas target (rasio 18,62x). (b) Penurunan CV Macro-F1 saat doors atau doors+lug_boot dibuang.")

![Heatmap probabilitas bersyarat P(class|fitur) dan asosiasi fitur terhadap target](figures/eda_conditional_heatmap.svg "Gambar 2. (a) Probabilitas bersyarat P(class | nilai fitur) pada 21 kategori. (b) Cramér's V dan Information Gain tiap fitur terhadap target.")

| Model Final | Subset Fitur | CV Macro-F1 (mean ± SD) | $\Delta$ F1 | CV Acc | Recall `good` / `vgood` |
| --- | --- | ---: | ---: | ---: | :---: |
| Decision Tree | `all_6` (6 fitur) | **0.9573 ± 0.0334** | `+0.0000` | 0.9834 | `0.8909` / `0.9600` |
| Decision Tree | `drop_doors` (5 fitur) | 0.8285 ± 0.0390 | **-0.1288** | 0.9334 | `0.6909` / `0.7127` |
| Decision Tree | `drop_doors_lug_boot` (4 fitur) | 0.6096 ± 0.0410 | **-0.3477** | 0.8661 | `0.2727` / `0.4436` |
| KNN | `all_6` (6 fitur) | **0.9343 ± 0.0442** | `+0.0000` | 0.9638 | `0.9091` / `0.9818` |
| KNN | `drop_doors` (5 fitur) | 0.8310 ± 0.0491 | **-0.1033** | 0.9341 | `0.6909` / `0.7327` |
| KNN | `drop_doors_lug_boot` (4 fitur) | 0.6075 ± 0.0407 | **-0.3268** | 0.8654 | `0.2909` / `0.4255` |

---

## 4. Evaluasi Hold-out & Ablasi Resampling

| Kelas (`support`) | KNN Final (`vdm_l1 1/d k=9`) — P / R / F1 | Decision Tree Final (`gini d=None`) — P / R / F1 |
| --- | :---: | :---: |
| `unacc` (242) | 0.9958 / 0.9793 / 0.9875 | 0.9837 / 0.9959 / 0.9897 |
| `acc` (77) | 0.9250 / 0.9610 / 0.9427 | 0.9600 / 0.9351 / 0.9474 |
| `good` (14) | 1.0000 / 0.7857 / 0.8800 | 0.9231 / 0.8571 / 0.8889 |
| `vgood` (13) | 0.7647 / 1.0000 / 0.8667 | 1.0000 / 1.0000 / **1.0000** |
| **Accuracy / Macro-F1** | **0.9682 / 0.9192** | **0.9769 / 0.9565** |

![Matriks konfusi ternormalisasi per baris pada data uji hold-out](figures/confusion_matrices.svg "Gambar 3. Matriks konfusi ternormalisasi per baris pada data uji (n=346). Fokus model final pada panel (b) KNN VDM-L1 + 1/d k=9 dan panel (c) Decision Tree Gini penuh.")

![Perbandingan strategi penanganan imbalance pada 5-Fold CV dan data uji](figures/resampling_ablation.svg "Gambar 4. 5-Fold CV Macro-F1 (batang) dan Test Macro-F1 (berlian) lintas strategi resampling. Tanpa resampling (None) unggul di kedua model.")

| Model Final | Strategi | `N` Fold Latih | CV Macro-F1 | $\Delta$ CV | Test Macro-F1 | Test Acc |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Decision Tree | **`none`** | 1.105,6 | **0.9573 ± 0.0334** | `+0.0000` | **0.9565** | 0.9769 |
| Decision Tree | `ros` | 3.097,6 | 0.9497 ± 0.0230 | `-0.0076` | 0.9516 | 0.9827 |
| Decision Tree | `class_weight="balanced"` | 1.105,6 | 0.9443 ± 0.0284 | `-0.0130` | 0.9259 | 0.9769 |
| Decision Tree | `smoten` | 3.097,6 | 0.9370 ± 0.0292 | `-0.0203` | 0.8641 | 0.9653 |
| Decision Tree | `rus` | 166,4 | 0.8362 ± 0.0448 | `-0.1211` | 0.8767 | 0.8844 |
| KNN | **`none`** | 1.105,6 | **0.9343 ± 0.0442** | `+0.0000` | **0.9192** | **0.9682** |
| KNN | `ros` | 3.097,6 | 0.9147 ± 0.0422 | `-0.0196` | 0.8940 | 0.9595 |
| KNN | `smoten` | 3.097,6 | 0.8396 ± 0.0301 | `-0.0947` | 0.7916 | 0.9046 |
| KNN | `rus` | 166,4 | 0.7352 ± 0.0332 | `-0.1991` | 0.7339 | 0.8295 |

---

## 5. Interpretabilitas (`DT Gini MDI` vs `SHAP` vs `LIME`) & *Disagreement*

![Perbandingan global DT Gini MDI vs SHAP vs LIME, SHAP per-kelas, dan penjelasan lokal Test#33](figures/feature_importance_shap_lime.svg "Gambar 5. (a) Global importance 5 metode (SHAP/LIME rho=1.00 vs DT Gini MDI rho=0.77). (b) Heatmap DT SHAP per kelas. (c) Atribusi lokal SHAP Test#33.")

| Metode | `safety` | `persons` | `buying` | `maint` | `lug_boot` | `doors` | Peringkat | $\rho$ vs MDI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| **`DT Gini MDI`** | 0.2383 | **0.2788** | 0.1209 | 0.1655 | 0.1322 | 0.0643 | `persons > safety > maint > lug_boot > buying > doors` | `1.0000` |
| **`DT SHAP`** | **0.2734** | 0.2667 | 0.1721 | 0.1504 | 0.0937 | 0.0437 | `safety > persons > buying > maint > lug_boot > doors` | **0.7714** |
| **`KNN SHAP`** | **0.2856** | 0.2632 | 0.1774 | 0.1558 | 0.0877 | 0.0303 | `safety > persons > buying > maint > lug_boot > doors` | **0.7714** |
| **`DT LIME`** | **0.3060** | 0.2924 | 0.1335 | 0.1224 | 0.0898 | 0.0559 | `safety > persons > buying > maint > lug_boot > doors` | **0.7714** |
| **`KNN LIME`** | **0.3091** | 0.2941 | 0.1341 | 0.1236 | 0.0858 | 0.0534 | `safety > persons > buying > maint > lug_boot > doors` | **0.7714** |

| ID Uji | Fitur (`buying, maint, doors, persons, lug_boot, safety`) | Aktual | Pred KNN | Pred DT | Penjelasan Lokal SHAP & LIME |
| ---: | --- | :---: | :---: | :---: | --- |
| `#33` | `med, med, 2, 4, med, high` | `acc` | `vgood` (`0.55`) | `acc` (`1.00`) | DT: `doors=2` dorong `acc` (`+0.1619`). KNN: tolak `doors=2` (`-0.1142`) kalah oleh `maint/buying/safety`. |
| `#59` | `med, high, 4, more, med, med` | `acc` | `acc` (`0.61`) | `unacc` (`1.00`) | **KNN benar, DT salah:** DT menghukum `maint=high` (`+0.2430`); KNN didorong `persons=more` (`+0.1737`) & `safety=med` (`+0.0955`). |
| `#112` | `med, med, 3, 4, med, high` | `acc` | `vgood` (`0.87`) | `good` (`1.00`) | **Keduanya salah** di batas 3 kelas: DT dipicu `persons/lug_boot/doors`; KNN dipicu `maint/safety`. |
| `#117` | `low, med, 3, 4, med, high` | `good` | `vgood` (`0.88`) | `good` (`1.00`) | DT menjaga syarat `doors=3` (`+0.1058`); KNN tertarik tetangga `vgood` oleh `safety` & `buying`. |

---

## 6. Cara Menjalankan & Etika Akademik

```bash
uv sync --locked
uv run --locked python tests/test_baseline.py
PYTHONUNBUFFERED=1 uv run --locked python run_experiment.py
```

- **Google Colab:** jalankan `FINAL_Topik6_KNN_DecisionTree_Colab.ipynb` (*Runtime > Run all*).
- **Etika:** UCI Car Evaluation adalah dataset sintetis bebas *noise* dari sistem pakar DEX (1988/1997); hasil murni untuk pembelajaran akademik AI dan bukan rekomendasi pembelian atau keselamatan kendaraan nyata.

### Referensi
1. Bohanec, M. (1997). *Car Evaluation*. UCI ML Repository. <https://archive.ics.uci.edu/dataset/19/car+evaluation>
2. Bohanec, M., et al. (2013). DEX Methodology. *Informatica*, 37(1), 49–54. <https://openalex.org/W1527015519>
3. Wilson, D. R., & Martinez, T. R. (1997). Improved Heterogeneous Distance Functions. *JAIR*, 6, 1–34. <https://doi.org/10.1613/jair.346>
4. Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why Should I Trust You?". *ACM SIGKDD*, 1135–1144. <https://arxiv.org/abs/1602.04938>
5. Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS*, 30. <https://arxiv.org/abs/1705.07874>
6. Mantovani, R. G., et al. (2024). Better trees. *DMKD*, 38(3), 1364–1416. <https://doi.org/10.1007/s10618-024-01002-5>
