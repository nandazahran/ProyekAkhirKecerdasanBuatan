"""Eksperimen Round 3: EDA Kategorikal & Feature-Drop, Ablasi Resampling CV, serta SHAP/LIME vs DT.

Turun dari pemenang Round 2B (VDM-L1 + 1/d KNN k=9, DT ordinal Gini d=None):
1. EDA pra-training khusus kategorikal (verifikasi produk Kartesian penuh, Cramér's V antar-fitur=0,
   P(class|fitur), Information Gain & Cramér's V ke target) + uji 5-fold CV feature-drop (doors, lug_boot).
2. Ablasi penanganan imbalance ketat di dalam 5-fold CV (none, class_weight='balanced',
   RandomOverSampler, SMOTEN, RandomUnderSampler) tanpa data leakage.
3. Perbandingan feature importance global, per-kelas, dan lokal: Decision Tree Gini MDI vs
   SHAP (TreeExplainer DT & KernelExplainer ScratchKNN) vs LIME (DT & ScratchKNN) + korelasi Spearman.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import sklearn

try:
    import orx_run as orx
except Exception:
    import sys

    class _Off:
        def __getattr__(self, name):
            return self

        def __call__(self, *args, **kwargs):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    sys.modules["orx_run"] = _Off()
    import orx_run as orx

from src.analysis import (
    compute_categorical_eda,
    compute_feature_importance_and_local_explanations,
    evaluate_feature_subsets_cv,
    evaluate_resampling_cv_and_test,
)
from src.data import CLASS_ORDER, FEATURE_COLS, audit_dataset, load_dataset, make_split

CONFIG = {
    "experiment": "r3_eda_resampling_shap_lime",
    "seed": 42,
    "test_size": 0.2,
    "cv_folds": 5,
    "best_knn": {"representation": "vdm", "metric": "manhattan", "weights": "distance", "k": 9},
    "best_dt": {"representation": "ordinal", "criterion": "gini", "max_depth": None},
    "feature_subsets": ["all_6", "drop_doors", "drop_doors_lug_boot"],
    "resampling_strategies": ["none", "class_weight_balanced", "ros", "smoten", "rus"],
    "shap_knn_background_n": 80,
    "lime_num_samples": 500,
    "n_local_disagreements": 5,
}


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    print("=== KONFIGURASI EKSPERIMEN: R3 (EDA, RESAMPLING CV & SHAP/LIME) ===")
    print(
        f"Python {platform.python_version()} | NumPy {np.__version__} | "
        f"pandas {pd.__version__} | scikit-learn {sklearn.__version__} | shap {shap.__version__}"
    )
    print(f"CONFIG: {json.dumps(CONFIG)}")

    orx.plan(
        [
            {"phase": "eda", "of": 7, "unit": "checks"},
            {"phase": "resampling", "of": 9, "unit": "configs"},
            {"phase": "importance", "of": 3, "unit": "analyses"},
        ]
    )
    run = orx.progress(total=7, unit="checks", phase="eda", interval=0.0)

    # Tahap 1: Audit, EDA kategorikal, dan feature-drop CV
    df = load_dataset("data/car.data", verify_checksum=True)
    audit = audit_dataset(df)
    X_train_df, X_test_df, y_train, y_test = make_split(
        df, test_size=CONFIG["test_size"], seed=CONFIG["seed"]
    )
    eda = compute_categorical_eda(df, X_train_df, y_train)
    run.step(1)

    print("\n=== TAHAP 1: EDA KATEGORIKAL PRA-TRAINING & FEATURE-DROP 5-FOLD CV ===")
    print(
        f"Produk Kartesian penuh: {eda['is_complete_cartesian']} "
        f"({eda['n_unique_feature_combos']}/{eda['cartesian_expected']}), "
        f"marginal seragam: {eda['all_feature_marginals_uniform']}, "
        f"max Cramér's V antar-fitur X = {eda['max_feature_feature_cramers_v']:.6f}"
    )
    print(
        f"Distribusi kelas (n={eda['n_rows']}, rasio maks/min={eda['imbalance_ratio_max_min']:.2f}x): "
        f"{eda['class_counts']}"
    )
    print("Asosiasi fitur terhadap target (full n=1728 | train n=1382):")
    for col in FEATURE_COLS:
        a = eda["target_association"][col]
        print(
            f"  {col:10s} | Cramér's V={a['cramers_v_full']:.4f} (p={a['p_value_full']:.2e}) | "
            f"IG={a['ig_bits_full']:.4f} bit (norm={a['ig_norm_full']:.4f}) | "
            f"train IG_norm={a['ig_norm_train']:.4f}"
        )

    print("\nProbabilitas bersyarat P(class | nilai_fitur) pada dataset penuh (n=1728):")
    for col in FEATURE_COLS:
        parts = []
        for cat, probs in eda["conditional_probs_full"][col].items():
            p_str = "/".join(f"{probs[c]:.3f}" for c in CLASS_ORDER)
            parts.append(f"{cat}=[{p_str}]")
        print(f"  {col:10s}: " + " | ".join(parts))

    subset_cv = evaluate_feature_subsets_cv(
        X_train_df, y_train, n_splits=CONFIG["cv_folds"], seed=CONFIG["seed"]
    )
    print("\nFeature-drop ablation (5-Fold Stratified CV data latih n=1382):")
    step_i = 1
    for key, rec in subset_cv.items():
        step_i += 1
        print(
            f"  {rec['model']:19s} {rec['subset']:20s} ({rec['n_features']} fitur) | "
            f"CV macro-F1={rec['cv_macro_f1_mean']:.4f} +/- {rec['cv_macro_f1_std']:.4f} "
            f"(delta={rec['delta_f1_vs_all_6_mean']:+.4f} +/- {rec['delta_f1_vs_all_6_std']:.4f}) | "
            f"CV acc={rec['cv_accuracy_mean']:.4f} | "
            f"good_rec={rec['cv_recall_per_class']['good']:.4f} vgood_rec={rec['cv_recall_per_class']['vgood']:.4f}"
        )
        run.row(
            "feature_drop",
            model=rec["model"],
            subset=rec["subset"],
            n_features=rec["n_features"],
            cv_macro_f1=rec["cv_macro_f1_mean"],
            delta_vs_all_6=rec["delta_f1_vs_all_6_mean"],
        )
        run.step(step_i)

    # Tahap 2: Ablasi resampling ketat dalam 5-fold CV + evaluasi uji
    with run.phase("resampling", total=9, unit="configs") as p:
        print("\n=== TAHAP 2: ABLASI RESAMPLING IMBALANCE (KETAT DALAM 5-FOLD CV + HOLD-OUT TEST) ===")
        resampling_rows = evaluate_resampling_cv_and_test(
            X_train_df,
            y_train,
            X_test_df,
            y_test,
            n_splits=CONFIG["cv_folds"],
            seed=CONFIG["seed"],
        )
        for idx, row in enumerate(resampling_rows, 1):
            print(
                f"  {row['model']:19s} {row['strategy']:22s} (fold_n~{row['train_fold_n_mean']:6.1f}) | "
                f"CV F1={row['cv_macro_f1_mean']:.4f} +/- {row['cv_macro_f1_std']:.4f} "
                f"(delta={row['delta_cv_f1_vs_none_mean']:+.4f}) | CV acc={row['cv_accuracy_mean']:.4f} | "
                f"Test F1={row['test_macro_f1']:.4f} Test acc={row['test_accuracy']:.4f} | "
                f"Test rec(good/vgood)={row['test_recall_good']:.4f}/{row['test_recall_vgood']:.4f}"
            )
            p.row(
                "resampling_cv",
                model=row["model"],
                strategy=row["strategy"],
                cv_macro_f1=row["cv_macro_f1_mean"],
                test_macro_f1=row["test_macro_f1"],
                delta_cv_f1=row["delta_cv_f1_vs_none_mean"],
            )
            p.step(idx)

    # Tahap 3: Feature importance global, per-kelas, dan lokal (DT MDI vs SHAP vs LIME)
    with run.phase("importance", total=3, unit="analyses") as p:
        print("\n=== TAHAP 3: FEATURE IMPORTANCE (DT GINI MDI vs SHAP vs LIME) ===")
        fi = compute_feature_importance_and_local_explanations(
            X_train_df,
            y_train,
            X_test_df,
            y_test,
            seed=CONFIG["seed"],
            shap_bg_size=CONFIG["shap_knn_background_n"],
            lime_num_samples=CONFIG["lime_num_samples"],
            n_local_disagreements=CONFIG["n_local_disagreements"],
        )
        p.step(1)

        print(
            f"Evaluasi SHAP & LIME pada seluruh {fi['n_test_explained']} sampel uji "
            f"(SHAP KNN background={fi['shap_knn_background_n']} stratified real rows, "
            f"LIME num_samples={fi['lime_num_samples']}):"
        )
        for method in ("dt_gini_mdi", "dt_shap", "knn_shap", "dt_lime", "knn_lime", "dt_perm_f1", "knn_perm_f1"):
            vals = fi["global_normalized"][method]
            val_str = " | ".join(f"{col}={vals[col]:.4f}" for col in FEATURE_COLS)
            print(f"  {method:12s} (share): {val_str}  -> rank={fi['rankings'][method]}")
            for col in FEATURE_COLS:
                p.row("importance_global", method=method, feature=col, share=vals[col], raw=fi["global_raw"][method][col])
        p.step(2)

        print("\nKorelasi peringkat Spearman antar metode:")
        key_methods = ("dt_gini_mdi", "dt_shap", "knn_shap", "dt_lime", "knn_lime")
        for m1 in key_methods:
            corrs = " | ".join(f"{m2}={fi['spearman_rank_corr'][m1][m2]:.4f}" for m2 in key_methods)
            print(f"  {m1:12s}: {corrs}")

        print("\nSHAP per-kelas (share ternormalisasi, membuktikan peran lug_boot & doors di minoritas):")
        for tag, per_cls in (("DT SHAP ", fi["dt_shap_per_class"]), ("KNN SHAP", fi["knn_shap_per_class"])):
            for cls in CLASS_ORDER:
                s = " | ".join(f"{col}={per_cls[cls][col]['share']:.4f}" for col in FEATURE_COLS)
                print(f"  {tag} [{cls:5s}]: {s}")

        print(f"\nPenjelasan lokal SHAP & LIME pada {len(fi['local_disagreement_explanations'])} sampel disagreement:")
        for case in fi["local_disagreement_explanations"]:
            print(
                f"  Test#{case['test_idx']:3d} {case['features']} | True={case['true_class']} | "
                f"DT={case['dt_pred']} ({case['dt_proba'][case['dt_pred']]:.2f}) | "
                f"KNN={case['knn_pred']} ({case['knn_proba'][case['knn_pred']]:.2f})"
            )
            print(f"    DT  SHAP({case['dt_pred']:5s}): {case['dt_shap_for_dt_pred']}")
            print(f"    KNN SHAP({case['knn_pred']:5s}): {case['knn_shap_for_knn_pred']}")
            print(f"    DT  LIME({case['dt_pred']:5s}): {case['dt_lime_for_dt_pred']}")
            print(f"    KNN LIME({case['knn_pred']:5s}): {case['knn_lime_for_knn_pred']}")

        # Ringkasan metrik headline untuk kartu eksperimen
        dt_none = next(r for r in resampling_rows if r["model"] == "dt_gini_dNone" and r["strategy"] == "none")
        knn_none = next(r for r in resampling_rows if r["model"] == "knn_vdm_l1_dist_k9" and r["strategy"] == "none")
        dt_best_res = max((r for r in resampling_rows if r["model"] == "dt_gini_dNone"), key=lambda r: r["cv_macro_f1_mean"])
        knn_best_res = max((r for r in resampling_rows if r["model"] == "knn_vdm_l1_dist_k9"), key=lambda r: r["cv_macro_f1_mean"])
        p.step(
            3,
            dt_cv_macro_f1=dt_none["cv_macro_f1_mean"],
            dt_test_macro_f1=dt_none["test_macro_f1"],
            knn_cv_macro_f1=knn_none["cv_macro_f1_mean"],
            knn_test_macro_f1=knn_none["test_macro_f1"],
            dt_drop_doors_delta_f1=subset_cv["dt_gini_dNone__drop_doors"]["delta_f1_vs_all_6_mean"],
            knn_drop_doors_delta_f1=subset_cv["knn_vdm_l1_dist_k9__drop_doors"]["delta_f1_vs_all_6_mean"],
            dt_best_resampling_cv_f1=dt_best_res["cv_macro_f1_mean"],
            knn_best_resampling_cv_f1=knn_best_res["cv_macro_f1_mean"],
            spearman_dt_mdi_vs_dt_shap=fi["spearman_rank_corr"]["dt_gini_mdi"]["dt_shap"],
            spearman_dt_mdi_vs_knn_shap=fi["spearman_rank_corr"]["dt_gini_mdi"]["knn_shap"],
            spearman_dt_mdi_vs_dt_lime=fi["spearman_rank_corr"]["dt_gini_mdi"]["dt_lime"],
            spearman_dt_mdi_vs_knn_lime=fi["spearman_rank_corr"]["dt_gini_mdi"]["knn_lime"],
        )

    # Simpan seluruh keluaran terstruktur di outputs/
    summary = {
        "config": CONFIG,
        "audit": audit,
        "eda": eda,
        "feature_subset_cv": subset_cv,
        "resampling": resampling_rows,
        "feature_importance": fi,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "r3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(resampling_rows).drop(columns=["fold_macro_f1s"]).to_csv(
        out_dir / "resampling_cv_all.csv", index=False
    )

    print(f"\nSelesai dalam {time.perf_counter() - t0:.2f} detik. Output tersimpan di outputs/")


if __name__ == "__main__":
    main()
