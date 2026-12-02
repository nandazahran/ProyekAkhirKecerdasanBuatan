"""Entry point baseline Topik 6 (UCI Car Evaluation: KNN mandiri & Decision Tree).

Dirancang bertahap dan observable: setiap tahap mencetak ringkasan terstruktur
dan melaporkan sinyal progres agar mudah ditelusuri sebelum eksperimen lanjutan.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import export_text

import orx_run as orx
from src.data import (
    CLASS_ORDER,
    FEATURE_COLS,
    ORDINAL_CATEGORIES,
    audit_dataset,
    encode_features,
    load_dataset,
    make_split,
)
from src.knn import ScratchKNN, check_knn_parity
from src.tree import explain_tree_path, manual_gini_split, train_decision_tree, verify_root_gini

# Konfigurasi baseline sederhana (ubah di branch eksperimen anak untuk sweep/tuning).
CONFIG = {
    "seed": 42,
    "test_size": 0.2,
    "cv_folds": 5,
    "knn_k": 5,
    "knn_variants": [
        ("knn_ordinal_euclidean", "ordinal", "euclidean"),
        ("knn_onehot_euclidean", "onehot", "euclidean"),
        ("knn_raw_hamming", "raw_cat", "hamming"),
    ],
    "dt_max_depth": 5,
    "dt_criterion": "gini",
    "dt_encodings": ["ordinal", "onehot"],
    "n_disagreement_samples": 3,
}


def cross_validate_knn(
    X_train_df: pd.DataFrame,
    y_train: np.ndarray,
    encoding: str,
    metric: str,
    k: int,
    n_splits: int,
    seed: int,
) -> dict:
    """Stratified k-fold CV hanya pada data latih (fit encoder di dalam tiap fold)."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    accs, f1s = [], []
    for tr_idx, va_idx in skf.split(X_train_df, y_train):
        X_tr, X_va, _ = encode_features(
            X_train_df.iloc[tr_idx],
            X_train_df.iloc[va_idx],
            method=encoding,
        )
        preds = ScratchKNN(k=k, metric=metric).fit(X_tr, y_train[tr_idx]).predict(X_va)
        accs.append(accuracy_score(y_train[va_idx], preds))
        f1s.append(f1_score(y_train[va_idx], preds, average="macro"))
    return {
        "cv_accuracy_mean": float(np.mean(accs)),
        "cv_accuracy_std": float(np.std(accs)),
        "cv_macro_f1_mean": float(np.mean(f1s)),
        "cv_macro_f1_std": float(np.std(f1s)),
    }


def cross_validate_tree(
    X_train_df: pd.DataFrame,
    y_train: np.ndarray,
    encoding: str,
    max_depth: int | None,
    criterion: str,
    n_splits: int,
    seed: int,
) -> dict:
    """Stratified k-fold CV hanya pada data latih untuk DecisionTreeClassifier."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    accs, f1s = [], []
    for tr_idx, va_idx in skf.split(X_train_df, y_train):
        X_tr, X_va, _ = encode_features(
            X_train_df.iloc[tr_idx],
            X_train_df.iloc[va_idx],
            method=encoding,
        )
        clf = train_decision_tree(
            X_tr,
            y_train[tr_idx],
            max_depth=max_depth,
            criterion=criterion,
            seed=seed,
        )
        preds = clf.predict(X_va)
        accs.append(accuracy_score(y_train[va_idx], preds))
        f1s.append(f1_score(y_train[va_idx], preds, average="macro"))
    return {
        "cv_accuracy_mean": float(np.mean(accs)),
        "cv_accuracy_std": float(np.std(accs)),
        "cv_macro_f1_mean": float(np.mean(f1s)),
        "cv_macro_f1_std": float(np.std(f1s)),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== KONFIGURASI & LINGKUNGAN BASELINE ===")
    print(
        f"Python {platform.python_version()} | NumPy {np.__version__} | "
        f"pandas {pd.__version__} | scikit-learn {sklearn.__version__}"
    )
    print(f"CONFIG: {json.dumps(CONFIG)}")

    # Tahap 1: Audit dataset
    run = orx.progress(total=1, unit="dataset", phase="audit", interval=0.0)
    df = load_dataset("data/car.data", verify_checksum=True)
    audit = audit_dataset(df)
    print("\n=== TAHAP 1: AUDIT DATASET UCI CAR EVALUATION ===")
    print(
        f"Baris={audit['n_rows']}, Fitur={audit['n_features']}, "
        f"Missing={audit['missing_values']}, Duplikat={audit['duplicate_rows']}"
    )
    print(f"Distribusi kelas: {audit['class_counts']}")
    print(
        f"Cek aturan domain: safety=low semua unacc ({audit['safety_low_all_unacc']}, "
        f"n={audit['safety_low_count']}); vgood hanya safety=high ({audit['vgood_only_safety_high']})"
    )
    run.step(1)

    # Tahap 2: Split stratified & persiapan 3 encoding
    with run.phase("prepare", total=3, unit="encodings") as p:
        X_train_df, X_test_df, y_train, y_test = make_split(
            df,
            test_size=CONFIG["test_size"],
            seed=CONFIG["seed"],
        )
        train_counts = {CLASS_ORDER[i]: int(np.sum(y_train == i)) for i in range(len(CLASS_ORDER))}
        test_counts = {CLASS_ORDER[i]: int(np.sum(y_test == i)) for i in range(len(CLASS_ORDER))}
        print("\n=== TAHAP 2: SPLIT STRATIFIED 80:20 & ENCODING ===")
        print(f"Train (n={len(y_train)}): {train_counts}")
        print(f"Test  (n={len(y_test)}): {test_counts}")

        encoded: dict[str, tuple[np.ndarray, np.ndarray, list[str]]] = {}
        for idx, method in enumerate(["ordinal", "onehot", "raw_cat"], start=1):
            X_tr, X_te, feat_names = encode_features(X_train_df, X_test_df, method=method)
            encoded[method] = (X_tr, X_te, feat_names)
            print(f"  Encoding {method:8s}: train={X_tr.shape}, test={X_te.shape}")
            p.step(idx)

    # Tahap 3: KNN baseline (CV di data latih + uji paritas vs KNeighborsClassifier)
    knn_cv_results: list[dict] = []
    with run.phase("knn_baseline", total=len(CONFIG["knn_variants"]), unit="variants") as p:
        print(f"\n=== TAHAP 3: BASELINE KNN MANDIRI (k={CONFIG['knn_k']}, 5-FOLD CV TRAIN) ===")
        for idx, (name, enc_name, metric) in enumerate(CONFIG["knn_variants"], start=1):
            cv = cross_validate_knn(
                X_train_df,
                y_train,
                encoding=enc_name,
                metric=metric,
                k=CONFIG["knn_k"],
                n_splits=CONFIG["cv_folds"],
                seed=CONFIG["seed"],
            )
            X_tr, X_te, _ = encoded[enc_name]
            # Uji paritas pada fold validasi pertama agar data uji tidak disentuh saat pengembangan.
            skf = StratifiedKFold(
                n_splits=CONFIG["cv_folds"],
                shuffle=True,
                random_state=CONFIG["seed"],
            )
            tr_i, va_i = next(skf.split(X_train_df, y_train))
            X_f_tr, X_f_va, _ = encode_features(
                X_train_df.iloc[tr_i],
                X_train_df.iloc[va_i],
                method=enc_name,
            )
            parity = check_knn_parity(
                X_f_tr,
                y_train[tr_i],
                X_f_va,
                y_train[va_i],
                k=CONFIG["knn_k"],
                metric=metric,
            )
            assert parity["n_non_tie_disagreements"] == 0, (
                f"Parity KNN gagal pada sampel non-tie ({name})"
            )

            row = {
                "model": name,
                "family": "knn",
                "encoding": enc_name,
                "metric": metric,
                **cv,
                "parity_agreement": parity["agreement_rate"],
                "parity_boundary_ties": parity["n_boundary_ties_total"],
                "parity_disagreements": parity["n_disagreements"],
            }
            knn_cv_results.append(row)
            print(
                f"  {name:22s} | CV macro-F1={cv['cv_macro_f1_mean']:.4f} +/- {cv['cv_macro_f1_std']:.4f} "
                f"| CV acc={cv['cv_accuracy_mean']:.4f} | parity vs sklearn={parity['agreement_rate']:.4f} "
                f"(diff={parity['n_disagreements']}, boundary_ties={parity['n_boundary_ties_total']})"
            )
            p.row(
                "cv_models",
                model=name,
                cv_macro_f1=cv["cv_macro_f1_mean"],
                cv_accuracy=cv["cv_accuracy_mean"],
                parity_agreement=parity["agreement_rate"],
            )
            p.step(idx)

    best_knn_cfg = max(knn_cv_results, key=lambda r: r["cv_macro_f1_mean"])

    # Tahap 4: Decision Tree baseline + verifikasi hitung manual Gini impurity
    dt_cv_results: list[dict] = []
    with run.phase("tree_baseline", total=len(CONFIG["dt_encodings"]), unit="variants") as p:
        print(
            f"\n=== TAHAP 4: BASELINE DECISION TREE "
            f"(criterion={CONFIG['dt_criterion']}, max_depth={CONFIG['dt_max_depth']}) ==="
        )
        for idx, enc_name in enumerate(CONFIG["dt_encodings"], start=1):
            name = f"dt_{enc_name}_d{CONFIG['dt_max_depth']}"
            cv = cross_validate_tree(
                X_train_df,
                y_train,
                encoding=enc_name,
                max_depth=CONFIG["dt_max_depth"],
                criterion=CONFIG["dt_criterion"],
                n_splits=CONFIG["cv_folds"],
                seed=CONFIG["seed"],
            )
            row = {
                "model": name,
                "family": "decision_tree",
                "encoding": enc_name,
                **cv,
            }
            dt_cv_results.append(row)
            print(
                f"  {name:22s} | CV macro-F1={cv['cv_macro_f1_mean']:.4f} +/- {cv['cv_macro_f1_std']:.4f} "
                f"| CV acc={cv['cv_accuracy_mean']:.4f}"
            )
            p.row(
                "cv_models",
                model=name,
                cv_macro_f1=cv["cv_macro_f1_mean"],
                cv_accuracy=cv["cv_accuracy_mean"],
                parity_agreement=1.0,
            )
            p.step(idx)

        # Peragaan hitung manual Gini impurity pada data latih (encoding ordinal)
        X_tr_ord, _, feat_ord = encoded["ordinal"]
        dt_ord_check = train_decision_tree(
            X_tr_ord,
            y_train,
            max_depth=CONFIG["dt_max_depth"],
            criterion=CONFIG["dt_criterion"],
            seed=CONFIG["seed"],
        )
        root_check = verify_root_gini(dt_ord_check, X_tr_ord, y_train, feat_ord)
        cand_safety = manual_gini_split(
            X_tr_ord, y_train, FEATURE_COLS.index("safety"), 0.5, "safety"
        )
        cand_persons = manual_gini_split(
            X_tr_ord, y_train, FEATURE_COLS.index("persons"), 0.5, "persons"
        )
        assert root_check["exact_match"], "Perhitungan manual Gini tidak cocok dengan sklearn"

        print("\n  -- Verifikasi Manual Gini Impurity (Root Node, Data Latih Ordinal) --")
        print(
            f"  Kandidat safety  <= 0.5 (low vs med/high): G_parent={cand_safety['gini_parent']:.6f}, "
            f"G_left={cand_safety['gini_left']:.6f} (n={cand_safety['n_left']}), "
            f"G_right={cand_safety['gini_right']:.6f} (n={cand_safety['n_right']}), "
            f"G_split={cand_safety['gini_split']:.6f}, gain={cand_safety['gini_gain']:.6f}"
        )
        print(
            f"  Kandidat persons <= 0.5 (2 vs 4/more)    : G_parent={cand_persons['gini_parent']:.6f}, "
            f"G_left={cand_persons['gini_left']:.6f} (n={cand_persons['n_left']}), "
            f"G_right={cand_persons['gini_right']:.6f} (n={cand_persons['n_right']}), "
            f"G_split={cand_persons['gini_split']:.6f}, gain={cand_persons['gini_gain']:.6f}"
        )
        print(
            f"  Root terpilih sklearn: {root_check['feature']} <= {root_check['threshold']:.2f} "
            f"| max_abs_error manual vs sklearn = {root_check['max_abs_error']:.2e}"
        )
        print("\n  -- Ringkasan Aturan Pohon Ordinal (max_depth=5) --")
        print(export_text(dt_ord_check, feature_names=feat_ord, class_names=CLASS_ORDER))

    best_dt_cfg = max(dt_cv_results, key=lambda r: r["cv_macro_f1_mean"])

    # Tahap 5: Evaluasi final pada test set (346 sampel) & ekstraksi sampel berbeda
    with run.phase("eval_test", total=2, unit="models") as p:
        print("=== TAHAP 5: EVALUASI FINAL DATA UJI (346 SAMPEL) ===")

        # 5a. Model KNN baseline terbaik dari CV
        X_tr_knn, X_te_knn, _ = encoded[best_knn_cfg["encoding"]]
        knn_test_parity = check_knn_parity(
            X_tr_knn,
            y_train,
            X_te_knn,
            y_test,
            k=CONFIG["knn_k"],
            metric=best_knn_cfg["metric"],
        )
        assert knn_test_parity["n_non_tie_disagreements"] == 0
        y_pred_knn = knn_test_parity["y_pred_scratch"]
        knn_model = knn_test_parity["model_scratch"]
        knn_test_acc = knn_test_parity["scratch_accuracy"]
        knn_test_f1 = knn_test_parity["scratch_macro_f1"]

        print(
            f"\n[KNN Terpilih: {best_knn_cfg['model']}] "
            f"Test Accuracy={knn_test_acc:.4f} | Test Macro-F1={knn_test_f1:.4f} | "
            f"Parity vs sklearn={knn_test_parity['agreement_rate']:.4f} "
            f"(diff={knn_test_parity['n_disagreements']}, boundary_ties={knn_test_parity['n_boundary_ties_total']})"
        )
        print(classification_report(y_test, y_pred_knn, target_names=CLASS_ORDER, digits=4, zero_division=0))
        print("Confusion matrix KNN (baris=aktual, kolom=prediksi):")
        print(pd.DataFrame(confusion_matrix(y_test, y_pred_knn), index=CLASS_ORDER, columns=CLASS_ORDER))
        p.row(
            "test_models",
            model=best_knn_cfg["model"],
            test_macro_f1=knn_test_f1,
            test_accuracy=knn_test_acc,
            cv_macro_f1=best_knn_cfg["cv_macro_f1_mean"],
        )
        p.step(
            1,
            knn_cv_macro_f1=best_knn_cfg["cv_macro_f1_mean"],
            knn_test_macro_f1=knn_test_f1,
            knn_test_accuracy=knn_test_acc,
            knn_parity_agreement=knn_test_parity["agreement_rate"],
        )

        # 5b. Model Decision Tree baseline terbaik dari CV
        X_tr_dt, X_te_dt, feat_dt = encoded[best_dt_cfg["encoding"]]
        dt_model = train_decision_tree(
            X_tr_dt,
            y_train,
            max_depth=CONFIG["dt_max_depth"],
            criterion=CONFIG["dt_criterion"],
            seed=CONFIG["seed"],
        )
        y_pred_dt = dt_model.predict(X_te_dt)
        dt_test_acc = float(accuracy_score(y_test, y_pred_dt))
        dt_test_f1 = float(f1_score(y_test, y_pred_dt, average="macro"))

        print(
            f"\n[Decision Tree Terpilih: {best_dt_cfg['model']}] "
            f"Test Accuracy={dt_test_acc:.4f} | Test Macro-F1={dt_test_f1:.4f} | "
            f"Depth aktual={dt_model.get_depth()}, Leaves={dt_model.get_n_leaves()}"
        )
        print(classification_report(y_test, y_pred_dt, target_names=CLASS_ORDER, digits=4, zero_division=0))
        print("Confusion matrix Decision Tree (baris=aktual, kolom=prediksi):")
        print(pd.DataFrame(confusion_matrix(y_test, y_pred_dt), index=CLASS_ORDER, columns=CLASS_ORDER))

        # 5c. Ekstraksi sampel uji dengan prediksi berbeda antara KNN vs Decision Tree
        diff_indices = np.where(y_pred_knn != y_pred_dt)[0]
        print(
            f"\n=== SAMPEL PREDIKSI BERBEDA KNN vs DECISION TREE "
            f"(Total berbeda: {len(diff_indices)} / {len(y_test)}) ==="
        )
        knn_dists, knn_nbrs = knn_model.kneighbors(X_te_knn)
        disagreement_rows: list[dict] = []
        for sample_i in diff_indices[: CONFIG["n_disagreement_samples"]]:
            raw_attrs = X_test_df.iloc[sample_i].to_dict()
            nbr_summary = [
                f"{CLASS_ORDER[y_train[n_idx]]}(d={dist:.2f})"
                for dist, n_idx in zip(knn_dists[sample_i], knn_nbrs[sample_i])
            ]
            tree_rules = explain_tree_path(dt_model, X_te_dt[sample_i], feat_dt)
            record = {
                "test_idx": int(sample_i),
                **raw_attrs,
                "true_class": CLASS_ORDER[int(y_test[sample_i])],
                "knn_pred": CLASS_ORDER[int(y_pred_knn[sample_i])],
                "dt_pred": CLASS_ORDER[int(y_pred_dt[sample_i])],
                "knn_neighbors": ", ".join(nbr_summary),
                "dt_path": " AND ".join(tree_rules),
            }
            disagreement_rows.append(record)
            print(
                f"  Test#{sample_i:3d} {raw_attrs} | Aktual={record['true_class']} | "
                f"KNN={record['knn_pred']} [{record['knn_neighbors']}] | "
                f"DT={record['dt_pred']} [{record['dt_path']}]"
            )

        # Simpan artefak ringkasan untuk Anggota D / inspeksi lanjutan
        out_dir = Path("outputs")
        out_dir.mkdir(exist_ok=True)
        summary = {
            "config": CONFIG,
            "audit": audit,
            "cv_results": knn_cv_results + dt_cv_results,
            "selected_knn": {
                "model": best_knn_cfg["model"],
                "cv_macro_f1": best_knn_cfg["cv_macro_f1_mean"],
                "test_accuracy": knn_test_acc,
                "test_macro_f1": knn_test_f1,
                "parity_agreement": knn_test_parity["agreement_rate"],
                "parity_disagreements": knn_test_parity["n_disagreements"],
            },
            "selected_dt": {
                "model": best_dt_cfg["model"],
                "cv_macro_f1": best_dt_cfg["cv_macro_f1_mean"],
                "test_accuracy": dt_test_acc,
                "test_macro_f1": dt_test_f1,
                "actual_depth": int(dt_model.get_depth()),
                "n_leaves": int(dt_model.get_n_leaves()),
            },
            "manual_gini_root": root_check,
            "n_test_disagreements_knn_vs_dt": int(len(diff_indices)),
            "disagreement_samples": disagreement_rows,
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
        }
        (out_dir / "baseline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        pd.DataFrame(disagreement_rows).to_csv(out_dir / "disagreement_samples.csv", index=False)

        p.row(
            "test_models",
            model=best_dt_cfg["model"],
            test_macro_f1=dt_test_f1,
            test_accuracy=dt_test_acc,
            cv_macro_f1=best_dt_cfg["cv_macro_f1_mean"],
        )
        p.step(
            2,
            dt_cv_macro_f1=best_dt_cfg["cv_macro_f1_mean"],
            dt_test_macro_f1=dt_test_f1,
            dt_test_accuracy=dt_test_acc,
            manual_gini_ok=int(root_check["exact_match"]),
            n_disagreements_knn_dt=int(len(diff_indices)),
        )

    print(f"\nSelesai dalam {time.perf_counter() - t0:.2f} detik. Output tersimpan di outputs/")


if __name__ == "__main__":
    main()
