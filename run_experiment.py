"""Eksperimen Round 1B: Perbaikan Berbasis Literatur (Scaled Ordinal, VDM & Entropy DT).

Rujukan langsung:
- Wilson & Martinez (1997, JAIR): range-normalized ordinal [0,1] (Eq. 5-6) dan Value Difference
  Metric / VDM (Eq. 8-10, q=2) untuk mengatasi kelemahan jarak kategorikal pada KNN.
- Pargent et al. (2022) & Zhu et al. (2024): representasi kategorikal berbasis target (di-fit
  ketat di tiap fold latih agar nol data leakage).
- Mantovani et al. (2024): perbandingan kriteria split (gini vs entropy) dan max_depth pada CART.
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
    audit_dataset,
    encode_features,
    encode_vdm,
    load_dataset,
    make_split,
)
from src.knn import ScratchKNN, check_knn_parity
from src.tree import explain_tree_path, manual_impurity_split, train_decision_tree, verify_root_impurity

CONFIG = {
    "experiment": "lit_guided_vdm_scaled_entropy",
    "seed": 42,
    "test_size": 0.2,
    "cv_folds": 5,
    "knn_ks": [1, 3, 5, 7, 9, 11, 15],
    "knn_variants": [
        ("ordinal_euclidean", "ordinal", "euclidean"),
        ("ordinal_scaled_euclidean", "ordinal_scaled", "euclidean"),
        ("vdm_euclidean", "vdm", "euclidean"),
    ],
    "dt_max_depths": [2, 3, 4, 5, 6, 8, None],
    "dt_criteria": ["gini", "entropy"],
    "dt_encoding": "ordinal",
    "n_disagreement_samples": 5,
}


def encode_pair(
    X_train_df: pd.DataFrame,
    y_train: np.ndarray,
    X_eval_df: pd.DataFrame,
    method: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if method == "vdm":
        X_tr, X_ev, names, _ = encode_vdm(X_train_df, y_train, X_eval_df)
        return X_tr, X_ev, names
    return encode_features(X_train_df, X_eval_df, method=method)


def sweep_knn_cv(
    X_train_df: pd.DataFrame,
    y_train: np.ndarray,
    encoding: str,
    metric: str,
    ks: list[int],
    n_splits: int,
    seed: int,
) -> dict[int, dict]:
    """5-fold Stratified CV (seluruh transformasi termasuk VDM di-fit ketat di tiap fold latih)."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    accs: dict[int, list[float]] = {k: [] for k in ks}
    f1s: dict[int, list[float]] = {k: [] for k in ks}

    for tr_idx, va_idx in skf.split(X_train_df, y_train):
        X_tr, X_va, _ = encode_pair(
            X_train_df.iloc[tr_idx],
            y_train[tr_idx],
            X_train_df.iloc[va_idx],
            method=encoding,
        )
        preds_by_k = ScratchKNN(k=max(ks), metric=metric).fit(X_tr, y_train[tr_idx]).predict_for_ks(X_va, ks)
        for k in ks:
            accs[k].append(accuracy_score(y_train[va_idx], preds_by_k[k]))
            f1s[k].append(f1_score(y_train[va_idx], preds_by_k[k], average="macro"))

    return {
        k: {
            "cv_accuracy_mean": float(np.mean(accs[k])),
            "cv_accuracy_std": float(np.std(accs[k])),
            "cv_macro_f1_mean": float(np.mean(f1s[k])),
            "cv_macro_f1_std": float(np.std(f1s[k])),
        }
        for k in ks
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
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    accs, f1s, train_f1s, actual_depths = [], [], [], []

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
        train_f1s.append(f1_score(y_train[tr_idx], clf.predict(X_tr), average="macro"))
        va_pred = clf.predict(X_va)
        accs.append(accuracy_score(y_train[va_idx], va_pred))
        f1s.append(f1_score(y_train[va_idx], va_pred, average="macro"))
        actual_depths.append(clf.get_depth())

    return {
        "train_macro_f1_mean": float(np.mean(train_f1s)),
        "cv_accuracy_mean": float(np.mean(accs)),
        "cv_accuracy_std": float(np.std(accs)),
        "cv_macro_f1_mean": float(np.mean(f1s)),
        "cv_macro_f1_std": float(np.std(f1s)),
        "mean_actual_depth": float(np.mean(actual_depths)),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== KONFIGURASI EKSPERIMEN: LIT-GUIDED (SCALED ORDINAL, VDM & ENTROPY) ===")
    print(
        f"Python {platform.python_version()} | NumPy {np.__version__} | "
        f"pandas {pd.__version__} | scikit-learn {sklearn.__version__}"
    )
    print(f"CONFIG: {json.dumps(CONFIG)}")

    # Tahap 1: Audit dataset
    run = orx.progress(total=1, unit="dataset", phase="audit", interval=0.0)
    df = load_dataset("data/car.data", verify_checksum=True)
    audit = audit_dataset(df)
    print("\n=== TAHAP 1: AUDIT DATASET ===")
    print(
        f"Baris={audit['n_rows']}, Fitur={audit['n_features']}, "
        f"Missing={audit['missing_values']}, Duplikat={audit['duplicate_rows']}, "
        f"Kelas={audit['class_counts']}"
    )
    run.step(1)

    # Tahap 2: Split stratified & persiapan 3 representasi (termasuk VDM yang di-fit di train)
    with run.phase("prepare", total=3, unit="encodings") as p:
        X_train_df, X_test_df, y_train, y_test = make_split(
            df,
            test_size=CONFIG["test_size"],
            seed=CONFIG["seed"],
        )
        encoded: dict[str, tuple[np.ndarray, np.ndarray, list[str]]] = {}
        print("\n=== TAHAP 2: SPLIT STRATIFIED 80:20 & REPRESENTASI LITERATUR ===")
        print(f"Train={len(y_train)}, Test={len(y_test)}")
        for idx, method in enumerate(["ordinal", "ordinal_scaled", "vdm"], start=1):
            if method == "vdm":
                X_tr, X_te, feat_names, vdm_tables = encode_vdm(X_train_df, y_train, X_test_df)
                encoded[method] = (X_tr, X_te, feat_names)
                print(f"  {method:14s}: train={X_tr.shape}, test={X_te.shape}")
                print(f"    Tabel P(class | safety) dari train: {vdm_tables['safety']}")
            else:
                X_tr, X_te, feat_names = encode_features(X_train_df, X_test_df, method=method)
                encoded[method] = (X_tr, X_te, feat_names)
                print(f"  {method:14s}: train={X_tr.shape}, test={X_te.shape}")
            p.step(idx)

    # Tahap 3: Sweep KNN (ordinal vs ordinal_scaled vs vdm x 7 k = 21 konfigurasi)
    knn_rows: list[dict] = []
    total_knn = len(CONFIG["knn_variants"]) * len(CONFIG["knn_ks"])
    with run.phase("knn_sweep", total=total_knn, unit="configs") as p:
        print("\n=== TAHAP 3: SWEEP KNN (ORDINAL vs SCALED ORDINAL vs VDM, 5-FOLD CV) ===")
        step_i = 0
        for label, enc_name, metric in CONFIG["knn_variants"]:
            by_k = sweep_knn_cv(
                X_train_df,
                y_train,
                encoding=enc_name,
                metric=metric,
                ks=CONFIG["knn_ks"],
                n_splits=CONFIG["cv_folds"],
                seed=CONFIG["seed"],
            )
            for k in CONFIG["knn_ks"]:
                stats = by_k[k]
                row = {
                    "variant": label,
                    "encoding": enc_name,
                    "metric": metric,
                    "k": k,
                    **stats,
                }
                knn_rows.append(row)
                print(
                    f"  {label:24s} k={k:2d} | CV macro-F1={stats['cv_macro_f1_mean']:.4f} "
                    f"+/- {stats['cv_macro_f1_std']:.4f} | CV acc={stats['cv_accuracy_mean']:.4f}"
                )
                step_i += 1
                p.row(
                    "knn_curve",
                    k=k,
                    encoding=label,
                    cv_macro_f1=stats["cv_macro_f1_mean"],
                    cv_accuracy=stats["cv_accuracy_mean"],
                )
                p.step(step_i)

    best_knn_cfg = max(knn_rows, key=lambda r: r["cv_macro_f1_mean"])
    print(
        f"  [Pemenang CV KNN] {best_knn_cfg['variant']} k={best_knn_cfg['k']} "
        f"(CV macro-F1={best_knn_cfg['cv_macro_f1_mean']:.4f})"
    )

    # Tahap 4: Sweep Decision Tree (gini vs entropy x 7 max_depth = 14 konfigurasi)
    dt_rows: list[dict] = []
    total_dt = len(CONFIG["dt_criteria"]) * len(CONFIG["dt_max_depths"])
    with run.phase("tree_sweep", total=total_dt, unit="configs") as p:
        print("\n=== TAHAP 4: SWEEP DECISION TREE (GINI vs ENTROPY, ORDINAL, 5-FOLD CV) ===")
        step_i = 0
        for criterion in CONFIG["dt_criteria"]:
            for depth in CONFIG["dt_max_depths"]:
                stats = cross_validate_tree(
                    X_train_df,
                    y_train,
                    encoding=CONFIG["dt_encoding"],
                    max_depth=depth,
                    criterion=criterion,
                    n_splits=CONFIG["cv_folds"],
                    seed=CONFIG["seed"],
                )
                depth_label = "None" if depth is None else str(depth)
                depth_num = int(round(stats["mean_actual_depth"])) if depth is None else int(depth)
                row = {
                    "encoding": CONFIG["dt_encoding"],
                    "criterion": criterion,
                    "max_depth": depth_label,
                    "depth_num": depth_num,
                    **stats,
                }
                dt_rows.append(row)
                print(
                    f"  {criterion:8s} depth={depth_label:4s} (aktual~{stats['mean_actual_depth']:4.1f}) "
                    f"| Train F1={stats['train_macro_f1_mean']:.4f} "
                    f"| CV macro-F1={stats['cv_macro_f1_mean']:.4f} +/- {stats['cv_macro_f1_std']:.4f} "
                    f"| CV acc={stats['cv_accuracy_mean']:.4f}"
                )
                step_i += 1
                p.row(
                    "dt_curve",
                    depth_num=depth_num,
                    encoding=criterion,
                    cv_macro_f1=stats["cv_macro_f1_mean"],
                    train_macro_f1=stats["train_macro_f1_mean"],
                    cv_accuracy=stats["cv_accuracy_mean"],
                )
                p.step(step_i)

    best_dt_cfg = max(dt_rows, key=lambda r: r["cv_macro_f1_mean"])
    best_dt_depth = None if best_dt_cfg["max_depth"] == "None" else int(best_dt_cfg["max_depth"])
    print(
        f"  [Pemenang CV DT] criterion={best_dt_cfg['criterion']} max_depth={best_dt_cfg['max_depth']} "
        f"(CV macro-F1={best_dt_cfg['cv_macro_f1_mean']:.4f})"
    )

    # Tahap 5: Evaluasi final pada test set (346 sampel)
    with run.phase("eval_test", total=2, unit="models") as p:
        print("\n=== TAHAP 5: EVALUASI FINAL DATA UJI (346 SAMPEL) ===")

        # 5a. Pemenang KNN + parity check vs KNeighborsClassifier
        X_tr_knn, X_te_knn, _ = encoded[best_knn_cfg["encoding"]]
        knn_parity = check_knn_parity(
            X_tr_knn,
            y_train,
            X_te_knn,
            y_test,
            k=best_knn_cfg["k"],
            metric=best_knn_cfg["metric"],
        )
        assert knn_parity["n_non_tie_disagreements"] == 0, "Ada perbedaan KNN pada sampel non-tie"
        y_pred_knn = knn_parity["y_pred_scratch"]
        knn_model = knn_parity["model_scratch"]
        knn_test_acc = knn_parity["scratch_accuracy"]
        knn_test_f1 = knn_parity["scratch_macro_f1"]
        knn_model_name = f"knn_{best_knn_cfg['variant']}_k{best_knn_cfg['k']}"

        print(
            f"\n[{knn_model_name}] Test Accuracy={knn_test_acc:.4f} | Test Macro-F1={knn_test_f1:.4f} "
            f"| Parity vs sklearn={knn_parity['agreement_rate']:.4f} "
            f"(diff={knn_parity['n_disagreements']}, boundary_ties={knn_parity['n_boundary_ties_total']})"
        )
        print(classification_report(y_test, y_pred_knn, target_names=CLASS_ORDER, digits=4, zero_division=0))
        print(pd.DataFrame(confusion_matrix(y_test, y_pred_knn), index=CLASS_ORDER, columns=CLASS_ORDER))

        p.row(
            "test_models",
            model=knn_model_name,
            test_macro_f1=knn_test_f1,
            test_accuracy=knn_test_acc,
            cv_macro_f1=best_knn_cfg["cv_macro_f1_mean"],
        )
        p.step(
            1,
            knn_cv_macro_f1=best_knn_cfg["cv_macro_f1_mean"],
            knn_test_macro_f1=knn_test_f1,
            knn_test_accuracy=knn_test_acc,
            knn_parity_agreement=knn_parity["agreement_rate"],
        )

        # 5b. Pemenang Decision Tree + verifikasi manual Gini & Entropy
        X_tr_dt, X_te_dt, feat_dt = encoded[CONFIG["dt_encoding"]]
        dt_model = train_decision_tree(
            X_tr_dt,
            y_train,
            max_depth=best_dt_depth,
            criterion=best_dt_cfg["criterion"],
            seed=CONFIG["seed"],
        )
        root_check = verify_root_impurity(dt_model, X_tr_dt, y_train, feat_dt)
        assert root_check["exact_match"], "Verifikasi manual impurity gagal"

        # Cek juga kriteria alternatif (gini & entropy) untuk dokumentasi manual lengkap
        gini_safety = manual_impurity_split(
            X_tr_dt, y_train, FEATURE_COLS.index("safety"), 0.5, "safety", criterion="gini"
        )
        ent_safety = manual_impurity_split(
            X_tr_dt, y_train, FEATURE_COLS.index("safety"), 0.5, "safety", criterion="entropy"
        )

        y_pred_dt = dt_model.predict(X_te_dt)
        dt_test_acc = float(accuracy_score(y_test, y_pred_dt))
        dt_test_f1 = float(f1_score(y_test, y_pred_dt, average="macro"))
        dt_model_name = f"dt_{best_dt_cfg['criterion']}_d{best_dt_cfg['max_depth']}"

        print(
            f"\n[{dt_model_name}] Test Accuracy={dt_test_acc:.4f} | Test Macro-F1={dt_test_f1:.4f} "
            f"| Depth aktual={dt_model.get_depth()}, Leaves={dt_model.get_n_leaves()} "
            f"| Manual {root_check['criterion']} root={root_check['feature']}<={root_check['threshold']:.2f} "
            f"(err={root_check['max_abs_error']:.2e})"
        )
        print(
            f"  [Manual safety<=0.5] Gini: parent={gini_safety['impurity_parent']:.6f}, "
            f"split={gini_safety['impurity_split']:.6f}, gain={gini_safety['gain']:.6f} | "
            f"Entropy: parent={ent_safety['impurity_parent']:.6f}, "
            f"split={ent_safety['impurity_split']:.6f}, IG={ent_safety['gain']:.6f}"
        )
        print(classification_report(y_test, y_pred_dt, target_names=CLASS_ORDER, digits=4, zero_division=0))
        print(pd.DataFrame(confusion_matrix(y_test, y_pred_dt), index=CLASS_ORDER, columns=CLASS_ORDER))

        # 5c. Sampel berbeda KNN vs DT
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
                f"{CLASS_ORDER[y_train[n_idx]]}(d={dist:.3f})"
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

        print("  [Contoh 3 level teratas pohon terpilih]:")
        print(export_text(dt_model, feature_names=feat_dt, class_names=CLASS_ORDER, max_depth=3))

        # Simpan artefak tabel
        out_dir = Path("outputs")
        out_dir.mkdir(exist_ok=True)
        pd.DataFrame(knn_rows).to_csv(out_dir / "knn_cv_sweep.csv", index=False)
        pd.DataFrame(dt_rows).to_csv(out_dir / "dt_cv_sweep.csv", index=False)
        pd.DataFrame(disagreement_rows).to_csv(out_dir / "disagreement_samples.csv", index=False)
        summary = {
            "config": CONFIG,
            "best_knn": {
                **best_knn_cfg,
                "test_accuracy": knn_test_acc,
                "test_macro_f1": knn_test_f1,
                "parity_agreement": knn_parity["agreement_rate"],
                "parity_disagreements": knn_parity["n_disagreements"],
                "parity_boundary_ties": knn_parity["n_boundary_ties_total"],
            },
            "best_dt": {
                **best_dt_cfg,
                "test_accuracy": dt_test_acc,
                "test_macro_f1": dt_test_f1,
                "actual_depth": int(dt_model.get_depth()),
                "n_leaves": int(dt_model.get_n_leaves()),
            },
            "manual_root_check": root_check,
            "n_test_disagreements_knn_vs_dt": int(len(diff_indices)),
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
        }
        (out_dir / "sweep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        p.row(
            "test_models",
            model=dt_model_name,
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
