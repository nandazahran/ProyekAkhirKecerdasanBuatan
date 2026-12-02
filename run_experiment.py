"""Eksperimen Round 2A: Distance-Weighted VDM-KNN & Cost-Complexity Pruning Decision Tree.

Turun dari pemenang Round 1B (VDM-KNN k=5, DT ordinal gini d=None):
- Hipotesis KNN: pada 4/5 sampel salah VDM-KNN uniform, tetangga ke-1 (d=0.019) benar namun kalah
  suara oleh tetangga lebih jauh (d=0.046..0.075); uji pembobotan jarak 1/d dan 1/d^2.
- Hipotesis DT (Mantovani et al., 2024): uji ccp_alpha dan min_samples_leaf pada pohon ordinal+gini
  untuk melihat apakah pruning menaikkan CV macro-F1 atau menyederhanakan pohon dari 73 leaves.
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
    audit_dataset,
    encode_features,
    encode_vdm,
    load_dataset,
    make_split,
)
from src.knn import ScratchKNN, check_knn_parity
from src.tree import explain_tree_path, train_decision_tree, verify_root_impurity

CONFIG = {
    "experiment": "r2a_dist_weighted_vdm_dt_pruning",
    "seed": 42,
    "test_size": 0.2,
    "cv_folds": 5,
    "knn_ks": [1, 3, 5, 7, 9, 11, 15],
    "knn_weight_schemes": [
        ("vdm_uniform", "uniform"),
        ("vdm_inv_dist", "distance"),
        ("vdm_inv_dist_sq", "distance_sq"),
    ],
    "dt_ccp_alphas": [0.0, 0.0005, 0.001, 0.002, 0.004, 0.008],
    "dt_min_samples_leaves": [1, 2, 3, 4, 5, 8],
    "dt_criterion": "gini",
    "dt_encoding": "ordinal",
    "n_disagreement_samples": 5,
}


def sweep_vdm_knn_cv(
    X_train_df: pd.DataFrame,
    y_train: np.ndarray,
    weights: str,
    ks: list[int],
    n_splits: int,
    seed: int,
) -> dict[int, dict]:
    """5-fold Stratified CV VDM-KNN (VDM di-fit ketat di tiap fold latih)."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    accs: dict[int, list[float]] = {k: [] for k in ks}
    f1s: dict[int, list[float]] = {k: [] for k in ks}

    for tr_idx, va_idx in skf.split(X_train_df, y_train):
        X_tr, X_va, _, _ = encode_vdm(
            X_train_df.iloc[tr_idx],
            y_train[tr_idx],
            X_train_df.iloc[va_idx],
        )
        preds_by_k = (
            ScratchKNN(k=max(ks), metric="euclidean", weights=weights)
            .fit(X_tr, y_train[tr_idx])
            .predict_for_ks(X_va, ks)
        )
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


def cross_validate_pruned_tree(
    X_train_df: pd.DataFrame,
    y_train: np.ndarray,
    ccp_alpha: float,
    min_samples_leaf: int,
    n_splits: int,
    seed: int,
) -> dict:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    accs, f1s, tr_f1s, leaves, depths = [], [], [], [], []

    for tr_idx, va_idx in skf.split(X_train_df, y_train):
        X_tr, X_va, _ = encode_features(
            X_train_df.iloc[tr_idx],
            X_train_df.iloc[va_idx],
            method=CONFIG["dt_encoding"],
        )
        clf = train_decision_tree(
            X_tr,
            y_train[tr_idx],
            max_depth=None,
            criterion=CONFIG["dt_criterion"],
            seed=seed,
            ccp_alpha=ccp_alpha,
            min_samples_leaf=min_samples_leaf,
        )
        tr_f1s.append(f1_score(y_train[tr_idx], clf.predict(X_tr), average="macro"))
        va_pred = clf.predict(X_va)
        accs.append(accuracy_score(y_train[va_idx], va_pred))
        f1s.append(f1_score(y_train[va_idx], va_pred, average="macro"))
        leaves.append(clf.get_n_leaves())
        depths.append(clf.get_depth())

    return {
        "train_macro_f1_mean": float(np.mean(tr_f1s)),
        "cv_accuracy_mean": float(np.mean(accs)),
        "cv_accuracy_std": float(np.std(accs)),
        "cv_macro_f1_mean": float(np.mean(f1s)),
        "cv_macro_f1_std": float(np.std(f1s)),
        "mean_leaves": float(np.mean(leaves)),
        "mean_depth": float(np.mean(depths)),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== KONFIGURASI EKSPERIMEN: R2A (DIST-WEIGHTED VDM & DT PRUNING) ===")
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
    print(f"Baris={audit['n_rows']}, Fitur={audit['n_features']}, Kelas={audit['class_counts']}")
    run.step(1)

    # Tahap 2: Split stratified & representasi (ordinal + vdm)
    with run.phase("prepare", total=2, unit="encodings") as p:
        X_train_df, X_test_df, y_train, y_test = make_split(
            df,
            test_size=CONFIG["test_size"],
            seed=CONFIG["seed"],
        )
        X_tr_ord, X_te_ord, feat_ord = encode_features(X_train_df, X_test_df, method="ordinal")
        print(f"\n=== TAHAP 2: SPLIT STRATIFIED 80:20 (Train={len(y_train)}, Test={len(y_test)}) ===")
        print(f"  ordinal: train={X_tr_ord.shape}, test={X_te_ord.shape}")
        p.step(1)
        X_tr_vdm, X_te_vdm, feat_vdm, _ = encode_vdm(X_train_df, y_train, X_test_df)
        print(f"  vdm    : train={X_tr_vdm.shape}, test={X_te_vdm.shape}")
        p.step(2)

    # Tahap 3: Sweep VDM-KNN (uniform vs 1/d vs 1/d^2 x 7 nilai k = 21 konfigurasi)
    knn_rows: list[dict] = []
    total_knn = len(CONFIG["knn_weight_schemes"]) * len(CONFIG["knn_ks"])
    with run.phase("knn_sweep", total=total_knn, unit="configs") as p:
        print("\n=== TAHAP 3: SWEEP VDM-KNN (UNIFORM vs 1/d vs 1/d^2, 5-FOLD CV) ===")
        step_i = 0
        for label, weights in CONFIG["knn_weight_schemes"]:
            by_k = sweep_vdm_knn_cv(
                X_train_df,
                y_train,
                weights=weights,
                ks=CONFIG["knn_ks"],
                n_splits=CONFIG["cv_folds"],
                seed=CONFIG["seed"],
            )
            for k in CONFIG["knn_ks"]:
                stats = by_k[k]
                row = {"variant": label, "weights": weights, "k": k, **stats}
                knn_rows.append(row)
                print(
                    f"  {label:16s} k={k:2d} | CV macro-F1={stats['cv_macro_f1_mean']:.4f} "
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

    # Tahap 4: Sweep pruning Decision Tree (6 ccp_alpha + 6 min_samples_leaf = 12 konfigurasi)
    dt_rows: list[dict] = []
    dt_grid: list[tuple[str, float, int]] = [
        *[("ccp_alpha", a, 1) for a in CONFIG["dt_ccp_alphas"]],
        *[("min_leaf", 0.0, ml) for ml in CONFIG["dt_min_samples_leaves"]],
    ]
    with run.phase("tree_sweep", total=len(dt_grid), unit="configs") as p:
        print("\n=== TAHAP 4: SWEEP PRUNING DECISION TREE (ccp_alpha & min_samples_leaf, 5-FOLD CV) ===")
        for idx, (sweep_kind, alpha, ml) in enumerate(dt_grid, start=1):
            stats = cross_validate_pruned_tree(
                X_train_df,
                y_train,
                ccp_alpha=alpha,
                min_samples_leaf=ml,
                n_splits=CONFIG["cv_folds"],
                seed=CONFIG["seed"],
            )
            row = {
                "sweep_kind": sweep_kind,
                "ccp_alpha": alpha,
                "min_samples_leaf": ml,
                **stats,
            }
            dt_rows.append(row)
            print(
                f"  {sweep_kind:9s} alpha={alpha:.4f} min_leaf={ml} | leaves~{stats['mean_leaves']:4.1f} "
                f"| Train F1={stats['train_macro_f1_mean']:.4f} "
                f"| CV macro-F1={stats['cv_macro_f1_mean']:.4f} +/- {stats['cv_macro_f1_std']:.4f} "
                f"| CV acc={stats['cv_accuracy_mean']:.4f}"
            )
            p.row(
                "dt_pruning",
                mean_leaves=round(stats["mean_leaves"], 1),
                encoding=sweep_kind,
                cv_macro_f1=stats["cv_macro_f1_mean"],
                cv_accuracy=stats["cv_accuracy_mean"],
            )
            p.step(idx)

    # Jika skor CV seri, pilih pohon dengan jumlah daun lebih sedikit (lebih interpretabel).
    best_dt_cfg = max(dt_rows, key=lambda r: (round(r["cv_macro_f1_mean"], 8), -r["mean_leaves"]))
    print(
        f"  [Pemenang CV DT] {best_dt_cfg['sweep_kind']} alpha={best_dt_cfg['ccp_alpha']} "
        f"min_leaf={best_dt_cfg['min_samples_leaf']} (leaves~{best_dt_cfg['mean_leaves']:.1f}, "
        f"CV macro-F1={best_dt_cfg['cv_macro_f1_mean']:.4f})"
    )

    # Tahap 5: Evaluasi final pada test set (346 sampel)
    with run.phase("eval_test", total=2, unit="models") as p:
        print("\n=== TAHAP 5: EVALUASI FINAL DATA UJI (346 SAMPEL) ===")

        # 5a. Pemenang KNN + parity check vs KNeighborsClassifier
        knn_parity = check_knn_parity(
            X_tr_vdm,
            y_train,
            X_te_vdm,
            y_test,
            k=best_knn_cfg["k"],
            metric="euclidean",
            weights=best_knn_cfg["weights"],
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

        # 5b. Pemenang Decision Tree + verifikasi manual Gini
        dt_model = train_decision_tree(
            X_tr_ord,
            y_train,
            max_depth=None,
            criterion=CONFIG["dt_criterion"],
            seed=CONFIG["seed"],
            ccp_alpha=best_dt_cfg["ccp_alpha"],
            min_samples_leaf=best_dt_cfg["min_samples_leaf"],
        )
        root_check = verify_root_impurity(dt_model, X_tr_ord, y_train, feat_ord)
        assert root_check["exact_match"], "Verifikasi manual Gini gagal"
        y_pred_dt = dt_model.predict(X_te_ord)
        dt_test_acc = float(accuracy_score(y_test, y_pred_dt))
        dt_test_f1 = float(f1_score(y_test, y_pred_dt, average="macro"))
        dt_model_name = f"dt_a{best_dt_cfg['ccp_alpha']}_ml{best_dt_cfg['min_samples_leaf']}"

        print(
            f"\n[{dt_model_name}] Test Accuracy={dt_test_acc:.4f} | Test Macro-F1={dt_test_f1:.4f} "
            f"| Depth aktual={dt_model.get_depth()}, Leaves={dt_model.get_n_leaves()} "
            f"| Manual gini root={root_check['feature']}<={root_check['threshold']:.2f} "
            f"(err={root_check['max_abs_error']:.2e})"
        )
        print(classification_report(y_test, y_pred_dt, target_names=CLASS_ORDER, digits=4, zero_division=0))
        print(pd.DataFrame(confusion_matrix(y_test, y_pred_dt), index=CLASS_ORDER, columns=CLASS_ORDER))

        # 5c. Sampel berbeda KNN vs DT
        diff_indices = np.where(y_pred_knn != y_pred_dt)[0]
        print(
            f"\n=== SAMPEL PREDIKSI BERBEDA KNN vs DECISION TREE "
            f"(Total berbeda: {len(diff_indices)} / {len(y_test)}) ==="
        )
        knn_dists, knn_nbrs = knn_model.kneighbors(X_te_vdm)
        disagreement_rows: list[dict] = []
        for sample_i in diff_indices[: CONFIG["n_disagreement_samples"]]:
            raw_attrs = X_test_df.iloc[sample_i].to_dict()
            nbr_summary = [
                f"{CLASS_ORDER[y_train[n_idx]]}(d={dist:.3f})"
                for dist, n_idx in zip(knn_dists[sample_i], knn_nbrs[sample_i])
            ]
            tree_rules = explain_tree_path(dt_model, X_te_ord[sample_i], feat_ord)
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

        out_dir = Path("outputs")
        out_dir.mkdir(exist_ok=True)
        pd.DataFrame(knn_rows).to_csv(out_dir / "knn_cv_sweep.csv", index=False)
        pd.DataFrame(dt_rows).to_csv(out_dir / "dt_pruning_cv.csv", index=False)
        pd.DataFrame(disagreement_rows).to_csv(out_dir / "disagreement_samples.csv", index=False)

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
            dt_leaves=int(dt_model.get_n_leaves()),
            manual_gini_ok=int(root_check["exact_match"]),
            n_disagreements_knn_dt=int(len(diff_indices)),
        )

    print(f"\nSelesai dalam {time.perf_counter() - t0:.2f} detik. Output tersimpan di outputs/")


if __name__ == "__main__":
    main()
