"""Eksperimen Round 2B: IG-Weighted VDM (q=1 Manhattan & q=2 Euclidean) & Class-Balanced DT.

Turun dari pemenang Round 1B (VDM-KNN k=5, DT ordinal gini d=None):
- Hipotesis KNN (Wilson & Martinez, 1997, Eq. 8 & p. 2): pembobotan atribut berbasis Information
  Gain (di-fit ketat di tiap fold latih) + pilihan norma q=1 (Manhattan) vs q=2 (Euclidean) dengan
  voting berbobot jarak 1/d memfokuskan tetangga pada atribut paling menentukan (safety, persons).
- Hipotesis DT: class_weight='balanced' memberi bobot lebih besar pada kelas minoritas (good, vgood)
  agar Decision Tree lebih sensitif menangkap kelas minoritas termasuk pada pohon lebih dangkal.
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

import orx_run as orx
from src.data import (
    CLASS_ORDER,
    audit_dataset,
    compute_ig_weights,
    encode_features,
    encode_vdm,
    load_dataset,
    make_split,
)
from src.knn import ScratchKNN, check_knn_parity
from src.tree import explain_tree_path, train_decision_tree, verify_root_impurity

CONFIG = {
    "experiment": "r2b_ig_weighted_vdm_l1_l2_balanced_dt",
    "seed": 42,
    "test_size": 0.2,
    "cv_folds": 5,
    "knn_ks": [1, 3, 5, 7, 9, 11, 15],
    "knn_variants": [
        # (label, metric, weight_by_ig, ig_power, knn_weights)
        ("vdm_l1_dist", "manhattan", False, 1.0, "distance"),
        ("ig_vdm_l2_dist", "euclidean", True, 0.5, "distance"),
        ("ig_vdm_l1_dist", "manhattan", True, 1.0, "distance"),
    ],
    "dt_max_depths": [2, 3, 4, 5, 6, 8, None],
    "dt_class_weights": [("unweighted", None), ("balanced", "balanced")],
    "dt_criterion": "gini",
    "dt_encoding": "ordinal",
    "n_disagreement_samples": 5,
}


def sweep_vdm_variant_cv(
    X_train_df: pd.DataFrame,
    y_train: np.ndarray,
    metric: str,
    weight_by_ig: bool,
    ig_power: float,
    weights: str,
    ks: list[int],
    n_splits: int,
    seed: int,
) -> dict[int, dict]:
    """5-fold Stratified CV dengan VDM & bobot IG di-fit ketat di tiap fold latih."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    accs: dict[int, list[float]] = {k: [] for k in ks}
    f1s: dict[int, list[float]] = {k: [] for k in ks}

    for tr_idx, va_idx in skf.split(X_train_df, y_train):
        X_tr, X_va, _, _ = encode_vdm(
            X_train_df.iloc[tr_idx],
            y_train[tr_idx],
            X_train_df.iloc[va_idx],
            weight_by_ig=weight_by_ig,
            ig_power=ig_power,
        )
        preds_by_k = (
            ScratchKNN(k=max(ks), metric=metric, weights=weights)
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


def cross_validate_balanced_tree(
    X_train_df: pd.DataFrame,
    y_train: np.ndarray,
    max_depth: int | None,
    class_weight: str | None,
    n_splits: int,
    seed: int,
) -> dict:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    accs, f1s, tr_f1s, depths, leaves = [], [], [], [], []

    for tr_idx, va_idx in skf.split(X_train_df, y_train):
        X_tr, X_va, _ = encode_features(
            X_train_df.iloc[tr_idx],
            X_train_df.iloc[va_idx],
            method=CONFIG["dt_encoding"],
        )
        clf = train_decision_tree(
            X_tr,
            y_train[tr_idx],
            max_depth=max_depth,
            criterion=CONFIG["dt_criterion"],
            seed=seed,
            class_weight=class_weight,
        )
        tr_f1s.append(f1_score(y_train[tr_idx], clf.predict(X_tr), average="macro"))
        va_pred = clf.predict(X_va)
        accs.append(accuracy_score(y_train[va_idx], va_pred))
        f1s.append(f1_score(y_train[va_idx], va_pred, average="macro"))
        depths.append(clf.get_depth())
        leaves.append(clf.get_n_leaves())

    return {
        "train_macro_f1_mean": float(np.mean(tr_f1s)),
        "cv_accuracy_mean": float(np.mean(accs)),
        "cv_accuracy_std": float(np.std(accs)),
        "cv_macro_f1_mean": float(np.mean(f1s)),
        "cv_macro_f1_std": float(np.std(f1s)),
        "mean_actual_depth": float(np.mean(depths)),
        "mean_leaves": float(np.mean(leaves)),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== KONFIGURASI EKSPERIMEN: R2B (IG-WEIGHTED VDM L1/L2 & BALANCED DT) ===")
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

    # Tahap 2: Split stratified & bobot Information Gain pada data latih
    with run.phase("prepare", total=3, unit="encodings") as p:
        X_train_df, X_test_df, y_train, y_test = make_split(
            df,
            test_size=CONFIG["test_size"],
            seed=CONFIG["seed"],
        )
        X_tr_ord, X_te_ord, feat_ord = encode_features(X_train_df, X_test_df, method="ordinal")
        ig_w = compute_ig_weights(X_train_df, y_train)
        print(f"\n=== TAHAP 2: SPLIT STRATIFIED 80:20 (Train={len(y_train)}, Test={len(y_test)}) ===")
        print("  Bobot IG ternormalisasi (fit hanya data latih):", {k: round(v, 4) for k, v in ig_w.items()})
        p.step(1)

        vdm_encoded: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        X_tr_v, X_te_v, _, _ = encode_vdm(X_train_df, y_train, X_test_df, weight_by_ig=False)
        vdm_encoded["vdm_l1_dist"] = (X_tr_v, X_te_v)
        p.step(2)

        X_tr_ig2, X_te_ig2, _, _ = encode_vdm(X_train_df, y_train, X_test_df, weight_by_ig=True, ig_power=0.5)
        X_tr_ig1, X_te_ig1, _, _ = encode_vdm(X_train_df, y_train, X_test_df, weight_by_ig=True, ig_power=1.0)
        vdm_encoded["ig_vdm_l2_dist"] = (X_tr_ig2, X_te_ig2)
        vdm_encoded["ig_vdm_l1_dist"] = (X_tr_ig1, X_te_ig1)
        p.step(3)

    # Tahap 3: Sweep KNN (3 varian VDM x 7 k = 21 konfigurasi)
    knn_rows: list[dict] = []
    total_knn = len(CONFIG["knn_variants"]) * len(CONFIG["knn_ks"])
    with run.phase("knn_sweep", total=total_knn, unit="configs") as p:
        print("\n=== TAHAP 3: SWEEP IG-WEIGHTED VDM-KNN (L1 & L2, 1/d, 5-FOLD CV) ===")
        step_i = 0
        for label, metric, use_ig, ig_pow, weights in CONFIG["knn_variants"]:
            by_k = sweep_vdm_variant_cv(
                X_train_df,
                y_train,
                metric=metric,
                weight_by_ig=use_ig,
                ig_power=ig_pow,
                weights=weights,
                ks=CONFIG["knn_ks"],
                n_splits=CONFIG["cv_folds"],
                seed=CONFIG["seed"],
            )
            for k in CONFIG["knn_ks"]:
                stats = by_k[k]
                row = {
                    "variant": label,
                    "metric": metric,
                    "weight_by_ig": use_ig,
                    "weights": weights,
                    "k": k,
                    **stats,
                }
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

    # Tahap 4: Sweep Decision Tree (unweighted vs balanced x 7 max_depth = 14 konfigurasi)
    dt_rows: list[dict] = []
    total_dt = len(CONFIG["dt_class_weights"]) * len(CONFIG["dt_max_depths"])
    with run.phase("tree_sweep", total=total_dt, unit="configs") as p:
        print("\n=== TAHAP 4: SWEEP DECISION TREE (UNWEIGHTED vs BALANCED, 5-FOLD CV) ===")
        step_i = 0
        for cw_label, cw_val in CONFIG["dt_class_weights"]:
            for depth in CONFIG["dt_max_depths"]:
                stats = cross_validate_balanced_tree(
                    X_train_df,
                    y_train,
                    max_depth=depth,
                    class_weight=cw_val,
                    n_splits=CONFIG["cv_folds"],
                    seed=CONFIG["seed"],
                )
                depth_label = "None" if depth is None else str(depth)
                depth_num = int(round(stats["mean_actual_depth"])) if depth is None else int(depth)
                row = {
                    "class_weight": cw_label,
                    "max_depth": depth_label,
                    "depth_num": depth_num,
                    **stats,
                }
                dt_rows.append(row)
                print(
                    f"  {cw_label:10s} depth={depth_label:4s} (leaves~{stats['mean_leaves']:4.1f}) "
                    f"| Train F1={stats['train_macro_f1_mean']:.4f} "
                    f"| CV macro-F1={stats['cv_macro_f1_mean']:.4f} +/- {stats['cv_macro_f1_std']:.4f} "
                    f"| CV acc={stats['cv_accuracy_mean']:.4f}"
                )
                step_i += 1
                p.row(
                    "dt_curve",
                    depth_num=depth_num,
                    encoding=cw_label,
                    cv_macro_f1=stats["cv_macro_f1_mean"],
                    train_macro_f1=stats["train_macro_f1_mean"],
                    cv_accuracy=stats["cv_accuracy_mean"],
                )
                p.step(step_i)

    best_dt_cfg = max(dt_rows, key=lambda r: r["cv_macro_f1_mean"])
    best_dt_depth = None if best_dt_cfg["max_depth"] == "None" else int(best_dt_cfg["max_depth"])
    best_dt_cw = None if best_dt_cfg["class_weight"] == "unweighted" else "balanced"
    print(
        f"  [Pemenang CV DT] class_weight={best_dt_cfg['class_weight']} max_depth={best_dt_cfg['max_depth']} "
        f"(CV macro-F1={best_dt_cfg['cv_macro_f1_mean']:.4f})"
    )

    # Tahap 5: Evaluasi final pada test set (346 sampel)
    with run.phase("eval_test", total=2, unit="models") as p:
        print("\n=== TAHAP 5: EVALUASI FINAL DATA UJI (346 SAMPEL) ===")

        # 5a. Pemenang KNN + parity check vs KNeighborsClassifier
        X_tr_knn, X_te_knn = vdm_encoded[best_knn_cfg["variant"]]
        knn_parity = check_knn_parity(
            X_tr_knn,
            y_train,
            X_te_knn,
            y_test,
            k=best_knn_cfg["k"],
            metric=best_knn_cfg["metric"],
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

        # 5b. Pemenang Decision Tree (+ verifikasi manual Gini unweighted)
        dt_model = train_decision_tree(
            X_tr_ord,
            y_train,
            max_depth=best_dt_depth,
            criterion=CONFIG["dt_criterion"],
            seed=CONFIG["seed"],
            class_weight=best_dt_cw,
        )
        dt_unw_check = train_decision_tree(X_tr_ord, y_train, max_depth=5, criterion="gini", seed=CONFIG["seed"])
        root_check = verify_root_impurity(dt_unw_check, X_tr_ord, y_train, feat_ord)
        assert root_check["exact_match"], "Verifikasi manual Gini gagal"

        y_pred_dt = dt_model.predict(X_te_ord)
        dt_test_acc = float(accuracy_score(y_test, y_pred_dt))
        dt_test_f1 = float(f1_score(y_test, y_pred_dt, average="macro"))
        dt_model_name = f"dt_{best_dt_cfg['class_weight']}_d{best_dt_cfg['max_depth']}"

        print(
            f"\n[{dt_model_name}] Test Accuracy={dt_test_acc:.4f} | Test Macro-F1={dt_test_f1:.4f} "
            f"| Depth aktual={dt_model.get_depth()}, Leaves={dt_model.get_n_leaves()}"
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
        pd.DataFrame(dt_rows).to_csv(out_dir / "dt_balanced_cv.csv", index=False)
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
