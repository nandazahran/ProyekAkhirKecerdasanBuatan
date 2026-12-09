"""Analisis EDA kategorikal, ablasi feature-drop & resampling CV, serta SHAP/LIME vs Decision Tree."""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import RandomOverSampler, SMOTEN
from imblearn.under_sampling import RandomUnderSampler
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import chi2_contingency, spearmanr
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.data import (
    CLASS_ORDER,
    FEATURE_COLS,
    ORDINAL_CATEGORIES,
    TARGET_COL,
    _entropy_bits,
    encode_features,
    encode_vdm,
    fit_vdm_lookup,
    transform_ordinal_to_vdm,
)
from src.knn import ScratchKNN
from src.tree import train_decision_tree


def _cramers_v(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Hitung Cramér's V standar, statistik chi-square, dan p-value untuk dua variabel kategorikal."""
    table = pd.crosstab(x, y)
    chi2, pval, _, _ = chi2_contingency(table, correction=False)
    n = int(table.to_numpy().sum())
    min_dim = min(table.shape) - 1
    v = float(np.sqrt(chi2 / (n * min_dim))) if min_dim > 0 and n > 0 else 0.0
    return v, float(chi2), float(pval)


def _raw_information_gain(df_x: pd.DataFrame, y: np.ndarray, cols: list[str]) -> dict[str, float]:
    h_y = _entropy_bits(y)
    n = len(y)
    out: dict[str, float] = {}
    for col in cols:
        vals = df_x[col].to_numpy()
        cond_h = 0.0
        for cat in ORDINAL_CATEGORIES[col]:
            mask = vals == cat
            cnt = int(np.sum(mask))
            if cnt > 0:
                cond_h += (cnt / n) * _entropy_bits(y[mask])
        out[col] = max(0.0, h_y - cond_h)
    return out


def compute_categorical_eda(
    df: pd.DataFrame,
    X_train_df: pd.DataFrame,
    y_train: np.ndarray,
) -> dict:
    """EDA pra-training khusus data kategorikal (produk Kartesian, P(class|x), IG, Cramér's V)."""
    y_full = df[TARGET_COL].map({c: i for i, c in enumerate(CLASS_ORDER)}).to_numpy(dtype=np.int64)
    cartesian_expected = int(np.prod([len(ORDINAL_CATEGORIES[c]) for c in FEATURE_COLS]))
    n_unique_combos = int(len(df[FEATURE_COLS].drop_duplicates()))

    marginals: dict[str, dict[str, int]] = {}
    all_uniform = True
    for col in FEATURE_COLS:
        counts = {cat: int((df[col] == cat).sum()) for cat in ORDINAL_CATEGORIES[col]}
        marginals[col] = counts
        if len(set(counts.values())) != 1:
            all_uniform = False

    # Matriks Cramér's V antar-fitur X (membuktikan independensi penuh pada grid Kartesian)
    ff_matrix = np.ones((len(FEATURE_COLS), len(FEATURE_COLS)), dtype=np.float64)
    max_off_diag = 0.0
    for i, c1 in enumerate(FEATURE_COLS):
        for j, c2 in enumerate(FEATURE_COLS):
            if i < j:
                v, _, _ = _cramers_v(df[c1].to_numpy(), df[c2].to_numpy())
                ff_matrix[i, j] = v
                ff_matrix[j, i] = v
                max_off_diag = max(max_off_diag, v)

    ig_full_raw = _raw_information_gain(df[FEATURE_COLS], y_full, FEATURE_COLS)
    ig_train_raw = _raw_information_gain(X_train_df, y_train, FEATURE_COLS)
    mean_ig_full = float(np.mean(list(ig_full_raw.values())))
    mean_ig_train = float(np.mean(list(ig_train_raw.values())))

    target_assoc: dict[str, dict] = {}
    conditional_probs_full: dict[str, dict[str, dict[str, float]]] = {}
    for col in FEATURE_COLS:
        v_full, chi2_full, p_full = _cramers_v(df[col].to_numpy(), y_full)
        v_tr, chi2_tr, p_tr = _cramers_v(X_train_df[col].to_numpy(), y_train)
        target_assoc[col] = {
            "cramers_v_full": round(v_full, 6),
            "chi2_full": round(chi2_full, 4),
            "p_value_full": float(p_full),
            "ig_bits_full": round(ig_full_raw[col], 6),
            "ig_norm_full": round(ig_full_raw[col] / mean_ig_full, 6),
            "cramers_v_train": round(v_tr, 6),
            "chi2_train": round(chi2_tr, 4),
            "p_value_train": float(p_tr),
            "ig_bits_train": round(ig_train_raw[col], 6),
            "ig_norm_train": round(ig_train_raw[col] / mean_ig_train, 6),
        }
        col_cond: dict[str, dict[str, float]] = {}
        for cat in ORDINAL_CATEGORIES[col]:
            sub = y_full[df[col].to_numpy() == cat]
            probs = np.bincount(sub, minlength=len(CLASS_ORDER)) / len(sub)
            col_cond[cat] = {cls: round(float(probs[idx]), 6) for idx, cls in enumerate(CLASS_ORDER)}
        conditional_probs_full[col] = col_cond

    class_counts = {c: int((df[TARGET_COL] == c).sum()) for c in CLASS_ORDER}
    class_props = {c: round(cnt / len(df), 6) for c, cnt in class_counts.items()}

    return {
        "n_rows": int(len(df)),
        "cartesian_expected": cartesian_expected,
        "n_unique_feature_combos": n_unique_combos,
        "is_complete_cartesian": bool(n_unique_combos == cartesian_expected and len(df) == cartesian_expected),
        "all_feature_marginals_uniform": all_uniform,
        "max_feature_feature_cramers_v": round(float(max_off_diag), 8),
        "feature_feature_cramers_v": {
            c1: {c2: round(float(ff_matrix[i, j]), 6) for j, c2 in enumerate(FEATURE_COLS)}
            for i, c1 in enumerate(FEATURE_COLS)
        },
        "class_counts": class_counts,
        "class_proportions": class_props,
        "imbalance_ratio_max_min": round(float(max(class_counts.values()) / min(class_counts.values())), 4),
        "feature_marginals": marginals,
        "target_association": target_assoc,
        "conditional_probs_full": conditional_probs_full,
    }


def evaluate_feature_subsets_cv(
    X_train_df: pd.DataFrame,
    y_train: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, dict]:
    """Uji 5-Fold Stratified CV ketika fitur IG marginal rendah (doors, lug_boot) dibuang."""
    subsets = [
        ("all_6", list(FEATURE_COLS)),
        ("drop_doors", ["buying", "maint", "persons", "lug_boot", "safety"]),
        ("drop_doors_lug_boot", ["buying", "maint", "persons", "safety"]),
    ]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(skf.split(X_train_df, y_train))

    results: dict[str, dict] = {}
    fold_f1_store: dict[tuple[str, str], np.ndarray] = {}

    for subset_name, cols in subsets:
        for model_name in ("dt_gini_dNone", "knn_vdm_l1_dist_k9"):
            f1s, accs, recalls = [], [], []
            for tr_idx, va_idx in folds:
                X_tr_sub = X_train_df.iloc[tr_idx]
                X_va_sub = X_train_df.iloc[va_idx]
                y_tr_sub = y_train[tr_idx]
                y_va_sub = y_train[va_idx]

                if model_name == "dt_gini_dNone":
                    X_tr, X_va, _ = encode_features(X_tr_sub, X_va_sub, "ordinal", feature_cols=cols)
                    clf = train_decision_tree(X_tr, y_tr_sub, max_depth=None, criterion="gini", seed=seed)
                    preds = clf.predict(X_va)
                else:
                    X_tr, X_va, _, _ = encode_vdm(X_tr_sub, y_tr_sub, X_va_sub, feature_cols=cols)
                    knn = ScratchKNN(k=9, metric="manhattan", weights="distance").fit(X_tr, y_tr_sub)
                    preds = knn.predict(X_va)

                f1s.append(f1_score(y_va_sub, preds, average="macro"))
                accs.append(accuracy_score(y_va_sub, preds))
                recalls.append(recall_score(y_va_sub, preds, labels=[0, 1, 2, 3], average=None, zero_division=0))

            arr_f1 = np.array(f1s, dtype=np.float64)
            arr_rec = np.vstack(recalls)
            fold_f1_store[(model_name, subset_name)] = arr_f1
            key = f"{model_name}__{subset_name}"
            results[key] = {
                "model": model_name,
                "subset": subset_name,
                "n_features": len(cols),
                "features": cols,
                "cv_macro_f1_mean": float(np.mean(arr_f1)),
                "cv_macro_f1_std": float(np.std(arr_f1)),
                "cv_accuracy_mean": float(np.mean(accs)),
                "cv_accuracy_std": float(np.std(accs)),
                "cv_recall_per_class": {
                    cls: float(np.mean(arr_rec[:, i])) for i, cls in enumerate(CLASS_ORDER)
                },
                "fold_macro_f1s": [float(v) for v in arr_f1],
            }

    for key, rec in results.items():
        base_f1 = fold_f1_store[(rec["model"], "all_6")]
        cur_f1 = fold_f1_store[(rec["model"], rec["subset"])]
        diff = cur_f1 - base_f1
        rec["delta_f1_vs_all_6_mean"] = float(np.mean(diff))
        rec["delta_f1_vs_all_6_std"] = float(np.std(diff))

    return results


def _apply_resampler(
    X_df: pd.DataFrame,
    y: np.ndarray,
    strategy: str,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Terapkan resampling ketat pada data latih saja (tidak pernah pada validasi/uji)."""
    if strategy in ("none", "class_weight_balanced"):
        return X_df.reset_index(drop=True), y
    if strategy == "ros":
        sampler = RandomOverSampler(random_state=seed)
    elif strategy == "smoten":
        sampler = SMOTEN(random_state=seed)
    elif strategy == "rus":
        sampler = RandomUnderSampler(random_state=seed)
    else:
        raise ValueError(f"Strategi resampling tidak dikenal: {strategy!r}")

    X_res, y_res = sampler.fit_resample(X_df, y)
    return pd.DataFrame(X_res, columns=X_df.columns).reset_index(drop=True), np.asarray(y_res, dtype=np.int64)


def evaluate_resampling_cv_and_test(
    X_train_df: pd.DataFrame,
    y_train: np.ndarray,
    X_test_df: pd.DataFrame,
    y_test: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> list[dict]:
    """Evaluasi strategi penanganan imbalance ketat dalam 5-Fold Stratified CV dan 1x uji hold-out."""
    configs = [
        ("dt_gini_dNone", "none"),
        ("dt_gini_dNone", "class_weight_balanced"),
        ("dt_gini_dNone", "ros"),
        ("dt_gini_dNone", "smoten"),
        ("dt_gini_dNone", "rus"),
        ("knn_vdm_l1_dist_k9", "none"),
        ("knn_vdm_l1_dist_k9", "ros"),
        ("knn_vdm_l1_dist_k9", "smoten"),
        ("knn_vdm_l1_dist_k9", "rus"),
    ]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(skf.split(X_train_df, y_train))

    rows: list[dict] = []
    baseline_folds: dict[str, np.ndarray] = {}

    for model_name, strategy in configs:
        f1s, accs, recalls, train_ns = [], [], [], []
        for fold_idx, (tr_idx, va_idx) in enumerate(folds):
            X_tr_raw = X_train_df.iloc[tr_idx]
            y_tr_raw = y_train[tr_idx]
            X_va_raw = X_train_df.iloc[va_idx]
            y_va = y_train[va_idx]

            X_tr_res, y_tr_res = _apply_resampler(X_tr_raw, y_tr_raw, strategy, seed=seed + fold_idx)
            train_ns.append(len(y_tr_res))

            if model_name == "dt_gini_dNone":
                cw = "balanced" if strategy == "class_weight_balanced" else None
                X_tr, X_va, _ = encode_features(X_tr_res, X_va_raw, "ordinal")
                clf = train_decision_tree(X_tr, y_tr_res, max_depth=None, criterion="gini", seed=seed, class_weight=cw)
                preds = clf.predict(X_va)
            else:
                X_tr, X_va, _, _ = encode_vdm(X_tr_res, y_tr_res, X_va_raw)
                knn = ScratchKNN(k=9, metric="manhattan", weights="distance").fit(X_tr, y_tr_res)
                preds = knn.predict(X_va)

            f1s.append(f1_score(y_va, preds, average="macro"))
            accs.append(accuracy_score(y_va, preds))
            recalls.append(recall_score(y_va, preds, labels=[0, 1, 2, 3], average=None, zero_division=0))

        # Evaluasi sekali pada hold-out test set (resampling ketat pada X_train penuh)
        X_full_res, y_full_res = _apply_resampler(X_train_df, y_train, strategy, seed=seed)
        if model_name == "dt_gini_dNone":
            cw = "balanced" if strategy == "class_weight_balanced" else None
            X_tr_f, X_te_f, _ = encode_features(X_full_res, X_test_df, "ordinal")
            clf_f = train_decision_tree(X_tr_f, y_full_res, max_depth=None, criterion="gini", seed=seed, class_weight=cw)
            test_preds = clf_f.predict(X_te_f)
        else:
            X_tr_f, X_te_f, _, _ = encode_vdm(X_full_res, y_full_res, X_test_df)
            knn_f = ScratchKNN(k=9, metric="manhattan", weights="distance").fit(X_tr_f, y_full_res)
            test_preds = knn_f.predict(X_te_f)

        arr_f1 = np.array(f1s, dtype=np.float64)
        arr_rec = np.vstack(recalls)
        if strategy == "none":
            baseline_folds[model_name] = arr_f1

        test_rec = recall_score(y_test, test_preds, labels=[0, 1, 2, 3], average=None, zero_division=0)
        rows.append(
            {
                "model": model_name,
                "strategy": strategy,
                "train_fold_n_mean": float(np.mean(train_ns)),
                "train_full_resampled_n": int(len(y_full_res)),
                "cv_macro_f1_mean": float(np.mean(arr_f1)),
                "cv_macro_f1_std": float(np.std(arr_f1)),
                "cv_accuracy_mean": float(np.mean(accs)),
                "cv_accuracy_std": float(np.std(accs)),
                "cv_recall_unacc": float(np.mean(arr_rec[:, 0])),
                "cv_recall_acc": float(np.mean(arr_rec[:, 1])),
                "cv_recall_good": float(np.mean(arr_rec[:, 2])),
                "cv_recall_vgood": float(np.mean(arr_rec[:, 3])),
                "test_macro_f1": float(f1_score(y_test, test_preds, average="macro")),
                "test_accuracy": float(accuracy_score(y_test, test_preds)),
                "test_recall_unacc": float(test_rec[0]),
                "test_recall_acc": float(test_rec[1]),
                "test_recall_good": float(test_rec[2]),
                "test_recall_vgood": float(test_rec[3]),
                "fold_macro_f1s": [float(v) for v in arr_f1],
            }
        )

    for row in rows:
        diff = np.array(row["fold_macro_f1s"]) - baseline_folds[row["model"]]
        row["delta_cv_f1_vs_none_mean"] = float(np.mean(diff))
        row["delta_cv_f1_vs_none_std"] = float(np.std(diff))

    return rows


def build_memoized_knn_proba(
    X_train_df: pd.DataFrame,
    y_train: np.ndarray,
    k: int = 9,
    metric: str = "manhattan",
    weights: str = "distance",
) -> tuple[ScratchKNN, list[np.ndarray], callable]:
    """Bangun cache inferensi eksak 1.728-sel untuk ScratchKNN (fit ketat hanya pada X_train)."""
    lookup = fit_vdm_lookup(X_train_df, y_train)
    X_tr_ord, _, _ = encode_features(X_train_df, X_train_df, "raw_cat")
    X_tr_vdm = transform_ordinal_to_vdm(X_tr_ord, lookup)
    knn = ScratchKNN(k=k, metric=metric, weights=weights).fit(X_tr_vdm, y_train)

    dims = [len(ORDINAL_CATEGORIES[c]) for c in FEATURE_COLS]
    all_ord = np.array(list(itertools.product(*[range(d) for d in dims])), dtype=np.int64)
    all_vdm = transform_ordinal_to_vdm(all_ord, lookup)
    all_proba = knn.predict_proba(all_vdm).reshape(*dims, len(CLASS_ORDER))

    def predict_proba_ord(X_ord: np.ndarray) -> np.ndarray:
        arr = np.rint(np.asarray(X_ord)).astype(np.int64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        idx = tuple(np.clip(arr[:, j], 0, dims[j] - 1) for j in range(len(dims)))
        return all_proba[idx]

    return knn, lookup, predict_proba_ord


def _normalize_scores(vec: np.ndarray) -> np.ndarray:
    total = float(np.sum(vec))
    return vec / total if total > 0 else np.zeros_like(vec, dtype=np.float64)


def _shap_to_3d(sv) -> np.ndarray:
    """Seragamkan keluaran shap_values menjadi bentuk (n_samples, n_features, n_classes)."""
    if isinstance(sv, list):
        return np.stack([np.asarray(a, dtype=np.float64) for a in sv], axis=-1)
    arr = np.asarray(sv, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Bentuk shap_values tidak terduga: {arr.shape}")
    return arr


def _lime_feature_weights(exp, n_features: int, n_classes: int) -> np.ndarray:
    """Ekstrak matriks bobot LIME (n_features, n_classes) terurut berdasarkan indeks fitur."""
    mat = np.zeros((n_features, n_classes), dtype=np.float64)
    as_map = exp.as_map()
    for cls_idx in range(n_classes):
        entries = as_map.get(cls_idx)
        if entries is None:
            entries = as_map.get(np.int64(cls_idx), [])
        for feat_idx, weight in entries:
            mat[int(feat_idx), cls_idx] = float(weight)
    return mat


def compute_feature_importance_and_local_explanations(
    X_train_df: pd.DataFrame,
    y_train: np.ndarray,
    X_test_df: pd.DataFrame,
    y_test: np.ndarray,
    seed: int = 42,
    shap_bg_size: int = 80,
    lime_num_samples: int = 500,
    n_local_disagreements: int = 5,
) -> dict:
    """Bandingkan DT Gini MDI vs SHAP (DT & KNN) vs LIME (DT & KNN) secara global, per-kelas, dan lokal."""
    X_tr_ord, X_te_ord, _ = encode_features(X_train_df, X_test_df, "ordinal")
    dt = train_decision_tree(X_tr_ord, y_train, max_depth=None, criterion="gini", seed=seed)
    knn, lookup, knn_proba_ord = build_memoized_knn_proba(X_train_df, y_train, k=9, metric="manhattan", weights="distance")

    # Verifikasi cache 1.728-sel identik persis dengan inferensi langsung ScratchKNN
    X_te_vdm = transform_ordinal_to_vdm(X_te_ord, lookup)
    direct_knn_proba = knn.predict_proba(X_te_vdm)
    cached_knn_proba = knn_proba_ord(X_te_ord)
    assert np.allclose(cached_knn_proba, direct_knn_proba, atol=1e-15), "Cache KNN tidak identik!"

    dt_proba = dt.predict_proba(X_te_ord)
    dt_preds = np.argmax(dt_proba, axis=1)
    knn_preds = np.argmax(cached_knn_proba, axis=1)

    # 1. Decision Tree Gini MDI + Permutation Importance (F1-macro di data uji)
    dt_mdi = np.asarray(dt.feature_importances_, dtype=np.float64)

    rng = np.random.default_rng(seed)
    n_perm = 30
    base_dt_f1 = f1_score(y_test, dt_preds, average="macro")
    base_knn_f1 = f1_score(y_test, knn_preds, average="macro")
    dt_perm_raw = np.zeros(len(FEATURE_COLS), dtype=np.float64)
    knn_perm_raw = np.zeros(len(FEATURE_COLS), dtype=np.float64)
    for j in range(len(FEATURE_COLS)):
        dt_drops, knn_drops = [], []
        for _ in range(n_perm):
            X_perm = X_te_ord.copy()
            X_perm[:, j] = rng.permutation(X_perm[:, j])
            dt_drops.append(base_dt_f1 - f1_score(y_test, dt.predict(X_perm), average="macro"))
            knn_drops.append(base_knn_f1 - f1_score(y_test, np.argmax(knn_proba_ord(X_perm), axis=1), average="macro"))
        dt_perm_raw[j] = float(np.mean(dt_drops))
        knn_perm_raw[j] = float(np.mean(knn_drops))

    # 2. SHAP TreeExplainer (DT, eksak pada seluruh 346 sampel uji)
    sv_dt = _shap_to_3d(shap.TreeExplainer(dt).shap_values(X_te_ord))
    dt_shap_per_class = np.mean(np.abs(sv_dt), axis=0)  # (6, 4)
    dt_shap_global = np.mean(dt_shap_per_class, axis=1)  # (6,)

    # 3. SHAP KernelExplainer (ScratchKNN, background stratified real rows dari X_train, 64 koalisi eksak)
    X_bg, _, _, _ = train_test_split(
        X_tr_ord, y_train, train_size=shap_bg_size, stratify=y_train, random_state=seed
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kexp = shap.KernelExplainer(knn_proba_ord, X_bg)
        sv_knn = _shap_to_3d(kexp.shap_values(X_te_ord, nsamples=64, silent=True))
    knn_shap_per_class = np.mean(np.abs(sv_knn), axis=0)  # (6, 4)
    knn_shap_global = np.mean(knn_shap_per_class, axis=1)  # (6,)

    # 4. LIME Tabular (categorical features eksplisit, pada seluruh 346 sampel uji untuk DT & KNN)
    cat_names = {i: ORDINAL_CATEGORIES[col] for i, col in enumerate(FEATURE_COLS)}
    lime_exp_dt = LimeTabularExplainer(
        X_tr_ord,
        feature_names=FEATURE_COLS,
        class_names=CLASS_ORDER,
        categorical_features=list(range(len(FEATURE_COLS))),
        categorical_names=cat_names,
        discretize_continuous=False,
        random_state=seed,
    )
    lime_exp_knn = LimeTabularExplainer(
        X_tr_ord,
        feature_names=FEATURE_COLS,
        class_names=CLASS_ORDER,
        categorical_features=list(range(len(FEATURE_COLS))),
        categorical_names=cat_names,
        discretize_continuous=False,
        random_state=seed,
    )

    lime_dt_all = np.zeros((len(X_te_ord), len(FEATURE_COLS), len(CLASS_ORDER)), dtype=np.float64)
    lime_knn_all = np.zeros((len(X_te_ord), len(FEATURE_COLS), len(CLASS_ORDER)), dtype=np.float64)
    for i in range(len(X_te_ord)):
        e_dt = lime_exp_dt.explain_instance(
            X_te_ord[i], dt.predict_proba, num_features=len(FEATURE_COLS), top_labels=len(CLASS_ORDER), num_samples=lime_num_samples
        )
        e_knn = lime_exp_knn.explain_instance(
            X_te_ord[i], knn_proba_ord, num_features=len(FEATURE_COLS), top_labels=len(CLASS_ORDER), num_samples=lime_num_samples
        )
        lime_dt_all[i] = _lime_feature_weights(e_dt, len(FEATURE_COLS), len(CLASS_ORDER))
        lime_knn_all[i] = _lime_feature_weights(e_knn, len(FEATURE_COLS), len(CLASS_ORDER))

    dt_lime_per_class = np.mean(np.abs(lime_dt_all), axis=0)  # (6, 4)
    knn_lime_per_class = np.mean(np.abs(lime_knn_all), axis=0)  # (6, 4)
    dt_lime_global = np.mean(dt_lime_per_class, axis=1)
    knn_lime_global = np.mean(knn_lime_per_class, axis=1)

    # Ringkasan global ternormalisasi (sum = 1.0) & peringkat
    raw_methods = {
        "dt_gini_mdi": dt_mdi,
        "dt_shap": dt_shap_global,
        "knn_shap": knn_shap_global,
        "dt_lime": dt_lime_global,
        "knn_lime": knn_lime_global,
        "dt_perm_f1": np.maximum(0.0, dt_perm_raw),
        "knn_perm_f1": np.maximum(0.0, knn_perm_raw),
    }
    norm_methods = {k: _normalize_scores(v) for k, v in raw_methods.items()}

    # Korelasi ranking Spearman antar metode
    method_names = list(raw_methods.keys())
    spearman_matrix: dict[str, dict[str, float]] = {}
    for m1 in method_names:
        spearman_matrix[m1] = {}
        for m2 in method_names:
            rho, _ = spearmanr(raw_methods[m1], raw_methods[m2])
            spearman_matrix[m1][m2] = round(float(rho), 6)

    # Penjelasan lokal pada sampel disagreement KNN vs DT
    disagree_idx = np.where(knn_preds != dt_preds)[0]
    local_cases: list[dict] = []
    for idx in disagree_idx[:n_local_disagreements]:
        idx_int = int(idx)
        true_c = int(y_test[idx_int])
        dt_c = int(dt_preds[idx_int])
        knn_c = int(knn_preds[idx_int])
        local_cases.append(
            {
                "test_idx": idx_int,
                "features": {col: str(X_test_df.iloc[idx_int][col]) for col in FEATURE_COLS},
                "true_class": CLASS_ORDER[true_c],
                "dt_pred": CLASS_ORDER[dt_c],
                "knn_pred": CLASS_ORDER[knn_c],
                "dt_proba": {cls: round(float(dt_proba[idx_int, c]), 4) for c, cls in enumerate(CLASS_ORDER)},
                "knn_proba": {cls: round(float(cached_knn_proba[idx_int, c]), 4) for c, cls in enumerate(CLASS_ORDER)},
                "dt_shap_for_true_class": {
                    col: round(float(sv_dt[idx_int, j, true_c]), 6) for j, col in enumerate(FEATURE_COLS)
                },
                "dt_shap_for_dt_pred": {
                    col: round(float(sv_dt[idx_int, j, dt_c]), 6) for j, col in enumerate(FEATURE_COLS)
                },
                "knn_shap_for_true_class": {
                    col: round(float(sv_knn[idx_int, j, true_c]), 6) for j, col in enumerate(FEATURE_COLS)
                },
                "knn_shap_for_knn_pred": {
                    col: round(float(sv_knn[idx_int, j, knn_c]), 6) for j, col in enumerate(FEATURE_COLS)
                },
                "dt_lime_for_dt_pred": {
                    col: round(float(lime_dt_all[idx_int, j, dt_c]), 6) for j, col in enumerate(FEATURE_COLS)
                },
                "knn_lime_for_knn_pred": {
                    col: round(float(lime_knn_all[idx_int, j, knn_c]), 6) for j, col in enumerate(FEATURE_COLS)
                },
                "dt_lime_for_true_class": {
                    col: round(float(lime_dt_all[idx_int, j, true_c]), 6) for j, col in enumerate(FEATURE_COLS)
                },
                "knn_lime_for_true_class": {
                    col: round(float(lime_knn_all[idx_int, j, true_c]), 6) for j, col in enumerate(FEATURE_COLS)
                },
            }
        )

    def _per_class_dict(mat: np.ndarray) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for c_idx, cls in enumerate(CLASS_ORDER):
            norm_col = _normalize_scores(mat[:, c_idx])
            out[cls] = {
                col: {
                    "raw": round(float(mat[j, c_idx]), 6),
                    "share": round(float(norm_col[j]), 6),
                }
                for j, col in enumerate(FEATURE_COLS)
            }
        return out

    return {
        "n_test_explained": int(len(X_te_ord)),
        "shap_knn_background_n": int(len(X_bg)),
        "lime_num_samples": int(lime_num_samples),
        "global_raw": {
            m: {col: round(float(vals[j]), 6) for j, col in enumerate(FEATURE_COLS)}
            for m, vals in raw_methods.items()
        },
        "global_normalized": {
            m: {col: round(float(vals[j]), 6) for j, col in enumerate(FEATURE_COLS)}
            for m, vals in norm_methods.items()
        },
        "rankings": {
            m: [FEATURE_COLS[j] for j in np.argsort(-vals)]
            for m, vals in raw_methods.items()
        },
        "spearman_rank_corr": spearman_matrix,
        "dt_shap_per_class": _per_class_dict(dt_shap_per_class),
        "knn_shap_per_class": _per_class_dict(knn_shap_per_class),
        "dt_lime_per_class": _per_class_dict(dt_lime_per_class),
        "knn_lime_per_class": _per_class_dict(knn_lime_per_class),
        "n_disagreements_total": int(len(disagree_idx)),
        "local_disagreement_explanations": local_cases,
    }
