"""Self-check fungsional baseline Topik 6 (tanpa dependency framework test tambahan)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.analysis import _apply_resampler, build_memoized_knn_proba, compute_categorical_eda
from src.data import audit_dataset, compute_ig_weights, encode_features, encode_vdm, load_dataset, make_split
from src.knn import ScratchKNN, check_knn_parity, pairwise_distances
from src.tree import train_decision_tree, verify_root_gini, verify_root_impurity


def test_distance_axioms_and_toy_knn() -> None:
    X_tr = np.array([[0.0, 0.0], [0.0, 1.0], [3.0, 3.0], [3.0, 4.0]])
    y_tr = np.array([0, 0, 1, 1])
    X_q = np.array([[0.0, 0.2], [2.9, 3.5]])

    d_self = pairwise_distances(X_tr, X_tr, "euclidean")
    assert np.allclose(np.diag(d_self), 0.0)
    assert np.allclose(d_self, d_self.T)

    pred = ScratchKNN(k=3, metric="euclidean").fit(X_tr, y_tr).predict(X_q)
    assert np.array_equal(pred, np.array([0, 1]))

    X_cat = np.array([[0, 1, 2], [0, 1, 0], [2, 2, 2]])
    d_ham = pairwise_distances(X_cat, X_cat, "hamming")
    assert np.isclose(d_ham[0, 1], 1.0 / 3.0)
    assert np.isclose(d_ham[0, 2], 2.0 / 3.0)


def test_onehot_euclidean_equals_scaled_hamming() -> None:
    df = load_dataset("data/car.data", verify_checksum=True)
    X_tr_df, X_te_df, _, _ = make_split(df, test_size=0.2, seed=42)
    X_tr_oh, X_te_oh, _ = encode_features(X_tr_df, X_te_df, method="onehot")
    X_tr_raw, X_te_raw, _ = encode_features(X_tr_df, X_te_df, method="raw_cat")

    d_oh = pairwise_distances(X_te_oh[:50], X_tr_oh[:200], "euclidean")
    d_ham = pairwise_distances(X_te_raw[:50], X_tr_raw[:200], "hamming")
    # 6 fitur kategorikal tanpa drop=first -> d_euclidean(onehot) = sqrt(2 * 6 * d_hamming)
    assert np.allclose(d_oh, np.sqrt(12.0 * d_ham), atol=1e-12)


def test_baseline_pipeline_checks() -> None:
    df = load_dataset("data/car.data", verify_checksum=True)
    audit_dataset(df)
    X_tr_df, X_te_df, y_tr, y_te = make_split(df, test_size=0.2, seed=42)

    X_tr_ord, X_te_ord, feat_ord = encode_features(X_tr_df, X_te_df, method="ordinal")

    # k=1 pada data latih tanpa duplikat wajib akurasi 1.0
    train_self_pred = ScratchKNN(k=1, metric="euclidean").fit(X_tr_ord, y_tr).predict(X_tr_ord)
    assert float(np.mean(train_self_pred == y_tr)) == 1.0

    # Paritas ScratchKNN vs KNeighborsClassifier wajib 0 beda pada sampel tanpa distance tie
    parity = check_knn_parity(X_tr_ord, y_tr, X_te_ord, y_te, k=5, metric="euclidean")
    assert parity["n_non_tie_disagreements"] == 0

    # Perhitungan manual Gini & Entropy root wajib cocok dengan atribut internal DecisionTreeClassifier
    dt_gini = train_decision_tree(X_tr_ord, y_tr, max_depth=5, criterion="gini", seed=42)
    assert verify_root_gini(dt_gini, X_tr_ord, y_tr, feat_ord)["exact_match"]

    dt_ent = train_decision_tree(X_tr_ord, y_tr, max_depth=5, criterion="entropy", seed=42)
    assert verify_root_impurity(dt_ent, X_tr_ord, y_tr, feat_ord)["exact_match"]

    # Range-normalized ordinal wajib berada di [0, 1]
    X_tr_sc, X_te_sc, _ = encode_features(X_tr_df, X_te_df, method="ordinal_scaled")
    assert np.allclose(X_tr_sc.min(axis=0), 0.0) and np.allclose(X_tr_sc.max(axis=0), 1.0)
    assert float(X_te_sc.min()) >= 0.0 and float(X_te_sc.max()) <= 1.0

    # VDM + IG weighting & Manhattan/Euclidean distance-weighted parity (hanya irisan train)
    ig_w = compute_ig_weights(X_tr_df, y_tr)
    assert np.isclose(np.mean(list(ig_w.values())), 1.0)
    assert ig_w["safety"] > ig_w["doors"] and ig_w["persons"] > ig_w["doors"]
    X_tr_vdm, _, _, tables = encode_vdm(X_tr_df, y_tr, X_te_df)
    assert X_tr_vdm.shape == (len(X_tr_df), 24)
    assert np.allclose(X_tr_vdm.reshape(-1, 6, 4).sum(axis=2), 1.0)
    assert tables["safety"]["low"] == [1.0, 0.0, 0.0, 0.0]
    for metric in ["euclidean", "manhattan"]:
        par = check_knn_parity(
            X_tr_vdm[:200], y_tr[:200], X_tr_vdm[200:250], y_tr[200:250], k=5, metric=metric, weights="distance"
        )
        assert par["n_non_tie_disagreements"] == 0


def test_r3_analysis_checks() -> None:
    from sklearn.neighbors import KNeighborsClassifier

    df = load_dataset("data/car.data", verify_checksum=True)
    X_tr_df, X_te_df, y_tr, _ = make_split(df, test_size=0.2, seed=42)

    # 1. EDA: produk Kartesian penuh, marginal seragam, Cramér's V antar-fitur X == 0
    eda = compute_categorical_eda(df, X_tr_df, y_tr)
    assert eda["is_complete_cartesian"]
    assert eda["all_feature_marginals_uniform"]
    assert eda["max_feature_feature_cramers_v"] == 0.0

    # 2. ScratchKNN.predict_proba paritas eksak vs KNeighborsClassifier + cache 1.728-sel
    X_tr_vdm, X_te_vdm, _, _ = encode_vdm(X_tr_df, y_tr, X_te_df)
    X_tr_ord, X_te_ord, _ = encode_features(X_tr_df, X_te_df, method="ordinal")
    knn_scratch, _, knn_cached = build_memoized_knn_proba(X_tr_df, y_tr, k=9, metric="manhattan", weights="distance")
    sk_knn = KNeighborsClassifier(n_neighbors=9, metric="manhattan", algorithm="brute", weights="distance").fit(
        X_tr_vdm, y_tr
    )
    p_scratch = knn_scratch.predict_proba(X_te_vdm)
    p_sk = sk_knn.predict_proba(X_te_vdm)
    p_cached = knn_cached(X_te_ord)
    assert np.allclose(p_scratch.sum(axis=1), 1.0, atol=1e-12)
    assert np.allclose(p_scratch, p_sk, atol=1e-12)
    assert np.allclose(p_scratch, p_cached, atol=1e-15)

    # 3. Resampler menyeimbangkan kelas secara eksak tanpa menyentuh urutan kolom
    for strat in ("ros", "smoten", "rus"):
        X_r, y_r = _apply_resampler(X_tr_df, y_tr, strat, seed=42)
        counts = np.bincount(y_r, minlength=4)
        assert len(set(counts.tolist())) == 1, f"{strat} tidak seimbang: {counts}"
        assert list(X_r.columns) == list(X_tr_df.columns)


def main() -> None:
    test_distance_axioms_and_toy_knn()
    test_onehot_euclidean_equals_scaled_hamming()
    test_baseline_pipeline_checks()
    test_r3_analysis_checks()
    print("OK: semua pengujian baseline & R3 lulus.")


if __name__ == "__main__":
    main()
