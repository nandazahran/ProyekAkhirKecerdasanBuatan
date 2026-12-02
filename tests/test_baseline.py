"""Self-check fungsional baseline Topik 6 (tanpa dependency framework test tambahan)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.data import audit_dataset, encode_features, load_dataset, make_split
from src.knn import ScratchKNN, check_knn_parity, pairwise_distances
from src.tree import train_decision_tree, verify_root_gini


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

    # predict_for_ks wajib identik bit-for-bit dengan predict per k
    ks = [1, 3, 5, 7]
    multi = ScratchKNN(k=max(ks), metric="euclidean").fit(X_tr_ord, y_tr).predict_for_ks(X_te_ord[:40], ks)
    for k in ks:
        single = ScratchKNN(k=k, metric="euclidean").fit(X_tr_ord, y_tr).predict(X_te_ord[:40])
        assert np.array_equal(multi[k], single)

    # Perhitungan manual Gini root wajib cocok dengan atribut internal DecisionTreeClassifier
    dt = train_decision_tree(X_tr_ord, y_tr, max_depth=5, criterion="gini", seed=42)
    root_check = verify_root_gini(dt, X_tr_ord, y_tr, feat_ord)
    assert root_check["exact_match"]


def main() -> None:
    test_distance_axioms_and_toy_knn()
    test_onehot_euclidean_equals_scaled_hamming()
    test_baseline_pipeline_checks()
    print("OK: semua pengujian baseline lulus.")


if __name__ == "__main__":
    main()
