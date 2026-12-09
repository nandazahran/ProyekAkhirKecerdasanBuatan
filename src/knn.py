"""Implementasi KNN mandiri (from scratch) dengan bobot seragam/jarak dan uji paritas sklearn."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier


def pairwise_distances(X_query: np.ndarray, X_train: np.ndarray, metric: str) -> np.ndarray:
    """Hitung matriks jarak (n_query, n_train) secara eksplisit tanpa fungsi KNN library."""
    if metric == "euclidean":
        diff = X_query[:, None, :] - X_train[None, :, :]
        return np.sqrt(np.sum(diff * diff, axis=2))
    if metric == "manhattan":
        return np.sum(np.abs(X_query[:, None, :] - X_train[None, :, :]), axis=2)
    if metric == "hamming":
        return np.mean(X_query[:, None, :] != X_train[None, :, :], axis=2)
    raise ValueError(f"Metrik jarak tidak didukung: {metric!r}")


def _distance_weight_matrix(dists: np.ndarray, power: int = 1) -> np.ndarray:
    """Bobot 1 / d^power; jika ada jarak tepat 0, hanya tetangga berjarak 0 yang diberi bobot 1."""
    w = np.zeros_like(dists, dtype=np.float64)
    for i, row in enumerate(dists):
        zeros = row == 0.0
        if np.any(zeros):
            w[i, zeros] = 1.0
        else:
            w[i] = 1.0 / (row**power)
    return w


def vote_probabilities(
    neighbor_labels: np.ndarray,
    n_classes: int,
    neighbor_dists: np.ndarray | None = None,
    weights: str = "uniform",
) -> np.ndarray:
    """Distribusi probabilitas suara tetangga (uniform, distance 1/d, atau distance_sq 1/d^2)."""
    probs = np.empty((len(neighbor_labels), n_classes), dtype=np.float64)
    if weights == "uniform":
        for i, labels in enumerate(neighbor_labels):
            counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
            probs[i] = counts / counts.sum()
        return probs

    if neighbor_dists is None:
        raise ValueError("neighbor_dists wajib diisi untuk voting berbobot jarak.")
    power = 1 if weights == "distance" else 2 if weights == "distance_sq" else None
    if power is None:
        raise ValueError(f"Skema weights tidak dikenal: {weights!r}")

    w_mat = _distance_weight_matrix(neighbor_dists, power=power)
    for i, (labels, w_row) in enumerate(zip(neighbor_labels, w_mat)):
        scores = np.bincount(labels, weights=w_row, minlength=n_classes)
        probs[i] = scores / scores.sum()
    return probs


def majority_vote(
    neighbor_labels: np.ndarray,
    n_classes: int,
    neighbor_dists: np.ndarray | None = None,
    weights: str = "uniform",
) -> np.ndarray:
    """Voting deterministik (uniform, distance 1/d, atau distance_sq 1/d^2)."""
    probs = vote_probabilities(neighbor_labels, n_classes, neighbor_dists, weights)
    return np.argmax(probs, axis=1).astype(np.int64)


class ScratchKNN:
    """K-Nearest Neighbors dari nol (NumPy murni) dengan tie-breaking deterministik."""

    def __init__(self, k: int = 5, metric: str = "euclidean", weights: str = "uniform") -> None:
        if k < 1:
            raise ValueError("k harus >= 1")
        self.k = k
        self.metric = metric
        self.weights = weights
        self.X_train_: np.ndarray | None = None
        self.y_train_: np.ndarray | None = None
        self.n_classes_: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> ScratchKNN:
        self.X_train_ = np.asarray(X)
        self.y_train_ = np.asarray(y, dtype=np.int64)
        self.n_classes_ = int(self.y_train_.max()) + 1
        return self

    def kneighbors(self, X: np.ndarray, k: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        if self.X_train_ is None:
            raise RuntimeError("Model belum di-fit.")
        n_neighbors = self.k if k is None else k
        dists = pairwise_distances(np.asarray(X), self.X_train_, self.metric)
        # mergesort stabil sehingga tie jarak selalu mengikuti urutan indeks data latih.
        order = np.argsort(dists, axis=1, kind="mergesort")
        top_idx = order[:, :n_neighbors]
        top_dist = np.take_along_axis(dists, top_idx, axis=1)
        return top_dist, top_idx

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.y_train_ is None:
            raise RuntimeError("Model belum di-fit.")
        top_dist, top_idx = self.kneighbors(X)
        return vote_probabilities(self.y_train_[top_idx], self.n_classes_, top_dist, self.weights)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.y_train_ is None:
            raise RuntimeError("Model belum di-fit.")
        top_dist, top_idx = self.kneighbors(X)
        return majority_vote(self.y_train_[top_idx], self.n_classes_, top_dist, self.weights)

    def predict_for_ks(self, X: np.ndarray, ks: list[int]) -> dict[int, np.ndarray]:
        """Hitung jarak sekali lalu keluarkan prediksi identik untuk beberapa nilai k sekaligus."""
        if self.y_train_ is None:
            raise RuntimeError("Model belum di-fit.")
        top_dist, top_idx = self.kneighbors(X, k=max(ks))
        all_labels = self.y_train_[top_idx]
        return {
            k: majority_vote(all_labels[:, :k], self.n_classes_, top_dist[:, :k], self.weights)
            for k in ks
        }


def check_knn_parity(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    k: int = 5,
    metric: str = "euclidean",
    weights: str = "uniform",
) -> dict:
    """Bandingkan ScratchKNN dan KNeighborsClassifier pada kondisi identik."""
    scratch = ScratchKNN(k=k, metric=metric, weights=weights).fit(X_train, y_train)
    sk_weights = (
        (lambda d: _distance_weight_matrix(d, power=2)) if weights == "distance_sq" else weights
    )
    sk_knn = KNeighborsClassifier(
        n_neighbors=k,
        metric=metric,
        algorithm="brute",
        weights=sk_weights,
    ).fit(X_train, y_train)

    y_pred_scratch = scratch.predict(X_eval)
    y_pred_sk = sk_knn.predict(X_eval)

    dists = pairwise_distances(X_eval, X_train, metric)
    sorted_d = np.sort(dists, axis=1)
    has_boundary_tie = np.isclose(sorted_d[:, k - 1], sorted_d[:, k], atol=1e-12)

    diff_mask = y_pred_scratch != y_pred_sk
    non_tie_diff = int(np.sum(diff_mask & ~has_boundary_tie))

    return {
        "k": k,
        "metric": metric,
        "weights": weights,
        "scratch_accuracy": float(accuracy_score(y_eval, y_pred_scratch)),
        "scratch_macro_f1": float(f1_score(y_eval, y_pred_scratch, average="macro")),
        "sklearn_accuracy": float(accuracy_score(y_eval, y_pred_sk)),
        "sklearn_macro_f1": float(f1_score(y_eval, y_pred_sk, average="macro")),
        "agreement_rate": float(np.mean(y_pred_scratch == y_pred_sk)),
        "n_disagreements": int(np.sum(diff_mask)),
        "n_boundary_ties_total": int(np.sum(has_boundary_tie)),
        "n_non_tie_disagreements": non_tie_diff,
        "y_pred_scratch": y_pred_scratch,
        "y_pred_sklearn": y_pred_sk,
        "model_scratch": scratch,
    }
