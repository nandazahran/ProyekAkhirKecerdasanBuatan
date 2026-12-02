"""Training Decision Tree, perhitungan manual Gini impurity, dan ekstraksi jalur aturan."""

from __future__ import annotations

import numpy as np
from sklearn.tree import DecisionTreeClassifier


def gini_impurity(y: np.ndarray) -> float:
    """Hitung Gini impurity: 1 - sum(p_c^2)."""
    n = len(y)
    if n == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    probs = counts / n
    return float(1.0 - np.sum(probs * probs))


def manual_gini_split(
    X: np.ndarray,
    y: np.ndarray,
    feature_idx: int,
    threshold: float,
    feature_name: str,
) -> dict:
    """Hitung langkah-langkah Gini impurity manual untuk satu kandidat split biner."""
    n = len(y)
    left_mask = X[:, feature_idx] <= threshold
    right_mask = ~left_mask

    y_left = y[left_mask]
    y_right = y[right_mask]

    g_parent = gini_impurity(y)
    g_left = gini_impurity(y_left)
    g_right = gini_impurity(y_right)
    g_split = (len(y_left) / n) * g_left + (len(y_right) / n) * g_right

    return {
        "feature": feature_name,
        "feature_idx": int(feature_idx),
        "threshold": float(threshold),
        "n_parent": int(n),
        "n_left": int(len(y_left)),
        "n_right": int(len(y_right)),
        "gini_parent": g_parent,
        "gini_left": g_left,
        "gini_right": g_right,
        "gini_split": float(g_split),
        "gini_gain": float(g_parent - g_split),
    }


def train_decision_tree(
    X_train: np.ndarray,
    y_train: np.ndarray,
    max_depth: int | None = 5,
    criterion: str = "gini",
    seed: int = 42,
) -> DecisionTreeClassifier:
    clf = DecisionTreeClassifier(
        criterion=criterion,
        max_depth=max_depth,
        random_state=seed,
    )
    return clf.fit(X_train, y_train)


def verify_root_gini(
    clf: DecisionTreeClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
) -> dict:
    """Bandingkan perhitungan manual Gini root split terhadap atribut internal scikit-learn."""
    tree = clf.tree_
    root_feat = int(tree.feature[0])
    root_thresh = float(tree.threshold[0])
    left_id = int(tree.children_left[0])
    right_id = int(tree.children_right[0])

    manual = manual_gini_split(X_train, y_train, root_feat, root_thresh, feature_names[root_feat])
    sklearn_parent = float(tree.impurity[0])
    sklearn_left = float(tree.impurity[left_id])
    sklearn_right = float(tree.impurity[right_id])

    max_abs_err = max(
        abs(manual["gini_parent"] - sklearn_parent),
        abs(manual["gini_left"] - sklearn_left),
        abs(manual["gini_right"] - sklearn_right),
    )

    return {
        **manual,
        "sklearn_gini_parent": sklearn_parent,
        "sklearn_gini_left": sklearn_left,
        "sklearn_gini_right": sklearn_right,
        "max_abs_error": float(max_abs_err),
        "exact_match": bool(max_abs_err < 1e-9),
    }


def explain_tree_path(
    clf: DecisionTreeClassifier,
    x_row: np.ndarray,
    feature_names: list[str],
) -> list[str]:
    """Kembalikan daftar syarat IF-THEN yang dilewati satu sampel dari root ke leaf."""
    tree = clf.tree_
    node_ids = clf.decision_path(x_row.reshape(1, -1)).indices
    rules: list[str] = []
    for node_id in node_ids[:-1]:
        feat_idx = int(tree.feature[node_id])
        thresh = float(tree.threshold[node_id])
        val = float(x_row[feat_idx])
        op = "<=" if val <= thresh else ">"
        rules.append(f"{feature_names[feat_idx]} ({val:g}) {op} {thresh:.2f}")
    return rules
