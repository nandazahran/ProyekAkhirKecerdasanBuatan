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


def entropy_impurity(y: np.ndarray) -> float:
    """Hitung Entropy (basis 2, selaras dengan sklearn): -sum(p_c * log2(p_c))."""
    n = len(y)
    if n == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    probs = counts / n
    return float(-np.sum(probs * np.log2(probs)))


def manual_impurity_split(
    X: np.ndarray,
    y: np.ndarray,
    feature_idx: int,
    threshold: float,
    feature_name: str,
    criterion: str = "gini",
) -> dict:
    """Hitung langkah-langkah Gini atau Entropy manual untuk satu kandidat split biner."""
    fn = gini_impurity if criterion == "gini" else entropy_impurity
    n = len(y)
    left_mask = X[:, feature_idx] <= threshold
    right_mask = ~left_mask

    y_left = y[left_mask]
    y_right = y[right_mask]

    imp_parent = fn(y)
    imp_left = fn(y_left)
    imp_right = fn(y_right)
    imp_split = (len(y_left) / n) * imp_left + (len(y_right) / n) * imp_right

    return {
        "criterion": criterion,
        "feature": feature_name,
        "feature_idx": int(feature_idx),
        "threshold": float(threshold),
        "n_parent": int(n),
        "n_left": int(len(y_left)),
        "n_right": int(len(y_right)),
        "impurity_parent": imp_parent,
        "impurity_left": imp_left,
        "impurity_right": imp_right,
        "impurity_split": float(imp_split),
        "gain": float(imp_parent - imp_split),
    }


def manual_gini_split(
    X: np.ndarray,
    y: np.ndarray,
    feature_idx: int,
    threshold: float,
    feature_name: str,
) -> dict:
    """Wrapper kompatibel untuk perhitungan manual Gini impurity."""
    res = manual_impurity_split(X, y, feature_idx, threshold, feature_name, criterion="gini")
    return {
        **res,
        "gini_parent": res["impurity_parent"],
        "gini_left": res["impurity_left"],
        "gini_right": res["impurity_right"],
        "gini_split": res["impurity_split"],
        "gini_gain": res["gain"],
    }


def train_decision_tree(
    X_train: np.ndarray,
    y_train: np.ndarray,
    max_depth: int | None = 5,
    criterion: str = "gini",
    seed: int = 42,
    ccp_alpha: float = 0.0,
    min_samples_leaf: int = 1,
    class_weight: str | None = None,
) -> DecisionTreeClassifier:
    clf = DecisionTreeClassifier(
        criterion=criterion,
        max_depth=max_depth,
        ccp_alpha=ccp_alpha,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        random_state=seed,
    )
    return clf.fit(X_train, y_train)


def verify_root_impurity(
    clf: DecisionTreeClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
) -> dict:
    """Bandingkan perhitungan manual Gini/Entropy root split terhadap atribut internal scikit-learn."""
    tree = clf.tree_
    root_feat = int(tree.feature[0])
    root_thresh = float(tree.threshold[0])
    left_id = int(tree.children_left[0])
    right_id = int(tree.children_right[0])

    manual = manual_impurity_split(
        X_train, y_train, root_feat, root_thresh, feature_names[root_feat], criterion=clf.criterion
    )
    sklearn_parent = float(tree.impurity[0])
    sklearn_left = float(tree.impurity[left_id])
    sklearn_right = float(tree.impurity[right_id])

    max_abs_err = max(
        abs(manual["impurity_parent"] - sklearn_parent),
        abs(manual["impurity_left"] - sklearn_left),
        abs(manual["impurity_right"] - sklearn_right),
    )

    return {
        **manual,
        "sklearn_impurity_parent": sklearn_parent,
        "sklearn_impurity_left": sklearn_left,
        "sklearn_impurity_right": sklearn_right,
        "max_abs_error": float(max_abs_err),
        "exact_match": bool(max_abs_err < 1e-9),
    }


def verify_root_gini(
    clf: DecisionTreeClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
) -> dict:
    """Wrapper kompatibel untuk verifikasi root Gini."""
    return verify_root_impurity(clf, X_train, y_train, feature_names)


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
