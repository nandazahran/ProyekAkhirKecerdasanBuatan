"""Loader, audit, split stratified, dan encoding dataset UCI Car Evaluation."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/car/car.data"
DATA_SHA256 = "b703a9ac69f11e64ce8c223c0a40de4d2e9d769f7fb20be5f8f2e8a619893d83"

FEATURE_COLS = ["buying", "maint", "doors", "persons", "lug_boot", "safety"]
TARGET_COL = "class"
COLUMNS = [*FEATURE_COLS, TARGET_COL]
CLASS_ORDER = ["unacc", "acc", "good", "vgood"]

# Ejaan mengikuti berkas car.data (vhigh, 5more), bukan car.names.
ORDINAL_CATEGORIES: dict[str, list[str]] = {
    "buying": ["low", "med", "high", "vhigh"],
    "maint": ["low", "med", "high", "vhigh"],
    "doors": ["2", "3", "4", "5more"],
    "persons": ["2", "4", "more"],
    "lug_boot": ["small", "med", "big"],
    "safety": ["low", "med", "high"],
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_dataset(path: str | Path = "data/car.data", verify_checksum: bool = True) -> pd.DataFrame:
    """Muat data/car.data secara deterministik; unduh otomatis dari UCI jika belum ada."""
    data_path = Path(path)
    if not data_path.exists():
        data_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, data_path)

    if verify_checksum:
        digest = sha256_file(data_path)
        if digest != DATA_SHA256:
            raise ValueError(f"Checksum car.data tidak cocok: {digest} != {DATA_SHA256}")

    return pd.read_csv(data_path, header=None, names=COLUMNS)


def audit_dataset(df: pd.DataFrame) -> dict:
    """Audit integritas dasar sesuai rancangan proposal."""
    class_counts = {c: int((df[TARGET_COL] == c).sum()) for c in CLASS_ORDER}
    safety_low = df[df["safety"] == "low"]
    vgood_rows = df[df[TARGET_COL] == "vgood"]

    summary = {
        "n_rows": int(len(df)),
        "n_features": len(FEATURE_COLS),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "class_counts": class_counts,
        "safety_low_count": int(len(safety_low)),
        "safety_low_all_unacc": bool((safety_low[TARGET_COL] == "unacc").all()),
        "vgood_only_safety_high": bool((vgood_rows["safety"] == "high").all()),
    }

    assert summary["n_rows"] == 1728, f"Harus 1728 baris, dapat {summary['n_rows']}"
    assert summary["missing_values"] == 0, "Ditemukan nilai kosong"
    assert summary["duplicate_rows"] == 0, "Ditemukan baris duplikat"
    assert summary["safety_low_all_unacc"], "Tidak semua safety=low berkelas unacc"
    assert summary["vgood_only_safety_high"], "Ada vgood di luar safety=high"
    return summary


def encode_target(series: pd.Series) -> np.ndarray:
    label_to_id = {label: idx for idx, label in enumerate(CLASS_ORDER)}
    return series.map(label_to_id).to_numpy(dtype=np.int64)


def make_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Split stratified tunggal (sama untuk KNN dan Decision Tree)."""
    X_df = df[FEATURE_COLS].copy()
    y = encode_target(df[TARGET_COL])
    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X_df,
        y,
        test_size=test_size,
        stratify=y,
        random_state=seed,
    )
    return (
        X_train_df.reset_index(drop=True),
        X_test_df.reset_index(drop=True),
        y_train,
        y_test,
    )


def encode_features(
    X_train_df: pd.DataFrame,
    X_eval_df: pd.DataFrame,
    method: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Transformasi fitur kategorikal dengan fit hanya pada data latih."""
    categories = [ORDINAL_CATEGORIES[col] for col in FEATURE_COLS]

    if method == "ordinal":
        enc = OrdinalEncoder(categories=categories, dtype=np.float64)
        return enc.fit_transform(X_train_df), enc.transform(X_eval_df), list(FEATURE_COLS)

    if method == "ordinal_scaled":
        # Normalisasi rentang [0, 1] per atribut berdasarkan data latih (Wilson & Martinez, 1997).
        enc = OrdinalEncoder(categories=categories, dtype=np.float64)
        X_tr = enc.fit_transform(X_train_df)
        X_ev = enc.transform(X_eval_df)
        col_min = X_tr.min(axis=0)
        col_range = np.where((X_tr.max(axis=0) - col_min) == 0, 1.0, X_tr.max(axis=0) - col_min)
        return (X_tr - col_min) / col_range, (X_ev - col_min) / col_range, list(FEATURE_COLS)

    if method == "onehot":
        # drop=None menjaga simetri jarak antarkategori pada ruang one-hot.
        enc = OneHotEncoder(categories=categories, sparse_output=False, drop=None, dtype=np.float64)
        X_tr = enc.fit_transform(X_train_df)
        X_ev = enc.transform(X_eval_df)
        return X_tr, X_ev, enc.get_feature_names_out(FEATURE_COLS).tolist()

    if method == "raw_cat":
        # Kode integer dipakai semata untuk uji kesamaan (x != y) pada jarak Hamming.
        enc = OrdinalEncoder(categories=categories, dtype=np.int64)
        return enc.fit_transform(X_train_df), enc.transform(X_eval_df), list(FEATURE_COLS)

    raise ValueError(f"Metode encoding tidak dikenal: {method!r}")


def _entropy_bits(y: np.ndarray) -> float:
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    probs = counts / len(y)
    return float(-np.sum(probs * np.log2(probs)))


def compute_ig_weights(X_train_df: pd.DataFrame, y_train: np.ndarray) -> dict[str, float]:
    """Hitung bobot atribut berbasis Information Gain ketat pada data latih (rata-rata = 1.0)."""
    h_y = _entropy_bits(y_train)
    n = len(y_train)
    raw_ig: dict[str, float] = {}
    for col in FEATURE_COLS:
        vals = X_train_df[col].to_numpy()
        cond_h = 0.0
        for cat in ORDINAL_CATEGORIES[col]:
            mask = vals == cat
            cnt = int(np.sum(mask))
            if cnt > 0:
                cond_h += (cnt / n) * _entropy_bits(y_train[mask])
        raw_ig[col] = max(0.0, h_y - cond_h)

    mean_ig = float(np.mean(list(raw_ig.values())))
    if mean_ig <= 0.0:
        return {col: 1.0 for col in FEATURE_COLS}
    return {col: float(val / mean_ig) for col, val in raw_ig.items()}


def encode_vdm(
    X_train_df: pd.DataFrame,
    y_train: np.ndarray,
    X_eval_df: pd.DataFrame,
    n_classes: int = len(CLASS_ORDER),
    weight_by_ig: bool = False,
    ig_power: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, dict[str, list[float]]]]:
    """Value Difference Metric (Wilson & Martinez, 1997, Eq. 8-10).

    Memetakan tiap nilai kategori x_a ke vektor probabilitas kelas bersyarat P(c | x_a)
    yang diestimasi ketat pada data latih. Dengan jarak Euclidean diperoleh VDM (q=2)
    dan dengan jarak Manhattan diperoleh VDM (q=1). Opsi weight_by_ig mengalikan blok
    tiap atribut dengan w_a^ig_power (ig_power=0.5 untuk L2, 1.0 untuk L1).
    """
    prior = np.bincount(y_train, minlength=n_classes).astype(np.float64) / len(y_train)
    ig_weights = compute_ig_weights(X_train_df, y_train) if weight_by_ig else {c: 1.0 for c in FEATURE_COLS}
    prob_tables: dict[str, dict[str, list[float]]] = {}
    tr_blocks: list[np.ndarray] = []
    ev_blocks: list[np.ndarray] = []
    feat_names: list[str] = []

    for col in FEATURE_COLS:
        col_table: dict[str, np.ndarray] = {}
        tr_vals = X_train_df[col].to_numpy()
        scale = float(ig_weights[col] ** ig_power)
        for cat in ORDINAL_CATEGORIES[col]:
            mask = tr_vals == cat
            count = int(np.sum(mask))
            if count > 0:
                probs = np.bincount(y_train[mask], minlength=n_classes).astype(np.float64) / count
            else:
                probs = prior.copy()
            col_table[cat] = probs * scale

        prob_tables[col] = {cat: [round(float(v), 4) for v in vec] for cat, vec in col_table.items()}
        tr_blocks.append(np.vstack([col_table.get(v, prior * scale) for v in tr_vals]))
        ev_blocks.append(np.vstack([col_table.get(v, prior * scale) for v in X_eval_df[col].to_numpy()]))
        feat_names.extend([f"{col}_P({cls})" for cls in CLASS_ORDER])

    return np.hstack(tr_blocks), np.hstack(ev_blocks), feat_names, prob_tables
