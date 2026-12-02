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
