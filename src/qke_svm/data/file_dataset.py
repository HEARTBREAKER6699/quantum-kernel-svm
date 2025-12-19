from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

@dataclass
class DatasetBundle:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: Optional[list[str]] = None
    target_names: Optional[list[str]] = None

def _read_table(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext in [".csv", ".txt"]:
        return pd.read_csv(path)
    if ext in [".xlsx", ".xls"]:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported file extension '{ext}'. Use .csv or .xlsx/.xls")

def load_from_file(
    path: str,
    target_col: str,
    feature_cols: Optional[list[str]],
    n_features: int,
    test_size: float,
    scale: bool,
    seed: int,
    dropna: bool = True,
    zero_as_nan_cols: Optional[list[str]] = None,
) -> DatasetBundle:
    df = _read_table(path)

    if target_col not in df.columns:
        raise ValueError(f"target_col='{target_col}' not found. Columns: {list(df.columns)}")

    # handle "invalid zeros" -> NaN -> impute by median
    zero_as_nan_cols = zero_as_nan_cols or []
    for c in zero_as_nan_cols:
        if c in df.columns:
            df.loc[df[c] == 0, c] = np.nan

    if dropna:
        # Instead of dropping many rows, we impute numeric NaNs with median
        num_cols = df.select_dtypes(include=["number"]).columns
        for c in num_cols:
            if df[c].isna().any():
                df[c] = df[c].fillna(df[c].median())

    if feature_cols is None:
        feature_cols = [c for c in df.columns if c != target_col]

    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"feature_cols contains missing columns: {missing}")

    # keep only numeric features
    X_df = df[feature_cols]
    X_df = X_df.select_dtypes(include=["number"])
    if X_df.shape[1] == 0:
        raise ValueError("No numeric feature columns found after filtering.")

    # Cut to n_features for quantum feature map
    if X_df.shape[1] < n_features:
        raise ValueError(f"Dataset has {X_df.shape[1]} numeric features, but n_features={n_features}.")
    X_df = X_df.iloc[:, :n_features]

    y = df[target_col].to_numpy()
    # enforce binary/int labels if possible
    if pd.api.types.is_numeric_dtype(df[target_col]):
        y = y.astype(int)
    else:
        y = pd.Categorical(df[target_col]).codes.astype(int)

    X = X_df.to_numpy(dtype=np.float64)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y if len(np.unique(y)) > 1 else None
    )

    if scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    return DatasetBundle(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        feature_names=list(X_df.columns),
        target_names=None,
    )
