from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import numpy as np
from sklearn import datasets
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

def _load_builtin(name: str):
    name = name.lower()
    if name == "iris":
        return datasets.load_iris(as_frame=False)
    if name == "wine":
        return datasets.load_wine(as_frame=False)
    if name == "breast_cancer":
        return datasets.load_breast_cancer(as_frame=False)
    if name == "digits":
        return datasets.load_digits(as_frame=False)
    raise ValueError(f"Unknown dataset '{name}'. Options: iris, wine, breast_cancer, digits.")

def load_sklearn_dataset(
    name: str,
    test_size: float,
    scale: bool,
    n_features: int,
    seed: int,
    class_subset: Optional[list[int]] = None,
) -> DatasetBundle:
    ds = _load_builtin(name)
    X = np.asarray(ds.data, dtype=np.float64)
    y = np.asarray(ds.target)

    if class_subset is not None:
        class_subset = list(class_subset)
        mask = np.isin(y, class_subset)
        X, y = X[mask], y[mask]
        mapping = {c:i for i, c in enumerate(sorted(set(class_subset)))}
        y = np.array([mapping[int(v)] for v in y], dtype=int)

    if X.shape[1] < n_features:
        raise ValueError(f"Dataset has only {X.shape[1]} features, but n_features={n_features}.")
    X = X[:, :n_features]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y if len(np.unique(y)) > 1 else None
    )

    if scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    feature_names = getattr(ds, "feature_names", None)
    if feature_names is not None:
        feature_names = list(feature_names)[:n_features]
    target_names = getattr(ds, "target_names", None)
    if target_names is not None:
        target_names = list(target_names)

    return DatasetBundle(X_train, X_test, y_train, y_test, feature_names, target_names)
