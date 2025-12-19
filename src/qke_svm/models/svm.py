from __future__ import annotations
import numpy as np
from sklearn.svm import SVC

def train_svm_precomputed(K_train: np.ndarray, y_train: np.ndarray, C: float, probability: bool=False) -> SVC:
    clf = SVC(kernel="precomputed", C=C, probability=probability)
    clf.fit(K_train, y_train)
    return clf
