from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

@dataclass
class EvalResult:
    accuracy: float
    confusion: np.ndarray
    report: str

def evaluate(y_true: np.ndarray, y_pred: np.ndarray, target_names=None) -> EvalResult:
    acc = float(accuracy_score(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred)
    rep = classification_report(y_true, y_pred, target_names=target_names, digits=4)
    return EvalResult(accuracy=acc, confusion=cm, report=rep)
