from __future__ import annotations
import os
import numpy as np
import matplotlib.pyplot as plt

def plot_confusion_matrix(cm: np.ndarray, out_path: str, class_names=None) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig = plt.figure()
    plt.imshow(cm)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    if class_names is not None:
        plt.xticks(range(len(class_names)), class_names, rotation=45, ha="right")
        plt.yticks(range(len(class_names)), class_names)
    for (i, j), v in np.ndenumerate(cm):
        plt.text(j, i, str(v), ha="center", va="center")
    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
