from __future__ import annotations
import os, json
from dataclasses import asdict
from datetime import datetime
import numpy as np

from .config import Config
from .data import load_from_file, load_sklearn_dataset
from .quantum.kernel import compute_quantum_kernels
from .models.svm import train_svm_precomputed
from .evaluation.metrics import evaluate
from .plotting import plot_confusion_matrix
from .utils.seed import set_global_seed

def run(cfg: Config, logger):
    set_global_seed(cfg.seed)

    if cfg.dataset.kind.lower() == "file":
        if not cfg.dataset.path:
            raise ValueError("dataset.path is required when dataset.kind='file'")
        bundle = load_from_file(
            path=cfg.dataset.path,
            target_col=cfg.dataset.target_col,
            feature_cols=cfg.dataset.feature_cols,
            n_features=cfg.dataset.n_features,
            test_size=cfg.dataset.test_size,
            scale=cfg.dataset.scale,
            seed=cfg.seed,
            dropna=cfg.dataset.dropna,
            zero_as_nan_cols=cfg.dataset.zero_as_nan_cols,
        )
        target_names = ["0", "1"] if set(np.unique(bundle.y_train)).issubset({0,1}) else None
    elif cfg.dataset.kind.lower() == "sklearn":
        bundle = load_sklearn_dataset(
            name=cfg.dataset.name,
            test_size=cfg.dataset.test_size,
            scale=cfg.dataset.scale,
            n_features=cfg.dataset.n_features,
            seed=cfg.seed,
            class_subset=cfg.dataset.class_subset,
        )
        target_names = bundle.target_names
    else:
        raise ValueError("dataset.kind must be 'file' or 'sklearn'")

    logger.info(f"Dataset kind={cfg.dataset.kind} | X_train={bundle.X_train.shape} X_test={bundle.X_test.shape} | features={bundle.feature_names}")
    logger.info(f"Class distribution train: {np.bincount(bundle.y_train) if bundle.y_train.ndim==1 else 'n/a'}")

    kernels = compute_quantum_kernels(
        X_train=bundle.X_train,
        X_test=bundle.X_test,
        feature_map=cfg.quantum.feature_map,
        reps=cfg.quantum.reps,
        entanglement=cfg.quantum.entanglement,
        shots=cfg.quantum.shots,
        cache_dir=cfg.run.cache_dir,
    )
    logger.info(f"Kernel computed: K_train={kernels.K_train.shape} K_test={kernels.K_test.shape}")

    clf = train_svm_precomputed(kernels.K_train, bundle.y_train, C=cfg.svm.c, probability=cfg.svm.probability)
    y_pred = clf.predict(kernels.K_test)

    result = evaluate(bundle.y_test, y_pred, target_names=target_names)
    logger.info(f"Accuracy: {result.accuracy:.4f}")
    logger.info("\n" + result.report)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{cfg.dataset.kind}_{ts}"
    out_dir = os.path.join(cfg.run.out_dir, run_name)
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump({
            "seed": cfg.seed,
            "dataset": asdict(cfg.dataset),
            "quantum": asdict(cfg.quantum),
            "svm": asdict(cfg.svm),
            "run": asdict(cfg.run),
            "feature_names_used": bundle.feature_names,
        }, f, indent=2, ensure_ascii=False)

    with open(os.path.join(out_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(result.report)

    np.save(os.path.join(out_dir, "confusion_matrix.npy"), result.confusion)

    if cfg.run.plot:
        plot_confusion_matrix(result.confusion, os.path.join(out_dir, "confusion_matrix.png"), class_names=target_names)

    logger.info(f"Saved run to: {out_dir}")
    return {"out_dir": out_dir, "accuracy": result.accuracy}
