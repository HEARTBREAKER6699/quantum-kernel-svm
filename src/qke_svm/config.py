from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Optional
import yaml

@dataclass
class DatasetConfig:
    kind: str = "file"  # file | sklearn

    # file dataset
    path: Optional[str] = None
    target_col: str = "Outcome"
    feature_cols: Optional[list[str]] = None
    dropna: bool = True
    zero_as_nan_cols: Optional[list[str]] = None

    # sklearn dataset
    name: str = "breast_cancer"
    class_subset: Optional[list[int]] = None

    # common
    test_size: float = 0.2
    scale: bool = True
    n_features: int = 4

@dataclass
class QuantumConfig:
    feature_map: str = "zz"
    reps: int = 2
    entanglement: str = "linear"
    shots: Optional[int] = 1024
    backend: str = "aer"
    method: str = "fidelity"

@dataclass
class SVMConfig:
    c: float = 1.0
    gamma: Any = "scale"
    probability: bool = False

@dataclass
class RunConfig:
    cache_dir: str = "outputs/cache"
    out_dir: str = "outputs/runs"
    plot: bool = True

@dataclass
class Config:
    seed: int = 42
    dataset: DatasetConfig = DatasetConfig()
    quantum: QuantumConfig = QuantumConfig()
    svm: SVMConfig = SVMConfig()
    run: RunConfig = RunConfig()

def load_config(path: str) -> Config:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    cfg = Config()

    if "seed" in raw: cfg.seed = int(raw["seed"])
    if "dataset" in raw and isinstance(raw["dataset"], dict):
        for k, v in raw["dataset"].items():
            setattr(cfg.dataset, k, v)
    if "quantum" in raw and isinstance(raw["quantum"], dict):
        for k, v in raw["quantum"].items():
            setattr(cfg.quantum, k, v)
    if "svm" in raw and isinstance(raw["svm"], dict):
        for k, v in raw["svm"].items():
            setattr(cfg.svm, k, v)
    if "run" in raw and isinstance(raw["run"], dict):
        for k, v in raw["run"].items():
            setattr(cfg.run, k, v)

    # normalize
    cfg.dataset.kind = str(cfg.dataset.kind)
    cfg.dataset.test_size = float(cfg.dataset.test_size)
    cfg.dataset.scale = bool(cfg.dataset.scale)
    cfg.dataset.n_features = int(cfg.dataset.n_features)
    cfg.dataset.dropna = bool(cfg.dataset.dropna)
    if cfg.dataset.zero_as_nan_cols is None:
        cfg.dataset.zero_as_nan_cols = []
    if cfg.dataset.feature_cols is not None:
        cfg.dataset.feature_cols = list(cfg.dataset.feature_cols)

    cfg.quantum.reps = int(cfg.quantum.reps)
    cfg.svm.c = float(cfg.svm.c)
    cfg.run.plot = bool(cfg.run.plot)

    return cfg
