from __future__ import annotations
import os, hashlib
from dataclasses import dataclass
from typing import Optional
import numpy as np

from qiskit_aer import Aer
from qiskit.primitives import Sampler, StatevectorSampler
from qiskit_machine_learning.kernels import FidelityQuantumKernel

from .feature_maps import build_feature_map

@dataclass
class QuantumKernelResult:
    K_train: np.ndarray
    K_test: np.ndarray

def _hash_array(x: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(x).view(np.uint8))
    return h.hexdigest()[:16]

def compute_quantum_kernels(
    X_train: np.ndarray,
    X_test: np.ndarray,
    feature_map: str,
    reps: int,
    entanglement: str,
    shots: Optional[int],
    cache_dir: Optional[str] = None,
) -> QuantumKernelResult:
    """Compute train-train and test-train kernels via FidelityQuantumKernel."""
    feature_dim = X_train.shape[1]
    fmap = build_feature_map(feature_map, feature_dim, reps, entanglement)

    if shots is None:
        sampler = StatevectorSampler()
        qkernel = FidelityQuantumKernel(feature_map=fmap, sampler=sampler)
    else:
        backend = Aer.get_backend("aer_simulator")
        sampler = Sampler(backend=backend, options={"shots": int(shots)})
        qkernel = FidelityQuantumKernel(feature_map=fmap, sampler=sampler)

    Ktr_path = Kte_path = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        key = f"{feature_map}_{reps}_{entanglement}_shots{shots}_{_hash_array(X_train)}_{_hash_array(X_test)}"
        Ktr_path = os.path.join(cache_dir, f"Ktrain_{key}.npy")
        Kte_path = os.path.join(cache_dir, f"Ktest_{key}.npy")
        if os.path.exists(Ktr_path) and os.path.exists(Kte_path):
            return QuantumKernelResult(np.load(Ktr_path), np.load(Kte_path))

    K_train = qkernel.evaluate(x_vec=X_train)
    K_test = qkernel.evaluate(x_vec=X_test, y_vec=X_train)

    if Ktr_path and Kte_path:
        np.save(Ktr_path, K_train)
        np.save(Kte_path, K_test)

    return QuantumKernelResult(K_train=K_train, K_test=K_test)
