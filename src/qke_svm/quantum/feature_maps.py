from __future__ import annotations
from qiskit.circuit.library import ZZFeatureMap, ZFeatureMap, PauliFeatureMap

def build_feature_map(kind: str, feature_dim: int, reps: int, entanglement: str):
    kind = kind.lower()
    if kind == "zz":
        return ZZFeatureMap(feature_dimension=feature_dim, reps=reps, entanglement=entanglement)
    if kind == "z":
        return ZFeatureMap(feature_dimension=feature_dim, reps=reps)
    if kind == "pauli":
        return PauliFeatureMap(feature_dimension=feature_dim, reps=reps, entanglement=entanglement)
    raise ValueError("feature_map must be one of: zz, z, pauli")
