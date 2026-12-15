"""Linear CKA (Kornblith, Norouzi, Lee, Hinton, ICML 2019).

For centered activation matrices ``X, Y`` with one row per observation,

    CKA(X, Y) = ||Y^T X||_F^2 / sqrt( ||X^T X||_F^2 ||Y^T Y||_F^2 ).

This is the linear-kernel HSIC CKA. The ``(n - 1)^2`` factors cancel. It is
invariant to orthogonal mixing and to a positive rescaling of either matrix,
and therefore to a permutation of neurons. No weight matching is required.
"""

from __future__ import annotations

import numpy as np


def _center(features: np.ndarray) -> np.ndarray:
    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"activations must be (observations, neurons), got {values.shape}")
    return values - values.mean(axis=0, keepdims=True)


def linear_cka(left: np.ndarray, right: np.ndarray) -> float:
    x_centered = _center(left)
    y_centered = _center(right)
    if x_centered.shape[0] != y_centered.shape[0]:
        raise ValueError("CKA requires the same observations for both networks")
    cross = x_centered.T @ y_centered
    left_gram = x_centered.T @ x_centered
    right_gram = y_centered.T @ y_centered
    numerator = float(np.sum(cross * cross))
    denominator = np.sqrt(float(np.sum(left_gram * left_gram)) * float(np.sum(right_gram * right_gram)))
    if denominator == 0.0:
        return float("nan")
    return numerator / denominator


def linear_cka_layers(left: dict[str, np.ndarray], right: dict[str, np.ndarray]) -> dict[str, float]:
    shared = [name for name in left if name in right]
    return {name: linear_cka(left[name], right[name]) for name in shared}
