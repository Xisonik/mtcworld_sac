"""Permutation weight matching for the SAC actor.

The coordinate descent is the Git Re-Basin procedure: for each hidden width,
build the sum of cross-covariance matrices of the tensors that touch that
width, solve a linear assignment, and repeat. ``scipy.optimize.linear_sum_assignment``
is the solver. Matching runs in float64 on the host. A permutation is an index
list, so applying it to the float32 checkpoint does not requantize the weights.

Restarts only change the initial permutation of coordinate descent. They
optimize the same objective. Positive scale canonicalization is a separate
exact symmetry and is not inside this objective.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from geometry.actor_params import AXES_TO_PERM, PERM_TO_AXES, check_actor_keys

_LEAKY_LAYERS = (
    ("MLP_0/Dense_1/kernel", "MLP_0/Dense_1/bias", ("MLP_0/Dense_2/kernel",)),
    ("MLP_0/Dense_2/kernel", "MLP_0/Dense_2/bias", ("MLP_0/Dense_3/kernel",)),
    ("MLP_0/Dense_3/kernel", "MLP_0/Dense_3/bias", ("Dense_0/kernel", "Dense_1/kernel")),
)


def _as_f64(tensors: dict) -> dict[str, np.ndarray]:
    check_actor_keys(tensors)
    return {key: np.asarray(tensors[key], dtype=np.float64) for key in AXES_TO_PERM}


def get_permuted_param(key: str, params: dict, perm: dict, except_axis: int | None = None) -> np.ndarray:
    weight = np.array(params[key], copy=True)
    for axis, name in enumerate(AXES_TO_PERM[key]):
        if name is None or axis == except_axis:
            continue
        weight = np.take(weight, perm[name], axis=axis)
    return weight


def apply_permutation(params: dict, perm: dict) -> dict[str, np.ndarray]:
    """Reorder hidden units. Values are copied; dtypes are unchanged."""
    check_actor_keys(params)
    out = {}
    for key, axes in AXES_TO_PERM.items():
        weight = np.array(params[key], copy=True)
        for axis, name in enumerate(axes):
            if name is not None:
                weight = np.take(weight, np.asarray(perm[name]), axis=axis)
        out[key] = weight
    return out


def invert_permutation(perm: dict) -> dict[str, np.ndarray]:
    inverse = {}
    for name, order in perm.items():
        order = np.asarray(order)
        recovered = np.empty_like(order)
        recovered[order] = np.arange(order.shape[0])
        inverse[name] = recovered
    return inverse


def identity_permutation(params: dict) -> dict[str, np.ndarray]:
    perm = {}
    for name, axes in PERM_TO_AXES.items():
        key, axis = axes[0]
        perm[name] = np.arange(params[key].shape[axis])
    return perm


def random_permutation(params: dict, rng: np.random.Generator) -> dict[str, np.ndarray]:
    perm = {}
    for name, axes in PERM_TO_AXES.items():
        key, axis = axes[0]
        perm[name] = rng.permutation(params[key].shape[axis])
    return perm


def _assignment_objective(params_a: dict, params_b: dict, perm: dict) -> float:
    aligned = apply_permutation(params_b, perm)
    total = 0.0
    for key in AXES_TO_PERM:
        total += float(np.vdot(params_a[key], aligned[key]))
    return total


def weight_matching(
    params_a: dict,
    params_b: dict,
    *,
    max_iter: int = 100,
    seed: int = 0,
    init_perm: dict | None = None,
) -> dict[str, np.ndarray]:
    """Permute ``params_b`` toward ``params_a``. Returns the permutation of ``b``."""
    params_a = _as_f64(params_a)
    params_b = _as_f64(params_b)
    perm_sizes = {}
    for name, axes in PERM_TO_AXES.items():
        key, axis = axes[0]
        width_a = params_a[key].shape[axis]
        width_b = params_b[key].shape[axis]
        if width_a != width_b:
            raise ValueError(f"{name} widths differ: {width_a} vs {width_b}")
        perm_sizes[name] = width_a

    rng = np.random.default_rng(seed)
    if init_perm is None:
        perm = {name: np.arange(width) for name, width in perm_sizes.items()}
    else:
        perm = {name: np.asarray(init_perm[name], dtype=np.int64).copy() for name in perm_sizes}
    names = list(perm)
    for _iteration in range(max_iter):
        progress = False
        for index in rng.permutation(len(names)):
            name = names[int(index)]
            width = perm_sizes[name]
            cost = np.zeros((width, width), dtype=np.float64)
            for key, axis in PERM_TO_AXES[name]:
                left = np.moveaxis(params_a[key], axis, 0).reshape(width, -1)
                right = get_permuted_param(key, params_b, perm, except_axis=axis)
                right = np.moveaxis(right, axis, 0).reshape(width, -1)
                cost += left @ right.T
            rows, cols = linear_sum_assignment(cost, maximize=True)
            if not np.array_equal(rows, np.arange(width)):
                raise RuntimeError("linear_sum_assignment did not return identity rows")
            previous = float(np.sum(cost[np.arange(width), perm[name]]))
            updated = float(np.sum(cost[np.arange(width), cols]))
            if updated > previous + 1e-8:
                progress = True
            perm[name] = cols.astype(np.int64)
        if not progress:
            break
    return perm


def weight_matching_restarts(
    params_a: dict,
    params_b: dict,
    *,
    max_iter: int = 100,
    seed: int = 0,
    restarts: int = 1,
) -> dict[str, np.ndarray]:
    """Keep the coordinate-descent solution with the largest Frobenius inner product."""
    if restarts < 1:
        raise ValueError("restarts must be positive")
    params_a_f = _as_f64(params_a)
    params_b_f = _as_f64(params_b)
    rng = np.random.default_rng(seed)
    best_perm = None
    best_score = -np.inf
    for restart in range(restarts):
        init = None if restart == 0 else random_permutation(params_b_f, rng)
        perm = weight_matching(
            params_a_f,
            params_b_f,
            max_iter=max_iter,
            seed=seed + restart,
            init_perm=init,
        )
        score = _assignment_objective(params_a_f, params_b_f, perm)
        if score > best_score:
            best_score = score
            best_perm = perm
    return best_perm


def canonicalize_leaky_scales(params: dict, eps: float = 1e-8) -> dict[str, np.ndarray]:
    """Push each leaky-ReLU unit's incoming column norm onto the next layer.

    The map is an exact positive scale symmetry of leaky ReLU. Layer 0 is left
    alone. This is not part of weight matching.
    """
    out = {key: np.array(value, dtype=np.float64, copy=True) for key, value in _as_f64(params).items()}
    for kernel_key, bias_key, next_keys in _LEAKY_LAYERS:
        kernel = out[kernel_key]
        bias = out[bias_key]
        for unit in range(kernel.shape[1]):
            scale = np.linalg.norm(kernel[:, unit])
            if scale < eps:
                continue
            kernel[:, unit] /= scale
            bias[unit] /= scale
            for next_key in next_keys:
                out[next_key][unit, :] *= scale
        out[kernel_key] = kernel
        out[bias_key] = bias
    source_dtype = np.asarray(next(iter(params.values()))).dtype
    return {key: out[key].astype(source_dtype) for key in AXES_TO_PERM}


def lerp(params_a: dict, params_b: dict, alpha: float) -> dict[str, np.ndarray]:
    check_actor_keys(params_a)
    check_actor_keys(params_b)
    weight = float(alpha)
    return {
        key: (1.0 - weight) * np.asarray(params_a[key]) + weight * np.asarray(params_b[key])
        for key in AXES_TO_PERM
    }
