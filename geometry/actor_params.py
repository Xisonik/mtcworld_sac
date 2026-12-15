"""Flat view of the single-head SAC actor and its exact permutation symmetry.

Flax names the compact modules ``MLP_0/Dense_0`` ... ``Dense_3``, then
``LayerNorm_0`` on the first block, then two head matrices ``Dense_0`` (mean)
and ``Dense_1`` (log std). Action axes are not permuted: they are the four
Sawyer commands, in a fixed order.

``P0`` is the width axis after LayerNorm and tanh. ``P1``–``P3`` are the three
leaky-ReLU widths. ``P3`` is shared by both heads, because both read the same
last hidden vector.

Positive scale symmetry exists only through leaky ReLU (``leaky(c x) = c leaky(x)``
for ``c > 0``). tanh and the shared LayerNorm statistics do not give a per-neuron
scale symmetry on ``P0``, so scale canonicalization never touches that layer.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from flax import traverse_util

from cw_sac.agent import ACTION_DIM, LOG_STD_MAX, LOG_STD_MIN, OBS_BODY

HIDDEN = 256
LEAKY_SLOPE = 0.2
LAYERNORM_EPS = 1e-3

# axes_to_perm[tensor] = tuple, one entry per axis. None is not a hidden axis.
AXES_TO_PERM: dict[str, tuple] = {
    "MLP_0/Dense_0/kernel": (None, "P0"),
    "MLP_0/Dense_0/bias": ("P0",),
    "MLP_0/LayerNorm_0/scale": ("P0",),
    "MLP_0/LayerNorm_0/bias": ("P0",),
    "MLP_0/Dense_1/kernel": ("P0", "P1"),
    "MLP_0/Dense_1/bias": ("P1",),
    "MLP_0/Dense_2/kernel": ("P1", "P2"),
    "MLP_0/Dense_2/bias": ("P2",),
    "MLP_0/Dense_3/kernel": ("P2", "P3"),
    "MLP_0/Dense_3/bias": ("P3",),
    "Dense_0/kernel": ("P3", None),
    "Dense_0/bias": (None,),
    "Dense_1/kernel": ("P3", None),
    "Dense_1/bias": (None,),
}

PERM_TO_AXES: dict[str, list[tuple[str, int]]] = defaultdict(list)
for _key, _axes in AXES_TO_PERM.items():
    for _axis, _name in enumerate(_axes):
        if _name is not None:
            PERM_TO_AXES[_name].append((_key, _axis))
PERM_TO_AXES = dict(PERM_TO_AXES)

LAYER_GROUPS: dict[str, tuple[str, ...]] = {
    "dense0_ln": (
        "MLP_0/Dense_0/kernel",
        "MLP_0/Dense_0/bias",
        "MLP_0/LayerNorm_0/scale",
        "MLP_0/LayerNorm_0/bias",
    ),
    "dense1": ("MLP_0/Dense_1/kernel", "MLP_0/Dense_1/bias"),
    "dense2": ("MLP_0/Dense_2/kernel", "MLP_0/Dense_2/bias"),
    "dense3": ("MLP_0/Dense_3/kernel", "MLP_0/Dense_3/bias"),
    "heads": ("Dense_0/kernel", "Dense_0/bias", "Dense_1/kernel", "Dense_1/bias"),
}

ACTIVATION_LAYERS = ("ln_tanh", "leaky_1", "leaky_2", "leaky_3")

ARCHITECTURE = {
    "module": "cw_sac.agent.Actor",
    "num_heads": 1,
    "obs_body": OBS_BODY,
    "action_dim": ACTION_DIM,
    "hidden_widths": [HIDDEN, HIDDEN, HIDDEN, HIDDEN],
    "layer0": f"Dense + LayerNorm(eps={LAYERNORM_EPS}) + tanh",
    "layers_1_to_3": f"Dense + leaky_relu(negative_slope={LEAKY_SLOPE})",
    "kernel_init": "glorot_uniform",
    "bias_init": "zeros",
    "layernorm_scale_init": "ones",
    "observation_normalization": None,
    "distribution": {
        "family": "diagonal_gaussian_tanh_squashed",
        "deterministic_action": "tanh(mu)",
        "log_std_clip": [LOG_STD_MIN, LOG_STD_MAX],
        "heads": {"mu": "Dense_0", "log_std": "Dense_1"},
        "note": (
            "tanh is a shared diffeomorphism from R to (-1, 1), so the KL "
            "between two squashed policies equals the KL between their "
            "pre-squash diagonal Gaussians. The clip is part of the network "
            "output and is applied before that KL is computed."
        ),
    },
}


def check_actor_keys(tensors: dict) -> None:
    missing = [key for key in AXES_TO_PERM if key not in tensors]
    extra = [key for key in tensors if key not in AXES_TO_PERM]
    if missing or extra:
        raise ValueError(f"actor tensors do not match the permutation spec: missing={missing} extra={extra}")


def tensors_from_variables(variables) -> dict[str, np.ndarray]:
    flat = traverse_util.flatten_dict(variables, sep="/")
    tensors = {}
    for key, value in flat.items():
        name = key[len("params/"):] if key.startswith("params/") else key
        tensors[name] = np.asarray(value)
    check_actor_keys(tensors)
    return tensors


def variables_from_tensors(tensors: dict[str, np.ndarray]) -> dict:
    import jax.numpy as jnp

    check_actor_keys(tensors)
    nested: dict = {}
    for key, value in tensors.items():
        node = nested
        parts = key.split("/")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = jnp.asarray(value)
    return {"params": nested}


def flat_vector(tensors: dict[str, np.ndarray], keys: tuple[str, ...] | list[str] | None = None) -> np.ndarray:
    chosen = list(AXES_TO_PERM) if keys is None else list(keys)
    return np.concatenate([np.asarray(tensors[key], dtype=np.float64).ravel() for key in chosen])


def normalized_l2(left: np.ndarray, right: np.ndarray) -> float:
    denom = np.linalg.norm(left) + np.linalg.norm(right)
    if denom == 0.0:
        return 0.0
    return float(np.linalg.norm(left - right) / denom)


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    denom = np.linalg.norm(left) * np.linalg.norm(right)
    if denom == 0.0:
        return float("nan")
    return float(np.dot(left, right) / denom)


def layer_distances(left: dict[str, np.ndarray], right: dict[str, np.ndarray]) -> dict[str, float]:
    distances = {"all": normalized_l2(flat_vector(left), flat_vector(right))}
    for name, keys in LAYER_GROUPS.items():
        distances[name] = normalized_l2(flat_vector(left, keys), flat_vector(right, keys))
    return distances
