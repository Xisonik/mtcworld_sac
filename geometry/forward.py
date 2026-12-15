"""Actor forward that also returns post-activations.

The arithmetic follows ``cw_sac.agent.Actor`` for ``num_heads=1``: the one-hot
has length 1 and does not enter the MLP. ``checks.py`` compares this forward
with ``Actor.apply`` and fails if LayerNorm or the squashed head drifts.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from cw_sac.agent import LOG_STD_MAX, LOG_STD_MIN, OBS_BODY, Actor

from geometry.actor_params import ACTIVATION_LAYERS, LAYERNORM_EPS, LEAKY_SLOPE


def layernorm(hidden: jax.Array, scale: jax.Array, bias: jax.Array) -> jax.Array:
    """Flax LayerNorm with the fast variance and epsilon 1e-3."""
    values = hidden.astype(jnp.float32)
    mean = jnp.mean(values, axis=-1, keepdims=True)
    second = jnp.mean(jnp.square(values), axis=-1, keepdims=True)
    variance = jnp.maximum(0.0, second - jnp.square(mean))
    normalized = (values - mean) * jax.lax.rsqrt(variance + LAYERNORM_EPS)
    return normalized * scale + bias


def forward_actor(tensors: dict, obs_body: jax.Array) -> tuple[jax.Array, jax.Array, dict[str, jax.Array]]:
    """Return ``mu``, clipped ``log_std``, and post-activations of the four blocks.

    ``obs_body`` is ``(batch, 39)``. The returned activations are what the next
    layer reads.
    """
    if obs_body.shape[-1] != OBS_BODY:
        raise ValueError(f"expected {OBS_BODY} observation features, got {obs_body.shape[-1]}")
    hidden = obs_body @ tensors["MLP_0/Dense_0/kernel"] + tensors["MLP_0/Dense_0/bias"]
    hidden = layernorm(hidden, tensors["MLP_0/LayerNorm_0/scale"], tensors["MLP_0/LayerNorm_0/bias"])
    blocks = [jnp.tanh(hidden)]
    hidden = blocks[0]
    for index in (1, 2, 3):
        hidden = hidden @ tensors[f"MLP_0/Dense_{index}/kernel"] + tensors[f"MLP_0/Dense_{index}/bias"]
        hidden = jax.nn.leaky_relu(hidden, negative_slope=LEAKY_SLOPE)
        blocks.append(hidden)
    mu = hidden @ tensors["Dense_0/kernel"] + tensors["Dense_0/bias"]
    log_std = hidden @ tensors["Dense_1/kernel"] + tensors["Dense_1/bias"]
    log_std = jnp.clip(log_std, LOG_STD_MIN, LOG_STD_MAX)
    activations = {name: value for name, value in zip(ACTIVATION_LAYERS, blocks)}
    return mu, log_std, activations


def apply_actor(variables, obs_body: jax.Array) -> tuple[jax.Array, jax.Array]:
    """``Actor.apply`` on the 39-dim body, with the single-task one-hot appended."""
    ones = jnp.ones((obs_body.shape[0], 1), dtype=obs_body.dtype)
    return Actor(num_heads=1).apply(variables, jnp.concatenate([obs_body, ones], axis=-1))


def distribution_on_probe(tensors: dict, obs_body: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    import numpy as np

    jax_tensors = {key: jnp.asarray(value) for key, value in tensors.items()}
    mu, log_std, activations = forward_actor(jax_tensors, jnp.asarray(obs_body, dtype=jnp.float32))
    mu, log_std, activations = jax.device_get((mu, log_std, activations))
    return (
        np.asarray(mu),
        np.asarray(log_std),
        {name: np.asarray(activations[name]) for name in ACTIVATION_LAYERS},
    )
