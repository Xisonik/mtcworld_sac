"""On-device ring buffer. Sampling never reads past ``size``."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from cw_sac.agent import ACTION_DIM


def empty(max_size: int, obs_dim: int) -> dict:
    return {
        "obs": jnp.zeros((max_size, obs_dim), dtype=jnp.float32),
        "action": jnp.zeros((max_size, ACTION_DIM), dtype=jnp.float32),
        "next_obs": jnp.zeros((max_size, obs_dim), dtype=jnp.float32),
        "reward": jnp.zeros((max_size, 1), dtype=jnp.float32),
        "done": jnp.zeros((max_size, 1), dtype=jnp.float32),
        "ptr": jnp.array(0, dtype=jnp.int32),
        "size": jnp.array(0, dtype=jnp.int32),
        "max_size": jnp.array(max_size, dtype=jnp.int32),
    }


def reset(buf: dict) -> dict:
    return {**buf, "ptr": jnp.array(0, dtype=jnp.int32), "size": jnp.array(0, dtype=jnp.int32)}


@partial(jax.jit, donate_argnums=(0,))
def insert(buf: dict, transitions: dict) -> dict:
    """Insert a time-major batch ``(steps, envs, ...)`` into the existing buffer."""
    obs = transitions["obs"].reshape(-1, transitions["obs"].shape[-1])
    n = obs.shape[0]
    action = transitions["action"].reshape(n, -1)
    next_obs = transitions["next_obs"].reshape(n, -1)
    reward = transitions["reward"].reshape(n, 1)
    done = transitions["done"].reshape(n, 1)
    idx = (buf["ptr"] + jnp.arange(n)) % buf["max_size"]
    return {
        "obs": buf["obs"].at[idx].set(obs),
        "action": buf["action"].at[idx].set(action),
        "next_obs": buf["next_obs"].at[idx].set(next_obs),
        "reward": buf["reward"].at[idx].set(reward),
        "done": buf["done"].at[idx].set(done),
        "ptr": (buf["ptr"] + n) % buf["max_size"],
        "size": jnp.minimum(buf["size"] + n, buf["max_size"]),
        "max_size": buf["max_size"],
    }


def sample(buf: dict, rng: jax.Array, batch_size: int) -> dict:
    idx = jax.random.randint(rng, (batch_size,), 0, buf["size"])
    return {
        "obs": buf["obs"][idx],
        "action": buf["action"][idx],
        "next_obs": buf["next_obs"][idx],
        "reward": buf["reward"][idx, 0],
        "done": buf["done"][idx, 0],
    }
