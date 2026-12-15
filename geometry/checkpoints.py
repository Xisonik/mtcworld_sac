"""Load and save the single-head actor checkpoint used by the analysis."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
from flax.serialization import from_bytes, to_bytes

from cw_sac.agent import OBS_BODY, Actor

from geometry.actor_params import tensors_from_variables, variables_from_tensors


def actor_template():
    return Actor(num_heads=1).init(
        jax.random.PRNGKey(0),
        jnp.zeros((1, OBS_BODY + 1), dtype=jnp.float32),
    )


def save_actor(path: Path, variables) -> None:
    path.write_bytes(to_bytes(variables))


def load_actor(path: Path):
    return from_bytes(actor_template(), Path(path).read_bytes())


def load_actor_tensors(path: Path):
    return tensors_from_variables(load_actor(path))


def actor_variables(tensors: dict):
    return variables_from_tensors(tensors)
