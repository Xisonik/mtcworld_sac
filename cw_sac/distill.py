"""Offline Reset-Distill step for the multi-head SAC actor.

The online experts are ordinary single-task SAC runs. This module only
updates the shared actor that is kept across tasks. Critics are not used.

The distillation term is KL(teacher || student) on the current expert's
observations. The regularizer is KL(student || stored expert) on a mixed
batch of previous tasks, which is the MetaWorld setting in Reset-Distill
(one batch, not a sum of per-task losses). Both KLs are between the diagonal
Gaussians before tanh. Garage's policy returns tanh of the mean together
with the pre-tanh std; the written KL is for the Gaussian the actor samples,
so the targets here are that Gaussian.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax

from cw_sac.agent import ACTION_DIM, OBS_BODY


class ExpertMemory(NamedTuple):
    obs: jax.Array
    mu: jax.Array
    log_std: jax.Array
    task: jax.Array
    size: jax.Array


def kl_diag_gaussian(mu1, log_std1, mu2, log_std2) -> jax.Array:
    """Mean KL(N1 || N2) over the batch. Summed over action dimensions."""
    log_var_ratio = 2.0 * (log_std1 - log_std2)
    per_dim = jnp.exp(log_var_ratio) + (mu1 - mu2) ** 2 * jnp.exp(-2.0 * log_std2) - 1.0 - log_var_ratio
    return 0.5 * jnp.mean(jnp.sum(per_dim, axis=-1))


def obs_with_task(obs: jax.Array, task, num_tasks: int) -> jax.Array:
    """Append a one-hot. ``task`` is a scalar or one index per row."""
    if jnp.ndim(task) == 0:
        eye = jax.nn.one_hot(task, num_tasks, dtype=obs.dtype)
        eye = jnp.broadcast_to(eye, (obs.shape[0], num_tasks))
    else:
        eye = jax.nn.one_hot(task, num_tasks, dtype=obs.dtype)
    return jnp.concatenate([obs, eye], axis=-1)


def copy_trunk_and_head0(student, expert, num_heads: int):
    """Copy the shared MLP and the expert's only head into head 0.

    Output kernels are laid out as ``(action, head)`` in the flattened dense
    vector, so head 0 sits on strides of ``num_heads``. Other heads stay at
    their initialization. The MLP does not read the one-hot.
    """

    def one(path, student_leaf, expert_leaf):
        keys = tuple(getattr(key, "key", None) for key in path)
        if "MLP_0" in keys:
            return jnp.array(expert_leaf)
        if keys[-1] in ("kernel", "bias"):
            features = int(expert_leaf.shape[-1])
            if int(student_leaf.shape[-1]) != features * num_heads:
                raise ValueError(
                    f"{keys}: student {student_leaf.shape} does not match "
                    f"expert {expert_leaf.shape} with {num_heads} heads"
                )
            slots = jnp.arange(features) * num_heads
            if student_leaf.ndim == 1:
                return student_leaf.at[slots].set(expert_leaf)
            return student_leaf.at[:, slots].set(expert_leaf)
        return student_leaf

    return jax.tree_util.tree_map_with_path(one, student, expert)


def precompute_gaussian(actor, params, obs: jax.Array, chunk: int = 4096):
    """(mu, log_std) of a one-head actor on ``obs``. Chunked so the forward fits."""
    obs = jnp.asarray(obs)

    @jax.jit
    def apply_chunk(actor_params, batch):
        return actor.apply(actor_params, obs_with_task(batch, jnp.int32(0), 1))

    mus = []
    log_stds = []
    count = int(obs.shape[0])
    for start in range(0, count, chunk):
        mu, log_std = apply_chunk(params, obs[start : start + chunk])
        mus.append(mu)
        log_stds.append(log_std)
    return jnp.concatenate(mus, axis=0), jnp.concatenate(log_stds, axis=0)


def empty_memory(slots: int, obs_dim: int = OBS_BODY, action_dim: int = ACTION_DIM) -> ExpertMemory:
    return ExpertMemory(
        obs=jnp.zeros((slots, obs_dim), dtype=jnp.float32),
        mu=jnp.zeros((slots, action_dim), dtype=jnp.float32),
        log_std=jnp.zeros((slots, action_dim), dtype=jnp.float32),
        task=jnp.zeros((slots,), dtype=jnp.int32),
        size=jnp.int32(0),
    )


def append_expert(memory: ExpertMemory, obs, mu, log_std, task_idx: int) -> ExpertMemory:
    """Append rows that already belong to one task. ``obs`` is the 39-dim body."""
    count = int(obs.shape[0])
    start = int(np_size(memory.size))
    slots = jnp.arange(start, start + count, dtype=jnp.int32)
    return ExpertMemory(
        obs=memory.obs.at[slots].set(jnp.asarray(obs)),
        mu=memory.mu.at[slots].set(jnp.asarray(mu)),
        log_std=memory.log_std.at[slots].set(jnp.asarray(log_std)),
        task=memory.task.at[slots].set(jnp.full((count,), task_idx, dtype=jnp.int32)),
        size=jnp.int32(start + count),
    )


def np_size(value) -> int:
    return int(jax.device_get(value))


def make_distill_epoch(actor, tx, batch_size: int, num_tasks: int, coef: float):
    """One shuffled pass over the teacher observations, plus a BC batch each step."""

    def distribution(params, obs, task):
        return actor.apply(params, obs_with_task(obs, task, num_tasks))

    @jax.jit
    def run(params, opt_state, obs, mu, log_std, memory, rng, task_idx):
        rng, perm_rng = jax.random.split(rng)
        count = obs.shape[0]
        full = (count // batch_size) * batch_size
        perm = jax.random.permutation(perm_rng, count)[:full].reshape((-1, batch_size))

        def body(carry, index):
            params, opt_state, rng, sum_distill, sum_bc, steps = carry
            rng, bc_rng = jax.random.split(rng)
            previous = jax.random.randint(bc_rng, (batch_size,), 0, memory.size)

            def loss_fn(actor_params):
                student_mu, student_log_std = distribution(actor_params, obs[index], task_idx)
                distill = kl_diag_gaussian(mu[index], log_std[index], student_mu, student_log_std)
                bc_mu, bc_log_std = distribution(
                    actor_params, memory.obs[previous], memory.task[previous]
                )
                bc = kl_diag_gaussian(bc_mu, bc_log_std, memory.mu[previous], memory.log_std[previous])
                return distill + jnp.float32(coef) * bc, (distill, bc)

            grads, (distill, bc) = jax.grad(loss_fn, has_aux=True)(params)
            updates, opt_state = tx.update(grads, opt_state, params)
            params = optax.apply_updates(params, updates)
            return (params, opt_state, rng, sum_distill + distill, sum_bc + bc, steps + 1), None

        zeros = jnp.float32(0)
        (params, opt_state, rng, sum_distill, sum_bc, steps), _ = jax.lax.scan(
            body,
            (params, opt_state, rng, zeros, zeros, zeros),
            perm,
        )
        metrics = {"distill_kl": sum_distill / steps, "bc_kl": sum_bc / steps}
        return params, opt_state, rng, metrics

    return run
