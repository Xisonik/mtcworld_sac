"""PackNet on top of the JAX SAC trainer.

The mask, prune and inference view follow continualworld.methods.packnet.PackNet_SAC.
Heads are not packed. Biases and LayerNorm freeze after task 0. Only kernels are pruned.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax

from cw_sac import buffer as replay
from cw_sac.agent import Params, SAC


class PackState(NamedTuple):
    actor_owner: dict
    critic1_owner: dict | None
    critic2_owner: dict | None
    freeze: jax.Array


def _path_keys(path) -> tuple:
    return tuple(getattr(key, "key", None) for key in path)


def _is_core(path) -> bool:
    return "MLP_0" in _path_keys(path)


def _is_core_kernel(path) -> bool:
    keys = _path_keys(path)
    return "MLP_0" in keys and keys[-1] == "kernel"


def _zeros_like_int(tree):
    return jax.tree.map(lambda leaf: jnp.zeros(leaf.shape, dtype=jnp.int32), tree)


def _prune_kernel(value, owner, prune_perc, seq_idx):
    """Drop the smallest ``prune_perc`` fraction of weights owned by ``seq_idx``.

    Matches Continual World: sort the owned absolute values, take the truncated
    index ``int(float32(count) * perc)``, and keep a weight when it is strictly
    larger than that threshold or owned by another task. Freed slots go to the
    next task and are set to zero.
    """
    owned = owner == seq_idx
    n_owned = jnp.sum(owned)
    absolute = jnp.abs(value)
    ordered = jnp.sort(jnp.where(owned, absolute, jnp.inf).reshape(-1))
    index = jnp.astype(
        jnp.astype(n_owned, jnp.float32) * jnp.asarray(prune_perc, dtype=jnp.float32),
        jnp.int32,
    )
    index = jnp.minimum(index, jnp.maximum(n_owned, jnp.int32(1)) - jnp.int32(1))
    index = jnp.minimum(index, jnp.int32(ordered.shape[0] - 1))
    threshold = ordered[index]
    keep = (absolute > threshold) | ~owned
    keep = jnp.where(n_owned > 0, keep, True)
    new_value = jnp.where(keep, value, jnp.zeros_like(value))
    new_owner = jnp.where(keep, owner, jnp.astype(seq_idx + 1, owner.dtype))
    return new_value, new_owner


def _prune_tree(values, owner, prune_perc, seq_idx):
    leaves, treedef = jax.tree_util.tree_flatten(values)
    owner_leaves, owner_def = jax.tree_util.tree_flatten(owner)
    paths = [path for path, _leaf in jax.tree_util.tree_leaves_with_path(values)]
    new_leaves = []
    new_owners = []
    for path, leaf, owned in zip(paths, leaves, owner_leaves):
        if _is_core_kernel(path):
            leaf, owned = _prune_kernel(leaf, owned, prune_perc, seq_idx)
        new_leaves.append(leaf)
        new_owners.append(owned)
    return treedef.unflatten(new_leaves), owner_def.unflatten(new_owners)


def _zeros_like(value):
    return jnp.zeros_like(value)


def _mask_grads(grads, owner, freeze, task_idx):
    """Keep gradients only on the current task's kernels.

    ``where`` rather than a multiply: ``0 * nan`` and ``0 * inf`` are nan, so a
    multiply writes that nan into frozen weights.
    """

    def one(path, grad, owned):
        if _is_core_kernel(path):
            return jnp.where(owned == task_idx, grad, _zeros_like(grad))
        if _is_core(path):
            return jnp.where(freeze, _zeros_like(grad), grad)
        return grad

    return jax.tree_util.tree_map_with_path(one, grads, owner)


def _finite(tree):
    """Drop non-finite entries before the norm. Otherwise one inf makes the scale nan and poisons every parameter."""
    return jax.tree.map(lambda grad: jnp.where(jnp.isfinite(grad), grad, _zeros_like(grad)), tree)


def _scale_by_global_norm(trees, max_norm: float):
    finite = [_finite(tree) for tree in trees]
    limit = jnp.float32(max_norm)
    norm = optax.global_norm(finite if len(finite) > 1 else finite[0])
    scale = jnp.where(norm < limit, jnp.float32(1.0), limit / (norm + jnp.float32(1e-6)))
    return [jax.tree.map(lambda grad: grad * scale, tree) for tree in finite]


def _clip(tree, max_norm: float):
    return _scale_by_global_norm((tree,), max_norm)[0]


def _clip_pair(first, second, max_norm: float):
    return tuple(_scale_by_global_norm((first, second), max_norm))


@jax.jit
def view_actor(actor, owner, seq_idx):
    """Zero core kernels whose owner is a later task. Training params stay untouched."""

    def one(path, value, owned):
        if _is_core_kernel(path):
            # Same reason as the gradient mask: multiplying a later task's nan by 0 leaves a nan in the forward pass.
            return jnp.where(owned <= seq_idx, value, _zeros_like(value))
        return value

    return jax.tree_util.tree_map_with_path(one, actor, owner)


def make_pack_updater(agent: "PackNetSAC", batch_size: int):
    metric_keys = ("pi_loss", "q1_loss", "q2_loss", "alpha_loss", "bc_loss")

    @jax.jit
    def run(params, targets, opt_state, buf, rng, n_updates, task_idx, pack):
        zeros = {key: jnp.array(0.0, dtype=jnp.float32) for key in metric_keys}

        def cond(carry):
            return carry[0] < n_updates

        def body(carry):
            i, params, targets, opt_state, rng, _metrics = carry
            rng, sample_rng, update_rng = jax.random.split(rng, 3)
            batch = replay.sample(buf, sample_rng, batch_size)
            params, targets, opt_state, metrics = agent.update(
                params, targets, opt_state, batch, update_rng, task_idx, pack
            )
            return i + 1, params, targets, opt_state, rng, metrics

        _, params, targets, opt_state, rng, metrics = jax.lax.while_loop(
            cond,
            body,
            (jnp.array(0, dtype=jnp.int32), params, targets, opt_state, rng, zeros),
        )
        return params, targets, opt_state, rng, metrics

    return run


class PackNetSAC(SAC):
    """SAC with PackNet masks on the shared MLP.

    ``retrain_steps`` and ``clipnorm`` default to the Continual World paper run
    (``examples/paper_cl_experiments.sh``): 100_000 retrain steps and global-norm
    clip 2e-5, applied separately to the actor, the two critics, and alpha.
    The class in Continual World defaults retrain to 0 and does not clip.
    """

    def __init__(
        self,
        num_tasks: int,
        *,
        retrain_steps: int = 100_000,
        regularize_critic: bool = False,
        clipnorm: float | None = 2e-5,
        **sac_kwargs,
    ):
        super().__init__(num_tasks, **sac_kwargs)
        self.retrain_steps = retrain_steps
        self.regularize_critic = regularize_critic
        self.clipnorm = clipnorm

    def init(self, rng: jax.Array):
        params, targets, opt_state = super().init(rng)
        pack = PackState(
            actor_owner=_zeros_like_int(params.actor),
            critic1_owner=_zeros_like_int(params.critic1) if self.regularize_critic else None,
            critic2_owner=_zeros_like_int(params.critic2) if self.regularize_critic else None,
            freeze=jnp.array(False),
        )
        return params, targets, opt_state, pack

    def adjust_gradients(self, grads: Params, task_idx, pack: PackState) -> Params:
        actor = _mask_grads(grads.actor, pack.actor_owner, pack.freeze, task_idx)
        critic1 = grads.critic1
        critic2 = grads.critic2
        if self.regularize_critic:
            critic1 = _mask_grads(critic1, pack.critic1_owner, pack.freeze, task_idx)
            critic2 = _mask_grads(critic2, pack.critic2_owner, pack.freeze, task_idx)
        alpha = grads.log_alpha
        if self.clipnorm is not None and self.clipnorm > 0:
            actor = _clip(actor, self.clipnorm)
            critic1, critic2 = _clip_pair(critic1, critic2, self.clipnorm)
            alpha = _clip(alpha, self.clipnorm)
        return Params(actor=actor, critic1=critic1, critic2=critic2, log_alpha=alpha)

    def prune(self, params: Params, pack: PackState, task_idx: int):
        """Give each remaining task an equal share of the current task's kernels."""
        tasks_left = self.num_tasks - task_idx - 1
        prune_perc = tasks_left / (tasks_left + 1)
        actor, actor_owner = _prune_tree(
            params.actor, pack.actor_owner, prune_perc, jnp.int32(task_idx)
        )
        params = params._replace(actor=actor)
        pack = pack._replace(actor_owner=actor_owner)
        if self.regularize_critic:
            critic1, owner1 = _prune_tree(
                params.critic1, pack.critic1_owner, prune_perc, jnp.int32(task_idx)
            )
            critic2, owner2 = _prune_tree(
                params.critic2, pack.critic2_owner, prune_perc, jnp.int32(task_idx)
            )
            params = params._replace(critic1=critic1, critic2=critic2)
            pack = pack._replace(critic1_owner=owner1, critic2_owner=owner2)
        return params, pack, prune_perc

    def finish_task(self, params, targets, pack, opt_state, buf, rng, task_idx: int, updater):
        """Prune, retrain on this task's replay, and reset Adam. Not called on the last task."""
        if task_idx >= self.num_tasks - 1:
            return params, targets, pack, opt_state, rng, None
        if task_idx == 0:
            pack = pack._replace(freeze=jnp.array(True))
        params, pack, prune_perc = self.prune(params, pack, task_idx)
        opt_state = self.reset_optimizer(params)
        if self.retrain_steps:
            params, targets, opt_state, rng, _metrics = updater(
                params,
                targets,
                opt_state,
                buf,
                rng,
                jnp.int32(self.retrain_steps),
                jnp.int32(task_idx),
                pack,
            )
        opt_state = self.reset_optimizer(params)
        return params, targets, pack, opt_state, rng, prune_perc
