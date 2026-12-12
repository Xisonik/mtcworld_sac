"""Seventeen continual-learning penalties on the same multi-head SAC.

Each method is a ``SAC`` subclass. The SAC term is unchanged. The subclass
adds ``R`` to the actor, critic, or temperature loss:

    L_total = L_SAC + coef * R

Weight penalties that protect a previous solution are zero until the first
task has been consolidated. Plasticity penalties (init L2, weight decay,
Parseval, dynamical isometry, churn) are active from the first update.

EWC stores one Fisher and one anchor per finished task. Online EWC keeps a
single running Fisher. MAS and SI accumulate importance and penalize distance
to the latest anchor. VCL samples a diagonal Gaussian posterior on the actor.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax
from jax.tree_util import tree_map_with_path

from cw_sac import buffer as replay
from cw_sac.agent import (
    ACTION_DIM,
    OBS_BODY,
    Critics,
    Params,
    SAC,
    Targets,
    _gaussian_logprob,
    _squash,
)
from cw_sac.distill import kl_diag_gaussian

LN_EPS = 1e-3
PARSEVAL_REF_WIDTH = 64.0


def _layer_norm(z, scale, bias):
    """Flax LayerNorm with the fast variance and epsilon used by ``MLP``."""
    mean = jnp.mean(z, axis=-1, keepdims=True)
    second = jnp.mean(jnp.square(z), axis=-1, keepdims=True)
    var = jnp.maximum(jnp.float32(0.0), second - jnp.square(mean))
    inv = jax.lax.rsqrt(var + jnp.float32(LN_EPS))
    return (z - mean) * inv * scale + bias, inv


def mlp_hidden(params, inputs):
    """Shared trunk, the 256-d vector before the task heads."""
    p = params["params"]["MLP_0"]
    z = jnp.matmul(inputs, p["Dense_0"]["kernel"]) + p["Dense_0"]["bias"]
    h, _inv = _layer_norm(z, p["LayerNorm_0"]["scale"], p["LayerNorm_0"]["bias"])
    h = jnp.tanh(h)
    for name in ("Dense_1", "Dense_2", "Dense_3"):
        z = jnp.matmul(h, p[name]["kernel"]) + p[name]["bias"]
        h = jnp.where(z >= 0.0, z, jnp.float32(0.2) * z)
    return h


def _path_names(path) -> tuple[str, ...]:
    names = []
    for part in path:
        key = getattr(part, "key", None)
        if key is None:
            key = getattr(part, "name", part)
        names.append(str(key))
    return tuple(names)


def _mlp_kernels(params):
    mlp = params["params"]["MLP_0"]
    return [mlp[name]["kernel"] for name in ("Dense_0", "Dense_1", "Dense_2", "Dense_3")]


def _all_kernels(params):
    """Every dense kernel, including task heads.

    Flax parameters are a ``FrozenDict``, which is not a ``dict``.
    """
    kernels = []
    for name, layer in params["params"].items():
        if name == "MLP_0":
            kernels.extend(_mlp_kernels(params))
        elif "kernel" in layer:
            kernels.append(layer["kernel"])
    return kernels


def parseval_gram(kernel, scale: float):
    """``||W W^T - s I||_F^2`` for a Flax kernel ``(in, out)``.

    PyTorch stores ``W`` as ``(out, in)``, so ``W W^T`` is ``kernel.T @ kernel``.
    """
    out = kernel.shape[1]
    gram = jnp.matmul(jnp.transpose(kernel), kernel)
    eye = jnp.eye(out, dtype=kernel.dtype) * jnp.float32(scale)
    return jnp.sum(jnp.square(gram - eye))


def network_parseval(params, scale: float = 1.0):
    """Sum of Parseval penalties on the shared trunk, not the task heads.

    The official implementation multiplies by ``(64 / width)^2`` so a
    coefficient tuned at width 64 keeps the same scale.
    """
    kernels = _mlp_kernels(params)
    total = jnp.float32(0.0)
    for kernel in kernels:
        total = total + parseval_gram(kernel, scale)
    width = jnp.float32(kernels[0].shape[1])
    return total * jnp.square(jnp.float32(PARSEVAL_REF_WIDTH) / width)


def isometry_gram(kernel):
    """Smaller Gram deviation of a Flax kernel, with no activation slope.

    Math ``W`` is ``(out, in)``. When ``out >= in`` the penalty is
    ``||W^T W - I||_F^2``; otherwise ``||W W^T - I||_F^2``.
    """
    in_f, out_f = kernel.shape
    if out_f >= in_f:
        gram = jnp.matmul(kernel, jnp.transpose(kernel))
        eye = jnp.eye(in_f, dtype=kernel.dtype)
    else:
        gram = jnp.matmul(jnp.transpose(kernel), kernel)
        eye = jnp.eye(out_f, dtype=kernel.dtype)
    return jnp.sum(jnp.square(gram - eye))


def network_isometry(params):
    """Sum of :func:`isometry_gram` over every dense kernel, including heads."""
    total = jnp.float32(0.0)
    for kernel in _all_kernels(params):
        total = total + isometry_gram(kernel)
    return total


def squashed_logprob(mu, log_std, action):
    raw = jnp.arctanh(jnp.clip(action, -1.0 + 1e-6, 1.0 - 1e-6))
    logp = _gaussian_logprob(raw, mu, log_std)
    _squashed, logp = _squash(raw, logp)
    return logp


def _zeros_like(tree):
    return jax.tree.map(jnp.zeros_like, tree)


def _ones_like(tree):
    return jax.tree.map(jnp.ones_like, tree)


def _tree_sum(tree):
    total = jnp.float32(0.0)
    for leaf in jax.tree.leaves(tree):
        total = total + jnp.sum(leaf)
    return total


def _add(left, right):
    return jax.tree.map(lambda a, b: a + b, left, right)


def _scale(tree, factor):
    factor = jnp.float32(factor)
    return jax.tree.map(lambda a: a * factor, tree)


def _mean_normalize(tree):
    """Divide by the mean so each task's Fisher has the same scale.

    Schwarz et al. normalise every task Fisher before accumulating it. The
    parameter count is fixed, so dividing by the mean removes the norm
    without changing which weights are relatively important.
    """
    total = jnp.float32(0.0)
    count = jnp.float32(0.0)
    for leaf in jax.tree.leaves(tree):
        total = total + jnp.sum(leaf)
        count = count + jnp.float32(leaf.size)
    mean = total / jnp.maximum(count, jnp.float32(1.0))
    scale = jnp.float32(1.0) / jnp.maximum(mean, jnp.float32(1e-12))
    return jax.tree.map(lambda leaf: leaf * scale, tree)


def weighted_sq(tree, anchor, weight):
    def one(value, origin, scale):
        return jnp.sum(scale * jnp.square(value - origin))

    total = jnp.float32(0.0)
    for leaf in jax.tree.leaves(jax.tree.map(one, tree, anchor, weight)):
        total = total + leaf
    return total


def plain_sq(tree, anchor):
    def one(value, origin):
        return jnp.sum(jnp.square(value - origin))

    total = jnp.float32(0.0)
    for leaf in jax.tree.leaves(jax.tree.map(one, tree, anchor)):
        total = total + leaf
    return total


def _previous(pack, value):
    return jnp.where(pack.has_previous, value, jnp.float32(0.0))


ACTOR_DIAG_KEYS = (
    "pi_loss",
    "reg_term",
    "pi_grad_norm",
    "reg_grad_norm",
    "grad_ratio",
    "grad_cosine",
    "anchor_l2",
)


def _l2(tree) -> jax.Array:
    total = jnp.float32(0.0)
    for leaf in jax.tree.leaves(tree):
        total = total + jnp.sum(jnp.square(leaf))
    return jnp.sqrt(total)


def _dot(left, right) -> jax.Array:
    total = jnp.float32(0.0)
    for left_leaf, right_leaf in zip(jax.tree.leaves(left), jax.tree.leaves(right)):
        total = total + jnp.sum(left_leaf * right_leaf)
    return total


def _shuffle_flat(values: jax.Array, key: jax.Array) -> jax.Array:
    flat = jnp.reshape(values, (-1,))
    perm = jax.random.permutation(key, flat.shape[0])
    return jnp.reshape(flat[perm], values.shape)


def shuffle_tree(tree, key: jax.Array):
    """Permute each tensor in place. The multiset of values is unchanged."""
    leaves, treedef = jax.tree.flatten(tree)
    if not leaves:
        return tree
    keys = jax.random.split(key, len(leaves))
    return jax.tree.unflatten(
        treedef, [_shuffle_flat(leaf, sub) for leaf, sub in zip(leaves, keys)]
    )


def _fill_mean(values: jax.Array) -> jax.Array:
    values = jnp.asarray(values)
    mean = jnp.mean(values).astype(values.dtype)
    return jnp.full(values.shape, mean)


def flatten_actor_importance(pack: RegPack, regularizer: str) -> RegPack:
    """Replace actor importance with its per-tensor mean. The sum is unchanged.

    EWC flattens only the task-0 Fisher inside each tensor. SI and MAS flatten
    ``imp_actor``. The anchor and critic importance stay as they were.
    """
    if regularizer == "ewc":
        leaves, treedef = jax.tree.flatten(pack.ewc_fisher)
        filled = []
        for leaf in leaves:
            leaf = jnp.asarray(leaf)
            if leaf.ndim < 1:
                raise ValueError("EWC Fisher leaf has no task axis")
            filled.append(leaf.at[0].set(_fill_mean(leaf[0])))
        return pack._replace(ewc_fisher=jax.tree.unflatten(treedef, filled))
    if regularizer in ("si", "mas"):
        return pack._replace(imp_actor=jax.tree.map(_fill_mean, pack.imp_actor))
    raise ValueError(f"--flatten-importance supports si, mas, and ewc, not {regularizer}")


def shuffle_actor_importance(pack: RegPack, key: jax.Array, regularizer: str) -> RegPack:
    """Permute actor importance once. The first-task anchor is not moved.

    EWC permutes the task-0 Fisher inside each tensor. SI and MAS permute
    ``imp_actor``. Critic importance stays as it was. ``key`` is
    ``PRNGKey(1000 + seed)``.
    """
    if regularizer == "ewc":
        leaves, treedef = jax.tree.flatten(pack.ewc_fisher)
        keys = jax.random.split(key, max(len(leaves), 1))
        shuffled = []
        for leaf, sub in zip(leaves, keys):
            # A loaded msgpack snapshot stores the Fisher as NumPy.
            leaf = jnp.asarray(leaf)
            if leaf.ndim < 1:
                raise ValueError("EWC Fisher leaf has no task axis")
            shuffled.append(leaf.at[0].set(_shuffle_flat(leaf[0], sub)))
        return pack._replace(ewc_fisher=jax.tree.unflatten(treedef, shuffled))
    if regularizer in ("si", "mas"):
        return pack._replace(imp_actor=shuffle_tree(pack.imp_actor, key))
    raise ValueError(f"--shuffle-importance supports si, mas, and ewc, not {regularizer}")


def _stack_zeros(tree, n: int):
    return jax.tree.map(lambda leaf: jnp.zeros((n,) + leaf.shape, leaf.dtype), tree)


def zero_current_head(tree, task_idx, num_tasks: int):
    """Drop the head that is training now. Old heads stay in the penalty."""
    task_idx = jnp.asarray(task_idx, dtype=jnp.int32)

    def one(path, leaf):
        names = _path_names(path)
        if "MLP_0" in names or not names or names[-1] not in ("kernel", "bias"):
            return leaf
        if leaf.ndim == 2:
            keep = (jnp.arange(leaf.shape[1]) % num_tasks) != task_idx
            return leaf * keep.astype(leaf.dtype)
        if leaf.ndim == 1:
            keep = (jnp.arange(leaf.shape[0]) % num_tasks) != task_idx
            return leaf * keep.astype(leaf.dtype)
        return leaf

    return tree_map_with_path(one, tree)


def decay_kernels(tree, step_scale):
    """Multiply dense kernels by ``1 - step_scale``. Biases and LayerNorm stay."""
    step_scale = jnp.float32(step_scale)

    def one(path, leaf):
        names = _path_names(path)
        if names and names[-1] == "kernel":
            return leaf * (jnp.float32(1.0) - step_scale)
        return leaf

    return tree_map_with_path(one, tree)


def _logvar_like(actor):
    """Posterior log-variance. Every kernel and bias starts at -6."""

    def one(path, leaf):
        names = _path_names(path)
        if names and names[-1] in ("kernel", "bias"):
            return jnp.full_like(leaf, jnp.float32(-6.0))
        return jnp.full_like(leaf, jnp.float32(-30.0))

    return tree_map_with_path(one, actor)


def _reparam(mean, logvar, eps):
    return jax.tree.map(lambda m, lv, e: m + jnp.exp(jnp.float32(0.5) * lv) * e, mean, logvar, eps)


def _eps_like(tree, key):
    leaves, treedef = jax.tree.flatten(tree)
    keys = jax.random.split(key, len(leaves))
    drawn = [jax.random.normal(k, leaf.shape, leaf.dtype) for k, leaf in zip(keys, leaves)]
    return jax.tree.unflatten(treedef, drawn)


class RegPack(NamedTuple):
    anchor_actor: dict
    anchor_critic1: dict
    anchor_critic2: dict
    anchor_alpha: jax.Array
    imp_actor: dict
    imp_critic1: dict
    imp_critic2: dict
    init_actor: dict
    init_critic1: dict
    init_critic2: dict
    init_alpha: jax.Array
    si_actor: dict
    si_critic1: dict
    si_critic2: dict
    si_start_actor: dict
    si_start_critic1: dict
    si_start_critic2: dict
    si_start_alpha: jax.Array
    obs: jax.Array
    next_obs: jax.Array
    action: jax.Array
    prev_action: jax.Array
    value: jax.Array
    q1: jax.Array
    q2: jax.Array
    feature: jax.Array
    next_feature: jax.Array
    mu: jax.Array
    log_std: jax.Array
    mem_size: jax.Array
    has_previous: jax.Array
    task_count: jax.Array
    ewc_anchor: dict
    ewc_fisher: dict
    ema_loss: jax.Array
    ema_churn: jax.Array
    vcl_logvar: dict
    vcl_prior_mean: dict
    vcl_prior_logvar: dict
    vcl_m: dict
    vcl_v: dict
    vcl_step: jax.Array
    prev_actor: dict
    prev_critic1: dict
    prev_critic2: dict


class RegularizedSAC(SAC):
    """SAC update plus one penalty. Subclasses only change the penalty."""

    name = "base"
    half = False
    estimate = None
    online_gamma = None
    use_si = False
    imp_init = "zeros"
    regularize_alpha = False
    regularize_critic = False
    mask_heads = False
    stores_memory = False
    pair_actions = False
    decoupled_decay = False
    decoupled_iso = False
    track_previous = False
    records_diag = False
    parseval_scale = 1.0
    fr_gamma = 1.0
    fr_delta = 0.5

    def __init__(
        self,
        num_tasks: int,
        *,
        coef: float,
        per_task: int = 1024,
        stat_batch: int = 2560,
        stat_chunk: int = 32,
        si_xi: float = 0.1,
        **sac_kwargs,
    ):
        num_envs = sac_kwargs.pop("num_envs", 128)
        online_gamma = sac_kwargs.pop("online_gamma", None)
        fr_gamma = sac_kwargs.pop("fr_gamma", None)
        fr_delta = sac_kwargs.pop("fr_delta", None)
        parseval_scale = sac_kwargs.pop("parseval_scale", None)
        regularize_critic = sac_kwargs.pop("regularize_critic", None)
        super().__init__(num_tasks, **sac_kwargs)
        if stat_batch % stat_chunk != 0:
            raise ValueError("stat_batch must be divisible by stat_chunk")
        self.coef = float(coef)
        self.per_task = int(per_task)
        self.stat_batch = int(stat_batch)
        self.stat_chunk = int(stat_chunk)
        self.si_xi = float(si_xi)
        self.lr = float(sac_kwargs.get("lr", 1e-3))
        self.num_envs = int(num_envs)
        if online_gamma is not None:
            self.online_gamma = float(online_gamma)
        if fr_gamma is not None:
            self.fr_gamma = float(fr_gamma)
        if fr_delta is not None:
            self.fr_delta = float(fr_delta)
        if parseval_scale is not None:
            self.parseval_scale = float(parseval_scale)
        if regularize_critic is not None:
            self.regularize_critic = bool(regularize_critic)
        self._estimate = jax.jit(self._estimate_importance) if self.estimate else None

    def initial_pack(self, params: Params) -> RegPack:
        slots = self.per_task * self.num_tasks
        obs_dim = OBS_BODY + self.num_tasks
        if self.imp_init == "ones":
            imp_actor = _ones_like(params.actor)
            imp_critic1 = _ones_like(params.critic1)
            imp_critic2 = _ones_like(params.critic2)
        else:
            imp_actor = _zeros_like(params.actor)
            imp_critic1 = _zeros_like(params.critic1)
            imp_critic2 = _zeros_like(params.critic2)
        return RegPack(
            anchor_actor=params.actor,
            anchor_critic1=params.critic1,
            anchor_critic2=params.critic2,
            anchor_alpha=params.log_alpha,
            imp_actor=imp_actor,
            imp_critic1=imp_critic1,
            imp_critic2=imp_critic2,
            init_actor=params.actor,
            init_critic1=params.critic1,
            init_critic2=params.critic2,
            init_alpha=params.log_alpha,
            si_actor=_zeros_like(params.actor),
            si_critic1=_zeros_like(params.critic1),
            si_critic2=_zeros_like(params.critic2),
            si_start_actor=params.actor,
            si_start_critic1=params.critic1,
            si_start_critic2=params.critic2,
            si_start_alpha=params.log_alpha,
            obs=jnp.zeros((slots, obs_dim), dtype=jnp.float32),
            next_obs=jnp.zeros((slots, obs_dim), dtype=jnp.float32),
            action=jnp.zeros((slots, ACTION_DIM), dtype=jnp.float32),
            prev_action=jnp.zeros((slots, ACTION_DIM), dtype=jnp.float32),
            value=jnp.zeros((slots,), dtype=jnp.float32),
            q1=jnp.zeros((slots,), dtype=jnp.float32),
            q2=jnp.zeros((slots,), dtype=jnp.float32),
            feature=jnp.zeros((slots, 256), dtype=jnp.float32),
            next_feature=jnp.zeros((slots, 256), dtype=jnp.float32),
            mu=jnp.zeros((slots, ACTION_DIM), dtype=jnp.float32),
            log_std=jnp.zeros((slots, ACTION_DIM), dtype=jnp.float32),
            mem_size=jnp.int32(0),
            has_previous=jnp.bool_(False),
            task_count=jnp.int32(0),
            ewc_anchor=params.actor,
            ewc_fisher=params.actor,
            ema_loss=jnp.float32(1.0),
            ema_churn=jnp.float32(1.0),
            vcl_logvar=params.actor,
            vcl_prior_mean=params.actor,
            vcl_prior_logvar=params.actor,
            vcl_m=params.actor,
            vcl_v=params.actor,
            vcl_step=jnp.int32(0),
            prev_actor=params.actor,
            prev_critic1=params.critic1,
            prev_critic2=params.critic2,
        )

    def _alpha(self, log_alpha, obs):
        return jnp.squeeze(obs[:, OBS_BODY:] @ log_alpha, axis=-1)

    def _sample(self, actor_params, inputs, key):
        mu, log_std = self.actor.apply(actor_params, inputs)
        raw = mu + jax.random.normal(key, mu.shape) * jnp.exp(log_std)
        logp = _gaussian_logprob(raw, mu, log_std)
        return _squash(raw, logp)

    def _actor_sac(self, actor_params, params, batch, rng):
        pi, logp = self._sample(actor_params, batch["obs"], rng)
        q1 = self.critic.apply(params.critic1, batch["obs"], pi)
        q2 = self.critic.apply(params.critic2, batch["obs"], pi)
        alpha = jax.lax.stop_gradient(jnp.exp(self._alpha(params.log_alpha, batch["obs"])))
        loss = jnp.mean(alpha * logp - jnp.minimum(q1, q2))
        return loss, logp

    def _critic_sac(self, box: Critics, params, targets, batch, rng, actor_params=None):
        if actor_params is None:
            actor_params = params.actor
        pi_next, logp_next = self._sample(actor_params, batch["next_obs"], rng)
        tq1 = self.critic.apply(targets.critic1, batch["next_obs"], pi_next)
        tq2 = self.critic.apply(targets.critic2, batch["next_obs"], pi_next)
        alpha = jax.lax.stop_gradient(jnp.exp(self._alpha(params.log_alpha, batch["next_obs"])))
        backup = jax.lax.stop_gradient(
            batch["reward"]
            + self.gamma * (1.0 - batch["done"]) * (jnp.minimum(tq1, tq2) - alpha * logp_next)
        )
        q1 = self.critic.apply(box.critic1, batch["obs"], batch["action"])
        q2 = self.critic.apply(box.critic2, batch["obs"], batch["action"])
        q1_loss = 0.5 * jnp.mean(jnp.square(q1 - backup))
        q2_loss = 0.5 * jnp.mean(jnp.square(q2 - backup))
        return q1_loss + q2_loss, q1_loss, q2_loss

    def _soft_value(self, params, obs, rng):
        """Soft value at the deterministic action ``tanh(μ)``.

        One sample of ``E_a[min(Q) - α log π]`` has variance large enough to
        dominate the penalty, so the stored target and the live value both use
        the mean action. The actor is held fixed: the penalty trains the critics.
        """
        del rng
        actor = jax.lax.stop_gradient(params.actor)
        mu, log_std = self.actor.apply(actor, obs)
        logp = _gaussian_logprob(mu, mu, log_std)
        pi, logp = _squash(mu, logp)
        q1 = self.critic.apply(params.critic1, obs, pi)
        q2 = self.critic.apply(params.critic2, obs, pi)
        alpha = jax.lax.stop_gradient(jnp.exp(self._alpha(params.log_alpha, obs)))
        return jnp.minimum(q1, q2) - alpha * logp

    def actor_penalty(self, actor_params, params, targets, batch, ref, pack, rng_pi, rng_aux, task_idx):
        del actor_params, params, targets, batch, ref, pack, rng_pi, rng_aux, task_idx
        return jnp.float32(0.0)

    def critic_penalty(self, box, params, targets, batch, ref, pack, rng_next, rng_aux, task_idx):
        del box, params, targets, batch, ref, pack, rng_next, rng_aux, task_idx
        return jnp.float32(0.0)

    def alpha_penalty(self, log_alpha, pack, task_idx):
        del log_alpha, pack, task_idx
        return jnp.float32(0.0)

    def _actor_diag(
        self, params, targets, batch, ref, pack, rng_pi, rng_aux, task_idx, actor_grads, sac_grads, actor_reg
    ):
        """Separate actor gradients. The penalty term already includes ``coef``.

        ``grad_ratio`` is ``||∇R|| / (||∇L_actor|| + 1e-8)``. Critic weights
        are not in either norm. SI already holds ``∇L_actor``, so its penalty
        gradient is the applied gradient minus that vector.
        """
        if sac_grads is not None:
            g_pi = sac_grads.actor
            g_reg = jax.tree.map(lambda total, pi: total - pi, actor_grads, g_pi)
        else:
            g_reg = jax.grad(
                lambda actor: self.actor_penalty(
                    actor, params, targets, batch, ref, pack, rng_pi, rng_aux, task_idx
                )
            )(params.actor)
            g_pi = jax.tree.map(lambda total, reg: total - reg, actor_grads, g_reg)
        pi_norm = _l2(g_pi)
        reg_norm = _l2(g_reg)
        dot = _dot(g_pi, g_reg)
        delta = jax.tree.map(lambda value, origin: value - origin, params.actor, pack.anchor_actor)
        return {
            "reg_term": actor_reg,
            "pi_grad_norm": pi_norm,
            "reg_grad_norm": reg_norm,
            "grad_ratio": reg_norm / (pi_norm + jnp.float32(1e-8)),
            "grad_cosine": dot / jnp.maximum(pi_norm * reg_norm, jnp.float32(1e-8)),
            "anchor_l2": _l2(delta),
        }

    def update(
        self,
        params: Params,
        targets: Targets,
        opt_state,
        batch: dict,
        rng: jax.Array,
        task_idx,
        pack: RegPack,
        ref: dict,
    ):
        rng_pi, rng_next, rng_aux = jax.random.split(rng, 3)
        before = params
        sac_grads = None
        if self.use_si:
            sac_actor = jax.grad(lambda actor: self._actor_sac(actor, before, batch, rng_pi)[0])(before.actor)
            if self.regularize_critic:
                sac_box = jax.grad(
                    lambda box: self._critic_sac(box, before, targets, batch, rng_next)[0]
                )(Critics(before.critic1, before.critic2))
            else:
                sac_box = Critics(_zeros_like(before.critic1), _zeros_like(before.critic2))
            sac_grads = Params(
                actor=sac_actor,
                critic1=sac_box.critic1,
                critic2=sac_box.critic2,
                log_alpha=jnp.zeros_like(before.log_alpha),
            )

        def actor_loss(actor_params):
            sac_loss, logp = self._actor_sac(actor_params, params, batch, rng_pi)
            penalty = self.actor_penalty(
                actor_params, params, targets, batch, ref, pack, rng_pi, rng_aux, task_idx
            )
            return sac_loss + penalty, (sac_loss, logp, penalty)

        def critic_loss(box: Critics):
            sac_loss, q1_loss, q2_loss = self._critic_sac(box, params, targets, batch, rng_next)
            penalty = self.critic_penalty(
                box, params, targets, batch, ref, pack, rng_next, rng_aux, task_idx
            )
            return sac_loss + penalty, (q1_loss, q2_loss, penalty)

        actor_grads, (pi_loss, logp, actor_reg) = jax.grad(actor_loss, has_aux=True)(params.actor)
        diag = None
        if self.records_diag:
            diag = self._actor_diag(
                params,
                targets,
                batch,
                ref,
                pack,
                rng_pi,
                rng_aux,
                task_idx,
                actor_grads,
                sac_grads,
                actor_reg,
            )
        critic_grads, (q1_loss, q2_loss, critic_reg) = jax.grad(critic_loss, has_aux=True)(
            Critics(params.critic1, params.critic2)
        )

        def alpha_only(log_alpha):
            per = self._alpha(log_alpha, batch["obs"])
            sac = -jnp.mean(per * jax.lax.stop_gradient(logp + self.target_entropy))
            extra = self.alpha_penalty(log_alpha, pack, task_idx)
            return sac + extra, extra

        (alpha_total, alpha_reg), alpha_grads = jax.value_and_grad(alpha_only, has_aux=True)(
            params.log_alpha
        )
        alpha_loss = alpha_total - alpha_reg
        grads = Params(
            actor=actor_grads,
            critic1=critic_grads.critic1,
            critic2=critic_grads.critic2,
            log_alpha=alpha_grads,
        )
        updates, opt_state = self.tx.update(grads, opt_state, params)
        stepped = optax.apply_updates(params, updates)
        if self.decoupled_decay:
            delta = jax.tree.map(lambda new, old: new - old, stepped, params)
            decayed = decay_kernels(params, self.lr * self.coef)
            params = jax.tree.map(lambda base, change: base + change, decayed, delta)
        else:
            params = stepped
        if self.decoupled_iso:
            params = self._iso_step(before, params)
        if self.use_si:
            pack = self._accumulate_si(pack, sac_grads, before, params)
        if self.track_previous:
            pack = pack._replace(
                prev_actor=before.actor,
                prev_critic1=before.critic1,
                prev_critic2=before.critic2,
            )

        def blend(target, online):
            return jax.tree.map(
                lambda left, right: self.polyak * left + (1.0 - self.polyak) * right,
                target,
                online,
            )

        targets = Targets(
            critic1=blend(targets.critic1, params.critic1),
            critic2=blend(targets.critic2, params.critic2),
        )
        metrics = {
            "pi_loss": pi_loss,
            "q1_loss": q1_loss,
            "q2_loss": q2_loss,
            "alpha_loss": alpha_loss,
            "bc_loss": actor_reg + critic_reg + alpha_reg,
        }
        if diag is not None:
            metrics.update(diag)
        return params, targets, opt_state, pack, metrics

    def _iso_step(self, before: Params, params: Params) -> Params:
        """Adam already used the SAC gradient. Subtract ``η λ ∇R`` at the pre-step weights."""
        scale = jnp.float32(self.lr * self.coef)
        r_actor = jax.grad(network_isometry)(before.actor)
        r_c1 = jax.grad(network_isometry)(before.critic1)
        r_c2 = jax.grad(network_isometry)(before.critic2)

        def sub(value, grad):
            return jax.tree.map(lambda leaf, direction: leaf - scale * direction, value, grad)

        return params._replace(
            actor=sub(params.actor, r_actor),
            critic1=sub(params.critic1, r_c1),
            critic2=sub(params.critic2, r_c2),
        )

    def _accumulate_si(self, pack: RegPack, grads: Params, before: Params, after: Params) -> RegPack:
        def one(omega, grad, old, new):
            return omega - grad * (new - old)

        return pack._replace(
            si_actor=jax.tree.map(one, pack.si_actor, grads.actor, before.actor, after.actor),
            si_critic1=jax.tree.map(one, pack.si_critic1, grads.critic1, before.critic1, after.critic1),
            si_critic2=jax.tree.map(one, pack.si_critic2, grads.critic2, before.critic2, after.critic2),
        )

    def _index(self, pack: RegPack, rng, n):
        limit = jnp.maximum(pack.mem_size, jnp.int32(1))
        return jax.random.randint(rng, (n,), 0, limit)

    def _reduce(self, contrib_one, params, obs, action):
        """Batch mean of a per-sample, per-parameter contribution."""
        chunk = self.stat_chunk
        n_chunks = obs.shape[0] // chunk
        obs_c = obs[: n_chunks * chunk].reshape((n_chunks, chunk) + obs.shape[1:])
        act_c = action[: n_chunks * chunk].reshape((n_chunks, chunk) + action.shape[1:])

        def one_chunk(obs_b, act_b):
            got = jax.vmap(contrib_one, in_axes=(None, 0, 0))(params, obs_b, act_b)
            return jax.tree.map(lambda g: jnp.sum(g, axis=0), got)

        def body(acc, xs):
            got = one_chunk(xs[0], xs[1])
            return jax.tree.map(lambda a, b: a + b, acc, got), None

        total, _ = jax.lax.scan(body, _zeros_like(params), (obs_c, act_c))
        denom = jnp.float32(n_chunks * chunk)
        return jax.tree.map(lambda x: x / denom, total)

    def _estimate_importance(self, params: Params, obs, action):
        """Fisher or MAS importance on states from the finished task.

        The actor Fisher is the expectation of the squared score under the
        actor's own diagonal Gaussian. For each action dimension that is
        ``(d mu / d theta)^2 / sigma^2 + 2 (d log sigma / d theta)^2``. Tanh
        does not change it: the squashing correction does not depend on the
        parameters. Replay actions are not samples from this policy.
        """

        def actor_fisher(actor_params, obs_i, act_i):
            del act_i

            def outputs(candidate):
                mu, log_std = self.actor.apply(candidate, obs_i[None])
                return mu[0], log_std[0]

            _mu, log_std = outputs(actor_params)
            jac_mu, jac_log_std = jax.jacrev(outputs)(actor_params)
            inv_var = jnp.exp(jnp.float32(-2.0) * log_std)

            def one(d_mu, d_log_std):
                weight = inv_var.reshape((-1,) + (1,) * (d_mu.ndim - 1))
                return jnp.sum(
                    jnp.square(d_mu) * weight + jnp.float32(2.0) * jnp.square(d_log_std), axis=0
                )

            return jax.tree.map(one, jac_mu, jac_log_std)

        def actor_mas(actor_params, obs_i, act_i):
            del act_i

            def norm(candidate):
                mu, _log_std = self.actor.apply(candidate, obs_i[None])
                return jnp.sum(jnp.square(mu))

            return jax.tree.map(jnp.abs, jax.grad(norm)(actor_params))

        def critic_fisher(critic_params, obs_i, act_i):
            def value(candidate):
                return self.critic.apply(candidate, obs_i[None], act_i[None])[0]

            return jax.tree.map(jnp.square, jax.grad(value)(critic_params))

        def critic_mas(critic_params, obs_i, act_i):
            def norm(candidate):
                return jnp.square(self.critic.apply(candidate, obs_i[None], act_i[None])[0])

            return jax.tree.map(jnp.abs, jax.grad(norm)(critic_params))

        fisher = self.estimate == "fisher"
        actor = self._reduce(actor_fisher if fisher else actor_mas, params.actor, obs, action)
        if self.regularize_critic:
            critic_one = critic_fisher if fisher else critic_mas
            critic1 = self._reduce(critic_one, params.critic1, obs, action)
            critic2 = self._reduce(critic_one, params.critic2, obs, action)
        else:
            critic1 = _zeros_like(params.critic1)
            critic2 = _zeros_like(params.critic2)
        return actor, critic1, critic2

    def consolidate(self, params: Params, buf: dict, pack: RegPack, rng: jax.Array, task_idx: int = 0) -> RegPack:
        """Snapshot this task: anchor, importance, and a slice of its replay."""
        del task_idx
        rng, mem_rng, stat_rng = jax.random.split(rng, 3)
        if self.stores_memory:
            if self.pair_actions:
                pack = self._store_jump_memory(params, buf, pack, mem_rng)
            else:
                pack = self._store_memory(params, replay.sample(buf, mem_rng, self.per_task), pack, mem_rng)
        if type(self) is EWC:
            batch = replay.sample(buf, stat_rng, self.stat_batch)
            fresh_actor, _c1, _c2 = self._estimate(params, batch["obs"], batch["action"])
            pack = self._write_ewc(pack, params.actor, fresh_actor)
        elif self.estimate is not None:
            batch = replay.sample(buf, stat_rng, self.stat_batch)
            fresh = self._estimate(params, batch["obs"], batch["action"])
            pack = self._fold_estimate(pack, fresh)
        if self.use_si:
            pack = self._fold_si(params, pack)
        return pack._replace(
            anchor_actor=params.actor,
            anchor_critic1=params.critic1,
            anchor_critic2=params.critic2,
            anchor_alpha=params.log_alpha,
            si_start_actor=params.actor,
            si_start_critic1=params.critic1,
            si_start_critic2=params.critic2,
            si_start_alpha=params.log_alpha,
            has_previous=jnp.bool_(True),
        )

    def _write_ewc(self, pack: RegPack, actor, fisher) -> RegPack:
        idx = pack.task_count

        def write(slot, value):
            return slot.at[idx].set(value)

        return pack._replace(
            ewc_anchor=jax.tree.map(write, pack.ewc_anchor, actor),
            ewc_fisher=jax.tree.map(write, pack.ewc_fisher, fisher),
            task_count=pack.task_count + jnp.int32(1),
        )

    def _fold_estimate(self, pack: RegPack, fresh) -> RegPack:
        actor, critic1, critic2 = fresh
        if self.online_gamma is None:
            return pack._replace(
                imp_actor=_add(pack.imp_actor, actor),
                imp_critic1=_add(pack.imp_critic1, critic1),
                imp_critic2=_add(pack.imp_critic2, critic2),
            )
        gamma = jnp.float32(self.online_gamma)
        actor = _mean_normalize(actor)
        critic1 = _mean_normalize(critic1)
        critic2 = _mean_normalize(critic2)
        return pack._replace(
            imp_actor=_add(_scale(pack.imp_actor, gamma), actor),
            imp_critic1=_add(_scale(pack.imp_critic1, gamma), critic1),
            imp_critic2=_add(_scale(pack.imp_critic2, gamma), critic2),
        )

    def _fold_si(self, params: Params, pack: RegPack) -> RegPack:
        xi = jnp.float32(self.si_xi)

        def one(omega, now, start, old):
            delta = now - start
            return old + omega / (jnp.square(delta) + xi)

        return pack._replace(
            imp_actor=jax.tree.map(one, pack.si_actor, params.actor, pack.si_start_actor, pack.imp_actor),
            imp_critic1=jax.tree.map(one, pack.si_critic1, params.critic1, pack.si_start_critic1, pack.imp_critic1),
            imp_critic2=jax.tree.map(one, pack.si_critic2, params.critic2, pack.si_start_critic2, pack.imp_critic2),
            si_actor=_zeros_like(pack.si_actor),
            si_critic1=_zeros_like(pack.si_critic1),
            si_critic2=_zeros_like(pack.si_critic2),
        )

    def _soft_value_batch(self, params, obs, rng):
        return self._soft_value(params, obs, rng)

    def _store_memory(self, params: Params, batch: dict, pack: RegPack, rng: jax.Array) -> RegPack:
        mu, log_std = self.actor.apply(params.actor, batch["obs"])
        value = self._soft_value(params, batch["obs"], rng)
        expert_action = jnp.tanh(mu)
        q1 = self.critic.apply(params.critic1, batch["obs"], expert_action)
        q2 = self.critic.apply(params.critic2, batch["obs"], expert_action)
        feature = mlp_hidden(params.actor, batch["obs"][:, :OBS_BODY])
        next_feature = mlp_hidden(params.actor, batch["next_obs"][:, :OBS_BODY])
        prev = batch["prev_action"] if "prev_action" in batch else batch["action"]
        n = int(batch["obs"].shape[0])
        start = int(jax.device_get(pack.mem_size))
        end = start + n
        if end > int(pack.obs.shape[0]):
            raise RuntimeError("regularizer memory is full")

        def put(dest, value_rows):
            return dest.at[start:end].set(value_rows)

        return pack._replace(
            obs=put(pack.obs, batch["obs"]),
            next_obs=put(pack.next_obs, batch["next_obs"]),
            action=put(pack.action, batch["action"]),
            prev_action=put(pack.prev_action, prev),
            value=put(pack.value, value),
            q1=put(pack.q1, q1),
            q2=put(pack.q2, q2),
            feature=put(pack.feature, feature),
            next_feature=put(pack.next_feature, next_feature),
            mu=put(pack.mu, mu),
            log_std=put(pack.log_std, log_std),
            mem_size=jnp.int32(end),
        )

    def _store_jump_memory(self, params: Params, buf: dict, pack: RegPack, rng: jax.Array) -> RegPack:
        """Store actions together with the previous action of the same lane.

        Inserts are flattened ``(time, env)``, so the same lane one step earlier
        is ``num_envs`` slots back along the ring. After the buffer has wrapped,
        that slot is ``(idx - num_envs) mod max_size``, and it is only the
        previous step when it is still older than ``idx``.
        """
        n = self.per_task
        num_envs = jnp.int32(self.num_envs)
        size = buf["size"]
        ptr = buf["ptr"]
        max_size = buf["max_size"]
        rng, idx_rng = jax.random.split(rng)

        def sample_open(k):
            return jax.random.randint(k, (n,), num_envs, size)

        def sample_full(k):
            rank = jax.random.randint(k, (n,), num_envs, max_size)
            return (ptr + rank) % max_size

        def sample_any(k):
            return jax.random.randint(k, (n,), 0, jnp.maximum(size, jnp.int32(1)))

        def sample_paired(k):
            return jax.lax.cond(size == max_size, sample_full, sample_open, k)

        idx = jax.lax.cond(size > num_envs, sample_paired, sample_any, idx_rng)
        prev = jnp.mod(idx - num_envs, max_size)
        action = buf["action"][idx]
        done_prev = jnp.reshape(buf["done"][prev], (n,))
        use_prev = (size > num_envs) & (done_prev < jnp.float32(0.5))
        prev_action = jnp.where(use_prev[:, None], buf["action"][prev], action)
        batch = {
            "obs": buf["obs"][idx],
            "action": action,
            "next_obs": buf["next_obs"][idx],
            "prev_action": prev_action,
        }
        return self._store_memory(params, batch, pack, rng)


def _quad(coef, half, tree, anchor, weight, pack):
    scale = jnp.float32(0.5 * coef if half else coef)
    return _previous(pack, scale * weighted_sq(tree, anchor, weight))


class _Quadratic(RegularizedSAC):
    def actor_penalty(self, actor_params, params, targets, batch, ref, pack, rng_pi, rng_aux, task_idx):
        del params, targets, batch, ref, rng_pi, rng_aux
        weight = pack.imp_actor
        if self.mask_heads:
            weight = zero_current_head(weight, task_idx, self.num_tasks)
        return _quad(self.coef, self.half, actor_params, pack.anchor_actor, weight, pack)

    def critic_penalty(self, box, params, targets, batch, ref, pack, rng_next, rng_aux, task_idx):
        del params, targets, batch, ref, rng_next, rng_aux
        if not self.regularize_critic:
            return jnp.float32(0.0)
        w1 = pack.imp_critic1
        w2 = pack.imp_critic2
        if self.mask_heads:
            w1 = zero_current_head(w1, task_idx, self.num_tasks)
            w2 = zero_current_head(w2, task_idx, self.num_tasks)
        return _quad(self.coef, self.half, box.critic1, pack.anchor_critic1, w1, pack) + _quad(
            self.coef, self.half, box.critic2, pack.anchor_critic2, w2, pack
        )

    def alpha_penalty(self, log_alpha, pack, task_idx):
        if not self.regularize_alpha:
            return jnp.float32(0.0)
        diff = jnp.square(log_alpha - pack.anchor_alpha)
        if self.mask_heads:
            keep = (jnp.arange(self.num_tasks) != jnp.asarray(task_idx))[:, None]
            diff = diff * keep.astype(diff.dtype)
        scale = jnp.float32(0.5 * self.coef if self.half else self.coef)
        return _previous(pack, scale * jnp.sum(diff))


class L2Previous(_Quadratic):
    """Continual World equation (7) with ``F = 1``.

    After each finished task every protected weight gains importance 1, and
    the anchor moves to that task's weights. While learning task ``k`` the
    trunk and the finished heads are pulled with weight ``k - 1``. The head
    that is training now is left out: with this coefficient a new head pinned
    to its initialization cannot move. The critic stays free unless
    ``regularize_critic=True``.
    """

    name = "l2"
    imp_init = "zeros"
    regularize_alpha = True
    mask_heads = True

    def consolidate(self, params: Params, buf: dict, pack: RegPack, rng: jax.Array, task_idx: int = 0) -> RegPack:
        pack = super().consolidate(params, buf, pack, rng, task_idx)
        return pack._replace(
            imp_actor=_add(pack.imp_actor, _ones_like(pack.imp_actor)),
            imp_critic1=_add(pack.imp_critic1, _ones_like(pack.imp_critic1)),
            imp_critic2=_add(pack.imp_critic2, _ones_like(pack.imp_critic2)),
        )

    def alpha_penalty(self, log_alpha, pack, task_idx):
        base = super().alpha_penalty(log_alpha, pack, task_idx)
        level = jnp.reshape(jax.tree.leaves(pack.imp_actor)[0], (-1,))[0]
        return base * level


class EWC(_Quadratic):
    """Per-task diagonal Fisher of ``log π(a|s)``, each with its own anchor.

    ``R = 1/2 Σ_{j<k} Σ_i F_{j,i} (θ_i - θ*_{j,i})^2``. Fisher is the
    expectation of the squared score under the actor's own Gaussian, in closed
    form. Replay actions are not the policy, so they are not used. Critic
    weights are not part of that Fisher.
    """

    name = "ewc"
    half = True
    estimate = "fisher"

    def initial_pack(self, params: Params) -> RegPack:
        pack = super().initial_pack(params)
        return pack._replace(
            ewc_anchor=_stack_zeros(params.actor, self.num_tasks),
            ewc_fisher=_stack_zeros(params.actor, self.num_tasks),
        )

    def actor_penalty(self, actor_params, params, targets, batch, ref, pack, rng_pi, rng_aux, task_idx):
        del params, targets, batch, ref, rng_pi, rng_aux, task_idx

        def one(fisher, anchor):
            return weighted_sq(actor_params, anchor, fisher)

        per_task = jax.vmap(one)(pack.ewc_fisher, pack.ewc_anchor)
        mask = (jnp.arange(self.num_tasks) < pack.task_count).astype(per_task.dtype)
        return jnp.float32(0.5 * self.coef) * jnp.sum(per_task * mask)


class MAS(_Quadratic):
    """Sensitivity of ``||μ||^2`` for the actor, accumulated onto one anchor.

    Aljundi et al. and Continual World both keep the parameters from the end
    of the previous task and add each task's ``Ω``. The penalty is
    ``Σ_i Ω_i (θ_i - θ*_i)^2``, not a separate anchor per task.
    """

    name = "mas"
    estimate = "mas"


class VCL(RegularizedSAC):
    records_diag = False
    """Diagonal Gaussian posterior on the actor, trained by reparameterization.

    The SAC loss is the expected likelihood term. After the first task the
    shared trunk is pulled toward the previous posterior by the diagonal KL.
    Task heads are sampled but not in the KL, matching Continual World's
    ``vcl_first_task_kl=False``: a new head has to be free to learn.
    """

    name = "vcl"
    kl_per = 1_000_000

    def initial_pack(self, params: Params) -> RegPack:
        pack = super().initial_pack(params)
        logvar = _logvar_like(params.actor)
        zeros = _zeros_like(params.actor)
        return pack._replace(
            vcl_logvar=logvar,
            vcl_prior_mean=_zeros_like(params.actor),
            vcl_prior_logvar=_zeros_like(params.actor),
            vcl_m=zeros,
            vcl_v=zeros,
            vcl_step=jnp.int32(0),
        )

    def _kl(self, means, logvar, pack: RegPack):
        """Closed-form KL(q_t || q_{t-1}) on every kernel and bias.

        The paper subtracts this once from the sum of log-likelihoods. The SAC
        term is a batch mean, so the KL is divided by the number of transitions
        in the task. On the first task q_0 is the Gaussian prior.
        """

        def part(path, mean, lv, pm, plv):
            names = _path_names(path)
            if not names or names[-1] not in ("kernel", "bias"):
                return jnp.float32(0.0)
            var = jnp.exp(lv)
            prior_var = jnp.exp(plv)
            return jnp.float32(0.5) * jnp.sum(
                plv - lv + (var + jnp.square(mean - pm)) / prior_var - jnp.float32(1.0)
            )

        pieces = tree_map_with_path(
            part, means, logvar, pack.vcl_prior_mean, pack.vcl_prior_logvar
        )
        total = jnp.float32(0.0)
        for leaf in jax.tree.leaves(pieces):
            total = total + leaf
        return total / jnp.float32(self.kl_per)

    def _snapshot_prior(self, params: Params, pack: RegPack) -> RegPack:
        def copy_leaf(path, prior, current):
            names = _path_names(path)
            if names and names[-1] in ("kernel", "bias"):
                return current
            return prior

        return pack._replace(
            vcl_prior_mean=tree_map_with_path(copy_leaf, pack.vcl_prior_mean, params.actor),
            vcl_prior_logvar=tree_map_with_path(copy_leaf, pack.vcl_prior_logvar, pack.vcl_logvar),
        )

    def consolidate(self, params: Params, buf: dict, pack: RegPack, rng: jax.Array, task_idx: int = 0) -> RegPack:
        pack = super().consolidate(params, buf, pack, rng, task_idx)
        return self._snapshot_prior(params, pack)

    def _adam_logvar(self, logvar, grad, pack: RegPack):
        step = pack.vcl_step + jnp.int32(1)
        b1 = jnp.float32(0.9)
        b2 = jnp.float32(0.999)
        eps = jnp.float32(1e-8)
        moment = jax.tree.map(lambda m, g: b1 * m + (jnp.float32(1.0) - b1) * g, pack.vcl_m, grad)
        second = jax.tree.map(lambda v, g: b2 * v + (jnp.float32(1.0) - b2) * jnp.square(g), pack.vcl_v, grad)
        corr1 = jnp.float32(1.0) - jnp.power(b1, step.astype(jnp.float32))
        corr2 = jnp.float32(1.0) - jnp.power(b2, step.astype(jnp.float32))

        def apply(value, m, v):
            mhat = m / corr1
            vhat = v / corr2
            return jnp.clip(value - jnp.float32(self.lr) * mhat / (jnp.sqrt(vhat) + eps), -20.0, 2.0)

        return jax.tree.map(apply, logvar, moment, second), moment, second, step

    def update(
        self,
        params: Params,
        targets: Targets,
        opt_state,
        batch: dict,
        rng: jax.Array,
        task_idx,
        pack: RegPack,
        ref: dict,
    ):
        rng_pi, rng_next, rng_aux, rng_eps = jax.random.split(rng, 4)
        eps = _eps_like(params.actor, rng_eps)

        def actor_loss(mean_and_var):
            means, logvar = mean_and_var
            sampled = _reparam(means, logvar, eps)
            sac_loss, logp = self._actor_sac(sampled, params, batch, rng_pi)
            kl = self._kl(means, logvar, pack)
            penalty = jnp.float32(self.coef) * kl
            return sac_loss + penalty, (sac_loss, logp, penalty)

        (actor_grads, logvar_grads), (pi_loss, logp, actor_reg) = jax.grad(
            actor_loss, has_aux=True
        )((params.actor, pack.vcl_logvar))

        def critic_loss(box: Critics):
            sampled = jax.lax.stop_gradient(_reparam(params.actor, pack.vcl_logvar, eps))
            sac_loss, q1_loss, q2_loss = self._critic_sac(
                box, params, targets, batch, rng_next, actor_params=sampled
            )
            return sac_loss, (q1_loss, q2_loss)

        critic_grads, (q1_loss, q2_loss) = jax.grad(critic_loss, has_aux=True)(
            Critics(params.critic1, params.critic2)
        )

        def alpha_only(log_alpha):
            per = self._alpha(log_alpha, batch["obs"])
            return -jnp.mean(per * jax.lax.stop_gradient(logp + self.target_entropy))

        alpha_loss, alpha_grads = jax.value_and_grad(alpha_only)(params.log_alpha)
        grads = Params(
            actor=actor_grads,
            critic1=critic_grads.critic1,
            critic2=critic_grads.critic2,
            log_alpha=alpha_grads,
        )
        updates, opt_state = self.tx.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        logvar, moment, second, step = self._adam_logvar(pack.vcl_logvar, logvar_grads, pack)
        pack = pack._replace(vcl_logvar=logvar, vcl_m=moment, vcl_v=second, vcl_step=step)

        def blend(target, online):
            return jax.tree.map(
                lambda left, right: self.polyak * left + (1.0 - self.polyak) * right,
                target,
                online,
            )

        targets = Targets(
            critic1=blend(targets.critic1, params.critic1),
            critic2=blend(targets.critic2, params.critic2),
        )
        metrics = {
            "pi_loss": pi_loss,
            "q1_loss": q1_loss,
            "q2_loss": q2_loss,
            "alpha_loss": alpha_loss,
            "bc_loss": actor_reg,
        }
        del rng_aux, task_idx, ref
        return params, targets, opt_state, pack, metrics


class OnlineEWC(EWC):
    """Schwarz equations (8) and (9).

    Each new Fisher is divided by its mean, then ``F* ← γ F* + F``. The
    penalty uses ``γ F*``, not the stored ``F*`` itself. One anchor, the
    latest MAP weights.
    """

    name = "online-ewc"
    online_gamma = 0.9

    def initial_pack(self, params: Params) -> RegPack:
        # The running Fisher lives in ``imp_actor``. Do not allocate per-task stacks.
        return RegularizedSAC.initial_pack(self, params)

    def _gamma_pack(self, pack: RegPack) -> RegPack:
        gamma = jnp.float32(self.online_gamma)
        return pack._replace(
            imp_actor=_scale(pack.imp_actor, gamma),
            imp_critic1=_scale(pack.imp_critic1, gamma),
            imp_critic2=_scale(pack.imp_critic2, gamma),
        )

    def actor_penalty(self, actor_params, params, targets, batch, ref, pack, rng_pi, rng_aux, task_idx):
        return _Quadratic.actor_penalty(
            self, actor_params, params, targets, batch, ref, self._gamma_pack(pack), rng_pi, rng_aux, task_idx
        )

    def critic_penalty(self, box, params, targets, batch, ref, pack, rng_next, rng_aux, task_idx):
        return _Quadratic.critic_penalty(
            self, box, params, targets, batch, ref, self._gamma_pack(pack), rng_next, rng_aux, task_idx
        )


class SI(_Quadratic):
    """Path-integral importance from the SAC gradient, not the regularized gradient.

    ``ω ← ω - g_task Δθ`` on every update, then
    ``Ω ← Ω + max(ω / ((θ* - θ_start)^2 + ξ), 0)``. The critic is free unless
    ``regularize_critic=True``.
    """

    name = "si"
    use_si = True


class L2Init(RegularizedSAC):
    """``Σ (θ - θ_init)^2``. The reference is the initialization, on every task."""

    name = "l2-init"
    regularize_alpha = True

    def actor_penalty(self, actor_params, params, targets, batch, ref, pack, rng_pi, rng_aux, task_idx):
        del params, targets, batch, ref, rng_pi, rng_aux, task_idx
        return jnp.float32(self.coef) * plain_sq(actor_params, pack.init_actor)

    def critic_penalty(self, box, params, targets, batch, ref, pack, rng_next, rng_aux, task_idx):
        del params, targets, batch, ref, rng_next, rng_aux, task_idx
        return jnp.float32(self.coef) * (
            plain_sq(box.critic1, pack.init_critic1) + plain_sq(box.critic2, pack.init_critic2)
        )

    def alpha_penalty(self, log_alpha, pack, task_idx):
        del task_idx
        return jnp.float32(self.coef) * jnp.sum(jnp.square(log_alpha - pack.init_alpha))


class WeightDecay(RegularizedSAC):
    """Decoupled AdamW on dense kernels. The decay does not enter Adam's moments.

    Biases and LayerNorm scales are left out. This is not the same run as an
    ``||θ||^2`` term inside the loss.
    """

    name = "weight-decay"
    decoupled_decay = True


class _MemoryPenalty(RegularizedSAC):
    stores_memory = True

    def _rows(self, pack, rng, n):
        return self._index(pack, rng, n)


class BehavioralCloning(_MemoryPenalty):
    """ClonEx algorithm 1: KL on the actor and squared error on both critics.

    Targets are the network outputs at the end of the finished task.
    ``D_KL(π || π_expert)`` uses the pre-tanh Gaussian. Each critic is
    evaluated at ``tanh(μ_expert)``, the action the expert used when the
    target Q was stored.
    """

    name = "bc"

    def actor_penalty(self, actor_params, params, targets, batch, ref, pack, rng_pi, rng_aux, task_idx):
        del params, targets, batch, rng_pi, task_idx
        index = self._rows(pack, rng_aux, ref["obs"].shape[0])
        mu, log_std = self.actor.apply(actor_params, pack.obs[index])
        kl = kl_diag_gaussian(mu, log_std, pack.mu[index], pack.log_std[index])
        return _previous(pack, jnp.float32(self.coef) * kl)

    def critic_penalty(self, box, params, targets, batch, ref, pack, rng_next, rng_aux, task_idx):
        del params, targets, batch, rng_next, task_idx
        index = self._rows(pack, rng_aux, ref["obs"].shape[0])
        obs = pack.obs[index]
        action = jax.lax.stop_gradient(jnp.tanh(pack.mu[index]))
        q1 = self.critic.apply(box.critic1, obs, action)
        q2 = self.critic.apply(box.critic2, obs, action)
        err = jnp.mean(jnp.square(q1 - pack.q1[index]) + jnp.square(q2 - pack.q2[index]))
        return _previous(pack, jnp.float32(self.coef) * err)


class PolicyKL(_MemoryPenalty):
    """``E[KL(π_θ || π_old)]`` on states from finished tasks.

    RECALL's auxiliary loss calls ``kl_divergence(current, expert)``, which is
    this direction. The Gaussian KL is unchanged by a shared invertible tanh.
    """

    name = "policy-kl"

    def actor_penalty(self, actor_params, params, targets, batch, ref, pack, rng_pi, rng_aux, task_idx):
        del params, targets, batch, rng_pi, task_idx
        index = self._rows(pack, rng_aux, ref["obs"].shape[0])
        mu, log_std = self.actor.apply(actor_params, pack.obs[index])
        kl = kl_diag_gaussian(mu, log_std, pack.mu[index], pack.log_std[index])
        return _previous(pack, jnp.float32(self.coef) * kl)


class ValueClone(_MemoryPenalty):
    """Squared error of the SAC soft value against the value stored at the task boundary.

    The expectation over actions is replaced by the deterministic action
    ``tanh(μ)``, with the squashed log-density at that action. The stored
    number is a constant. This is the SAC adaptation of CLEAR, which has a
    separate value head.
    """

    name = "value-clone"

    def critic_penalty(self, box, params, targets, batch, ref, pack, rng_next, rng_aux, task_idx):
        del targets, batch, rng_next, task_idx
        rng_idx, rng_act = jax.random.split(rng_aux)
        index = self._index(pack, rng_idx, ref["obs"].shape[0])
        obs = pack.obs[index]
        live = params._replace(critic1=box.critic1, critic2=box.critic2)
        value = self._soft_value(live, obs, rng_act)
        err = jnp.mean(jnp.square(value - pack.value[index]))
        return _previous(pack, jnp.float32(self.coef) * err)


class FeatureDistill(_MemoryPenalty):
    """C-NAV equation (1): squared distance to the frozen previous encoder.

    Both trunks see the same observations. The teacher is the actor at the
    end of the previous task. Gradients flow only through the current trunk.
    The paper sums over the trajectory; this is that sum divided by its length.
    """

    name = "feature-distill"

    def actor_penalty(self, actor_params, params, targets, batch, ref, pack, rng_pi, rng_aux, task_idx):
        del params, targets, ref, rng_pi, rng_aux, task_idx
        body = batch["obs"][:, :OBS_BODY]
        current = mlp_hidden(actor_params, body)
        teacher = mlp_hidden(pack.anchor_actor, body)
        err = jnp.mean(jnp.sum(jnp.square(current - jax.lax.stop_gradient(teacher)), axis=-1))
        return _previous(pack, jnp.float32(self.coef) * err)


class FeatureReplay(_MemoryPenalty):
    """C-NAV equation (2), on this actor.

    ``w_t = 1 + γ 1[a_t ≠ a_{t-1}]`` and the loss is ``-E[w log π(a_t | ·)]``.
    The paper's decoder reads the feature history ``h_{1:t}``. This actor is
    ``π(a | s)`` and has no sequence decoder, so the condition is the state.
    The indicator is inequality of the stored actions, not a distance threshold.
    """

    name = "feature-replay"
    pair_actions = True

    def actor_penalty(self, actor_params, params, targets, batch, ref, pack, rng_pi, rng_aux, task_idx):
        del params, targets, batch, rng_pi, task_idx
        index = self._rows(pack, rng_aux, ref["obs"].shape[0])
        mu, log_std = self.actor.apply(actor_params, pack.obs[index])
        logp = squashed_logprob(mu, log_std, pack.action[index])
        changed = jnp.any(
            jnp.abs(pack.action[index] - pack.prev_action[index]) > jnp.float32(0.0), axis=-1
        )
        weight = jnp.float32(1.0) + jnp.float32(self.fr_gamma) * changed.astype(jnp.float32)
        return _previous(pack, -jnp.float32(self.coef) * jnp.mean(weight * logp))


class ParsevalReg(RegularizedSAC):
    """``||W W^T - s I||_F^2`` on every trunk layer of the actor and both critics.

    The last linear layer is the task head and is not penalized. ``s`` is
    :attr:`parseval_scale`.
    """

    name = "parseval"

    def actor_penalty(self, actor_params, params, targets, batch, ref, pack, rng_pi, rng_aux, task_idx):
        del params, targets, batch, ref, pack, rng_pi, rng_aux, task_idx
        return jnp.float32(self.coef) * network_parseval(actor_params, self.parseval_scale)

    def critic_penalty(self, box, params, targets, batch, ref, pack, rng_next, rng_aux, task_idx):
        del params, targets, batch, ref, pack, rng_next, rng_aux, task_idx
        return jnp.float32(self.coef) * (
            network_parseval(box.critic1, self.parseval_scale) + network_parseval(box.critic2, self.parseval_scale)
        )


class DynIsometry(RegularizedSAC):
    """Weight-Gram isometry, applied as its own step after Adam.

    Adam's moments see only the SAC gradient. The isometry gradient is
    subtracted afterwards: ``θ ← θ - η m̂/(√v̂+ε) - η λ ∇R``.
    """

    name = "dyn-isometry"
    decoupled_iso = True


class PolicyChurn(RegularizedSAC):
    """KL change of the Gaussian policy since the previous update.

    CHAIN uses KL for a stochastic policy and the network before the last
    step as a constant target, because the post-update weights are not
    available while the loss is formed. ``lambda = beta EMA(|L_actor|) /
    (EMA(|R|) + eps)``. For SAC the paper's target relative scale beta is 5e-5.
    """

    name = "policy-churn"
    track_previous = True

    def _churn(self, actor_params, previous, obs):
        mu_now, log_std_now = self.actor.apply(actor_params, obs)
        mu_before, log_std_before = self.actor.apply(previous, obs)
        return kl_diag_gaussian(
            mu_now,
            log_std_now,
            jax.lax.stop_gradient(mu_before),
            jax.lax.stop_gradient(log_std_before),
        )

    def _lam(self, pack: RegPack):
        return jnp.float32(self.coef) * pack.ema_loss / (pack.ema_churn + jnp.float32(1e-8))

    def actor_penalty(self, actor_params, params, targets, batch, ref, pack, rng_pi, rng_aux, task_idx):
        del params, targets, batch, rng_pi, rng_aux, task_idx
        raw = self._churn(actor_params, pack.prev_actor, ref["obs"])
        return jax.lax.stop_gradient(self._lam(pack)) * raw

    def update(
        self,
        params: Params,
        targets: Targets,
        opt_state,
        batch: dict,
        rng: jax.Array,
        task_idx,
        pack: RegPack,
        ref: dict,
    ):
        raw = self._churn(params.actor, pack.prev_actor, ref["obs"])
        params, targets, opt_state, pack, metrics = RegularizedSAC.update(
            self, params, targets, opt_state, batch, rng, task_idx, pack, ref
        )
        decay = jnp.float32(0.99)
        pack = pack._replace(
            ema_loss=decay * pack.ema_loss + (jnp.float32(1.0) - decay) * jnp.abs(metrics["pi_loss"]),
            ema_churn=decay * pack.ema_churn + (jnp.float32(1.0) - decay) * jnp.abs(raw),
        )
        return params, targets, opt_state, pack, metrics


class ValueChurn(RegularizedSAC):
    """Squared change of each critic since the previous update, on a reference batch.

    CHAIN equation 5: ``R = 1/2 E[(Q_t - Q_{t-1})^2]`` for each critic. The
    previous network is a constant. The comparison is the last update, not the
    previous task.
    """

    name = "value-churn"
    track_previous = True

    def critic_penalty(self, box, params, targets, batch, ref, pack, rng_next, rng_aux, task_idx):
        del params, targets, batch, rng_next, rng_aux, task_idx

        def one(now, previous):
            q_now = self.critic.apply(now, ref["obs"], ref["action"])
            q_before = self.critic.apply(previous, ref["obs"], ref["action"])
            return jnp.mean(jnp.square(q_now - jax.lax.stop_gradient(q_before)))

        raw = jnp.float32(0.5) * (
            one(box.critic1, pack.prev_critic1) + one(box.critic2, pack.prev_critic2)
        )
        return jnp.float32(self.coef) * raw


# L2, EWC and MAS use the Continual World coefficients for an un-normalized sum.
# AdamW's coefficient is λ in ``θ ← θ - ηλθ``, so with η = 1e-3 a value of 1e-4
# shrinks kernels by about ten percent over a million steps.
# Parseval follows the official loss, including (64 / width)^2. At width 256
# that gradient is about 10 at initialization, so λ = 1e-4 adds about 0.001
# to the SAC gradient. Isometry is its own step: ||∇R|| is about 160 and
# λ = 1e-3 makes η λ ||∇R|| about 1.6e-4.
# Policy churn's coefficient is CHAIN's SAC target relative loss, 5e-5.
DEFAULT_COEF = {
    "l2": 1e5,
    "ewc": 1e4,
    "mas": 1e4,
    "vcl": 1.0,
    "online-ewc": 1e4,
    "si": 1.0,
    "l2-init": 0.1,
    "weight-decay": 1e-4,
    "bc": 1.0,
    "policy-kl": 1.0,
    "value-clone": 1.0,
    "feature-distill": 1.0,
    "feature-replay": 1.0,
    "parseval": 1e-4,
    "dyn-isometry": 1e-3,
    "policy-churn": 5e-5,
    "value-churn": 1.0,
}

REGULARIZERS = {
    "l2": L2Previous,
    "ewc": EWC,
    "mas": MAS,
    "vcl": VCL,
    "online-ewc": OnlineEWC,
    "si": SI,
    "l2-init": L2Init,
    "weight-decay": WeightDecay,
    "bc": BehavioralCloning,
    "policy-kl": PolicyKL,
    "value-clone": ValueClone,
    "feature-distill": FeatureDistill,
    "feature-replay": FeatureReplay,
    "parseval": ParsevalReg,
    "dyn-isometry": DynIsometry,
    "policy-churn": PolicyChurn,
    "value-churn": ValueChurn,
}


def make_agent(name: str, num_tasks: int, coef: float | None = None, **sac_kwargs) -> RegularizedSAC:
    if name not in REGULARIZERS:
        known = ", ".join(REGULARIZERS)
        raise KeyError(f"unknown regularizer {name}. known: {known}")
    if coef is None:
        coef = DEFAULT_COEF[name]
    return REGULARIZERS[name](num_tasks, coef=coef, **sac_kwargs)


def _gather_batch(buf: dict, idx) -> dict:
    return {
        "obs": buf["obs"][idx],
        "action": buf["action"][idx],
        "next_obs": buf["next_obs"][idx],
        "reward": buf["reward"][idx, 0],
        "done": buf["done"][idx, 0],
    }


def _sample_without_replacement(key, n, count: int):
    """``count`` distinct indices in ``[0, n)``.

    ``n`` is a traced buffer size, so the draw cannot allocate an array of
    length ``n``. Floyd sampling walks ``count`` steps and shifts each draw
    past the indices already taken.
    """
    count = int(count)
    sentinel = jnp.int32(2**30)
    chosen = jnp.full((count,), sentinel)

    def body(i, state):
        key, chosen = state
        key, sub = jax.random.split(key)
        pick = jax.random.randint(sub, (), jnp.int32(0), n - i)
        ordered = jnp.sort(chosen)

        def bump(j, value):
            return value + (ordered[j] <= value).astype(jnp.int32)

        pick = jax.lax.fori_loop(0, count, bump, pick)
        return key, chosen.at[i].set(pick)

    _key, chosen = jax.lax.fori_loop(0, count, body, (key, chosen))
    return chosen


def _sample_pair(key, size, batch_size: int):
    """Two batches drawn independently. Compiles as a pair of integer draws."""
    k1, k2 = jax.random.split(key)
    high = jnp.maximum(size, jnp.int32(1))
    return (
        jax.random.randint(k1, (batch_size,), 0, high),
        jax.random.randint(k2, (batch_size,), 0, high),
    )


def sample_train_and_ref(buf: dict, rng: jax.Array, batch_size: int, *, disjoint: bool = False):
    """Two batches.

    ``disjoint=True`` keeps them from sharing rows when the buffer is large
    enough. That path is a sequential draw, so only the churn penalties use it.
    Every other method takes two plain draws, which compile with the SAC step.
    """
    rng, key = jax.random.split(rng)
    size = buf["size"]
    if disjoint:
        need = batch_size * 2

        def apart(k):
            choice = _sample_without_replacement(k, size, need)
            return choice[:batch_size], choice[batch_size:]

        def overlap(k):
            return _sample_pair(k, size, batch_size)

        train_idx, ref_idx = jax.lax.cond(size >= jnp.int32(need), apart, overlap, key)
    else:
        train_idx, ref_idx = _sample_pair(key, size, batch_size)
    return _gather_batch(buf, train_idx), _gather_batch(buf, ref_idx)


def make_reg_updater(agent: RegularizedSAC, batch_size: int):
    metric_keys = ("pi_loss", "q1_loss", "q2_loss", "alpha_loss", "bc_loss")
    # A Python flag, so the sequential sampler is not traced into the other methods.
    disjoint = agent.name in ("policy-churn", "value-churn")
    record_diag = bool(agent.records_diag)

    @jax.jit
    def run(params, targets, opt_state, buf, rng, n_updates, task_idx, pack):
        metric_init = metric_keys
        if record_diag:
            metric_init = tuple(dict.fromkeys((*metric_keys, *ACTOR_DIAG_KEYS)))
        zeros = {key: jnp.array(0.0, dtype=jnp.float32) for key in metric_init}
        diag0 = {key: jnp.array(0.0, dtype=jnp.float32) for key in ACTOR_DIAG_KEYS}

        def cond(carry):
            return carry[0] < n_updates

        def body(carry):
            i, params, targets, opt_state, rng, pack, _metrics, diag_sum = carry
            rng, sample_rng, update_rng = jax.random.split(rng, 3)
            batch, ref = sample_train_and_ref(buf, sample_rng, batch_size, disjoint=disjoint)
            params, targets, opt_state, pack, metrics = agent.update(
                params, targets, opt_state, batch, update_rng, task_idx, pack, ref
            )
            if record_diag:
                diag_sum = {key: diag_sum[key] + metrics[key] for key in ACTOR_DIAG_KEYS}
            return i + 1, params, targets, opt_state, rng, pack, metrics, diag_sum

        _i, params, targets, opt_state, rng, pack, metrics, diag_sum = jax.lax.while_loop(
            cond,
            body,
            (jnp.array(0, dtype=jnp.int32), params, targets, opt_state, rng, pack, zeros, diag0),
        )
        return params, targets, opt_state, rng, pack, metrics, diag_sum

    return run
