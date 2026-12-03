"""Seventeen continual-learning penalties on the same multi-head SAC.

Each method is a ``SAC`` subclass. The SAC term is unchanged. The subclass
adds ``R`` to the actor, critic, or temperature loss:

    L_total = L_SAC + coef * R

Weight penalties that protect a previous solution are zero until the first
task has been consolidated. Plasticity penalties (init L2, weight decay,
Parseval, dynamical isometry, churn) are active from the first update.

EWC, online EWC, MAS and SI accumulate a diagonal importance. Each task's
new importance is rescaled to mean 1, so ``coef`` is comparable across those
methods and across L2. VCL uses the same Fisher as a Laplace precision on
top of a unit Gaussian prior, and its penalty is the diagonal KL.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax

from cw_sac import buffer as replay
from cw_sac.agent import (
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


def _tanh_ln_gain(z, scale, bias):
    """Diagonal gain of ``tanh(LayerNorm(z))`` w.r.t. the dense pre-activation."""
    y, inv = _layer_norm(z, scale, bias)
    dtanh = jnp.float32(1.0) - jnp.square(jnp.tanh(y))
    return dtanh * scale * inv


def gram_penalty(kernel, gain):
    """Mean squared gap between the smaller activated Gram matrix and ``I``.

    ``kernel`` has Flax's ``(in, out)`` layout. ``gain`` is the activation
    derivative, shaped ``(out,)`` or ``(batch, out)``. Parseval is this with
    a unit gain. Dynamical isometry uses the real derivative.
    """
    if gain.ndim == 1:
        gain = gain[None, :]
    in_f, out_f = kernel.shape
    if in_f <= out_f:
        g2 = jnp.mean(jnp.square(gain), axis=0)
        gram = jnp.matmul(kernel * g2, jnp.transpose(kernel))
        eye = jnp.eye(in_f, dtype=kernel.dtype)
    else:
        batch = jnp.float32(gain.shape[0])
        ggt = jnp.matmul(jnp.transpose(gain), gain) / batch
        wtw = jnp.matmul(jnp.transpose(kernel), kernel)
        gram = ggt * wtw
        eye = jnp.eye(out_f, dtype=kernel.dtype)
    return jnp.mean(jnp.square(gram - eye))


def network_parseval(params):
    p = params["params"]
    penalties = []
    mlp = p["MLP_0"]
    for name in ("Dense_0", "Dense_1", "Dense_2", "Dense_3"):
        kernel = mlp[name]["kernel"]
        penalties.append(gram_penalty(kernel, jnp.ones((kernel.shape[1],), dtype=kernel.dtype)))
    for name, layer in p.items():
        if name == "MLP_0":
            continue
        kernel = layer["kernel"]
        penalties.append(gram_penalty(kernel, jnp.ones((kernel.shape[1],), dtype=kernel.dtype)))
    return jnp.mean(jnp.stack(penalties))


def network_dyn_isometry(params, inputs):
    """Per-layer ``||J^T J - I||`` with the local activation derivative.

    The first-layer gain is the diagonal of ``tanh`` composed with LayerNorm.
    Off-diagonal LayerNorm terms are left out; the hidden layers use the
    leaky-ReLU derivative. Heads stay linear.
    """
    p = params["params"]
    mlp = p["MLP_0"]
    penalties = []
    kernel = mlp["Dense_0"]["kernel"]
    z = jnp.matmul(inputs, kernel) + mlp["Dense_0"]["bias"]
    gain = _tanh_ln_gain(z, mlp["LayerNorm_0"]["scale"], mlp["LayerNorm_0"]["bias"])
    penalties.append(gram_penalty(kernel, gain))
    h, _inv = _layer_norm(z, mlp["LayerNorm_0"]["scale"], mlp["LayerNorm_0"]["bias"])
    h = jnp.tanh(h)
    for name in ("Dense_1", "Dense_2", "Dense_3"):
        kernel = mlp[name]["kernel"]
        z = jnp.matmul(h, kernel) + mlp[name]["bias"]
        gain = jnp.where(z >= 0.0, jnp.float32(1.0), jnp.float32(0.2))
        penalties.append(gram_penalty(kernel, gain))
        h = jnp.where(z >= 0.0, z, jnp.float32(0.2) * z)
    for name, layer in p.items():
        if name == "MLP_0":
            continue
        kernel = layer["kernel"]
        ones = jnp.ones((h.shape[0], kernel.shape[1]), dtype=h.dtype)
        penalties.append(gram_penalty(kernel, ones))
    return jnp.mean(jnp.stack(penalties))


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


def _tree_count(tree) -> int:
    return int(sum(leaf.size for leaf in jax.tree.leaves(tree)))


def _add(left, right):
    return jax.tree.map(lambda a, b: a + b, left, right)


def _scale(tree, factor):
    factor = jnp.float32(factor)
    return jax.tree.map(lambda a: a * factor, tree)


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


def sum_squares(tree):
    total = jnp.float32(0.0)
    for leaf in jax.tree.leaves(tree):
        total = total + jnp.sum(jnp.square(leaf))
    return total


def _previous(pack, value):
    return jnp.where(pack.has_previous, value, jnp.float32(0.0))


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
    value: jax.Array
    feature: jax.Array
    next_feature: jax.Array
    mu: jax.Array
    log_std: jax.Array
    mem_size: jax.Array
    has_previous: jax.Array


class RegularizedSAC(SAC):
    """SAC update plus one penalty. Subclasses only change the penalty."""

    name = "base"
    half = False
    estimate = None
    online_gamma = None
    use_si = False
    imp_init = "zeros"
    regularize_alpha = False
    stores_memory = False

    def __init__(
        self,
        num_tasks: int,
        *,
        coef: float,
        per_task: int = 1024,
        stat_batch: int = 256,
        stat_chunk: int = 32,
        si_xi: float = 0.1,
        **sac_kwargs,
    ):
        super().__init__(num_tasks, **sac_kwargs)
        if stat_batch % stat_chunk != 0:
            raise ValueError("stat_batch must be divisible by stat_chunk")
        self.coef = float(coef)
        self.per_task = int(per_task)
        self.stat_batch = int(stat_batch)
        self.stat_chunk = int(stat_chunk)
        self.si_xi = float(si_xi)
        self.lr = float(sac_kwargs.get("lr", 1e-3))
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
            action=jnp.zeros((slots, 4), dtype=jnp.float32),
            value=jnp.zeros((slots,), dtype=jnp.float32),
            feature=jnp.zeros((slots, 256), dtype=jnp.float32),
            next_feature=jnp.zeros((slots, 256), dtype=jnp.float32),
            mu=jnp.zeros((slots, 4), dtype=jnp.float32),
            log_std=jnp.zeros((slots, 4), dtype=jnp.float32),
            mem_size=jnp.int32(0),
            has_previous=jnp.bool_(False),
        )

    def _alpha(self, log_alpha, obs):
        return jnp.squeeze(obs[:, OBS_BODY :] @ log_alpha, axis=-1)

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

    def _critic_sac(self, box: Critics, params, targets, batch, rng):
        pi_next, logp_next = self._sample(params.actor, batch["next_obs"], rng)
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

    def actor_penalty(self, actor_params, params, targets, batch, ref, pack, rng_pi, rng_aux):
        del actor_params, params, targets, batch, ref, pack, rng_pi, rng_aux
        return jnp.float32(0.0)

    def critic_penalty(self, box, params, targets, batch, ref, pack, rng_next, rng_aux):
        del box, params, targets, batch, ref, pack, rng_next, rng_aux
        return jnp.float32(0.0)

    def alpha_penalty(self, log_alpha, pack):
        del log_alpha, pack
        return jnp.float32(0.0)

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
        del task_idx
        rng_pi, rng_next, rng_aux = jax.random.split(rng, 3)
        before = params

        def actor_loss(actor_params):
            sac_loss, logp = self._actor_sac(actor_params, params, batch, rng_pi)
            penalty = self.actor_penalty(
                actor_params, params, targets, batch, ref, pack, rng_pi, rng_aux
            )
            return sac_loss + penalty, (sac_loss, logp, penalty)

        def critic_loss(box: Critics):
            sac_loss, q1_loss, q2_loss = self._critic_sac(box, params, targets, batch, rng_next)
            penalty = self.critic_penalty(
                box, params, targets, batch, ref, pack, rng_next, rng_aux
            )
            return sac_loss + penalty, (q1_loss, q2_loss, penalty)

        actor_grads, (pi_loss, logp, actor_reg) = jax.grad(actor_loss, has_aux=True)(params.actor)
        critic_grads, (q1_loss, q2_loss, critic_reg) = jax.grad(critic_loss, has_aux=True)(
            Critics(params.critic1, params.critic2)
        )

        def alpha_only(log_alpha):
            per = self._alpha(log_alpha, batch["obs"])
            sac = -jnp.mean(per * jax.lax.stop_gradient(logp + self.target_entropy))
            extra = self.alpha_penalty(log_alpha, pack)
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
        params = optax.apply_updates(params, updates)
        if self.use_si:
            pack = self._accumulate_si(pack, grads, before, params)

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
        return params, targets, opt_state, pack, metrics

    def _accumulate_si(self, pack: RegPack, grads: Params, before: Params, after: Params) -> RegPack:
        def one(omega, grad, old, new):
            return omega + grad * (old - new)

        return pack._replace(
            si_actor=jax.tree.map(one, pack.si_actor, grads.actor, before.actor, after.actor),
            si_critic1=jax.tree.map(one, pack.si_critic1, grads.critic1, before.critic1, after.critic1),
            si_critic2=jax.tree.map(one, pack.si_critic2, grads.critic2, before.critic2, after.critic2),
        )

    def _index(self, pack: RegPack, rng, n):
        limit = jnp.maximum(pack.mem_size, jnp.int32(1))
        return jax.random.randint(rng, (n,), 0, limit)

    def _reduce_grads(self, loss_one, params, obs, action, how: str):
        chunk = self.stat_chunk
        n_chunks = obs.shape[0] // chunk
        obs_c = obs[: n_chunks * chunk].reshape((n_chunks, chunk) + obs.shape[1:])
        act_c = action[: n_chunks * chunk].reshape((n_chunks, chunk) + action.shape[1:])

        def one_chunk(obs_b, act_b):
            grads = jax.vmap(jax.grad(loss_one), in_axes=(None, 0, 0))(params, obs_b, act_b)
            if how == "square":
                return jax.tree.map(lambda g: jnp.sum(jnp.square(g), axis=0), grads)
            return jax.tree.map(lambda g: jnp.sum(jnp.abs(g), axis=0), grads)

        def body(acc, xs):
            got = one_chunk(xs[0], xs[1])
            return jax.tree.map(lambda a, b: a + b, acc, got), None

        total, _ = jax.lax.scan(body, _zeros_like(params), (obs_c, act_c))
        denom = jnp.float32(n_chunks * chunk)
        return jax.tree.map(lambda x: x / denom, total)

    def _estimate_importance(self, params: Params, obs, action):
        how = "square" if self.estimate == "fisher" else "abs"

        def actor_one(actor_params, obs_i, act_i):
            if self.estimate == "fisher":
                mu, log_std = self.actor.apply(actor_params, obs_i[None])
                return squashed_logprob(mu, log_std, act_i[None])[0]
            mu, _log_std = self.actor.apply(actor_params, obs_i[None])
            return jnp.sum(jnp.square(mu))

        def critic_one(critic_params, obs_i, act_i):
            q = self.critic.apply(critic_params, obs_i[None], act_i[None])[0]
            if self.estimate == "fisher":
                return q
            return jnp.square(q)

        actor = self._reduce_grads(actor_one, params.actor, obs, action, how)
        critic1 = self._reduce_grads(critic_one, params.critic1, obs, action, how)
        critic2 = self._reduce_grads(critic_one, params.critic2, obs, action, how)
        count = _tree_count(actor) + _tree_count(critic1) + _tree_count(critic2)
        total = _tree_sum(actor) + _tree_sum(critic1) + _tree_sum(critic2)
        mean = total / jnp.float32(count)

        def scale(leaf):
            scaled = leaf / (mean + jnp.float32(1e-8))
            return jnp.where(mean > jnp.float32(1e-12), scaled, jnp.zeros_like(leaf))

        return jax.tree.map(scale, actor), jax.tree.map(scale, critic1), jax.tree.map(scale, critic2)

    def consolidate(self, params: Params, buf: dict, pack: RegPack, rng: jax.Array) -> RegPack:
        """Snapshot this task: anchor, importance, and a slice of its replay."""
        rng, mem_rng, stat_rng = jax.random.split(rng, 3)
        if self.stores_memory:
            pack = self._store_memory(params, replay.sample(buf, mem_rng, self.per_task), pack)
        if self.estimate is not None:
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

    def _fold_estimate(self, pack: RegPack, fresh) -> RegPack:
        actor, critic1, critic2 = fresh
        if self.online_gamma is None:
            return pack._replace(
                imp_actor=_add(pack.imp_actor, actor),
                imp_critic1=_add(pack.imp_critic1, critic1),
                imp_critic2=_add(pack.imp_critic2, critic2),
            )
        gamma = jnp.float32(self.online_gamma)
        return pack._replace(
            imp_actor=_add(_scale(pack.imp_actor, gamma), actor),
            imp_critic1=_add(_scale(pack.imp_critic1, gamma), critic1),
            imp_critic2=_add(_scale(pack.imp_critic2, gamma), critic2),
        )

    def _fold_si(self, params: Params, pack: RegPack) -> RegPack:
        xi = jnp.float32(self.si_xi)

        def one(omega, now, start, old):
            delta = now - start
            added = jnp.maximum(omega, 0.0) / (jnp.square(delta) + xi)
            return old + added

        raw_actor = jax.tree.map(one, pack.si_actor, params.actor, pack.si_start_actor, pack.imp_actor)
        raw_c1 = jax.tree.map(one, pack.si_critic1, params.critic1, pack.si_start_critic1, pack.imp_critic1)
        raw_c2 = jax.tree.map(one, pack.si_critic2, params.critic2, pack.si_start_critic2, pack.imp_critic2)
        # ``one`` already added the previous importance. Normalize only the new term.
        extra_actor = jax.tree.map(lambda raw, old: raw - old, raw_actor, pack.imp_actor)
        extra_c1 = jax.tree.map(lambda raw, old: raw - old, raw_c1, pack.imp_critic1)
        extra_c2 = jax.tree.map(lambda raw, old: raw - old, raw_c2, pack.imp_critic2)
        count = _tree_count(extra_actor) + _tree_count(extra_c1) + _tree_count(extra_c2)
        total = _tree_sum(extra_actor) + _tree_sum(extra_c1) + _tree_sum(extra_c2)
        mean = total / jnp.float32(count)

        def scale(leaf):
            scaled = leaf / (mean + jnp.float32(1e-8))
            return jnp.where(mean > jnp.float32(1e-12), scaled, jnp.zeros_like(leaf))

        return pack._replace(
            imp_actor=_add(pack.imp_actor, jax.tree.map(scale, extra_actor)),
            imp_critic1=_add(pack.imp_critic1, jax.tree.map(scale, extra_c1)),
            imp_critic2=_add(pack.imp_critic2, jax.tree.map(scale, extra_c2)),
            si_actor=_zeros_like(pack.si_actor),
            si_critic1=_zeros_like(pack.si_critic1),
            si_critic2=_zeros_like(pack.si_critic2),
        )

    def _store_memory(self, params: Params, batch: dict, pack: RegPack) -> RegPack:
        mu, log_std = self.actor.apply(params.actor, batch["obs"])
        deterministic = jnp.tanh(mu)
        q1 = self.critic.apply(params.critic1, batch["obs"], deterministic)
        q2 = self.critic.apply(params.critic2, batch["obs"], deterministic)
        value = jnp.minimum(q1, q2)
        feature = mlp_hidden(params.actor, batch["obs"][:, :OBS_BODY])
        next_feature = mlp_hidden(params.actor, batch["next_obs"][:, :OBS_BODY])
        n = int(batch["obs"].shape[0])
        start = int(jax.device_get(pack.mem_size))
        end = start + n
        if end > int(pack.obs.shape[0]):
            raise RuntimeError("regularizer memory is full")

        def put(dest, value):
            return dest.at[start:end].set(value)

        return pack._replace(
            obs=put(pack.obs, batch["obs"]),
            next_obs=put(pack.next_obs, batch["next_obs"]),
            action=put(pack.action, batch["action"]),
            value=put(pack.value, value),
            feature=put(pack.feature, feature),
            next_feature=put(pack.next_feature, next_feature),
            mu=put(pack.mu, mu),
            log_std=put(pack.log_std, log_std),
            mem_size=jnp.int32(end),
        )


def _quad(coef, half, tree, anchor, weight, pack):
    scale = jnp.float32(0.5 * coef if half else coef)
    return _previous(pack, scale * weighted_sq(tree, anchor, weight))


class _Quadratic(RegularizedSAC):
    def actor_penalty(self, actor_params, params, targets, batch, ref, pack, rng_pi, rng_aux):
        del params, targets, batch, ref, rng_pi, rng_aux
        return _quad(self.coef, self.half, actor_params, pack.anchor_actor, pack.imp_actor, pack)

    def critic_penalty(self, box, params, targets, batch, ref, pack, rng_next, rng_aux):
        del params, targets, batch, ref, rng_next, rng_aux
        return _quad(self.coef, self.half, box.critic1, pack.anchor_critic1, pack.imp_critic1, pack) + _quad(
            self.coef, self.half, box.critic2, pack.anchor_critic2, pack.imp_critic2, pack
        )

    def alpha_penalty(self, log_alpha, pack):
        if not self.regularize_alpha:
            return jnp.float32(0.0)
        scale = jnp.float32(0.5 * self.coef if self.half else self.coef)
        raw = jnp.sum(jnp.square(log_alpha - pack.anchor_alpha))
        return _previous(pack, scale * raw)


class L2Previous(_Quadratic):
    """``||θ - θ*||^2`` on every parameter, including temperature."""

    name = "l2"
    imp_init = "ones"
    regularize_alpha = True


class EWC(_Quadratic):
    """Diagonal empirical Fisher. ``(1/2) Σ F_i (θ_i - θ*_i)^2``."""

    name = "ewc"
    half = True
    estimate = "fisher"


class MAS(_Quadratic):
    """``Σ Ω_i (θ_i - θ*_i)^2`` with Ω the mean absolute output sensitivity."""

    name = "mas"
    estimate = "mas"


class VCL(_Quadratic):
    """Diagonal KL to the Laplace posterior of the finished tasks.

    Precision starts at the unit prior and adds the same normalized Fisher
    as EWC. During a task the variance is frozen, so the KL is
    ``(1/2) Σ (F_i + 1) (θ_i - θ*_i)^2``.
    """

    name = "vcl"
    half = True
    estimate = "fisher"
    imp_init = "ones"


class OnlineEWC(EWC):
    """One running Fisher, ``F ← γ F + F_new``, instead of a sum over tasks."""

    name = "online-ewc"
    online_gamma = 0.9


class SI(_Quadratic):
    """Synaptic Intelligence. Importance is the loss drop per squared step."""

    name = "si"
    use_si = True


class L2Init(RegularizedSAC):
    """``||θ - θ_init||^2``. Active on the first task, so the net can still move."""

    name = "l2-init"
    regularize_alpha = True

    def actor_penalty(self, actor_params, params, targets, batch, ref, pack, rng_pi, rng_aux):
        del params, targets, batch, ref, rng_pi, rng_aux
        return jnp.float32(self.coef) * plain_sq(actor_params, pack.init_actor)

    def critic_penalty(self, box, params, targets, batch, ref, pack, rng_next, rng_aux):
        del params, targets, batch, ref, rng_next, rng_aux
        return jnp.float32(self.coef) * (
            plain_sq(box.critic1, pack.init_critic1) + plain_sq(box.critic2, pack.init_critic2)
        )

    def alpha_penalty(self, log_alpha, pack):
        return jnp.float32(self.coef) * jnp.sum(jnp.square(log_alpha - pack.init_alpha))


class WeightDecay(RegularizedSAC):
    """``||θ||^2`` toward zero. A plasticity control, not an anti-forgetting term."""

    name = "weight-decay"
    regularize_alpha = True

    def actor_penalty(self, actor_params, params, targets, batch, ref, pack, rng_pi, rng_aux):
        del params, targets, batch, ref, pack, rng_pi, rng_aux
        return jnp.float32(self.coef) * sum_squares(actor_params)

    def critic_penalty(self, box, params, targets, batch, ref, pack, rng_next, rng_aux):
        del params, targets, batch, ref, pack, rng_next, rng_aux
        return jnp.float32(self.coef) * (sum_squares(box.critic1) + sum_squares(box.critic2))

    def alpha_penalty(self, log_alpha, pack):
        del pack
        return jnp.float32(self.coef) * jnp.sum(jnp.square(log_alpha))


class _MemoryPenalty(RegularizedSAC):
    stores_memory = True

    def _rows(self, pack, rng, n):
        index = self._index(pack, rng, n)
        return index


class BehavioralCloning(_MemoryPenalty):
    """``E[-log π_θ(a|s)]`` on actions stored from finished tasks."""

    name = "bc"

    def actor_penalty(self, actor_params, params, targets, batch, ref, pack, rng_pi, rng_aux):
        del params, targets, batch, rng_pi
        index = self._rows(pack, rng_aux, ref["obs"].shape[0])
        mu, log_std = self.actor.apply(actor_params, pack.obs[index])
        logp = squashed_logprob(mu, log_std, pack.action[index])
        return _previous(pack, -jnp.float32(self.coef) * jnp.mean(logp))


class PolicyKL(_MemoryPenalty):
    """``E[KL(π_old || π_θ)]`` on states from finished tasks."""

    name = "policy-kl"

    def actor_penalty(self, actor_params, params, targets, batch, ref, pack, rng_pi, rng_aux):
        del params, targets, batch, rng_pi
        index = self._rows(pack, rng_aux, ref["obs"].shape[0])
        mu, log_std = self.actor.apply(actor_params, pack.obs[index])
        kl = kl_diag_gaussian(pack.mu[index], pack.log_std[index], mu, log_std)
        return _previous(pack, jnp.float32(self.coef) * kl)


class ValueClone(_MemoryPenalty):
    """``E[(V_θ(s) - V_old(s))^2]``. ``V`` is the min Q at the deterministic action."""

    name = "value-clone"

    def critic_penalty(self, box, params, targets, batch, ref, pack, rng_next, rng_aux):
        del targets, batch, rng_next
        index = self._index(pack, rng_aux, ref["obs"].shape[0])
        obs = pack.obs[index]
        mu, _log_std = self.actor.apply(jax.lax.stop_gradient(params.actor), obs)
        q1 = self.critic.apply(box.critic1, obs, jnp.tanh(mu))
        q2 = self.critic.apply(box.critic2, obs, jnp.tanh(mu))
        err = jnp.mean(jnp.square(jnp.minimum(q1, q2) - pack.value[index]))
        return _previous(pack, jnp.float32(self.coef) * err)


class FeatureDistill(_MemoryPenalty):
    """``E ||h_θ(s) - h_old(s)||^2`` on the shared actor trunk."""

    name = "feature-distill"

    def actor_penalty(self, actor_params, params, targets, batch, ref, pack, rng_pi, rng_aux):
        del params, targets, batch, rng_pi
        index = self._index(pack, rng_aux, ref["obs"].shape[0])
        hidden = mlp_hidden(actor_params, pack.obs[index][:, :OBS_BODY])
        err = jnp.mean(jnp.square(hidden - pack.feature[index]))
        return _previous(pack, jnp.float32(self.coef) * err)


class FeatureReplay(_MemoryPenalty):
    """``E ||z_θ(s, s') - z_old||^2``. ``z`` is the trunk on the state and the next state."""

    name = "feature-replay"

    def actor_penalty(self, actor_params, params, targets, batch, ref, pack, rng_pi, rng_aux):
        del params, targets, rng_pi
        index = self._index(pack, rng_aux, ref["obs"].shape[0])
        hidden = mlp_hidden(actor_params, pack.obs[index][:, :OBS_BODY])
        nxt = mlp_hidden(actor_params, pack.next_obs[index][:, :OBS_BODY])
        err = jnp.mean(jnp.square(hidden - pack.feature[index])) + jnp.mean(
            jnp.square(nxt - pack.next_feature[index])
        )
        return _previous(pack, jnp.float32(self.coef) * err)


class ParsevalReg(RegularizedSAC):
    """Mean squared distance of each weight Gram matrix to ``I``."""

    name = "parseval"

    def actor_penalty(self, actor_params, params, targets, batch, ref, pack, rng_pi, rng_aux):
        del params, targets, batch, ref, pack, rng_pi, rng_aux
        return jnp.float32(self.coef) * network_parseval(actor_params)

    def critic_penalty(self, box, params, targets, batch, ref, pack, rng_next, rng_aux):
        del params, targets, batch, ref, pack, rng_next, rng_aux
        return jnp.float32(self.coef) * (
            network_parseval(box.critic1) + network_parseval(box.critic2)
        )


class DynIsometry(RegularizedSAC):
    """Same Gram penalty on each layer Jacobian, including the activation slope."""

    name = "dyn-isometry"

    def actor_penalty(self, actor_params, params, targets, batch, ref, pack, rng_pi, rng_aux):
        del params, targets, ref, pack, rng_pi, rng_aux
        return jnp.float32(self.coef) * network_dyn_isometry(actor_params, batch["obs"][:, :OBS_BODY])

    def critic_penalty(self, box, params, targets, batch, ref, pack, rng_next, rng_aux):
        del params, targets, ref, pack, rng_next, rng_aux
        critic_in = jnp.concatenate([batch["obs"][:, :OBS_BODY], batch["action"]], axis=-1)
        return jnp.float32(self.coef) * (
            network_dyn_isometry(box.critic1, critic_in) + network_dyn_isometry(box.critic2, critic_in)
        )


class _Churn(RegularizedSAC):
    stores_memory = True

    def _mix(self, pack, current, previous):
        return jnp.where(pack.has_previous, 0.5 * (current + previous), current)


class PolicyChurn(_Churn):
    """KL from the pre-step policy to the policy after one gradient step, on a reference batch."""

    name = "policy-churn"

    def actor_penalty(self, actor_params, params, targets, batch, ref, pack, rng_pi, rng_aux):
        del targets

        def sac_only(actor_step):
            loss, _logp = self._actor_sac(actor_step, params, batch, rng_pi)
            return loss

        grads = jax.grad(sac_only)(actor_params)
        updated = jax.tree.map(lambda value, grad: value - jnp.float32(self.lr) * grad, actor_params, grads)
        frozen = jax.lax.stop_gradient(actor_params)

        def shift(obs):
            mu_b, ls_b = self.actor.apply(frozen, obs)
            mu_a, ls_a = self.actor.apply(updated, obs)
            return kl_diag_gaussian(mu_b, ls_b, mu_a, ls_a)

        index = self._index(pack, rng_aux, ref["obs"].shape[0])
        mixed = self._mix(pack, shift(ref["obs"]), shift(pack.obs[index]))
        return jnp.float32(self.coef) * mixed


class ValueChurn(_Churn):
    """Squared Q change on a reference batch after one critic gradient step."""

    name = "value-churn"

    def critic_penalty(self, box, params, targets, batch, ref, pack, rng_next, rng_aux):
        def sac_only(step):
            loss, _q1, _q2 = self._critic_sac(step, params, targets, batch, rng_next)
            return loss

        grads = jax.grad(sac_only)(box)
        updated = jax.tree.map(lambda value, grad: value - jnp.float32(self.lr) * grad, box, grads)
        frozen = jax.lax.stop_gradient(box)

        def qmin(which, obs, action):
            q1 = self.critic.apply(which.critic1, obs, action)
            q2 = self.critic.apply(which.critic2, obs, action)
            return jnp.minimum(q1, q2)

        def shift(obs, action):
            return jnp.mean(jnp.square(qmin(updated, obs, action) - qmin(frozen, obs, action)))

        index = self._index(pack, rng_aux, ref["obs"].shape[0])
        mixed = self._mix(pack, shift(ref["obs"], ref["action"]), shift(pack.obs[index], pack.action[index]))
        return jnp.float32(self.coef) * mixed


# Coefficients are on the penalty as written (a sum over parameters, or a mean
# over the batch). Anchor methods use 1 so that a drift of about 0.01 per
# weight pushes back with a gradient comparable to a SAC step. Geometry and
# churn are scaled up because their raw gradients are much smaller than SAC.
# Weight decay stays light: it is a plasticity control, not an anchor.
DEFAULT_COEF = {
    "l2": 1.0,
    "ewc": 1.0,
    "mas": 1.0,
    "vcl": 1.0,
    "online-ewc": 1.0,
    "si": 1.0,
    "l2-init": 0.1,
    "weight-decay": 1e-2,
    "bc": 1.0,
    "policy-kl": 1.0,
    "value-clone": 1.0,
    "feature-distill": 1.0,
    "feature-replay": 1.0,
    "parseval": 50.0,
    "dyn-isometry": 50.0,
    "policy-churn": 10.0,
    "value-churn": 10.0,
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


def make_reg_updater(agent: RegularizedSAC, batch_size: int):
    metric_keys = ("pi_loss", "q1_loss", "q2_loss", "alpha_loss", "bc_loss")

    @jax.jit
    def run(params, targets, opt_state, buf, rng, n_updates, task_idx, pack):
        zeros = {key: jnp.array(0.0, dtype=jnp.float32) for key in metric_keys}

        def cond(carry):
            return carry[0] < n_updates

        def body(carry):
            i, params, targets, opt_state, rng, pack, _metrics = carry
            rng, sample_rng, ref_rng, update_rng = jax.random.split(rng, 4)
            batch = replay.sample(buf, sample_rng, batch_size)
            ref = replay.sample(buf, ref_rng, batch_size)
            params, targets, opt_state, pack, metrics = agent.update(
                params, targets, opt_state, batch, update_rng, task_idx, pack, ref
            )
            return i + 1, params, targets, opt_state, rng, pack, metrics

        _i, params, targets, opt_state, rng, pack, metrics = jax.lax.while_loop(
            cond,
            body,
            (jnp.array(0, dtype=jnp.int32), params, targets, opt_state, rng, pack, zeros),
        )
        return params, targets, opt_state, rng, pack, metrics

    return run
