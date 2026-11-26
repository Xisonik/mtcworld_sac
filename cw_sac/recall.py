"""RECALL on the multi-head SAC used by the rest of this repo.

The replay buffer is append-only. On later tasks each Adam step uses one
batch from the current task and one batch from everything before it; the
past SAC term is multiplied by the task index, which is how the reference
implementation scales that half. Before those tasks, every previous head
plays the new environment and the best head's actor outputs are copied onto
the new head. With carried critics, the critic head moves with it and the
target networks are set to the online critics. After a task, a fixed number
of its transitions are labeled with that head's pre-tanh Gaussian. Later
actor updates add the mean reverse KL toward those labels.

The actor head stays one linear layer. The critic shares the first 256
layer and then gives every task its own three hidden layers plus a scalar.
PopArt keeps a mean and a scale per task and normalizes the critic
backup. The actor reads the unnormalized value, on the same scale as the
reward and the temperature. After the Adam step, both the online critics
and the targets have their last layers rescaled so that value does not jump.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax
from flax import linen as nn

from cw_sac.agent import (
    ACTION_DIM,
    OBS_BODY,
    Critics,
    Params,
    SAC,
    Targets,
    _GLOROT,
    _gaussian_logprob,
    _squash,
)
from cw_sac.distill import obs_with_task

from MTCWorldMJX.cw_benchmarks import CW_EPISODE_HORIZON

POPART_BETA = 3e-4
_HEAD_WIDTHS = (256, 256, 256)
_HEAD_NAMES = {f"h{i}_kernel" for i in range(3)} | {f"h{i}_bias" for i in range(3)} | {"out_kernel", "out_bias"}


class PopArt(NamedTuple):
    """Per-task return mean and scale. Not trained by Adam and not copied with a head."""

    moment1: jax.Array
    moment2: jax.Array
    sigma: jax.Array


def initial_popart(num_tasks: int) -> PopArt:
    return PopArt(
        moment1=jnp.zeros((num_tasks, 1), dtype=jnp.float32),
        moment2=jnp.ones((num_tasks, 1), dtype=jnp.float32),
        sigma=jnp.ones((num_tasks, 1), dtype=jnp.float32),
    )


def _column(stats: jax.Array, one_hot: jax.Array) -> jax.Array:
    return jnp.squeeze(one_hot @ stats, axis=-1)


def unnormalize(value: jax.Array, one_hot: jax.Array, pop: PopArt) -> jax.Array:
    return value * _column(pop.sigma, one_hot) + _column(pop.moment1, one_hot)


def normalize(value: jax.Array, one_hot: jax.Array, pop: PopArt) -> jax.Array:
    return (value - _column(pop.moment1, one_hot)) / _column(pop.sigma, one_hot)


def update_popart(pop: PopArt, returns: jax.Array, one_hot: jax.Array) -> PopArt:
    """EMA of the unnormalized return, one mean and one second moment per task."""
    counts = jnp.sum(one_hot, axis=0)
    safe = jnp.maximum(counts, 1.0)
    moment1 = jnp.sum(returns[:, None] * one_hot, axis=0) / safe
    moment2 = jnp.sum((returns[:, None] ** 2) * one_hot, axis=0) / safe
    present = (counts > 0.0).astype(jnp.float32)[:, None]
    new_m1 = pop.moment1 + present * POPART_BETA * (moment1[:, None] - pop.moment1)
    new_m2 = pop.moment2 + present * POPART_BETA * (moment2[:, None] - pop.moment2)
    variance = jnp.maximum(new_m2 - new_m1 ** 2, 0.0)
    sigma = jnp.clip(jnp.sqrt(variance), 1e-4, 1e6)
    return PopArt(moment1=new_m1, moment2=new_m2, sigma=sigma)


def _rescale_last_layer(tree, old: PopArt, new: PopArt):
    """Keep the unnormalized critic value fixed when the return statistics move."""
    ratio = old.sigma / new.sigma
    shift = old.moment1 - new.moment1

    def one(path, leaf):
        name = getattr(path[-1], "key", None) if path else None
        if name == "out_kernel":
            return leaf * ratio[:, None, :]
        if name == "out_bias":
            return (leaf * old.sigma + shift) / new.sigma
        return leaf

    return jax.tree_util.tree_map_with_path(one, tree)


def copy_task_head(tree, src: int, dst: int):
    """Copy one task's critic MLP. The shared first layer stays put."""

    def one(path, leaf):
        name = getattr(path[-1], "key", None) if path else None
        if name in _HEAD_NAMES:
            return leaf.at[dst].set(leaf[src])
        return leaf

    return jax.tree_util.tree_map_with_path(one, tree)


class RecallCritic(nn.Module):
    """Shared first layer, then a three-layer head for each task."""

    num_heads: int

    @nn.compact
    def __call__(self, obs: jax.Array, action: jax.Array) -> jax.Array:
        one_hot = obs[:, OBS_BODY:]
        hidden = jnp.concatenate([obs[:, :OBS_BODY], action], axis=-1)
        hidden = nn.Dense(256, kernel_init=_GLOROT)(hidden)
        hidden = nn.LayerNorm(epsilon=1e-3)(hidden)
        hidden = nn.tanh(hidden)
        head = hidden
        for index, width in enumerate(_HEAD_WIDTHS):
            in_dim = 256 if index == 0 else _HEAD_WIDTHS[index - 1]
            kernel = self.param(
                f"h{index}_kernel",
                _GLOROT,
                (self.num_heads, in_dim, width),
            )
            bias = self.param(f"h{index}_bias", nn.initializers.zeros, (self.num_heads, width))
            if index == 0:
                head = jnp.einsum("bi,hio->bho", hidden, kernel) + bias[None, :, :]
            else:
                head = jnp.einsum("bhi,hio->bho", head, kernel) + bias[None, :, :]
            head = nn.leaky_relu(head, negative_slope=0.2)
        out_kernel = self.param("out_kernel", _GLOROT, (self.num_heads, _HEAD_WIDTHS[-1], 1))
        out_bias = self.param("out_bias", nn.initializers.zeros, (self.num_heads, 1))
        value = jnp.einsum("bhi,hio->bho", head, out_kernel) + out_bias[None, :, :]
        value = jnp.squeeze(value, axis=-1)
        return jnp.sum(value * one_hot, axis=-1)


class RecallMemory(NamedTuple):
    obs: jax.Array
    action: jax.Array
    mu: jax.Array
    log_std: jax.Array
    q1: jax.Array
    q2: jax.Array
    size: jax.Array


class ExpertBatch(NamedTuple):
    obs: jax.Array
    action: jax.Array
    mu: jax.Array
    log_std: jax.Array
    q1: jax.Array
    q2: jax.Array


def empty_memory(slots: int, obs_dim: int) -> RecallMemory:
    return RecallMemory(
        obs=jnp.zeros((slots, obs_dim), dtype=jnp.float32),
        action=jnp.zeros((slots, ACTION_DIM), dtype=jnp.float32),
        mu=jnp.zeros((slots, ACTION_DIM), dtype=jnp.float32),
        log_std=jnp.zeros((slots, ACTION_DIM), dtype=jnp.float32),
        q1=jnp.zeros((slots,), dtype=jnp.float32),
        q2=jnp.zeros((slots,), dtype=jnp.float32),
        size=jnp.int32(0),
    )


def kl_diag_gaussian_mean(mu1, log_std1, mu2, log_std2) -> jax.Array:
    """Mean over batch and action dims of KL(N1 || N2). Matches TF reduce_mean."""
    log_var_ratio = 2.0 * (log_std1 - log_std2)
    per_dim = jnp.exp(log_var_ratio) + (mu1 - mu2) ** 2 * jnp.exp(-2.0 * log_std2) - 1.0 - log_var_ratio
    return 0.5 * jnp.mean(per_dim)


def _clip_global(tree, max_norm: float):
    clipped, _state = optax.clip_by_global_norm(max_norm).update(tree, optax.EmptyState())
    return clipped


def copy_output_head(tree, src: int, dst: int, num_heads: int):
    """Copy one linear head onto another. Shared MLP leaves stay put.

    Actor outputs are interleaved as ``feature * num_heads + head``. A critic
    head is a single column, which is that same rule with one feature.
    """

    def one(path, leaf):
        if not hasattr(leaf, "shape") or leaf.ndim == 0:
            return leaf
        keys = tuple(getattr(key, "key", None) for key in path)
        if "MLP_0" in keys:
            return leaf
        width = int(leaf.shape[-1])
        if width % num_heads != 0:
            return leaf
        features = width // num_heads
        if features not in (1, ACTION_DIM):
            return leaf
        src_idx = jnp.arange(features) * num_heads + src
        dst_idx = jnp.arange(features) * num_heads + dst
        return leaf.at[..., dst_idx].set(leaf[..., src_idx])

    return jax.tree_util.tree_map_with_path(one, tree)


class RecallSAC(SAC):
    """SAC update with perfect-memory replay and an optional policy KL."""

    def __init__(
        self,
        num_tasks: int,
        *,
        policy_reg_coef: float = 10.0,
        value_reg_coef: float = 1.0,
        regularize_critic: bool = False,
        behavior_cloning: bool = True,
        clipnorm: float | None = 0.1,
        **sac_kwargs,
    ):
        super().__init__(num_tasks, **sac_kwargs)
        self.critic = RecallCritic(num_heads=num_tasks)
        self.policy_reg_coef = policy_reg_coef
        self.value_reg_coef = value_reg_coef
        self.regularize_critic = regularize_critic
        self.behavior_cloning = behavior_cloning
        self.clipnorm = clipnorm

    def adjust_gradients(self, grads: Params, task_idx, pack) -> Params:
        if self.clipnorm is None:
            return grads
        limit = float(self.clipnorm)
        critics = _clip_global(Critics(grads.critic1, grads.critic2), limit)
        return Params(
            actor=_clip_global(grads.actor, limit),
            critic1=critics.critic1,
            critic2=critics.critic2,
            log_alpha=_clip_global(grads.log_alpha, limit),
        )

    def recall_update(
        self,
        params: Params,
        targets: Targets,
        opt_state,
        popart: PopArt,
        current: dict,
        history: dict,
        rng: jax.Array,
        history_weight: jax.Array,
        bc_scale: jax.Array,
        expert: ExpertBatch | None,
    ):
        """One Adam step. ``history_weight`` is the current task index."""
        rng_pi, rng_next, rng_pi_h, rng_next_h = jax.random.split(rng, 4)

        def alpha_of(obs, log_alpha):
            return jnp.squeeze(obs[:, OBS_BODY:] @ log_alpha, axis=-1)

        def sample(actor_params, inputs, key):
            mu, log_std = self.actor.apply(actor_params, inputs)
            raw = mu + jax.random.normal(key, mu.shape) * jnp.exp(log_std)
            logp = _gaussian_logprob(raw, mu, log_std)
            return _squash(raw, logp)

        def actor_loss(actor_params):
            def sac_term(obs, key):
                pi, logp = sample(actor_params, obs, key)
                q1 = self.critic.apply(params.critic1, obs, pi)
                q2 = self.critic.apply(params.critic2, obs, pi)
                q = unnormalize(jnp.minimum(q1, q2), obs[:, OBS_BODY:], popart)
                alpha = jax.lax.stop_gradient(jnp.exp(alpha_of(obs, params.log_alpha)))
                return jnp.mean(alpha * logp - q), logp

            current_loss, logp = sac_term(current["obs"], rng_pi)
            history_loss, _hist_logp = sac_term(history["obs"], rng_pi_h)
            sac_loss = current_loss + history_weight * history_loss
            penalty = jnp.float32(0.0)
            if self.behavior_cloning and expert is not None:
                mu, log_std = self.actor.apply(actor_params, expert.obs)
                penalty = bc_scale * jnp.float32(self.policy_reg_coef) * kl_diag_gaussian_mean(
                    mu, log_std, expert.mu, expert.log_std
                )
            return sac_loss + penalty, (sac_loss, logp, penalty)

        def critic_loss(box: Critics):
            def piece(critic_params, obs, next_obs, action, reward, done, key):
                pi_next, logp_next = sample(params.actor, next_obs, key)
                tq1 = self.critic.apply(targets.critic1, next_obs, pi_next)
                tq2 = self.critic.apply(targets.critic2, next_obs, pi_next)
                alpha = jax.lax.stop_gradient(jnp.exp(alpha_of(next_obs, params.log_alpha)))
                raw = reward + self.gamma * (1.0 - done) * (
                    unnormalize(jnp.minimum(tq1, tq2), next_obs[:, OBS_BODY:], popart) - alpha * logp_next
                )
                backup = jax.lax.stop_gradient(normalize(raw, obs[:, OBS_BODY:], popart))
                q1 = self.critic.apply(critic_params.critic1, obs, action)
                q2 = self.critic.apply(critic_params.critic2, obs, action)
                q1_loss = 0.5 * jnp.mean((q1 - backup) ** 2)
                q2_loss = 0.5 * jnp.mean((q2 - backup) ** 2)
                return q1_loss, q2_loss, jax.lax.stop_gradient(raw)

            q1_c, q2_c, raw_c = piece(
                box,
                current["obs"],
                current["next_obs"],
                current["action"],
                current["reward"],
                current["done"],
                rng_next,
            )
            q1_h, q2_h, raw_h = piece(
                box,
                history["obs"],
                history["next_obs"],
                history["action"],
                history["reward"],
                history["done"],
                rng_next_h,
            )
            q1_loss = q1_c + history_weight * q1_h
            q2_loss = q2_c + history_weight * q2_h
            value_reg = jnp.float32(0.0)
            if self.regularize_critic and self.behavior_cloning and expert is not None:
                cur_q1 = self.critic.apply(box.critic1, expert.obs, expert.action)
                cur_q2 = self.critic.apply(box.critic2, expert.obs, expert.action)
                value_reg = 0.5 * jnp.mean((cur_q1 - expert.q1) ** 2) + 0.5 * jnp.mean(
                    (cur_q2 - expert.q2) ** 2
                )
            return q1_loss + q2_loss + bc_scale * jnp.float32(self.value_reg_coef) * value_reg, (
                q1_loss,
                q2_loss,
                value_reg,
                jnp.concatenate([raw_c, raw_h]),
                jnp.concatenate([current["obs"][:, OBS_BODY:], history["obs"][:, OBS_BODY:]]),
            )

        actor_grads, (pi_loss, logp, bc_loss) = jax.grad(actor_loss, has_aux=True)(params.actor)
        critic_grads, (q1_loss, q2_loss, value_reg, raw_return, raw_one_hot) = jax.grad(
            critic_loss, has_aux=True
        )(
            Critics(params.critic1, params.critic2)
        )

        def alpha_only(log_alpha):
            per = alpha_of(current["obs"], log_alpha)
            return -jnp.mean(per * jax.lax.stop_gradient(logp + self.target_entropy))

        alpha_loss, alpha_grads = jax.value_and_grad(alpha_only)(params.log_alpha)
        grads = self.adjust_gradients(
            Params(
                actor=actor_grads,
                critic1=critic_grads.critic1,
                critic2=critic_grads.critic2,
                log_alpha=alpha_grads,
            ),
            None,
            None,
        )
        # Step in the normalization the loss was computed in, then move both
        # the online critics and the targets onto the new PopArt scale.
        updates, opt_state = self.tx.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        new_popart = update_popart(popart, raw_return, raw_one_hot)
        params = params._replace(
            critic1=_rescale_last_layer(params.critic1, popart, new_popart),
            critic2=_rescale_last_layer(params.critic2, popart, new_popart),
        )
        targets = Targets(
            critic1=_rescale_last_layer(targets.critic1, popart, new_popart),
            critic2=_rescale_last_layer(targets.critic2, popart, new_popart),
        )

        def blend(target, online):
            return jax.tree.map(
                lambda left, right: self.polyak * left + (1.0 - self.polyak) * right, target, online
            )

        targets = Targets(
            critic1=blend(targets.critic1, params.critic1),
            critic2=blend(targets.critic2, params.critic2),
        )
        if self.regularize_critic and self.behavior_cloning:
            bc_loss = bc_loss + jnp.float32(self.value_reg_coef) * value_reg
        metrics = {
            "pi_loss": pi_loss,
            "q1_loss": q1_loss,
            "q2_loss": q2_loss,
            "alpha_loss": alpha_loss,
            "bc_loss": bc_loss,
            "popart_sigma": jnp.mean(new_popart.sigma),
        }
        return params, targets, opt_state, new_popart, metrics


def _take(buf: dict, idx: jax.Array) -> dict:
    return {
        "obs": buf["obs"][idx],
        "action": buf["action"][idx],
        "next_obs": buf["next_obs"][idx],
        "reward": buf["reward"][idx, 0],
        "done": buf["done"][idx, 0],
    }


def make_recall_updater(agent: RecallSAC, batch_size: int):
    """Adam steps that mix the current task with the perfect-memory past."""
    metric_keys = ("pi_loss", "q1_loss", "q2_loss", "alpha_loss", "bc_loss", "popart_sigma")

    @jax.jit
    def run(params, targets, opt_state, popart, buf, rng, n_updates, task_idx, task_start, memory):
        zeros = {key: jnp.array(0.0, dtype=jnp.float32) for key in metric_keys}
        weight = task_idx.astype(jnp.float32)

        def cond(carry):
            return carry[0] < n_updates

        def body(carry):
            i, params, targets, opt_state, popart, rng, _metrics = carry
            rng, cur_rng, his_rng, bc_rng, update_rng = jax.random.split(rng, 5)
            current = _take(
                buf, jax.random.randint(cur_rng, (batch_size,), task_start, buf["size"])
            )
            # Task 0 has no past. A one-row dummy is multiplied by a zero weight.
            past_end = jnp.maximum(task_start, jnp.int32(1))
            history = _take(buf, jax.random.randint(his_rng, (batch_size,), 0, past_end))
            expert = None
            if agent.behavior_cloning:
                index = jax.random.randint(
                    bc_rng, (batch_size,), 0, jnp.maximum(memory.size, jnp.int32(1))
                )
                expert = ExpertBatch(
                    obs=memory.obs[index],
                    action=memory.action[index],
                    mu=memory.mu[index],
                    log_std=memory.log_std[index],
                    q1=memory.q1[index],
                    q2=memory.q2[index],
                )
            bc_scale = (memory.size > 0).astype(jnp.float32)
            params, targets, opt_state, popart, metrics = agent.recall_update(
                params,
                targets,
                opt_state,
                popart,
                current,
                history,
                update_rng,
                weight,
                bc_scale,
                expert,
            )
            return i + 1, params, targets, opt_state, popart, rng, metrics

        _, params, targets, opt_state, popart, rng, metrics = jax.lax.while_loop(
            cond,
            body,
            (jnp.array(0, dtype=jnp.int32), params, targets, opt_state, popart, rng, zeros),
        )
        return params, targets, opt_state, popart, rng, metrics

    return run


def snapshot_task(agent: RecallSAC, memory: RecallMemory, params: Params, buf, rng, task_start: int, capacity: int):
    """Label ``capacity`` states from this task with the current head."""
    size = int(jax.device_get(buf["size"]))
    if size <= task_start:
        raise RuntimeError("the current task has no transitions to snapshot")
    idx = jax.random.randint(rng, (capacity,), task_start, size)
    obs = buf["obs"][idx]
    action = buf["action"][idx]
    mu, log_std = agent.actor.apply(params.actor, obs)
    q1 = agent.critic.apply(params.critic1, obs, action)
    q2 = agent.critic.apply(params.critic2, obs, action)
    start = int(jax.device_get(memory.size))
    slots = jnp.arange(start, start + capacity, dtype=jnp.int32)
    return memory._replace(
        obs=memory.obs.at[slots].set(obs),
        action=memory.action.at[slots].set(action),
        mu=memory.mu.at[slots].set(jax.lax.stop_gradient(mu)),
        log_std=memory.log_std.at[slots].set(jax.lax.stop_gradient(log_std)),
        q1=memory.q1.at[slots].set(jax.lax.stop_gradient(q1)),
        q2=memory.q2.at[slots].set(jax.lax.stop_gradient(q2)),
        size=jnp.int32(start + capacity),
    )


def make_return_probe(agent: SAC, env, num_envs: int):
    """Mean undiscounted return of one head over ``num_envs`` fresh episodes."""
    num_tasks = agent.num_tasks

    @jax.jit
    def run(actor_params, rng, act_task):
        rng, reset_rng = jax.random.split(rng)
        state = jax.vmap(env.reset)(jax.random.split(reset_rng, num_envs))

        def body(state, key):
            action = agent.act(
                actor_params,
                obs_with_task(state.obs, act_task, num_tasks),
                key,
                deterministic=False,
            )
            state = jax.vmap(env.step)(state, action)
            return state, state.reward.astype(jnp.float32)

        _state, rewards = jax.lax.scan(body, state, jax.random.split(rng, CW_EPISODE_HORIZON))
        return jnp.mean(jnp.sum(rewards, axis=0))

    return run


def transfer_head(params: Params, targets: Targets, src: int, dst: int, num_heads: int, carry_critic: bool):
    """Initialize head ``dst`` from head ``src`` before the new task trains."""
    actor = copy_output_head(params.actor, src, dst, num_heads)
    critic1 = params.critic1
    critic2 = params.critic2
    if carry_critic:
        critic1 = copy_task_head(params.critic1, src, dst)
        critic2 = copy_task_head(params.critic2, src, dst)
        targets = Targets(critic1=critic1, critic2=critic2)
    params = params._replace(actor=actor, critic1=critic1, critic2=critic2)
    return params, targets
