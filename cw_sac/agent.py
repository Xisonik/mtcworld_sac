"""Continual World finetuning SAC, in Flax.

Network and losses follow continualworld.sac (multi-head, task id hidden
from the MLP, per-task temperature). The observation body is the 39-dim
MetaWorld v3 vector; the one-hot is only used to select the head.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax
from flax import linen as nn

OBS_BODY = 39
ACTION_DIM = 4
LOG_STD_MIN = -20.0
LOG_STD_MAX = 2.0
_GLOROT = nn.initializers.glorot_uniform()


def target_entropy(action_dim: int, target_std: float) -> float:
    """Entropy of a diagonal Gaussian with the given per-dimension std."""
    one_dim = math.log(target_std * math.sqrt(2.0 * math.pi * math.e))
    return float(action_dim) * one_dim


def _choose_head(out: jax.Array, one_hot: jax.Array, num_heads: int) -> jax.Array:
    """Pick the task head. ``out`` is ``(batch, features * num_heads)``."""
    features = out.shape[-1] // num_heads
    grouped = out.reshape(out.shape[0], features, num_heads)
    selected = jnp.matmul(grouped, one_hot[:, :, None])
    return jnp.squeeze(selected, axis=-1)


def _gaussian_logprob(x: jax.Array, mu: jax.Array, log_std: jax.Array) -> jax.Array:
    pre = -0.5 * (
        ((x - mu) / (jnp.exp(log_std) + 1e-8)) ** 2
        + 2.0 * log_std
        + jnp.log(2.0 * jnp.pi)
    )
    return jnp.sum(pre, axis=-1)


def _squash(raw: jax.Array, logp: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Tanh squashing and the change-of-variables correction from SAC appendix C."""
    logp = logp - jnp.sum(
        2.0 * (jnp.log(2.0) - raw - jax.nn.softplus(-2.0 * raw)), axis=-1
    )
    return jnp.tanh(raw), logp


class MLP(nn.Module):
    """Four layers of 256. First block is LayerNorm + tanh, then leaky ReLU."""

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        for i, width in enumerate((256, 256, 256, 256)):
            x = nn.Dense(width, kernel_init=_GLOROT)(x)
            if i == 0:
                x = nn.LayerNorm(epsilon=1e-3)(x)
                x = nn.tanh(x)
            else:
                x = nn.leaky_relu(x, negative_slope=0.2)
        return x


class Actor(nn.Module):
    num_heads: int
    obs_body: int = OBS_BODY
    action_dim: int = ACTION_DIM

    @nn.compact
    def __call__(self, obs: jax.Array) -> tuple[jax.Array, jax.Array]:
        one_hot = obs[:, self.obs_body :]
        hidden = MLP()(obs[:, : self.obs_body])
        mu = nn.Dense(self.action_dim * self.num_heads, kernel_init=_GLOROT)(hidden)
        log_std = nn.Dense(self.action_dim * self.num_heads, kernel_init=_GLOROT)(hidden)
        mu = _choose_head(mu, one_hot, self.num_heads)
        log_std = _choose_head(log_std, one_hot, self.num_heads)
        log_std = jnp.clip(log_std, LOG_STD_MIN, LOG_STD_MAX)
        return mu, log_std


class Critic(nn.Module):
    num_heads: int
    obs_body: int = OBS_BODY

    @nn.compact
    def __call__(self, obs: jax.Array, action: jax.Array) -> jax.Array:
        one_hot = obs[:, self.obs_body :]
        hidden = MLP()(jnp.concatenate([obs[:, : self.obs_body], action], axis=-1))
        q = nn.Dense(self.num_heads, kernel_init=_GLOROT)(hidden)
        q = _choose_head(q, one_hot, self.num_heads)
        return q[..., 0]


class Params(NamedTuple):
    actor: dict
    critic1: dict
    critic2: dict
    log_alpha: jax.Array


class Critics(NamedTuple):
    critic1: dict
    critic2: dict


class Targets(NamedTuple):
    critic1: dict
    critic2: dict


class SAC:
    """One Adam step per call. Targets track the online critics with polyak."""

    def __init__(
        self,
        num_tasks: int,
        *,
        lr: float = 1e-3,
        gamma: float = 0.99,
        polyak: float = 0.995,
        target_std: float = 0.089,
    ):
        self.num_tasks = num_tasks
        self.gamma = gamma
        self.polyak = polyak
        self.target_entropy = target_entropy(ACTION_DIM, target_std)
        self.actor = Actor(num_heads=num_tasks)
        self.critic = Critic(num_heads=num_tasks)
        self.tx = optax.adam(lr, eps=1e-7)

    def init(self, rng: jax.Array) -> tuple[Params, Targets, optax.OptState]:
        obs = jnp.zeros((1, OBS_BODY + self.num_tasks), dtype=jnp.float32)
        action = jnp.zeros((1, ACTION_DIM), dtype=jnp.float32)
        r1, r2, r3 = jax.random.split(rng, 3)
        params = Params(
            actor=self.actor.init(r1, obs),
            critic1=self.critic.init(r2, obs, action),
            critic2=self.critic.init(r3, obs, action),
            log_alpha=jnp.ones((self.num_tasks, 1), dtype=jnp.float32),
        )
        targets = Targets(critic1=params.critic1, critic2=params.critic2)
        return params, targets, self.tx.init(params)

    def reset_optimizer(self, params: Params) -> optax.OptState:
        return self.tx.init(params)

    def act(
        self,
        actor_params,
        obs: jax.Array,
        rng: jax.Array,
        *,
        deterministic: bool,
    ) -> jax.Array:
        mu, log_std = self.actor.apply(actor_params, obs)
        if deterministic:
            return jnp.tanh(mu)
        raw = mu + jax.random.normal(rng, mu.shape) * jnp.exp(log_std)
        action, _ = _squash(raw, jnp.zeros(raw.shape[:1]))
        return action

    def adjust_gradients(self, grads: Params, task_idx, pack) -> Params:
        """Continual-learning hook. Finetuning returns the gradients unchanged."""
        return grads

    def policy_penalty(self, actor_params, task_idx, pack) -> jax.Array:
        """Extra term on the actor loss. Finetuning adds nothing."""
        del actor_params, task_idx, pack
        return jnp.zeros((), dtype=jnp.float32)

    def update(
        self,
        params: Params,
        targets: Targets,
        opt_state,
        batch: dict,
        rng: jax.Array,
        task_idx=None,
        pack=None,
    ):
        rng_pi, rng_next = jax.random.split(rng)
        obs = batch["obs"]
        next_obs = batch["next_obs"]
        action = batch["action"]
        reward = batch["reward"]
        done = batch["done"]
        one_hot = obs[:, OBS_BODY:]

        def alpha_per(log_alpha: jax.Array) -> jax.Array:
            return jnp.squeeze(one_hot @ log_alpha, axis=-1)

        def sample(actor_params, inputs, key):
            mu, log_std = self.actor.apply(actor_params, inputs)
            raw = mu + jax.random.normal(key, mu.shape) * jnp.exp(log_std)
            logp = _gaussian_logprob(raw, mu, log_std)
            return _squash(raw, logp)

        def actor_loss(actor_params):
            pi, logp = sample(actor_params, obs, rng_pi)
            q1 = self.critic.apply(params.critic1, obs, pi)
            q2 = self.critic.apply(params.critic2, obs, pi)
            alpha = jax.lax.stop_gradient(jnp.exp(alpha_per(params.log_alpha)))
            sac_loss = jnp.mean(alpha * logp - jnp.minimum(q1, q2))
            penalty = self.policy_penalty(actor_params, task_idx, pack)
            return sac_loss + penalty, (sac_loss, logp, penalty)

        def critic_loss(critic_params: Critics):
            pi_next, logp_next = sample(params.actor, next_obs, rng_next)
            tq1 = self.critic.apply(targets.critic1, next_obs, pi_next)
            tq2 = self.critic.apply(targets.critic2, next_obs, pi_next)
            alpha = jax.lax.stop_gradient(jnp.exp(alpha_per(params.log_alpha)))
            backup = jax.lax.stop_gradient(
                reward
                + self.gamma
                * (1.0 - done)
                * (jnp.minimum(tq1, tq2) - alpha * logp_next)
            )
            q1 = self.critic.apply(critic_params.critic1, obs, action)
            q2 = self.critic.apply(critic_params.critic2, obs, action)
            q1_loss = 0.5 * jnp.mean((q1 - backup) ** 2)
            q2_loss = 0.5 * jnp.mean((q2 - backup) ** 2)
            return q1_loss + q2_loss, (q1_loss, q2_loss)

        actor_grads, (pi_loss, logp, bc_loss) = jax.grad(actor_loss, has_aux=True)(params.actor)

        def critic_loss_box(box: Critics):
            return critic_loss(box)

        critic_grads, (q1_loss, q2_loss) = jax.grad(critic_loss_box, has_aux=True)(
            Critics(params.critic1, params.critic2)
        )

        def alpha_only(log_alpha):
            per = alpha_per(log_alpha)
            return -jnp.mean(per * jax.lax.stop_gradient(logp + self.target_entropy))

        alpha_loss, alpha_grads = jax.value_and_grad(alpha_only)(params.log_alpha)

        grads = self.adjust_gradients(
            Params(
                actor=actor_grads,
                critic1=critic_grads.critic1,
                critic2=critic_grads.critic2,
                log_alpha=alpha_grads,
            ),
            task_idx,
            pack,
        )
        updates, opt_state = self.tx.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)

        def blend(target, online):
            return jax.tree.map(lambda t, o: self.polyak * t + (1.0 - self.polyak) * o, target, online)

        targets = Targets(
            critic1=blend(targets.critic1, params.critic1),
            critic2=blend(targets.critic2, params.critic2),
        )
        metrics = {
            "pi_loss": pi_loss,
            "q1_loss": q1_loss,
            "q2_loss": q2_loss,
            "alpha_loss": alpha_loss,
            "bc_loss": bc_loss,
        }
        return params, targets, opt_state, metrics
