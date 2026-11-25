"""ClonEx on the multi-head SAC actor.

At the start of every task after the first, each existing head rolls out the
new environment. The head with the largest discounted return fills the
initial replay; later steps are the current head. The shared trunk and the
new head then train with SAC. A reverse KL keeps every finished head on the
snapshot taken from that task's replay when the task ended. Critics stay
multi-head, and only the current head's temperature is reinitialized.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from cw_sac import buffer as replay
from cw_sac.agent import OBS_BODY, SAC
from cw_sac.distill import ExpertMemory, append_expert, kl_diag_gaussian, obs_with_task


class ClonExBatch(NamedTuple):
    memory: ExpertMemory
    index: jax.Array


class ClonExSAC(SAC):
    """SAC whose actor loss adds behavioral cloning of finished tasks."""

    def __init__(self, num_tasks: int, *, cl_reg_coef: float = 1.0, expert_batch: int = 64, **sac_kwargs):
        super().__init__(num_tasks, **sac_kwargs)
        self.cl_reg_coef = cl_reg_coef
        self.expert_batch = expert_batch

    def policy_penalty(self, actor_params, task_idx, pack) -> jax.Array:
        del task_idx
        obs = obs_with_task(pack.memory.obs[pack.index], pack.memory.task[pack.index], self.num_tasks)
        mu, log_std = self.actor.apply(actor_params, obs)
        penalty = kl_diag_gaussian(
            mu, log_std, pack.memory.mu[pack.index], pack.memory.log_std[pack.index]
        )
        active = pack.memory.size > 0
        return jnp.where(active, penalty * jnp.float32(self.cl_reg_coef), jnp.float32(0.0))


def make_clonex_updater(agent: ClonExSAC, batch_size: int):
    metric_keys = ("pi_loss", "q1_loss", "q2_loss", "alpha_loss", "bc_loss")
    expert_batch = agent.expert_batch

    @jax.jit
    def run(params, targets, opt_state, buf, rng, n_updates, task_idx, memory):
        zeros = {key: jnp.array(0.0, dtype=jnp.float32) for key in metric_keys}

        def cond(carry):
            return carry[0] < n_updates

        def body(carry):
            i, params, targets, opt_state, rng, _metrics = carry
            rng, sample_rng, update_rng, bc_rng = jax.random.split(rng, 4)
            batch = replay.sample(buf, sample_rng, batch_size)
            index = jax.random.randint(
                bc_rng, (expert_batch,), 0, jnp.maximum(memory.size, jnp.int32(1))
            )
            params, targets, opt_state, metrics = agent.update(
                params, targets, opt_state, batch, update_rng, task_idx, ClonExBatch(memory, index)
            )
            return i + 1, params, targets, opt_state, rng, metrics

        _, params, targets, opt_state, rng, metrics = jax.lax.while_loop(
            cond,
            body,
            (jnp.array(0, dtype=jnp.int32), params, targets, opt_state, rng, zeros),
        )
        return params, targets, opt_state, rng, metrics

    return run


def reset_task_alpha(params, opt_state, task_idx: int):
    """New temperature for this head. Actor and critic Adam moments stay."""
    log_alpha = params.log_alpha.at[task_idx].set(jnp.ones((1,), dtype=jnp.float32))
    params = params._replace(log_alpha=log_alpha)
    adam, rest = opt_state
    zeros = jnp.zeros_like(adam.mu.log_alpha)
    adam = adam._replace(
        mu=adam.mu._replace(log_alpha=zeros),
        nu=adam.nu._replace(log_alpha=zeros),
    )
    return params, (adam, rest)


def snapshot_task(agent: SAC, memory: ExpertMemory, actor_params, buf, rng, task_idx: int, capacity: int):
    """Store this head's pre-tanh Gaussian on states drawn from its replay."""
    size = int(jax.device_get(buf["size"]))
    if size <= 0:
        raise RuntimeError("replay is empty, cannot snapshot the policy")
    idx = jax.random.choice(rng, size, (capacity,), replace=size < capacity)
    obs = buf["obs"][idx]
    mu, log_std = agent.actor.apply(actor_params, obs)
    return append_expert(memory, obs[:, :OBS_BODY], mu, log_std, task_idx)


def make_probe_collect(agent: SAC, env, num_envs: int):
    """Roll out one head in the current env and store the current task's one-hot.

    The acting head only chooses actions. The replay rows belong to the task
    being learned, so SAC updates that head rather than the one that explored.
    """
    num_tasks = agent.num_tasks
    gamma = jnp.float32(agent.gamma)

    @partial(jax.jit, static_argnames=("n_steps",))
    def collect(state, rng, actor_params, act_task, store_task, n_steps, t):
        def body(carry, _):
            state, rng, t, score = carry
            rng, act_rng = jax.random.split(rng)
            action = agent.act(
                actor_params,
                obs_with_task(state.obs, act_task, num_tasks),
                act_rng,
                deterministic=False,
            )
            nxt = jax.vmap(env.step)(state, action)
            reward = nxt.reward.astype(jnp.float32)
            score = score + jnp.sum(reward * jnp.power(gamma, t.astype(reward.dtype)))
            ended = (nxt.truncated + nxt.terminated) > 0
            t = jnp.where(ended, jnp.zeros_like(t), t + jnp.int32(1))
            transition = {
                "obs": obs_with_task(state.obs, store_task, num_tasks),
                "action": action,
                "next_obs": obs_with_task(nxt.obs, store_task, num_tasks),
                "reward": reward,
                "done": nxt.terminated.astype(jnp.float32),
            }
            return (nxt, rng, t, score), transition

        (state, rng, t, score), transitions = jax.lax.scan(
            body,
            (state, rng, t, jnp.float32(0.0)),
            None,
            length=n_steps,
        )
        return state, rng, t, score, transitions

    return collect
