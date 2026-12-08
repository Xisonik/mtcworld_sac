"""Batched MJX rollouts for one Continual World task.

Lanes of a single task step together and share the episode clock. The caller
keeps ``chunk_steps`` a divisor of the horizon, so a timeout lands on the
last step of a chunk and the caller resets after that chunk. The stored
``done`` flag stays 0 on a time-limit, which is the bootstrap Continual
World uses.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from MTCWorldMJX.cw_benchmarks import CW_EPISODE_HORIZON
from MTCWorldMJX.env_dict import make
from MTCWorldMJX.envs.sawyer_xyz import SawyerXYZConfig
from MTCWorldMJX.mt_benchmarks import vector_env_naconmax

from cw_sac.agent import ACTION_DIM, OBS_BODY, SAC


def make_env(name: str, num_envs: int):
    config = SawyerXYZConfig(
        max_path_length=CW_EPISODE_HORIZON,
        partially_observable=False,
        naconmax=vector_env_naconmax(num_envs),
    )
    env = make(name, config=config)
    if env.observation_size != OBS_BODY:
        raise RuntimeError(f"{name} observation is {env.observation_size}, expected {OBS_BODY}")
    return env


def _one_hot(obs: jax.Array, task_idx: int, num_tasks: int) -> jax.Array:
    eye = jnp.zeros((num_tasks,), dtype=obs.dtype).at[task_idx].set(1.0)
    tiled = jnp.broadcast_to(eye, (obs.shape[0], num_tasks))
    return jnp.concatenate([obs, tiled], axis=-1)


def make_task_fns(agent: SAC, env, task_idx: int, num_envs: int, num_eval: int):
    """Jitted collect and eval closed over this task's Sawyer env."""
    num_tasks = agent.num_tasks

    def reset_n(rng, n):
        return jax.vmap(env.reset)(jax.random.split(rng, n))

    @partial(jax.jit, static_argnames=("n_steps",))
    def collect(state, rng, actor_params, n_steps, task_env_steps, start_steps, ep_ret, ep_succ):
        def body(carry, _):
            state, rng, ep_ret, ep_succ, step_i, sums = carry
            rng, act_rng = jax.random.split(rng)
            obs = _one_hot(state.obs, task_idx, num_tasks)
            use_random = (task_env_steps + step_i * num_envs) < start_steps
            action = jax.lax.cond(
                use_random,
                lambda key: jax.random.uniform(
                    key, (num_envs, ACTION_DIM), minval=-1.0, maxval=1.0
                ),
                lambda key: agent.act(actor_params, obs, key, deterministic=False),
                act_rng,
            )
            nxt = jax.vmap(env.step)(state, action)
            done = (nxt.truncated + nxt.terminated) > 0
            ep_succ = ep_succ | (nxt.metrics["success"] >= 1.0)
            ep_ret = ep_ret + nxt.reward.astype(jnp.float32)

            transition = {
                "obs": obs,
                "action": action,
                "next_obs": _one_hot(nxt.obs, task_idx, num_tasks),
                "reward": nxt.reward.astype(jnp.float32),
                "done": nxt.terminated.astype(jnp.float32),
                "success": (nxt.metrics["success"] >= 1.0).astype(jnp.float32),
            }

            succ_sum, ret_sum, count, rew_sum = sums
            done_f = done.astype(jnp.float32)
            succ_sum = succ_sum + jnp.sum(jnp.where(done, ep_succ.astype(jnp.float32), 0.0))
            ret_sum = ret_sum + jnp.sum(jnp.where(done, ep_ret, 0.0))
            count = count + jnp.sum(done_f)
            rew_sum = rew_sum + jnp.sum(transition["reward"])

            ep_succ = jnp.where(done, jnp.zeros_like(ep_succ), ep_succ)
            ep_ret = jnp.where(done, jnp.zeros_like(ep_ret), ep_ret)
            state = nxt
            carry = (
                state,
                rng,
                ep_ret,
                ep_succ,
                step_i + 1,
                (succ_sum, ret_sum, count, rew_sum),
            )
            return carry, transition

        init_sums = (
            jnp.array(0.0, dtype=jnp.float32),
            jnp.array(0.0, dtype=jnp.float32),
            jnp.array(0.0, dtype=jnp.float32),
            jnp.array(0.0, dtype=jnp.float32),
        )
        (state, rng, ep_ret, ep_succ, _, sums), transitions = jax.lax.scan(
            body,
            (state, rng, ep_ret, ep_succ, jnp.array(0, dtype=jnp.int32), init_sums),
            None,
            length=n_steps,
        )
        return state, rng, ep_ret, ep_succ, transitions, sums

    @partial(jax.jit, static_argnames=("deterministic",))
    def evaluate(actor_params, rng, deterministic: bool):
        rng, reset_rng = jax.random.split(rng)
        state = reset_n(reset_rng, num_eval)

        def body(state, key):
            obs = _one_hot(state.obs, task_idx, num_tasks)
            action = agent.act(actor_params, obs, key, deterministic=deterministic)
            state = jax.vmap(env.step)(state, action)
            return state, (state.reward.astype(jnp.float32), state.metrics["success"] >= 1.0)

        _, (rewards, successes) = jax.lax.scan(
            body, state, jax.random.split(rng, CW_EPISODE_HORIZON)
        )
        ep_success = jnp.any(successes, axis=0).astype(jnp.float32)
        ep_return = jnp.sum(rewards, axis=0)
        return jnp.mean(ep_success), jnp.mean(ep_return)

    @jax.jit
    def initial_state(rng):
        state = reset_n(rng, num_envs)
        ep_ret = jnp.zeros((num_envs,), dtype=jnp.float32)
        ep_succ = jnp.zeros((num_envs,), dtype=jnp.bool_)
        return state, ep_ret, ep_succ

    return initial_state, collect, evaluate
