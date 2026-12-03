"""Finite-loss check for all seventeen regularizers. No environment."""

from __future__ import annotations

import os

os.environ["JAX_PLATFORMS"] = "cpu"

import jax
import jax.numpy as jnp
import numpy as np

from cw_sac import buffer as replay
from cw_sac.agent import OBS_BODY, _choose_head
from cw_sac.regularize import REGULARIZERS, mlp_hidden, make_agent


def _tree_norm(tree) -> float:
    total = 0.0
    for leaf in jax.tree.leaves(tree):
        total += float(np.sum(np.square(np.asarray(jax.device_get(leaf)))))
    return float(np.sqrt(total))


def check_trunk(num_tasks: int) -> None:
    agent = make_agent("l2", num_tasks, coef=0.0, per_task=8, stat_batch=8, stat_chunk=8)
    params, _targets, _opt = agent.init(jax.random.PRNGKey(0))
    obs = jax.random.normal(jax.random.PRNGKey(1), (4, OBS_BODY + num_tasks))
    action = jax.random.normal(jax.random.PRNGKey(2), (4, 4))
    hidden = mlp_hidden(params.actor, obs[:, :OBS_BODY])
    head = params.actor["params"]["Dense_0"]
    mu = _choose_head(hidden @ head["kernel"] + head["bias"], obs[:, OBS_BODY:], num_tasks)
    mu_net, _log_std = agent.actor.apply(params.actor, obs)
    if not np.allclose(np.asarray(mu), np.asarray(mu_net), atol=1e-5):
        raise SystemExit("actor trunk does not match Actor.apply")
    critic_in = jnp.concatenate([obs[:, :OBS_BODY], action], axis=-1)
    hidden_c = mlp_hidden(params.critic1, critic_in)
    head_c = params.critic1["params"]["Dense_0"]
    q = _choose_head(hidden_c @ head_c["kernel"] + head_c["bias"], obs[:, OBS_BODY:], num_tasks)[:, 0]
    q_net = agent.critic.apply(params.critic1, obs, action)
    if not np.allclose(np.asarray(q), np.asarray(q_net), atol=1e-5):
        raise SystemExit("critic trunk does not match Critic.apply")
    print("trunk matches the modules")


def _batch(rng, num_tasks, batch):
    rng, k1, k2, k3 = jax.random.split(rng, 4)
    obs = jax.random.normal(k1, (batch, OBS_BODY + num_tasks))
    # One-hot so the head selection is a real task.
    obs = obs.at[:, OBS_BODY:].set(0)
    obs = obs.at[:, OBS_BODY].set(1)
    return {
        "obs": obs,
        "action": jnp.tanh(jax.random.normal(k2, (batch, 4))),
        "next_obs": obs,
        "reward": jax.random.normal(k3, (batch,)),
        "done": jnp.zeros((batch,), dtype=jnp.float32),
    }


def check_one(name: str) -> None:
    num_tasks = 2
    batch_n = 8
    agent = make_agent(
        name,
        num_tasks,
        per_task=8,
        stat_batch=8,
        stat_chunk=8,
        lr=1e-3,
        gamma=0.99,
        polyak=0.995,
        target_std=0.089,
    )
    rng = jax.random.PRNGKey(0)
    rng, init_rng = jax.random.split(rng)
    params, targets, opt_state = agent.init(init_rng)
    pack = agent.initial_pack(params)
    buf = replay.empty(64, OBS_BODY + num_tasks)
    transitions = _batch(rng, num_tasks, 32)
    buf = replay.insert(
        buf,
        {
            "obs": transitions["obs"],
            "action": transitions["action"],
            "next_obs": transitions["next_obs"],
            "reward": transitions["reward"],
            "done": transitions["done"],
        },
    )
    rng, sample_rng, ref_rng, step_rng = jax.random.split(rng, 4)
    batch = replay.sample(buf, sample_rng, batch_n)
    ref = replay.sample(buf, ref_rng, batch_n)
    params, targets, opt_state, pack, metrics = agent.update(
        params, targets, opt_state, batch, step_rng, jnp.int32(0), pack, ref
    )
    for key, value in metrics.items():
        number = float(np.asarray(jax.device_get(value)))
        if not np.isfinite(number):
            raise SystemExit(f"{name} first update {key} is {number}")
    pack = agent.consolidate(params, buf, pack, jax.random.PRNGKey(3))
    if not bool(jax.device_get(pack.has_previous)):
        raise SystemExit(f"{name} consolidate did not arm the penalty")
    rng, sample_rng, ref_rng, step_rng = jax.random.split(rng, 4)
    batch = replay.sample(buf, sample_rng, batch_n)
    ref = replay.sample(buf, ref_rng, batch_n)
    _params, _targets, _opt, pack, metrics = agent.update(
        params, targets, opt_state, batch, step_rng, jnp.int32(1), pack, ref
    )
    for key, value in metrics.items():
        number = float(np.asarray(jax.device_get(value)))
        if not np.isfinite(number):
            raise SystemExit(f"{name} second update {key} is {number}")
    reg = float(np.asarray(jax.device_get(metrics["bc_loss"])))
    print(f"{name:16} reg {reg:.6f}  pi {float(np.asarray(metrics['pi_loss'])):.3f}")


def main() -> None:
    check_trunk(2)
    if tuple(REGULARIZERS) != tuple(REGULARIZERS.keys()):
        raise SystemExit("registry is not a stable mapping")
    if len(REGULARIZERS) != 17:
        raise SystemExit(f"expected 17 regularizers, found {len(REGULARIZERS)}")
    for name in REGULARIZERS:
        check_one(name)
    print("all 17 regularizers finite")


if __name__ == "__main__":
    main()
