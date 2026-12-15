"""Reproducible probe observations for representation and behavior comparisons.

In-distribution states are simulator trajectories: a random policy, and, when a
finished actor exists, that actor. Even episodes are the alignment split and
odd episodes are the evaluation split. Weight matching does not read either
split. CKA, SVCCA and behavior use the evaluation split only.

OOD states are resets from an expanded randomization box. Dimensions that the
task keeps fixed (usually height) are not expanded. Every kept observation is
the result of ``reset`` or of subsequent ``step`` calls, so it is a simulated
state. Non-finite rows are dropped.

The cross-task set takes the same number of evenly spaced rows from each
task's evaluation split. One shared matrix is what every actor sees.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from MTCWorldMJX.cw_benchmarks import CW_EPISODE_HORIZON

from cw_sac.agent import ACTION_DIM, OBS_BODY, SAC
from cw_sac.rollout import make_env
from geometry.checkpoints import load_actor
from geometry.config import ExperimentConfig
from geometry.layout import experiment_dir, is_complete, policy_dir, probe_dir, write_json
from train import _configure_gpu, _release_gpu


def _even_rows(observations: np.ndarray, count: int) -> np.ndarray:
    if len(observations) == 0 or count <= 0:
        return np.zeros((0, OBS_BODY), dtype=np.float32)
    if len(observations) <= count:
        return observations
    index = np.linspace(0, len(observations) - 1, count, dtype=int)
    return observations[index]


def _finite(observations: np.ndarray) -> np.ndarray:
    mask = np.isfinite(observations).all(axis=-1)
    return np.asarray(observations[mask], dtype=np.float32)


def _save_set(directory: Path, name: str, observations: np.ndarray) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.npy"
    np.save(path, np.asarray(observations, dtype=np.float32))
    return {"path": str(path), "count": int(len(observations)), "dim": OBS_BODY}


def _rollout_episodes(env, num_envs: int, n_episodes: int, seed: int, actor_params):
    agent = SAC(num_tasks=1)

    def reset_n(rng):
        return jax.vmap(env.reset)(jax.random.split(rng, num_envs))

    @jax.jit
    def random_episode(rng):
        rng, reset_rng = jax.random.split(rng)
        state = reset_n(reset_rng)

        def body(carry, _):
            state, rng = carry
            rng, key = jax.random.split(rng)
            action = jax.random.uniform(key, (num_envs, ACTION_DIM), minval=-1.0, maxval=1.0)
            state = jax.vmap(env.step)(state, action)
            return (state, rng), state.obs

        (_state, rng), obs = jax.lax.scan(body, (state, rng), None, length=CW_EPISODE_HORIZON)
        return rng, obs

    @jax.jit
    def policy_episode(rng, params):
        rng, reset_rng = jax.random.split(rng)
        state = reset_n(reset_rng)

        def body(carry, _):
            state, rng = carry
            rng, key = jax.random.split(rng)
            full = jnp.concatenate(
                [state.obs, jnp.ones((num_envs, 1), dtype=state.obs.dtype)],
                axis=-1,
            )
            action = agent.act(params, full, key, deterministic=False)
            state = jax.vmap(env.step)(state, action)
            return (state, rng), state.obs

        (_state, rng), obs = jax.lax.scan(body, (state, rng), None, length=CW_EPISODE_HORIZON)
        return rng, obs

    rng = jax.random.PRNGKey(seed)
    episodes = []
    for _index in range(n_episodes):
        if actor_params is None:
            rng, obs = random_episode(rng)
        else:
            rng, obs = policy_episode(rng, actor_params)
        episodes.append(np.asarray(jax.device_get(obs), dtype=np.float32))
    return episodes


def _split_episodes(episodes: list[np.ndarray], stride: int) -> tuple[np.ndarray, np.ndarray]:
    align_rows = []
    eval_rows = []
    for index, episode in enumerate(episodes):
        kept = episode[::stride].reshape(-1, OBS_BODY)
        if index % 2 == 0:
            align_rows.append(kept)
        else:
            eval_rows.append(kept)
    align = _finite(np.concatenate(align_rows, axis=0))
    evaluation = _finite(np.concatenate(eval_rows, axis=0))
    return align, evaluation


def _collect_ood(env, n_resets: int, n_steps: int, seed: int, expand: float) -> tuple[np.ndarray, dict]:
    low, high = env.random_reset_bounds()
    low_np = np.asarray(jax.device_get(low), dtype=np.float32)
    high_np = np.asarray(jax.device_get(high), dtype=np.float32)
    span = high_np - low_np
    grow = np.where(span > 1e-5, expand * span, 0.0).astype(np.float32)
    ood_low = low_np - grow
    ood_high = high_np + grow
    rng = np.random.default_rng(seed)
    batch = min(n_resets, 16)
    draws = []
    remaining = n_resets
    while remaining > 0:
        take = min(batch, remaining)
        draws.append(rng.uniform(ood_low, ood_high, size=(take, ood_low.shape[0])).astype(np.float32))
        remaining -= take
    rand_vecs = jnp.asarray(np.concatenate(draws, axis=0))

    def reset_one(key, rand_vec):
        return env.reset(key, rand_vec)

    @jax.jit
    def rollout(keys, rand_vecs):
        state = jax.vmap(reset_one)(keys, rand_vecs)

        def body(state, key):
            action = jax.random.uniform(key, (rand_vecs.shape[0], ACTION_DIM), minval=-1.0, maxval=1.0)
            state = jax.vmap(env.step)(state, action)
            return state, state.obs

        _state, stepped = jax.lax.scan(body, state, jax.random.split(jax.random.PRNGKey(seed + 1), n_steps))
        return state.obs, stepped

    keys = jax.random.split(jax.random.PRNGKey(seed), rand_vecs.shape[0])
    if n_steps <= 0:
        state = jax.vmap(reset_one)(keys, rand_vecs)
        rows = np.asarray(jax.device_get(state.obs), dtype=np.float32)
    else:
        reset_obs, stepped = rollout(keys, rand_vecs)
        reset_obs = np.asarray(jax.device_get(reset_obs), dtype=np.float32)
        stepped = np.asarray(jax.device_get(stepped), dtype=np.float32).transpose(1, 0, 2)
        rows = np.concatenate([reset_obs, stepped.reshape(-1, OBS_BODY)], axis=0)
    kept = _finite(rows)
    info = {
        "requested_resets": n_resets,
        "kept": int(len(kept)),
        "dropped_nonfinite": int(len(rows) - len(kept)),
        "expanded_axes": [int(index) for index, value in enumerate(grow) if value > 0],
        "ood_low": ood_low.tolist(),
        "ood_high": ood_high.tolist(),
    }
    return kept, info


def collect_task(cfg: ExperimentConfig, task: str, task_index: int) -> dict:
    directory = probe_dir(cfg) / task
    manifest = {"task": task}
    env = make_env(task, cfg.probe_num_envs)
    random_eps = _rollout_episodes(
        env,
        cfg.probe_num_envs,
        cfg.probe_episodes,
        cfg.probe_seed + 1000 + task_index,
        None,
    )
    align, evaluation = _split_episodes(random_eps, cfg.probe_stride)
    manifest["random_align"] = _save_set(directory, "random_align", align)
    manifest["random_eval"] = _save_set(directory, "random_eval", evaluation)
    del env
    _release_gpu({})

    policy_align = []
    policy_eval = []
    used_seeds = []
    for seed in cfg.seeds:
        run_dir = policy_dir(cfg, task, seed)
        final = run_dir / "actor_final.msgpack"
        if not is_complete(run_dir) or not final.exists():
            continue
        env = make_env(task, cfg.probe_num_envs)
        actor = load_actor(final)
        episodes = _rollout_episodes(
            env,
            cfg.probe_num_envs,
            cfg.probe_episodes,
            cfg.probe_seed + 17 * (task_index + 1) + seed,
            actor,
        )
        align, evaluation = _split_episodes(episodes, cfg.probe_stride)
        policy_align.append(align)
        policy_eval.append(evaluation)
        used_seeds.append(seed)
        del env, actor
        _release_gpu({})
    if policy_eval:
        manifest["policy_align"] = _save_set(directory, "policy_align", np.concatenate(policy_align, axis=0))
        manifest["policy_eval"] = _save_set(directory, "policy_eval", np.concatenate(policy_eval, axis=0))
        manifest["policy_seeds"] = used_seeds

    ood_env = make_env(task, 1)
    try:
        ood, ood_info = _collect_ood(
            ood_env,
            cfg.ood_resets,
            cfg.ood_steps,
            cfg.probe_seed + 2000 + task_index,
            cfg.ood_expand,
        )
    except Exception as exc:
        ood = np.zeros((0, OBS_BODY), dtype=np.float32)
        ood_info = {"error": f"{type(exc).__name__}: {exc}"}
    manifest["ood_eval"] = _save_set(directory, "ood_eval", ood)
    manifest["ood"] = ood_info
    del ood_env
    _release_gpu({})
    write_json(directory / "manifest.json", manifest)
    print(
        f"probes {task}  random {manifest['random_eval']['count']}  "
        f"policy {manifest.get('policy_eval', {}).get('count', 0)}  "
        f"ood {manifest['ood_eval']['count']}",
        flush=True,
    )
    return manifest


def _stack_cross(per_task: list[np.ndarray], per_task_cap: int) -> tuple[np.ndarray, np.ndarray]:
    capped = [_even_rows(rows, per_task_cap) for rows in per_task]
    count = min(len(rows) for rows in capped)
    if count == 0:
        return np.zeros((0, OBS_BODY), dtype=np.float32), np.zeros((0,), dtype=np.int32)
    pieces = [rows[:count] for rows in capped]
    ids = np.concatenate([np.full(count, index, dtype=np.int32) for index in range(len(pieces))])
    return np.concatenate(pieces, axis=0), ids


def build_cross_task(cfg: ExperimentConfig, manifests: list[dict]) -> dict:
    directory = probe_dir(cfg)
    summary = {"tasks": [item["task"] for item in manifests]}
    for source, align_key, eval_key in (
        ("policy", "policy_align", "policy_eval"),
        ("random", "random_align", "random_eval"),
    ):
        if any(eval_key not in item for item in manifests):
            continue
        align_rows = [np.load(item[align_key]["path"]) for item in manifests]
        eval_rows = [np.load(item[eval_key]["path"]) for item in manifests]
        align, align_ids = _stack_cross(align_rows, cfg.cross_task_per_task)
        evaluation, eval_ids = _stack_cross(eval_rows, cfg.cross_task_per_task)
        summary[f"cross_{source}_align"] = _save_set(directory, f"cross_{source}_align", align)
        summary[f"cross_{source}_eval"] = _save_set(directory, f"cross_{source}_eval", evaluation)
        np.save(directory / f"cross_{source}_eval_task_ids.npy", eval_ids)
        np.save(directory / f"cross_{source}_align_task_ids.npy", align_ids)
    ood_rows = []
    ood_ids = []
    for index, item in enumerate(manifests):
        rows = np.load(item["ood_eval"]["path"])
        capped = _even_rows(rows, cfg.cross_task_per_task)
        ood_rows.append(capped)
        ood_ids.append(np.full(len(capped), index, dtype=np.int32))
    if ood_rows:
        summary["cross_ood_eval"] = _save_set(directory, "cross_ood_eval", np.concatenate(ood_rows, axis=0))
        np.save(directory / "cross_ood_eval_task_ids.npy", np.concatenate(ood_ids))
    summary["eval_split"] = "odd episodes"
    summary["align_split"] = "even episodes"
    summary["note"] = (
        "CKA, SVCCA and behavior read the eval split. The align split is held "
        "out for any later method that fits a map on activations."
    )
    write_json(directory / "manifest.json", summary)
    return summary


def probes_command(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Collect probe observations")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    cfg = ExperimentConfig.load(args.config)
    experiment_dir(cfg).mkdir(parents=True, exist_ok=True)
    _configure_gpu()
    manifests = []
    for index, task in enumerate(cfg.tasks):
        manifests.append(collect_task(cfg, task, index))
    summary = build_cross_task(cfg, manifests)
    print(f"probes written to {probe_dir(cfg)}", flush=True)
    for key, value in summary.items():
        if isinstance(value, dict) and "count" in value:
            print(f"  {key} {value['count']}", flush=True)
    return 0
