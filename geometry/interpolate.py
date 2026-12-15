"""Linear interpolation of two actors, before and after weight matching.

This module does not collect probes and does not compute CKA. With ``--eval``
it measures stochastic success of the interpolated actors in the simulator.
Without ``--eval`` it only records how far the interpolated distribution moves
from the first actor on a fixed Gaussian probe in observation space. That probe
is not a Meta-World state distribution; the success numbers are the simulator ones.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from geometry.actor_params import normalized_l2, flat_vector
from geometry.checkpoints import actor_variables, load_actor_tensors
from geometry.config import ExperimentConfig
from geometry.forward import distribution_on_probe
from geometry.layout import analysis_dir, policy_dir, read_json, write_json
from geometry.weight_matching import apply_permutation, lerp, weight_matching_restarts


def _curve(tensors_a: dict, tensors_b: dict, alphas: np.ndarray, obs: np.ndarray) -> list[dict]:
    mu_a, log_std_a, _acts = distribution_on_probe(tensors_a, obs)
    rows = []
    reference = flat_vector(tensors_a)
    for alpha in alphas:
        mixed = lerp(tensors_a, tensors_b, float(alpha))
        mu, log_std, _acts = distribution_on_probe(mixed, obs)
        rows.append(
            {
                "alpha": float(alpha),
                "normalized_l2_to_a": normalized_l2(reference, flat_vector(mixed)),
                "deterministic_action_l2_to_a": float(np.mean(np.linalg.norm(np.tanh(mu) - np.tanh(mu_a), axis=-1))),
                "mu_l2_to_a": float(np.mean(np.linalg.norm(mu - mu_a, axis=-1))),
                "log_std_l2_to_a": float(np.mean(np.linalg.norm(log_std - log_std_a, axis=-1))),
            }
        )
    return rows


def _success(task: str, tensors: dict, episodes: int, seed: int) -> dict:
    import jax

    from cw_sac.agent import SAC
    from cw_sac.rollout import make_env, make_task_fns
    from train import _block_scalar, _release_gpu

    agent = SAC(num_tasks=1)
    env = make_env(task, episodes)
    _initial, _collect, evaluate = make_task_fns(agent, env, 0, episodes, episodes)
    success, eval_return = evaluate(actor_variables(tensors), jax.random.PRNGKey(seed), False)
    result = {"stochastic_success": _block_scalar(success), "eval_return": _block_scalar(eval_return)}
    del env, evaluate
    _release_gpu({})
    return result


def interpolate_command(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Interpolate two independent actors")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed-a", type=int, required=True)
    parser.add_argument("--seed-b", type=int, required=True)
    parser.add_argument("--other-task", default=None)
    parser.add_argument("--points", type=int, default=11)
    parser.add_argument("--eval", action="store_true")
    args = parser.parse_args(argv)
    cfg = ExperimentConfig.load(args.config)
    task_b = args.task if args.other_task is None else args.other_task
    path_a = policy_dir(cfg, args.task, args.seed_a) / "actor_final.msgpack"
    path_b = policy_dir(cfg, task_b, args.seed_b) / "actor_final.msgpack"
    if not path_a.exists() or not path_b.exists():
        raise RuntimeError(f"missing final actor: {path_a} or {path_b}")
    tensors_a = load_actor_tensors(path_a)
    tensors_b = load_actor_tensors(path_b)
    perm = weight_matching_restarts(
        tensors_a,
        tensors_b,
        max_iter=cfg.weight_matching_iters,
        seed=0,
        restarts=cfg.weight_matching_restarts,
    )
    aligned = apply_permutation(tensors_b, perm)
    alphas = np.linspace(0.0, 1.0, args.points)
    obs = np.random.default_rng(0).normal(size=(128, 39)).astype(np.float32)
    payload = {
        "task_a": args.task,
        "seed_a": args.seed_a,
        "task_b": task_b,
        "seed_b": args.seed_b,
        "meta_a": read_json(path_a.parent / "meta.json").get("stochastic_success"),
        "meta_b": read_json(path_b.parent / "meta.json").get("stochastic_success"),
        "naive": _curve(tensors_a, tensors_b, alphas, obs),
        "aligned": _curve(tensors_a, aligned, alphas, obs),
        "probe": "128 standard-normal observation bodies, not simulator states",
    }
    if args.eval:
        payload["simulator"] = []
        tasks = [args.task] if task_b == args.task else [args.task, task_b]
        for alpha in alphas:
            naive = lerp(tensors_a, tensors_b, float(alpha))
            matched = lerp(tensors_a, aligned, float(alpha))
            row = {"alpha": float(alpha), "naive": {}, "aligned": {}}
            for task in tasks:
                row["naive"][task] = _success(task, naive, cfg.eval_episodes, args.seed_a)
                row["aligned"][task] = _success(task, matched, cfg.eval_episodes, args.seed_a)
            payload["simulator"].append(row)
            print(f"alpha {alpha:.2f} evaluated on {tasks}", flush=True)
    out = analysis_dir(cfg) / "interpolation"
    out.mkdir(parents=True, exist_ok=True)
    destination = out / f"{args.task}_s{args.seed_a}__{task_b}_s{args.seed_b}.json"
    write_json(destination, payload)
    print(destination)
    return 0
