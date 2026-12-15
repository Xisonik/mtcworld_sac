"""Train one SAC actor on one CW10 task.

The update, buffer, rollout and evaluation are the ones in ``train.py`` and
``cw_sac``. The only change in the learning problem is that each run has a
single head and a single task, so seeds do not share weights. Runs are not
written into the continual-learning ``experiments`` table.

A finished seed (``meta.json`` status ``complete`` and ``actor_final.msgpack``)
is skipped. An unfinished seed continues from ``train_state.msgpack`` and
``replay.npz``, which are deleted after the run completes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import jax
import jax.numpy as jnp
import numpy as np
from flax.serialization import from_bytes, to_bytes

from MTCWorldMJX.cw_benchmarks import CW_EPISODE_HORIZON, TASK_SEQS

from cw_sac import buffer as replay
from cw_sac.agent import OBS_BODY, SAC
from cw_sac.rollout import make_env, make_task_fns
from geometry.actor_params import ARCHITECTURE
from geometry.config import ExperimentConfig
from geometry.layout import (
    actor_step_path,
    experiment_dir,
    is_complete,
    meta_path,
    pid_alive,
    policy_dir,
    read_json,
    write_json,
)
from train import _block_scalar, _configure_gpu, _release_gpu, _task_env_steps, make_updater, updates_in_range

_MOSCOW = ZoneInfo("Europe/Moscow")
_CURVE_FIELDS = ("task_steps", "stochastic_success", "eval_return", "mean_reward")


def _fingerprint(cfg: ExperimentConfig, task: str, seed: int) -> str:
    payload = json.dumps(cfg.fingerprint_payload(task, seed), sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _write_bytes(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(to_bytes(payload))
    tmp.replace(path)


def _state_payload(params, targets, opt_state, rng, task_steps: int) -> dict:
    return {
        "actor": params.actor,
        "critic1": params.critic1,
        "critic2": params.critic2,
        "log_alpha": params.log_alpha,
        "target_critic1": targets.critic1,
        "target_critic2": targets.critic2,
        "opt_state": opt_state,
        "rng": rng,
        "task_steps": jnp.asarray(task_steps, dtype=jnp.int32),
    }


def _save_replay(path: Path, buf, task_steps: int) -> None:
    tmp = path.with_suffix(".tmp.npz")
    arrays = {key: np.asarray(jax.device_get(buf[key])) for key in buf}
    arrays["task_steps"] = np.asarray(task_steps, dtype=np.int32)
    np.savez(tmp, **arrays)
    tmp.replace(path)


def _load_replay(path: Path, task_steps: int) -> dict:
    with np.load(path) as data:
        stored = int(data["task_steps"])
        if stored != task_steps:
            raise RuntimeError(
                f"{path} was saved at step {stored}, but the training state is at {task_steps}"
            )
        return {key: jnp.asarray(data[key]) for key in ("obs", "action", "next_obs", "reward", "done", "ptr", "size", "max_size")}


def _append_curve(path: Path, task_steps: int, success: float, eval_return: float, mean_reward: float) -> None:
    with path.open("a", newline="") as handle:
        csv.writer(handle).writerow(
            (task_steps, f"{success:.6f}", f"{eval_return:.6f}", f"{mean_reward:.6f}")
        )


def _open_curve(path: Path, resume_steps: int) -> None:
    if resume_steps == 0 or not path.exists():
        with path.open("w", newline="") as handle:
            csv.writer(handle).writerow(_CURVE_FIELDS)
        return
    with path.open(newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if int(row["task_steps"]) < resume_steps]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_CURVE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _base_meta(cfg: ExperimentConfig, task: str, seed: int, fingerprint: str) -> dict:
    return {
        "status": "running",
        "task": task,
        "seed": seed,
        "fingerprint": fingerprint,
        "num_heads": 1,
        "observation_normalization": None,
        "architecture": ARCHITECTURE,
        "sac": cfg.fingerprint_payload(task, seed),
        "checkpoints": [],
        "created": datetime.now(_MOSCOW).isoformat(timespec="seconds"),
    }


def _claim(run_dir: Path) -> None:
    pid_path = run_dir / "pid"
    if pid_path.exists():
        try:
            pid = int(pid_path.read_text().strip())
        except ValueError:
            pid = -1
        if pid != os.getpid() and pid_alive(pid):
            raise RuntimeError(f"{run_dir} is already training as pid {pid}")
    pid_path.write_text(str(os.getpid()))


def _release_claim(run_dir: Path) -> None:
    pid_path = run_dir / "pid"
    if pid_path.exists():
        pid_path.unlink()


def train_seed(cfg: ExperimentConfig, task: str, seed: int, *, restart_incomplete: bool) -> str:
    if task not in TASK_SEQS["CW10"]:
        raise ValueError(f"{task} is not a CW10-v3 task")
    run_dir = policy_dir(cfg, task, seed)
    fingerprint = _fingerprint(cfg, task, seed)
    if is_complete(run_dir):
        meta = read_json(meta_path(run_dir))
        if meta.get("fingerprint") not in (None, fingerprint):
            print(
                f"skip {task} seed {seed}: complete, but fingerprint {meta.get('fingerprint')} "
                f"!= {fingerprint}",
                flush=True,
            )
        else:
            print(f"skip {task} seed {seed}: complete", flush=True)
        for leftover in (run_dir / "train_state.msgpack", run_dir / "replay.npz"):
            if leftover.exists():
                leftover.unlink()
        return "skipped"

    if restart_incomplete and run_dir.exists():
        for path in run_dir.iterdir():
            if path.is_file():
                path.unlink()

    run_dir.mkdir(parents=True, exist_ok=True)
    _claim(run_dir)
    try:
        return _train_claimed(cfg, task, seed, fingerprint, run_dir)
    finally:
        _release_claim(run_dir)


def _train_claimed(cfg: ExperimentConfig, task: str, seed: int, fingerprint: str, run_dir: Path) -> str:
    chunk_transitions = cfg.chunk_steps * cfg.num_envs
    planned_steps = _task_env_steps(cfg.steps, chunk_transitions)
    agent = SAC(
        1,
        lr=cfg.lr,
        gamma=cfg.gamma,
        polyak=cfg.polyak,
        target_std=cfg.target_std,
    )
    rng = jax.random.PRNGKey(seed)
    rng, init_rng = jax.random.split(rng)
    params, targets, opt_state = agent.init(init_rng)
    updater = make_updater(agent, cfg.batch_size)
    buf = replay.empty(cfg.replay_size, OBS_BODY + 1)
    task_steps = 0
    state_path = run_dir / "train_state.msgpack"
    replay_path = run_dir / "replay.npz"
    if state_path.exists():
        template = _state_payload(params, targets, opt_state, rng, 0)
        loaded = from_bytes(template, state_path.read_bytes())
        params = params._replace(
            actor=loaded["actor"],
            critic1=loaded["critic1"],
            critic2=loaded["critic2"],
            log_alpha=jnp.asarray(loaded["log_alpha"]),
        )
        targets = targets._replace(critic1=loaded["target_critic1"], critic2=loaded["target_critic2"])
        opt_state = loaded["opt_state"]
        rng = loaded["rng"]
        task_steps = int(np.asarray(jax.device_get(loaded["task_steps"])))
        if task_steps > 0:
            if not replay_path.exists():
                raise RuntimeError(f"{state_path} is at step {task_steps} but {replay_path} is missing")
            buf = _load_replay(replay_path, task_steps)
        meta = read_json(meta_path(run_dir)) if meta_path(run_dir).exists() else _base_meta(cfg, task, seed, fingerprint)
        if meta.get("fingerprint") not in (None, fingerprint):
            raise RuntimeError(
                f"{run_dir} fingerprint {meta.get('fingerprint')} does not match this config ({fingerprint})"
            )
        print(f"resume {task} seed {seed} from step {task_steps}", flush=True)
    else:
        meta = _base_meta(cfg, task, seed, fingerprint)
        write_json(meta_path(run_dir), meta)
        for stale in run_dir.glob("actor_step_*.msgpack"):
            stale.unlink()
        for stale_name in ("actor_final.msgpack", "critic_final.msgpack", "curve.csv"):
            stale = run_dir / stale_name
            if stale.exists():
                stale.unlink()

    print(f"loading {task} for seed {seed}", flush=True)
    env = make_env(task, cfg.num_envs)
    initial_state, collect, _evaluate = make_task_fns(agent, env, 0, cfg.num_envs, cfg.num_envs)
    eval_env = make_env(task, cfg.eval_episodes)
    _initial_eval, _collect_eval, evaluate = make_task_fns(
        agent, eval_env, 0, cfg.eval_episodes, cfg.eval_episodes
    )
    curve_path = run_dir / "curve.csv"
    _open_curve(curve_path, task_steps)

    def solved(success: float, step: int) -> bool:
        # Step 0 is the random initialization. A perfect score there is not a trained agent.
        return cfg.stop_at_success is not None and step > 0 and success >= cfg.stop_at_success

    def store_checkpoint(actor, step: int, success: float, eval_return: float) -> None:
        path = actor_step_path(run_dir, step)
        _write_bytes(path, actor)
        meta["checkpoints"] = [
            row for row in meta.get("checkpoints", []) if int(row["env_steps"]) != step
        ]
        meta["checkpoints"].append(
            {
                "file": path.name,
                "env_steps": step,
                "stochastic_success": success,
                "eval_return": eval_return,
            }
        )
        meta["checkpoints"].sort(key=lambda row: row["env_steps"])
        meta["stochastic_success"] = success
        meta["eval_return"] = eval_return
        meta["env_steps"] = step
        write_json(meta_path(run_dir), meta)
        if step > 0:
            _write_bytes(state_path, _state_payload(params, targets, opt_state, rng, step))
            _save_replay(replay_path, buf, step)

    def record(actor, step: int, mean_reward: float, *, save_actor: bool) -> tuple[float, float]:
        nonlocal rng, meta
        rng, eval_rng = jax.random.split(rng)
        success, eval_return = evaluate(actor, eval_rng, False)
        success = _block_scalar(success)
        eval_return = _block_scalar(eval_return)
        _append_curve(curve_path, step, success, eval_return, mean_reward)
        print(
            f"{task} seed {seed}  steps {step}  "
            f"test_success {success:.3f}  eval_return {eval_return:.3f}",
            flush=True,
        )
        if save_actor:
            store_checkpoint(actor, step, success, eval_return)
        return success, eval_return

    if task_steps == 0 and not actor_step_path(run_dir, 0).exists():
        record(params.actor, 0, 0.0, save_actor=True)

    # fold_in leaves the training key for the next collect. A resumed run then
    # continues from the key stored at the checkpoint instead of skipping one split.
    reset_rng = jax.random.fold_in(rng, jnp.uint32(task_steps + 1))
    state, ep_ret, ep_succ = initial_state(reset_rng)
    if task_steps == 0:
        buf = replay.reset(buf)
        opt_state = agent.reset_optimizer(params)
    last_log = task_steps
    last_ckpt_bucket = task_steps // cfg.checkpoint_every
    wall = time.perf_counter()
    logged_steps = task_steps

    stopped_early = False
    prior = meta.get("checkpoints") or []
    if prior and solved(float(prior[-1]["stochastic_success"]), task_steps):
        stopped_early = True
        print(
            f"stop {task} seed {seed} at step {task_steps}: "
            f"stochastic success already {float(prior[-1]['stochastic_success']):.3f}",
            flush=True,
        )

    while task_steps < cfg.steps and not stopped_early:
        state, rng, ep_ret, ep_succ, transitions, sums = collect(
            state,
            rng,
            params.actor,
            cfg.chunk_steps,
            jnp.int32(task_steps),
            jnp.int32(cfg.start_steps),
            ep_ret,
            ep_succ,
        )
        buf = replay.insert(buf, transitions)
        new_steps = chunk_transitions
        n_updates = updates_in_range(task_steps, task_steps + new_steps, cfg.update_after, cfg.update_every)
        task_steps += new_steps
        if n_updates:
            params, targets, opt_state, rng, _metrics = updater(
                params, targets, opt_state, buf, rng, jnp.int32(n_updates)
            )
        if (task_steps // cfg.num_envs) % CW_EPISODE_HORIZON == 0:
            rng, reset_rng = jax.random.split(rng)
            state, ep_ret, ep_succ = initial_state(reset_rng)

        need_log = task_steps - last_log >= cfg.log_every or task_steps >= cfg.steps
        ckpt_bucket = task_steps // cfg.checkpoint_every
        need_ckpt = ckpt_bucket > last_ckpt_bucket or task_steps >= cfg.steps
        if need_log or need_ckpt:
            _succ_sum, _ret_sum, _count, rew_sum = (_block_scalar(value) for value in sums)
            elapsed = time.perf_counter() - wall
            rate = (task_steps - logged_steps) / elapsed if elapsed > 0 else 0.0
            print(f"{task} seed {seed}  steps {task_steps}  {rate:.0f} env-steps/s", flush=True)
            success, eval_return = record(
                params.actor, task_steps, rew_sum / new_steps, save_actor=need_ckpt
            )
            if solved(success, task_steps):
                if not need_ckpt:
                    store_checkpoint(params.actor, task_steps, success, eval_return)
                stopped_early = True
                print(
                    f"stop {task} seed {seed} at step {task_steps}: "
                    f"stochastic success {success:.3f}",
                    flush=True,
                )
            if need_log:
                last_log = task_steps
            if need_ckpt:
                last_ckpt_bucket = ckpt_bucket
            logged_steps = task_steps
            wall = time.perf_counter()
            if stopped_early:
                break

    rng, eval_rng = jax.random.split(rng)
    det_success, _det_return = evaluate(params.actor, eval_rng, True)
    meta["deterministic_success"] = _block_scalar(det_success)
    meta["env_steps"] = task_steps
    meta["planned_env_steps"] = planned_steps
    if not meta.get("checkpoints"):
        raise RuntimeError(f"{run_dir} finished without an actor checkpoint")
    meta["stochastic_success"] = meta["checkpoints"][-1]["stochastic_success"]
    meta["stopped_early"] = stopped_early
    meta["stop_reason"] = "stochastic_success" if stopped_early else "budget"
    meta["status"] = "complete"
    meta["updated"] = datetime.now(_MOSCOW).isoformat(timespec="seconds")
    _write_bytes(run_dir / "actor_final.msgpack", params.actor)
    if cfg.save_critic:
        _write_bytes(
            run_dir / "critic_final.msgpack",
            {
                "actor": params.actor,
                "critic1": params.critic1,
                "critic2": params.critic2,
                "log_alpha": params.log_alpha,
                "target_critic1": targets.critic1,
                "target_critic2": targets.critic2,
            },
        )
    write_json(meta_path(run_dir), meta)
    for leftover in (state_path, replay_path):
        if leftover.exists():
            leftover.unlink()
    del env, eval_env, evaluate, collect, initial_state
    _release_gpu({})
    print(
        f"complete {task} seed {seed}  steps {task_steps}  "
        f"stop {meta['stop_reason']}  "
        f"stochastic {meta['stochastic_success']:.3f}  deterministic {meta['deterministic_success']:.3f}",
        flush=True,
    )
    return "complete"


def train_command(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Train independent single-task SAC actors")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--restart-incomplete", action="store_true")
    parser.add_argument("--task", default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)
    cfg = ExperimentConfig.load(args.config)
    tasks = cfg.tasks if args.task is None else [args.task]
    seeds = cfg.seeds if args.seed is None else [args.seed]
    unknown = [task for task in tasks if task not in cfg.tasks]
    if unknown:
        raise ValueError(f"--task {unknown} is not in the config")
    if args.seed is not None and args.seed not in cfg.seeds:
        raise ValueError(f"--seed {args.seed} is not in the config")
    root = experiment_dir(cfg)
    root.mkdir(parents=True, exist_ok=True)
    snapshot = root / "config.json"
    if not snapshot.exists():
        snapshot.write_text(Path(args.config).read_text())
    print("JAX devices:", jax.devices(), flush=True)
    print(f"{len(tasks)} tasks x {len(seeds)} seeds -> {root}", flush=True)
    if not args.dry_run:
        _configure_gpu()
    for task in tasks:
        for seed in seeds:
            run_dir = policy_dir(cfg, task, seed)
            if args.dry_run:
                state = "complete" if is_complete(run_dir) else "pending"
                print(f"dry-run {state}  {task} seed {seed}")
                continue
            train_seed(cfg, task, seed, restart_incomplete=args.restart_incomplete)
    return 0
