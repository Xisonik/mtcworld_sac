"""Reset-Distill on CW10, CW20, CW30, CW40 or CW50 with the MTCWorldMJX SAC actor.

Two phases. Each task first trains a fresh SAC from a random initialization
on that task alone: that reset is what avoids negative transfer. The expert
then rolls out ``expert_obs`` deterministic observations. After every expert
exists, one multi-head actor is trained offline. Head 0 is copied from the
first expert. Each later task minimizes KL(teacher || student) on that
expert's observations plus KL(student || stored expert) on a mixed batch
from the previous tasks. The stored rows are the teacher's pre-tanh
Gaussian,  ``expert_buffer_size`` per task. Critics are not distilled.

The online loop matches ``train.py``: 128 lanes, one Adam step per env step
after the warmup, buffer and Adam reset because the network is new anyway.
The reported matrix is the offline actor, stochastic, ``eval_episodes``
episodes, same protocol as finetuning and PackNet.
"""

from __future__ import annotations

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")

import argparse
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.serialization import from_bytes, to_bytes

from MTCWorldMJX.cw_benchmarks import CW_EPISODE_HORIZON, CW_STEPS_PER_TASK, TASK_SEQS

from cw_sac import buffer as replay
from cw_sac.agent import OBS_BODY, SAC
from cw_sac.distill import (
    append_expert,
    copy_trunk_and_head0,
    empty_memory,
    make_distill_epoch,
    np_size,
    obs_with_task,
    precompute_gaussian,
)
from cw_sac.rollout import make_env, make_task_fns
from train import (
    _append_curve,
    _begin_experiment,
    _block_scalar,
    _configure_gpu,
    _open_curve,
    _release_gpu,
    _scores_dict,
    _task_env_steps,
    _update_experiment,
    make_updater,
    updates_in_range,
)


def _sci2int(text: str) -> int:
    return int(float(text))


def _expert_dir(log_dir: Path) -> Path:
    return log_dir / "experts"


def _expert_actor_path(log_dir: Path, task_idx: int) -> Path:
    return _expert_dir(log_dir) / f"task_{task_idx}.msgpack"


def _expert_obs_path(log_dir: Path, task_idx: int) -> Path:
    return _expert_dir(log_dir) / f"task_{task_idx}_obs.npy"


def _memory_path(log_dir: Path) -> Path:
    return log_dir / "expert_memory.npz"


def _save_actor(path: Path, actor_params) -> None:
    path.write_bytes(to_bytes({"actor": actor_params}))


def _load_actor(path: Path, template):
    loaded = from_bytes({"actor": template}, path.read_bytes())
    return loaded["actor"]


def _save_memory(path: Path, memory) -> None:
    size = np_size(memory.size)
    np.savez(
        path,
        obs=np.asarray(jax.device_get(memory.obs[:size])),
        mu=np.asarray(jax.device_get(memory.mu[:size])),
        log_std=np.asarray(jax.device_get(memory.log_std[:size])),
        task=np.asarray(jax.device_get(memory.task[:size])),
    )


def _load_memory(path: Path, slots: int):
    data = np.load(path)
    memory = empty_memory(slots)
    size = int(data["obs"].shape[0])
    if size > slots:
        raise ValueError(f"{path} has {size} rows, capacity is {slots}")
    return memory._replace(
        obs=memory.obs.at[:size].set(jnp.asarray(data["obs"])),
        mu=memory.mu.at[:size].set(jnp.asarray(data["mu"])),
        log_std=memory.log_std.at[:size].set(jnp.asarray(data["log_std"])),
        task=memory.task.at[:size].set(jnp.asarray(data["task"], dtype=jnp.int32)),
        size=jnp.int32(size),
    )


def _require_experts(log_dir: Path, tasks: list[str]) -> None:
    missing = []
    for task_idx, name in enumerate(tasks):
        actor = _expert_actor_path(log_dir, task_idx)
        obs = _expert_obs_path(log_dir, task_idx)
        if not actor.exists() or not obs.exists():
            missing.append(f"{task_idx} {name}")
    if missing:
        raise FileNotFoundError(
            "missing experts for " + ", ".join(missing) + f" under {_expert_dir(log_dir)}"
        )


def _collect_observations(agent: SAC, env, actor_params, rng, num_obs: int, num_envs: int) -> np.ndarray:
    """Deterministic episodes. The stored array is the 39-dim body, no one-hot."""

    @jax.jit
    def rollout(params, key):
        key, reset_key = jax.random.split(key)
        state = jax.vmap(env.reset)(jax.random.split(reset_key, num_envs))

        def body(state, step_key):
            obs = state.obs
            mu, _log_std = agent.actor.apply(params, obs_with_task(obs, jnp.int32(0), 1))
            state = jax.vmap(env.step)(state, jnp.tanh(mu))
            return state, obs

        _state, obs = jax.lax.scan(body, state, jax.random.split(key, CW_EPISODE_HORIZON))
        return obs

    out = np.empty((num_obs, OBS_BODY), dtype=np.float32)
    filled = 0
    while filled < num_obs:
        rng, key = jax.random.split(rng)
        chunk = np.asarray(jax.device_get(rollout(actor_params, key)), dtype=np.float32)
        flat = chunk.reshape(-1, OBS_BODY)
        take = min(int(flat.shape[0]), num_obs - filled)
        out[filled : filled + take] = flat[:take]
        filled += take
        print(f"  observations {filled}/{num_obs}", flush=True)
    return out


def _check_head0(student: SAC, student_actor, expert: SAC, expert_actor, obs: np.ndarray) -> None:
    batch = jnp.asarray(obs[: min(32, obs.shape[0])])
    student_mu, student_log_std = student.actor.apply(
        student_actor, obs_with_task(batch, jnp.int32(0), student.num_tasks)
    )
    expert_mu, expert_log_std = expert.actor.apply(expert_actor, obs_with_task(batch, jnp.int32(0), 1))
    delta = max(
        float(np.max(np.abs(np.asarray(student_mu - expert_mu)))),
        float(np.max(np.abs(np.asarray(student_log_std - expert_log_std)))),
    )
    print(f"task 0 head copy  max abs diff {delta:.3e}", flush=True)
    if delta > 1e-4:
        raise RuntimeError(f"head 0 does not match the copied expert (max abs diff {delta})")


def train_experts(args: argparse.Namespace, tasks: list[str], log_dir: Path, history: dict) -> int:
    num_tasks = len(tasks)
    chunk_transitions = args.chunk_steps * args.num_envs
    expert = SAC(
        1,
        lr=args.lr,
        gamma=args.gamma,
        polyak=args.polyak,
        target_std=args.target_std,
    )
    updater = make_updater(expert, args.batch_size)
    success_path = _expert_dir(log_dir) / "success.json"
    if args.expert_start == 0 or not success_path.exists():
        expert_success: list[float] = []
    else:
        expert_success = json.loads(success_path.read_text())[: args.expert_start]
    done_steps = args.expert_start * _task_env_steps(args.steps_per_task, chunk_transitions)

    for task_idx, name in enumerate(tasks):
        if task_idx < args.expert_start:
            continue
        print(f"loading {name}", flush=True)
        env = make_env(name, args.num_envs)
        initial_state, collect, _evaluate = make_task_fns(
            expert, env, 0, args.num_envs, args.num_envs
        )
        eval_env = make_env(name, args.eval_episodes)
        _, _, current_eval = make_task_fns(expert, eval_env, 0, args.eval_episodes, args.eval_episodes)
        rng = jax.random.fold_in(jax.random.PRNGKey(args.seed), task_idx)
        rng, init_rng = jax.random.split(rng)
        params, targets, opt_state = expert.init(init_rng)
        buf = replay.empty(args.replay_size, OBS_BODY + 1)
        print(f"expert {task_idx} {name}: reset", flush=True)
        rng, reset_rng = jax.random.split(rng)
        state, ep_ret, ep_succ = initial_state(reset_rng)
        task_steps = 0
        last_log = 0
        wall = time.perf_counter()
        logged_steps = 0
        test_success = None

        while task_steps < args.steps_per_task:
            state, rng, ep_ret, ep_succ, transitions, sums = collect(
                state,
                rng,
                params.actor,
                args.chunk_steps,
                jnp.int32(task_steps),
                jnp.int32(args.start_steps),
                ep_ret,
                ep_succ,
            )
            buf = replay.insert(buf, transitions)
            new_steps = chunk_transitions
            n_updates = updates_in_range(
                task_steps, task_steps + new_steps, args.update_after, args.update_every
            )
            task_steps += new_steps
            metrics = None
            if n_updates:
                params, targets, opt_state, rng, metrics = updater(
                    params, targets, opt_state, buf, rng, jnp.int32(n_updates)
                )
            if (task_steps // args.num_envs) % CW_EPISODE_HORIZON == 0:
                rng, reset_rng = jax.random.split(rng)
                state, ep_ret, ep_succ = initial_state(reset_rng)

            if task_steps - last_log >= args.log_every or task_steps >= args.steps_per_task:
                succ_sum, ret_sum, count, rew_sum = (_block_scalar(x) for x in sums)
                elapsed = time.perf_counter() - wall
                rate = (task_steps - logged_steps) / elapsed if elapsed > 0 else 0.0
                message = f"expert {task_idx} {name}  steps {task_steps}  {rate:.0f} env-steps/s"
                if count > 0:
                    message += f"  ep_success {succ_sum / count:.3f}  ep_return {ret_sum / count:.3f}"
                message += f"  mean_reward {rew_sum / new_steps:.3f}"
                if metrics is not None:
                    message += (
                        f"  pi {_block_scalar(metrics['pi_loss']):.3f}"
                        f"  q1 {_block_scalar(metrics['q1_loss']):.3f}"
                    )
                rng, eval_rng = jax.random.split(rng)
                test_success = _block_scalar(current_eval(params.actor, eval_rng, False)[0])
                message += f"  test_success {test_success:.3f}"
                print(message, flush=True)
                last_log = task_steps
                logged_steps = task_steps
                wall = time.perf_counter()

        done_steps += task_steps
        if test_success is None:
            raise RuntimeError(f"expert {task_idx} finished without an evaluation")
        expert_success.append(test_success)
        del buf, state, ep_ret, ep_succ, transitions, sums, current_eval, eval_env
        print(f"expert {task_idx} {name}: collect {args.expert_obs} observations", flush=True)
        rng = jax.random.fold_in(jax.random.PRNGKey(args.seed), 10_000 + task_idx)
        observations = _collect_observations(expert, env, params.actor, rng, args.expert_obs, args.num_envs)
        _expert_dir(log_dir).mkdir(parents=True, exist_ok=True)
        actor_path = _expert_actor_path(log_dir, task_idx)
        _save_actor(actor_path, params.actor)
        np.save(_expert_obs_path(log_dir, task_idx), observations)
        success_path.write_text(json.dumps(expert_success))
        history["expert_success"] = expert_success
        (log_dir / "metrics.json").write_text(json.dumps(history, indent=2))
        _update_experiment(
            args.experiment_id,
            weights=actor_path,
            steps=done_steps,
            tasks_trained=0,
        )
        print(f"expert {task_idx} {name}: saved {actor_path.name}", flush=True)
        del observations, params, targets, opt_state, collect, initial_state, _evaluate, env
        _release_gpu({})

    history["expert_success"] = expert_success
    return done_steps


def _eval_offline(agent: SAC, tasks: list[str], actor_params, rng, eval_episodes: int):
    row = []
    eval_envs: dict[str, object] = {}
    for eval_idx, eval_name in enumerate(tasks):
        if eval_name not in eval_envs:
            print(f"loading {eval_name}", flush=True)
            eval_envs[eval_name] = make_env(eval_name, eval_episodes)
        _initial, _collect, evaluate = make_task_fns(
            agent, eval_envs[eval_name], eval_idx, eval_episodes, eval_episodes
        )
        rng, eval_rng = jax.random.split(rng)
        success, _mean_return = evaluate(actor_params, eval_rng, False)
        row.append(_block_scalar(success))
        print(f"  {eval_idx} {eval_name} success {row[-1]:.3f}", flush=True)
        del evaluate, _collect, _initial
    _release_gpu(eval_envs)
    return row, rng


def distill(args: argparse.Namespace, tasks: list[str], log_dir: Path, history: dict, done_steps: int) -> None:
    num_tasks = len(tasks)
    _require_experts(log_dir, tasks)
    student = SAC(num_tasks, lr=args.lr, gamma=args.gamma, polyak=args.polyak, target_std=args.target_std)
    expert = SAC(1, lr=args.lr, gamma=args.gamma, polyak=args.polyak, target_std=args.target_std)
    rng = jax.random.fold_in(jax.random.PRNGKey(args.seed), 20_000)
    rng, init_rng = jax.random.split(rng)
    params, _targets, _opt_state = student.init(init_rng)
    actor = params.actor
    tx = optax.adam(args.distill_lr)
    memory = empty_memory(num_tasks * args.expert_buffer_size)
    epoch = make_distill_epoch(student.actor, tx, args.distill_batch_size, num_tasks, args.cl_reg_coef)
    opt_state = None
    success_path = _expert_dir(log_dir) / "success.json"
    if success_path.exists():
        history["expert_success"] = json.loads(success_path.read_text())

    if args.distill_from > 0:
        checkpoint = log_dir / f"task_{args.distill_from - 1}.msgpack"
        memory_file = _memory_path(log_dir)
        if not checkpoint.exists() or not memory_file.exists():
            raise FileNotFoundError(
                f"--distill-from {args.distill_from} needs {checkpoint.name} and {memory_file.name}"
            )
        print(f"loading {checkpoint}", flush=True)
        actor = _load_actor(checkpoint, actor)
        memory = _load_memory(memory_file, num_tasks * args.expert_buffer_size)
        expected = args.distill_from * args.expert_buffer_size
        if np_size(memory.size) != expected:
            raise ValueError(f"{memory_file} has {np_size(memory.size)} rows, expected {expected}")
        opt_state = tx.init(actor)

    curve_path = log_dir / "current_task_success.csv"
    _open_curve(curve_path, args.distill_from)
    matrix: list[list[float]] = history.get("matrix", [])
    if args.distill_from and len(matrix) != args.distill_from:
        raise ValueError(
            f"metrics.json has {len(matrix)} finished tasks, expected {args.distill_from}"
        )

    for task_idx, name in enumerate(tasks):
        if task_idx < args.distill_from:
            continue
        rng = jax.random.fold_in(jax.random.PRNGKey(args.seed), 30_000 + task_idx)
        expert_actor = _load_actor(_expert_actor_path(log_dir, task_idx), expert.init(jax.random.PRNGKey(0))[0].actor)
        observations = np.load(_expert_obs_path(log_dir, task_idx))
        if observations.shape != (args.expert_obs, OBS_BODY):
            raise ValueError(
                f"{_expert_obs_path(log_dir, task_idx)} has shape {observations.shape}, "
                f"expected {(args.expert_obs, OBS_BODY)}"
            )
        observations = observations.astype(np.float32, copy=False)

        if task_idx == 0:
            actor = copy_trunk_and_head0(actor, expert_actor, num_tasks)
            opt_state = tx.init(actor)
            _check_head0(student, actor, expert, expert_actor, observations)
        else:
            print(f"task {task_idx} {name}: precompute teacher", flush=True)
            teacher_obs = jnp.asarray(observations)
            teacher_mu, teacher_log_std = precompute_gaussian(expert.actor, expert_actor, teacher_obs)
            del expert_actor
            for epoch_idx in range(args.distill_epochs):
                print(
                    f"task {task_idx} {name}: distill epoch {epoch_idx + 1}/{args.distill_epochs}",
                    flush=True,
                )
                actor, opt_state, rng, metrics = epoch(
                    actor,
                    opt_state,
                    teacher_obs,
                    teacher_mu,
                    teacher_log_std,
                    memory,
                    rng,
                    jnp.int32(task_idx),
                )
                distill_kl = _block_scalar(metrics["distill_kl"])
                bc_kl = _block_scalar(metrics["bc_kl"])
                print(
                    f"task {task_idx} {name}: epoch {epoch_idx + 1}  "
                    f"distill {distill_kl:.4f}  bc {bc_kl:.4f}",
                    flush=True,
                )
                if not np.isfinite(distill_kl) or not np.isfinite(bc_kl):
                    raise RuntimeError(f"non-finite distillation loss on task {task_idx}")
            rng, sample_rng = jax.random.split(rng)
            take = jax.random.choice(sample_rng, teacher_obs.shape[0], (args.expert_buffer_size,), replace=False)
            memory = append_expert(
                memory, teacher_obs[take], teacher_mu[take], teacher_log_std[take], task_idx
            )
            del teacher_obs, teacher_mu, teacher_log_std, take

        if task_idx == 0:
            rng, sample_rng = jax.random.split(rng)
            take = np.asarray(
                jax.device_get(
                    jax.random.choice(
                        sample_rng, observations.shape[0], (args.expert_buffer_size,), replace=False
                    )
                )
            )
            subset = jnp.asarray(observations[take])
            subset_mu, subset_log_std = precompute_gaussian(expert.actor, expert_actor, subset)
            memory = append_expert(memory, subset, subset_mu, subset_log_std, 0)
            del subset, subset_mu, subset_log_std, expert_actor

        weights_path = log_dir / f"task_{task_idx}.msgpack"
        _save_actor(weights_path, actor)
        _save_memory(_memory_path(log_dir), memory)

        print(f"task {task_idx} {name}: eval", flush=True)
        rng = jax.random.fold_in(jax.random.PRNGKey(args.seed), 40_000 + task_idx)
        row, _eval_rng = _eval_offline(student, tasks, actor, rng, args.eval_episodes)
        matrix.append(row)
        history["matrix"] = matrix
        (log_dir / "metrics.json").write_text(json.dumps(history, indent=2))
        per_task = done_steps // num_tasks
        _append_curve(
            curve_path,
            (task_idx + 1) * per_task,
            per_task,
            task_idx,
            name,
            row[task_idx],
        )
        _update_experiment(
            args.experiment_id,
            weights=weights_path,
            steps=done_steps,
            tasks_trained=task_idx + 1,
        )

    scores = _scores_dict(matrix)
    history["scores"] = scores
    (log_dir / "metrics.json").write_text(json.dumps(history, indent=2))
    print(
        "P {average_performance:.3f}  F {forgetting:.3f}  B {backward_transfer:.3f}".format(**scores),
        flush=True,
    )


def train(args: argparse.Namespace) -> None:
    sequence = TASK_SEQS[args.tasks]
    limit = len(sequence) if args.num_tasks is None else args.num_tasks
    if not 1 <= limit <= len(sequence):
        raise ValueError(f"num_tasks must be in 1..{len(sequence)} for {args.tasks}")
    tasks = list(sequence[:limit])
    num_tasks = len(tasks)
    chunk_transitions = args.chunk_steps * args.num_envs
    if args.batch_size > args.replay_size:
        raise ValueError("batch_size cannot exceed replay_size")
    if chunk_transitions > args.replay_size:
        raise ValueError("chunk_steps * num_envs cannot exceed replay_size")
    if CW_EPISODE_HORIZON % args.chunk_steps != 0:
        raise ValueError(f"chunk_steps must divide the episode horizon ({CW_EPISODE_HORIZON})")
    if args.expert_buffer_size > args.expert_obs:
        raise ValueError("expert_buffer_size cannot exceed expert_obs")
    if args.distill_batch_size > args.expert_obs:
        raise ValueError("distill_batch_size cannot exceed expert_obs")
    if args.expert_start < 0 or args.expert_start > num_tasks:
        raise ValueError(f"expert_start must be in 0..{num_tasks}")
    if args.distill_from < 0 or args.distill_from > num_tasks:
        raise ValueError(f"distill_from must be in 0..{num_tasks}")
    if args.experts_only and args.distill_only:
        raise ValueError("choose one of --experts-only and --distill-only")
    if args.expert_start == num_tasks:
        if args.experts_only:
            raise ValueError("expert_start is past the last task, nothing to train")
        args.distill_only = True
        args.expert_start = 0
    elif args.expert_start and args.distill_only:
        raise ValueError("--expert-start applies to expert training; use --distill-only to skip it")

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    print("JAX devices:", jax.devices(), flush=True)
    print(f"{args.tasks}: {num_tasks} tasks  Reset-Distill", flush=True)
    task_steps = _task_env_steps(args.steps_per_task, chunk_transitions)
    if args.expert_start:
        _require_experts(log_dir, tasks[: args.expert_start])

    history = {
        "sequence": args.tasks,
        "tasks": tasks,
        "seed": args.seed,
        "cl_method": "rnd",
        "num_envs": args.num_envs,
        "steps_per_task": args.steps_per_task,
        "chunk_steps": args.chunk_steps,
        "expert_obs": args.expert_obs,
        "expert_buffer_size": args.expert_buffer_size,
        "distill_epochs": args.distill_epochs,
        "distill_batch_size": args.distill_batch_size,
        "distill_lr": args.distill_lr,
        "cl_reg_coef": args.cl_reg_coef,
        "matrix": [],
    }
    if args.distill_from:
        metrics_path = log_dir / "metrics.json"
        if not metrics_path.exists():
            raise FileNotFoundError(f"--distill-from {args.distill_from} needs {metrics_path}")
        previous = json.loads(metrics_path.read_text())
        if previous.get("sequence") != args.tasks:
            raise ValueError(f"{metrics_path} is {previous.get('sequence')}, this run is {args.tasks}")
        history = previous
        history["matrix"] = previous.get("matrix", [])
    else:
        (log_dir / "metrics.json").write_text(json.dumps(history, indent=2))

    _configure_gpu()
    # The table's tasks_trained counts distilled tasks, not experts.
    args.start_task = args.distill_from
    args.resume = None if args.distill_from == 0 else log_dir / f"task_{args.distill_from - 1}.msgpack"
    done_steps = args.expert_start * task_steps
    if args.distill_only:
        done_steps = num_tasks * task_steps
    args.experiment_id = _begin_experiment(args, log_dir, done_steps)

    if not args.distill_only:
        done_steps = train_experts(args, tasks, log_dir, history)
    if args.experts_only:
        print(f"experts saved in {_expert_dir(log_dir)}", flush=True)
        return
    if args.distill_only:
        done_steps = num_tasks * task_steps
    distill(args, tasks, log_dir, history, done_steps)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reset-Distill SAC on CW10–CW50 / MTCWorldMJX")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tasks", choices=tuple(sorted(TASK_SEQS)), default="CW10")
    parser.add_argument("--num-tasks", type=int, default=None)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--steps-per-task", type=_sci2int, default=CW_STEPS_PER_TASK)
    parser.add_argument("--chunk-steps", type=int, default=50)
    parser.add_argument("--start-steps", type=_sci2int, default=10_000)
    parser.add_argument("--update-after", type=_sci2int, default=1_000)
    parser.add_argument("--update-every", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--replay-size", type=_sci2int, default=1_000_000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--polyak", type=float, default=0.995)
    parser.add_argument("--target-std", type=float, default=0.089)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--log-every", type=_sci2int, default=20_000)
    parser.add_argument("--expert-obs", type=_sci2int, default=1_000_000)
    parser.add_argument("--expert-buffer-size", type=int, default=10_000)
    parser.add_argument("--distill-epochs", type=int, default=5)
    parser.add_argument("--distill-batch-size", type=int, default=128)
    parser.add_argument("--distill-lr", type=float, default=3e-4)
    parser.add_argument("--cl-reg-coef", type=float, default=1.0)
    parser.add_argument("--expert-start", type=int, default=0, help="Skip experts before this index.")
    parser.add_argument(
        "--distill-from",
        type=int,
        default=0,
        help="Resume distillation at this task. Needs the previous task checkpoint and expert_memory.npz.",
    )
    parser.add_argument("--experts-only", action="store_true")
    parser.add_argument("--distill-only", action="store_true")
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--comment", default="")
    args = parser.parse_args(argv)
    args.flags = list(sys.argv[1:] if argv is None else argv)
    args.cl_method = "rnd"
    args.start_task = 0
    args.resume = None
    if args.log_dir is None:
        args.log_dir = Path("runs") / f"{args.tasks.lower()}_rnd"
    return args


if __name__ == "__main__":
    train(parse_args())
