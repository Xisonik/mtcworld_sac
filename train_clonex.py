"""ClonEx-SAC on CW10, CW20, CW30, CW40 or CW50 with MTCWorldMJX.

One multi-head network for the whole sequence. Replay resets on each task;
the trunk, heads, critics and actor Adam moments do not. After the first
task, every head already trained rolls out the new environment. The head
with the largest discounted return supplies the initial replay, in place of
uniform random actions. SAC then trains the current head. When the task
ends,  ``expert_buffer_size`` states from its replay are labeled with that
head's pre-tanh Gaussian. Later actor updates add the reverse KL to those
snapshots. Only the current task's temperature is reinitialized.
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

from MTCWorldMJX.cw_benchmarks import CW_EPISODE_HORIZON, CW_STEPS_PER_TASK, TASK_SEQS

from cw_sac import buffer as replay
from cw_sac.agent import OBS_BODY
from cw_sac.clonex import (
    ClonExSAC,
    make_clonex_updater,
    make_probe_collect,
    reset_task_alpha,
    snapshot_task,
)
from cw_sac.distill import empty_memory, np_size
from cw_sac.rollout import make_env, make_task_fns
from train import (
    _append_curve,
    _begin_experiment,
    _block_scalar,
    _configure_gpu,
    _load_params,
    _open_curve,
    _release_gpu,
    _save_params,
    _scores_dict,
    _task_env_steps,
    _update_experiment,
    updates_in_range,
)


def _sci2int(text: str) -> int:
    return int(float(text))


def _memory_path(log_dir: Path) -> Path:
    return log_dir / "expert_memory.npz"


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


def _concat(parts: list[dict]) -> dict:
    return {key: jnp.concatenate([part[key] for part in parts], axis=0) for key in parts[0]}


def _probe(agent, env, initial_state, actor_params, rng, task_idx, n_chunks, chunk_steps, num_envs):
    """Return the winning head's transitions, its index and its discounted return."""
    collect = make_probe_collect(agent, env, num_envs)
    best = None
    best_score = None
    best_head = 0
    for head in range(task_idx + 1):
        rng, reset_rng = jax.random.split(rng)
        state, _ep_ret, _ep_succ = initial_state(reset_rng)
        clock = jnp.zeros((num_envs,), dtype=jnp.int32)
        parts = []
        score = 0.0
        env_steps = 0
        for _ in range(n_chunks):
            state, rng, clock, chunk_score, transitions = collect(
                state,
                rng,
                actor_params,
                jnp.int32(head),
                jnp.int32(task_idx),
                chunk_steps,
                clock,
            )
            parts.append(transitions)
            score += _block_scalar(chunk_score)
            env_steps += chunk_steps * num_envs
            if (env_steps // num_envs) % CW_EPISODE_HORIZON == 0:
                rng, reset_rng = jax.random.split(rng)
                state, _ep_ret, _ep_succ = initial_state(reset_rng)
                clock = jnp.zeros((num_envs,), dtype=jnp.int32)
        if best_score is None or score >= best_score:
            best_score = score
            best_head = head
            best = _concat(parts)
        del parts, state
    return best, best_head, best_score, rng


def train(args: argparse.Namespace) -> None:
    sequence = TASK_SEQS[args.tasks]
    limit = len(sequence) if args.num_tasks is None else args.num_tasks
    if not 1 <= limit <= len(sequence):
        raise ValueError(f"num_tasks must be in 1..{len(sequence)} for {args.tasks}")
    tasks = list(sequence[:limit])
    num_tasks = len(tasks)
    chunk_transitions = args.chunk_steps * args.num_envs
    if not 0 <= args.start_task < num_tasks:
        raise ValueError(f"start_task must be in 0..{num_tasks - 1}")
    if args.start_task and args.resume is None:
        raise ValueError("--start-task requires --resume pointing at the previous task checkpoint")
    if args.batch_size > args.replay_size:
        raise ValueError("batch_size cannot exceed replay_size")
    if chunk_transitions > args.replay_size:
        raise ValueError("chunk_steps * num_envs cannot exceed replay_size")
    if CW_EPISODE_HORIZON % args.chunk_steps != 0:
        raise ValueError(f"chunk_steps must divide the episode horizon ({CW_EPISODE_HORIZON})")
    if args.expert_buffer_size < 1:
        raise ValueError("expert_buffer_size must be positive")
    n_probe_chunks = max(1, (args.start_steps + chunk_transitions - 1) // chunk_transitions)
    if args.exploration and n_probe_chunks * chunk_transitions > args.replay_size:
        raise ValueError("the exploration rollout does not fit in replay_size")

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    print("JAX devices:", jax.devices(), flush=True)
    print(
        f"{args.tasks}: {num_tasks} tasks  ClonEx-SAC  "
        f"exploration {args.exploration}  bc {args.cl_reg_coef}",
        flush=True,
    )

    agent = ClonExSAC(
        num_tasks,
        cl_reg_coef=args.cl_reg_coef,
        expert_batch=args.expert_batch_size,
        lr=args.lr,
        gamma=args.gamma,
        polyak=args.polyak,
        target_std=args.target_std,
    )
    rng = jax.random.PRNGKey(args.seed)
    rng, init_rng = jax.random.split(rng)
    params, targets, opt_state = agent.init(init_rng)
    memory = empty_memory(num_tasks * args.expert_buffer_size)
    if args.resume is not None:
        print(f"loading {args.resume}", flush=True)
        params, targets, _pack = _load_params(args.resume, params, targets, None)
        opt_state = agent.reset_optimizer(params)
        memory_file = _memory_path(log_dir)
        if not memory_file.exists():
            raise FileNotFoundError(f"--resume needs {memory_file}")
        memory = _load_memory(memory_file, num_tasks * args.expert_buffer_size)
        expected = args.start_task * args.expert_buffer_size
        if np_size(memory.size) != expected:
            raise ValueError(f"{memory_file} has {np_size(memory.size)} rows, expected {expected}")
    updater = make_clonex_updater(agent, args.batch_size)
    buf = replay.empty(args.replay_size, OBS_BODY + num_tasks)

    eval_envs: dict[str, object] = {}
    eval_fns: dict[int, object] = {}

    def eval_fn(name: str, task_idx: int):
        if task_idx not in eval_fns:
            if name not in eval_envs:
                print(f"loading {name}", flush=True)
                eval_envs[name] = make_env(name, args.eval_episodes)
            _initial, _collect, evaluate = make_task_fns(
                agent, eval_envs[name], task_idx, args.eval_episodes, args.eval_episodes
            )
            eval_fns[task_idx] = evaluate
        return eval_fns[task_idx]

    metrics_path = log_dir / "metrics.json"
    matrix: list[list[float]] = []
    explore_heads: list[int] = []
    if args.start_task and metrics_path.exists():
        previous = json.loads(metrics_path.read_text())
        matrix = previous.get("matrix", [])
        explore_heads = previous.get("explore_heads", [])
        if len(matrix) != args.start_task:
            raise ValueError(
                f"{metrics_path} has {len(matrix)} finished tasks, expected {args.start_task}"
            )
        if previous.get("sequence") != args.tasks:
            raise ValueError(f"{metrics_path} is {previous.get('sequence')}, this run is {args.tasks}")
    history = {
        "sequence": args.tasks,
        "tasks": tasks,
        "seed": args.seed,
        "cl_method": "clonex",
        "num_envs": args.num_envs,
        "steps_per_task": args.steps_per_task,
        "chunk_steps": args.chunk_steps,
        "cl_reg_coef": args.cl_reg_coef,
        "expert_buffer_size": args.expert_buffer_size,
        "expert_batch_size": args.expert_batch_size,
        "exploration": args.exploration,
        "matrix": matrix,
        "explore_heads": explore_heads,
    }
    _configure_gpu()
    curve_path = log_dir / "current_task_success.csv"
    _open_curve(curve_path, args.start_task)
    done_steps = args.start_task * _task_env_steps(args.steps_per_task, chunk_transitions)
    experiment_id = _begin_experiment(args, log_dir, done_steps)

    for task_idx, name in enumerate(tasks):
        if task_idx < args.start_task:
            continue
        print(f"loading {name}", flush=True)
        env = make_env(name, args.num_envs)
        initial_state, collect, _evaluate = make_task_fns(
            agent, env, task_idx, args.num_envs, args.num_envs
        )
        eval_env = make_env(name, args.eval_episodes)
        _, _, current_eval = make_task_fns(
            agent, eval_env, task_idx, args.eval_episodes, args.eval_episodes
        )
        buf = replay.reset(buf)
        if task_idx > 0:
            params, opt_state = reset_task_alpha(params, opt_state, task_idx)
        learned = 0
        probed = False
        rng, reset_rng = jax.random.split(rng)
        if task_idx > 0 and args.exploration:
            print(f"task {task_idx} {name}: probe heads 0..{task_idx}", flush=True)
            winner, head, score, rng = _probe(
                agent,
                env,
                initial_state,
                params.actor,
                rng,
                task_idx,
                n_probe_chunks,
                args.chunk_steps,
                args.num_envs,
            )
            buf = replay.insert(buf, winner)
            learned = n_probe_chunks * chunk_transitions
            probed = True
            print(
                f"task {task_idx} {name}: explore head {head}  "
                f"discounted return {score:.1f}  replay {learned}",
                flush=True,
            )
            del winner
        explore_heads.append(-1 if not probed else head)
        history["explore_heads"] = explore_heads

        print(f"task {task_idx} {name}: reset", flush=True)
        state, ep_ret, ep_succ = initial_state(reset_rng)
        clock = 0
        last_log = learned
        wall = time.perf_counter()
        logged_steps = learned
        collect_start = 0 if probed else args.start_steps

        while learned < args.steps_per_task:
            state, rng, ep_ret, ep_succ, transitions, sums = collect(
                state,
                rng,
                params.actor,
                args.chunk_steps,
                jnp.int32(0 if probed else clock),
                jnp.int32(collect_start),
                ep_ret,
                ep_succ,
            )
            buf = replay.insert(buf, transitions)
            new_steps = chunk_transitions
            n_updates = updates_in_range(
                learned, learned + new_steps, args.update_after, args.update_every
            )
            learned += new_steps
            clock += new_steps
            metrics = None
            if n_updates:
                params, targets, opt_state, rng, metrics = updater(
                    params,
                    targets,
                    opt_state,
                    buf,
                    rng,
                    jnp.int32(n_updates),
                    jnp.int32(task_idx),
                    memory,
                )
            if (clock // args.num_envs) % CW_EPISODE_HORIZON == 0:
                rng, reset_rng = jax.random.split(rng)
                state, ep_ret, ep_succ = initial_state(reset_rng)

            if learned - last_log >= args.log_every or learned >= args.steps_per_task:
                succ_sum, ret_sum, count, rew_sum = (_block_scalar(x) for x in sums)
                elapsed = time.perf_counter() - wall
                rate = (learned - logged_steps) / elapsed if elapsed > 0 else 0.0
                message = f"task {task_idx} {name}  steps {learned}  {rate:.0f} env-steps/s"
                if count > 0:
                    message += f"  ep_success {succ_sum / count:.3f}  ep_return {ret_sum / count:.3f}"
                message += f"  mean_reward {rew_sum / new_steps:.3f}"
                if metrics is not None:
                    message += (
                        f"  pi {_block_scalar(metrics['pi_loss']):.3f}"
                        f"  bc {_block_scalar(metrics['bc_loss']):.3f}"
                        f"  q1 {_block_scalar(metrics['q1_loss']):.3f}"
                    )
                rng, eval_rng = jax.random.split(rng)
                test_success = _block_scalar(current_eval(params.actor, eval_rng, False)[0])
                _append_curve(
                    curve_path,
                    done_steps + learned,
                    learned,
                    task_idx,
                    name,
                    test_success,
                )
                message += f"  test_success {test_success:.3f}"
                print(message, flush=True)
                last_log = learned
                logged_steps = learned
                wall = time.perf_counter()

        done_steps += learned
        del state, ep_ret, ep_succ, transitions, sums, collect, initial_state, _evaluate, env
        del current_eval, eval_env
        _release_gpu({})
        rng, snap_rng = jax.random.split(rng)
        memory = snapshot_task(
            agent, memory, params.actor, buf, snap_rng, task_idx, args.expert_buffer_size
        )
        _save_memory(_memory_path(log_dir), memory)

        print(f"task {task_idx} {name}: eval", flush=True)
        row = []
        for eval_idx, eval_name in enumerate(tasks):
            evaluate = eval_fn(eval_name, eval_idx)
            rng, eval_rng = jax.random.split(rng)
            success, _mean_return = evaluate(params.actor, eval_rng, False)
            row.append(_block_scalar(success))
            print(f"  {eval_idx} {eval_name} success {row[-1]:.3f}", flush=True)
        eval_fns.clear()
        _release_gpu(eval_envs)
        matrix.append(row)
        history["matrix"] = matrix
        weights_path = log_dir / f"task_{task_idx}.msgpack"
        _save_params(weights_path, params, targets)
        (log_dir / "metrics.json").write_text(json.dumps(history, indent=2))
        _update_experiment(
            experiment_id,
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ClonEx-SAC on CW10–CW50 / MTCWorldMJX")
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
    parser.add_argument("--cl-reg-coef", type=float, default=1.0)
    parser.add_argument("--expert-buffer-size", type=int, default=10_000)
    parser.add_argument("--expert-batch-size", type=int, default=64)
    parser.add_argument("--no-exploration", action="store_false", dest="exploration")
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--comment", default="")
    parser.add_argument("--start-task", type=int, default=0)
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args(argv)
    args.flags = list(sys.argv[1:] if argv is None else argv)
    args.cl_method = "clonex"
    if args.log_dir is None:
        args.log_dir = Path("runs") / f"{args.tasks.lower()}_clonex"
    return args


if __name__ == "__main__":
    train(parse_args())
