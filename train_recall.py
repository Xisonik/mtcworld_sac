"""RECALL on CW10, CW20, CW30, CW40 or CW50 with MTCWorldMJX.

One multi-head network for the whole sequence. The replay buffer is never
cleared: later updates draw the current task and, separately, every previous
task. Adam moments stay. On every task after the first, previous heads are
scored by undiscounted return and the best head is copied onto the new one.
Finished tasks also leave a behavioral-cloning snapshot; the actor is then
pulled toward that pre-tanh Gaussian. Only the first task collects uniform
random actions. The critic has a three-layer head per task, and PopArt
normalizes its backup. PopArt statistics are stored in popart.npz. A
checkpoint from the older linear critic cannot be resumed.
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
from cw_sac.distill import np_size
from cw_sac.recall import (
    PopArt,
    RecallSAC,
    empty_memory,
    initial_popart,
    make_recall_updater,
    make_return_probe,
    snapshot_task,
    transfer_head,
)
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


def _popart_path(log_dir: Path) -> Path:
    return log_dir / "popart.npz"


def _save_popart(path: Path, popart: PopArt) -> None:
    np.savez(
        path,
        moment1=np.asarray(jax.device_get(popart.moment1)),
        moment2=np.asarray(jax.device_get(popart.moment2)),
        sigma=np.asarray(jax.device_get(popart.sigma)),
    )


def _load_popart(path: Path) -> PopArt:
    data = np.load(path)
    return PopArt(
        moment1=jnp.asarray(data["moment1"]),
        moment2=jnp.asarray(data["moment2"]),
        sigma=jnp.asarray(data["sigma"]),
    )


def _sci2int(text: str) -> int:
    return int(float(text))


def _memory_path(log_dir: Path) -> Path:
    return log_dir / "expert_memory.npz"


def _replay_path(log_dir: Path) -> Path:
    return log_dir / "replay.npz"


def _save_memory(path: Path, memory) -> None:
    size = np_size(memory.size)
    np.savez(
        path,
        obs=np.asarray(jax.device_get(memory.obs[:size])),
        action=np.asarray(jax.device_get(memory.action[:size])),
        mu=np.asarray(jax.device_get(memory.mu[:size])),
        log_std=np.asarray(jax.device_get(memory.log_std[:size])),
        q1=np.asarray(jax.device_get(memory.q1[:size])),
        q2=np.asarray(jax.device_get(memory.q2[:size])),
    )


def _load_memory(path: Path, slots: int, obs_dim: int):
    data = np.load(path)
    memory = empty_memory(slots, obs_dim)
    size = int(data["obs"].shape[0])
    if size > slots:
        raise ValueError(f"{path} has {size} rows, capacity is {slots}")
    return memory._replace(
        obs=memory.obs.at[:size].set(jnp.asarray(data["obs"])),
        action=memory.action.at[:size].set(jnp.asarray(data["action"])),
        mu=memory.mu.at[:size].set(jnp.asarray(data["mu"])),
        log_std=memory.log_std.at[:size].set(jnp.asarray(data["log_std"])),
        q1=memory.q1.at[:size].set(jnp.asarray(data["q1"])),
        q2=memory.q2.at[:size].set(jnp.asarray(data["q2"])),
        size=jnp.int32(size),
    )


def _save_replay(path: Path, buf, filled: int) -> None:
    np.savez(
        path,
        obs=np.asarray(jax.device_get(buf["obs"][:filled])),
        action=np.asarray(jax.device_get(buf["action"][:filled])),
        next_obs=np.asarray(jax.device_get(buf["next_obs"][:filled])),
        reward=np.asarray(jax.device_get(buf["reward"][:filled])),
        done=np.asarray(jax.device_get(buf["done"][:filled])),
        size=np.int32(filled),
    )


def _load_replay(path: Path, buf) -> tuple[dict, int]:
    data = np.load(path)
    filled = int(data["size"])
    if filled > int(buf["max_size"]):
        raise ValueError(f"{path} has {filled} rows, replay capacity is {int(buf['max_size'])}")
    buf = {
        **buf,
        "obs": buf["obs"].at[:filled].set(jnp.asarray(data["obs"])),
        "action": buf["action"].at[:filled].set(jnp.asarray(data["action"])),
        "next_obs": buf["next_obs"].at[:filled].set(jnp.asarray(data["next_obs"])),
        "reward": buf["reward"].at[:filled].set(jnp.asarray(data["reward"])),
        "done": buf["done"].at[:filled].set(jnp.asarray(data["done"])),
        "ptr": jnp.int32(filled % int(buf["max_size"])),
        "size": jnp.int32(filled),
    }
    return buf, filled


def train(args: argparse.Namespace) -> None:
    sequence = TASK_SEQS[args.tasks]
    limit = len(sequence) if args.num_tasks is None else args.num_tasks
    if not 1 <= limit <= len(sequence):
        raise ValueError(f"num_tasks must be in 1..{len(sequence)} for {args.tasks}")
    tasks = list(sequence[:limit])
    num_tasks = len(tasks)
    chunk_transitions = args.chunk_steps * args.num_envs
    task_env_steps = _task_env_steps(args.steps_per_task, chunk_transitions)
    if args.replay_size is None:
        args.replay_size = num_tasks * task_env_steps
    if not 0 <= args.start_task < num_tasks:
        raise ValueError(f"start_task must be in 0..{num_tasks - 1}")
    if args.start_task and args.resume is None:
        raise ValueError("--start-task requires --resume pointing at the previous task checkpoint")
    if args.batch_size > args.replay_size:
        raise ValueError("batch_size cannot exceed replay_size")
    if chunk_transitions > args.replay_size:
        raise ValueError("chunk_steps * num_envs cannot exceed replay_size")
    if args.replay_size < num_tasks * task_env_steps:
        raise ValueError(
            f"replay_size must hold every task ({num_tasks * task_env_steps} transitions)"
        )
    if CW_EPISODE_HORIZON % args.chunk_steps != 0:
        raise ValueError(f"chunk_steps must divide the episode horizon ({CW_EPISODE_HORIZON})")
    if args.behavior_cloning and args.memory_size < 1:
        raise ValueError("memory_size must be positive")

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    print("JAX devices:", jax.devices(), flush=True)
    print(
        f"{args.tasks}: {num_tasks} tasks  RECALL  "
        f"replay {args.replay_size}  bc {args.behavior_cloning}  "
        f"policy coef {args.policy_reg_coef}  clip {args.clipnorm}",
        flush=True,
    )

    agent = RecallSAC(
        num_tasks,
        policy_reg_coef=args.policy_reg_coef,
        value_reg_coef=args.value_reg_coef,
        regularize_critic=args.regularize_critic,
        behavior_cloning=args.behavior_cloning,
        clipnorm=args.clipnorm,
        lr=args.lr,
        gamma=args.gamma,
        polyak=args.polyak,
        target_std=args.target_std,
    )
    rng = jax.random.PRNGKey(args.seed)
    rng, init_rng = jax.random.split(rng)
    params, targets, opt_state = agent.init(init_rng)
    popart = initial_popart(num_tasks)
    obs_dim = OBS_BODY + num_tasks
    memory = empty_memory(num_tasks * args.memory_size, obs_dim)
    buf = replay.empty(args.replay_size, obs_dim)
    filled = 0
    if args.resume is not None:
        print(f"loading {args.resume}", flush=True)
        params, targets, _pack = _load_params(args.resume, params, targets, None)
        opt_state = agent.reset_optimizer(params)
        replay_file = _replay_path(log_dir)
        if not replay_file.exists():
            raise FileNotFoundError(f"--resume needs {replay_file}")
        buf, filled = _load_replay(replay_file, buf)
        expected = args.start_task * task_env_steps
        if filled != expected:
            raise ValueError(f"{replay_file} has {filled} rows, expected {expected}")
        popart_file = _popart_path(log_dir)
        if not popart_file.exists():
            raise FileNotFoundError(f"--resume needs {popart_file}")
        popart = _load_popart(popart_file)
        if args.behavior_cloning:
            memory_file = _memory_path(log_dir)
            if not memory_file.exists():
                raise FileNotFoundError(f"--resume needs {memory_file}")
            memory = _load_memory(memory_file, num_tasks * args.memory_size, obs_dim)
            expected_memory = args.start_task * args.memory_size
            if np_size(memory.size) != expected_memory:
                raise ValueError(
                    f"{memory_file} has {np_size(memory.size)} rows, expected {expected_memory}"
                )
    recall_updater = make_recall_updater(agent, args.batch_size)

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
        "cl_method": "recall",
        "num_envs": args.num_envs,
        "steps_per_task": args.steps_per_task,
        "chunk_steps": args.chunk_steps,
        "replay_size": args.replay_size,
        "policy_reg_coef": args.policy_reg_coef,
        "value_reg_coef": args.value_reg_coef,
        "regularize_critic": args.regularize_critic,
        "behavior_cloning": args.behavior_cloning,
        "clipnorm": args.clipnorm,
        "memory_size": args.memory_size,
        "exploration": args.exploration,
        "carried_critic": args.carried_critic,
        "matrix": matrix,
        "explore_heads": explore_heads,
    }
    _configure_gpu()
    curve_path = log_dir / "current_task_success.csv"
    _open_curve(curve_path, args.start_task)
    done_steps = args.start_task * task_env_steps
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
        copied = -1
        if task_idx > 0 and args.exploration:
            print(f"task {task_idx} {name}: probe heads 0..{task_idx - 1}", flush=True)
            probe = make_return_probe(agent, eval_env, args.eval_episodes)
            best_head = 0
            best_score = None
            for head in range(task_idx):
                rng, probe_rng = jax.random.split(rng)
                score = _block_scalar(probe(params.actor, probe_rng, jnp.int32(head)))
                if best_score is None or score > best_score:
                    best_score = score
                    best_head = head
            params, targets = transfer_head(
                params,
                targets,
                best_head,
                task_idx,
                num_tasks,
                args.carried_critic,
            )
            copied = best_head
            print(
                f"task {task_idx} {name}: copy head {best_head}  "
                f"return {best_score:.1f}",
                flush=True,
            )
        explore_heads.append(copied)
        history["explore_heads"] = explore_heads

        print(f"task {task_idx} {name}: reset", flush=True)
        rng, reset_rng = jax.random.split(rng)
        state, ep_ret, ep_succ = initial_state(reset_rng)
        task_start = filled
        learned = 0
        last_log = 0
        wall = time.perf_counter()
        logged_steps = 0
        start_steps = 0 if task_idx > 0 and args.exploration else args.start_steps

        while learned < args.steps_per_task:
            state, rng, ep_ret, ep_succ, transitions, sums = collect(
                state,
                rng,
                params.actor,
                args.chunk_steps,
                jnp.int32(learned),
                jnp.int32(start_steps),
                ep_ret,
                ep_succ,
            )
            buf = replay.insert(buf, transitions)
            new_steps = chunk_transitions
            n_updates = updates_in_range(
                learned, learned + new_steps, args.update_after, args.update_every
            )
            learned += new_steps
            filled += new_steps
            metrics = None
            if n_updates:
                params, targets, opt_state, popart, rng, metrics = recall_updater(
                    params,
                    targets,
                    opt_state,
                    popart,
                    buf,
                    rng,
                    jnp.int32(n_updates),
                    jnp.int32(task_idx),
                    jnp.int32(task_start),
                    memory,
                )
            if (learned // args.num_envs) % CW_EPISODE_HORIZON == 0:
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
        if args.behavior_cloning:
            rng, snap_rng = jax.random.split(rng)
            memory = snapshot_task(
                agent, memory, params, buf, snap_rng, task_start, args.memory_size
            )
            _save_memory(_memory_path(log_dir), memory)
        _save_replay(_replay_path(log_dir), buf, filled)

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
        _save_popart(_popart_path(log_dir), popart)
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
    parser = argparse.ArgumentParser(description="RECALL on CW10–CW50 / MTCWorldMJX")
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
    parser.add_argument("--replay-size", type=_sci2int, default=None)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--polyak", type=float, default=0.995)
    parser.add_argument("--target-std", type=float, default=0.089)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--log-every", type=_sci2int, default=20_000)
    parser.add_argument("--policy-reg-coef", type=float, default=10.0)
    parser.add_argument("--value-reg-coef", type=float, default=1.0)
    parser.add_argument("--regularize-critic", action="store_true")
    parser.add_argument("--no-bc", action="store_false", dest="behavior_cloning")
    parser.add_argument("--clipnorm", type=float, default=None)
    parser.add_argument("--memory-size", type=int, default=10_000)
    parser.add_argument("--no-exploration", action="store_false", dest="exploration")
    parser.add_argument("--no-carried-critic", action="store_false", dest="carried_critic")
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--comment", default="")
    parser.add_argument("--start-task", type=int, default=0)
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args(argv)
    args.flags = list(sys.argv[1:] if argv is None else argv)
    args.cl_method = "recall"
    if args.behavior_cloning and args.clipnorm is None:
        args.clipnorm = 0.1
    if args.log_dir is None:
        args.log_dir = Path("runs") / f"{args.tasks.lower()}_recall"
    return args


if __name__ == "__main__":
    train(parse_args())
