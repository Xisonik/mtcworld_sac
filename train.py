"""Train finetuning SAC on CW10 with MTCWorldMJX.

Tasks run one after another. Within a task, ``num_envs`` lanes step on GPU.
After ``update_after`` env steps, Adam runs once per env step, in bursts of
``update_every``, matching Continual World's ratio. The replay buffer and
Adam moments reset on each task boundary. Network weights do not.
"""

from __future__ import annotations

import os

# JAX must not reserve the whole GPU. Warp allocates its own collision
# scratch outside that pool, and a full reservation leaves it nothing.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")

import argparse
import csv
import gc
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax.serialization import from_bytes, to_bytes

from MTCWorldMJX import compute_cl_scores
from MTCWorldMJX.cw_benchmarks import CW_EPISODE_HORIZON, CW_STEPS_PER_TASK, TASK_SEQS

from cw_sac import buffer as replay
from cw_sac.agent import OBS_BODY, SAC
from cw_sac.rollout import make_env, make_task_fns


def _sci2int(text: str) -> int:
    return int(float(text))


def updates_in_range(start: int, end: int, update_after: int, update_every: int) -> int:
    """Adam steps Continual World takes while the env-step counter goes ``[start, end)``."""
    if end <= update_after:
        return 0
    first = max(start, update_after)
    remainder = first % update_every
    if remainder != 0:
        first += update_every - remainder
    if first >= end:
        return 0
    bursts = (end - 1 - first) // update_every + 1
    return bursts * update_every


def make_updater(agent: SAC, batch_size: int):
    metric_keys = ("pi_loss", "q1_loss", "q2_loss", "alpha_loss")

    @jax.jit
    def run(params, targets, opt_state, buf, rng, n_updates):
        zeros = {key: jnp.array(0.0, dtype=jnp.float32) for key in metric_keys}

        def cond(carry):
            return carry[0] < n_updates

        def body(carry):
            i, params, targets, opt_state, rng, _metrics = carry
            rng, sample_rng, update_rng = jax.random.split(rng, 3)
            batch = replay.sample(buf, sample_rng, batch_size)
            params, targets, opt_state, metrics = agent.update(
                params, targets, opt_state, batch, update_rng
            )
            return i + 1, params, targets, opt_state, rng, metrics

        _, params, targets, opt_state, rng, metrics = jax.lax.while_loop(
            cond,
            body,
            (jnp.array(0, dtype=jnp.int32), params, targets, opt_state, rng, zeros),
        )
        return params, targets, opt_state, rng, metrics

    return run


def _block_scalar(value) -> float:
    return float(np.asarray(jax.device_get(value)))


_CURVE_FIELDS = (
    "total_env_steps",
    "task_steps",
    "task_index",
    "task",
    "stochastic_success",
)


def _task_env_steps(steps_per_task: int, chunk_transitions: int) -> int:
    """Env steps one task actually runs. Chunks are not split, so the total can pass 1e6."""
    if steps_per_task % chunk_transitions == 0:
        return steps_per_task
    return steps_per_task + (chunk_transitions - steps_per_task % chunk_transitions)


def _open_curve(path: Path, start_task: int) -> None:
    """Keep finished tasks when resuming. A new run starts a fresh curve file."""
    if start_task == 0 or not path.exists():
        with path.open("w", newline="") as handle:
            csv.writer(handle).writerow(_CURVE_FIELDS)
        return
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    kept = [row for row in rows if int(row["task_index"]) < start_task]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_CURVE_FIELDS)
        writer.writeheader()
        writer.writerows(kept)


def _append_curve(path: Path, total: int, task_steps: int, task_idx: int, name: str, success: float) -> None:
    with path.open("a", newline="") as handle:
        csv.writer(handle).writerow((total, task_steps, task_idx, name, f"{success:.6f}"))


def _configure_gpu() -> None:
    """Let Warp return unused pool memory on the next sync."""
    import warp as wp

    if not wp.is_cuda_available():
        return
    wp.set_mempool_release_threshold(wp.get_device("cuda:0"), 0)


def _release_gpu(held: dict) -> None:
    """Drop simulators and Warp's CUDA graphs so the next task can allocate."""
    held.clear()
    jax.clear_caches()
    gc.collect()
    # Graphs are keyed by buffer address and kept in a process-wide registry.
    # Deleting the env does not drop them; each task otherwise adds another set.
    from mujoco.mjx.third_party.warp._src.jax_experimental.ffi import (
        clear_jax_callable_graph_cache,
    )

    clear_jax_callable_graph_cache()
    gc.collect()
    import warp as wp

    if not wp.is_cuda_available():
        return
    device = wp.get_device("cuda:0")
    wp.set_mempool_release_threshold(device, 0)
    wp.synchronize()


def _payload(params, targets) -> dict:
    return {
        "actor": params.actor,
        "critic1": params.critic1,
        "critic2": params.critic2,
        "log_alpha": params.log_alpha,
        "target_critic1": targets.critic1,
        "target_critic2": targets.critic2,
    }


def _save_params(path: Path, params, targets) -> None:
    path.write_bytes(to_bytes(_payload(params, targets)))


def _load_params(path: Path, params, targets):
    loaded = from_bytes(_payload(params, targets), path.read_bytes())
    params = params._replace(
        actor=loaded["actor"],
        critic1=loaded["critic1"],
        critic2=loaded["critic2"],
        log_alpha=jnp.asarray(loaded["log_alpha"]),
    )
    targets = targets._replace(
        critic1=loaded["target_critic1"],
        critic2=loaded["target_critic2"],
    )
    return params, targets


def _scores_dict(matrix: list[list[float]]) -> dict:
    end_of_training = [matrix[i][i] for i in range(len(matrix))]
    final = matrix[-1]
    scores = compute_cl_scores(end_of_training, final)
    return {
        "average_performance": scores.average_performance,
        "forgetting": scores.forgetting,
        "backward_transfer": scores.backward_transfer,
        "end_of_training_success": end_of_training,
        "final_success": final,
    }


def train(args: argparse.Namespace) -> None:
    tasks = list(TASK_SEQS["CW10"][: args.num_tasks])
    num_tasks = len(tasks)
    if not 1 <= num_tasks <= len(TASK_SEQS["CW10"]):
        raise ValueError(f"num_tasks must be in 1..{len(TASK_SEQS['CW10'])}")
    if args.start_task < 0 or args.start_task >= num_tasks:
        raise ValueError(f"start_task must be in 0..{num_tasks - 1}")
    if args.start_task and args.resume is None:
        raise ValueError("--start-task requires --resume pointing at the previous task checkpoint")
    if args.batch_size > args.replay_size:
        raise ValueError("batch_size cannot exceed replay_size")
    chunk_transitions = args.chunk_steps * args.num_envs
    if chunk_transitions > args.replay_size:
        raise ValueError("chunk_steps * num_envs cannot exceed replay_size")
    if CW_EPISODE_HORIZON % args.chunk_steps != 0:
        raise ValueError(
            f"chunk_steps must divide the episode horizon ({CW_EPISODE_HORIZON})"
        )

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    print("JAX devices:", jax.devices(), flush=True)

    agent = SAC(
        num_tasks,
        lr=args.lr,
        gamma=args.gamma,
        polyak=args.polyak,
        target_std=args.target_std,
    )
    rng = jax.random.PRNGKey(args.seed)
    rng, init_rng = jax.random.split(rng)
    params, targets, opt_state = agent.init(init_rng)
    if args.resume is not None:
        print(f"loading {args.resume}", flush=True)
        params, targets = _load_params(args.resume, params, targets)
    updater = make_updater(agent, args.batch_size)
    buf = replay.empty(args.replay_size, OBS_BODY + num_tasks)

    # Eval lanes are a separate, small model. The training model is one task
    # at a time. Keeping every 128-lane model resident fills a 16 GB GPU.
    eval_fns: dict[str, object] = {}

    def eval_fn(name: str, task_idx: int):
        if name not in eval_fns:
            print(f"loading {name}", flush=True)
            env = make_env(name, args.eval_episodes)
            _initial, _collect, evaluate = make_task_fns(
                agent, env, task_idx, args.eval_episodes, args.eval_episodes
            )
            eval_fns[name] = evaluate
        return eval_fns[name]

    metrics_path = log_dir / "metrics.json"
    matrix: list[list[float]] = []
    if args.start_task and metrics_path.exists():
        previous = json.loads(metrics_path.read_text())
        matrix = previous.get("matrix", [])
        if len(matrix) != args.start_task:
            raise ValueError(
                f"{metrics_path} has {len(matrix)} finished tasks, expected {args.start_task}"
            )
    history = {
        "tasks": tasks,
        "seed": args.seed,
        "num_envs": args.num_envs,
        "steps_per_task": args.steps_per_task,
        "chunk_steps": args.chunk_steps,
        "matrix": matrix,
    }
    _configure_gpu()
    curve_path = log_dir / "current_task_success.csv"
    _open_curve(curve_path, args.start_task)
    done_steps = args.start_task * _task_env_steps(args.steps_per_task, chunk_transitions)

    for task_idx, name in enumerate(tasks):
        if task_idx < args.start_task:
            continue
        print(f"loading {name}", flush=True)
        env = make_env(name, args.num_envs)
        initial_state, collect, _evaluate = make_task_fns(
            agent, env, task_idx, args.num_envs, args.num_envs
        )
        # Ten lanes, current task only. This is the stochastic probe Continual
        # World logs every 20k steps. It stays for this task and is dropped after.
        eval_env = make_env(name, args.eval_episodes)
        _, _, current_eval = make_task_fns(
            agent, eval_env, task_idx, args.eval_episodes, args.eval_episodes
        )
        print(f"task {task_idx} {name}: reset", flush=True)
        rng, reset_rng = jax.random.split(rng)
        state, ep_ret, ep_succ = initial_state(reset_rng)
        buf = replay.reset(buf)
        opt_state = agent.reset_optimizer(params)
        task_steps = 0
        last_log = 0
        wall = time.perf_counter()
        logged_steps = 0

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
            # Lanes share the episode clock, and chunk_steps divides the horizon,
            # so a timeout falls on a chunk boundary. Reset without reading the device.
            if (task_steps // args.num_envs) % CW_EPISODE_HORIZON == 0:
                rng, reset_rng = jax.random.split(rng)
                state, ep_ret, ep_succ = initial_state(reset_rng)

            if task_steps - last_log >= args.log_every or task_steps >= args.steps_per_task:
                succ_sum, ret_sum, count, rew_sum = (_block_scalar(x) for x in sums)
                elapsed = time.perf_counter() - wall
                rate = (task_steps - logged_steps) / elapsed if elapsed > 0 else 0.0
                message = (
                    f"task {task_idx} {name}  steps {task_steps}  "
                    f"{rate:.0f} env-steps/s"
                )
                if count > 0:
                    message += f"  ep_success {succ_sum / count:.3f}  ep_return {ret_sum / count:.3f}"
                message += f"  mean_reward {rew_sum / new_steps:.3f}"
                if metrics is not None:
                    message += (
                        f"  pi { _block_scalar(metrics['pi_loss']):.3f}"
                        f"  q1 {_block_scalar(metrics['q1_loss']):.3f}"
                    )
                rng, eval_rng = jax.random.split(rng)
                test_success, _test_return = current_eval(params.actor, eval_rng, False)
                test_success = _block_scalar(test_success)
                _append_curve(
                    curve_path,
                    done_steps + task_steps,
                    task_steps,
                    task_idx,
                    name,
                    test_success,
                )
                message += f"  test_success {test_success:.3f}"
                print(message, flush=True)
                last_log = task_steps
                logged_steps = task_steps
                wall = time.perf_counter()

        done_steps += task_steps
        del (
            state,
            ep_ret,
            ep_succ,
            transitions,
            sums,
            collect,
            initial_state,
            _evaluate,
            env,
            current_eval,
            eval_env,
        )
        _release_gpu({})

        print(f"task {task_idx} {name}: eval", flush=True)
        row = []
        for eval_idx, eval_name in enumerate(tasks):
            evaluate = eval_fn(eval_name, eval_idx)
            rng, eval_rng = jax.random.split(rng)
            success, _mean_return = evaluate(params.actor, eval_rng, False)
            row.append(_block_scalar(success))
            print(f"  {eval_name} success {row[-1]:.3f}", flush=True)
        _release_gpu(eval_fns)
        matrix.append(row)
        _save_params(log_dir / f"task_{task_idx}.msgpack", params, targets)
        (log_dir / "metrics.json").write_text(json.dumps(history, indent=2))

    scores = _scores_dict(matrix)
    history["scores"] = scores
    (log_dir / "metrics.json").write_text(json.dumps(history, indent=2))
    print(
        "P {average_performance:.3f}  F {forgetting:.3f}  B {backward_transfer:.3f}".format(
            **scores
        ),
        flush=True,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Finetuning SAC on CW10 / MTCWorldMJX")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--num-tasks", type=int, default=10)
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
    parser.add_argument("--log-dir", type=Path, default=Path("runs/cw10"))
    parser.add_argument("--start-task", type=int, default=0)
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Checkpoint to load before --start-task. Optimizer and replay still reset.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
