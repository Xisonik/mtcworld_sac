"""Train SAC on CW10 or CW20 with MTCWorldMJX.

``--cl-method finetune`` is Continual World without a continual-learning penalty.
``--cl-method packnet`` adds PackNet on the shared MLP. Tasks run one after another.
Within a task, ``num_envs`` lanes step on GPU. After ``update_after`` env steps,
Adam runs once per env step, in bursts of ``update_every``. The replay buffer and
Adam moments reset on each task boundary. Finetuning keeps the network weights.
PackNet prunes them at the boundary, then retrains the surviving weights.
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
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import jax
import jax.numpy as jnp
import numpy as np
from flax.serialization import from_bytes, to_bytes

from MTCWorldMJX import compute_cl_scores
from MTCWorldMJX.cw_benchmarks import CW_EPISODE_HORIZON, CW_STEPS_PER_TASK, TASK_SEQS

from cw_sac import buffer as replay
from cw_sac.agent import OBS_BODY, SAC
from cw_sac.packnet import PackNetSAC, make_pack_updater, view_actor
from cw_sac.rollout import make_env, make_task_fns

_EXPERIMENTS_PATH = Path(__file__).resolve().parent / "experiments"
_MOSCOW = ZoneInfo("Europe/Moscow")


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


def _pack_payload(pack) -> dict:
    return {
        "actor_owner": pack.actor_owner,
        "critic1_owner": pack.critic1_owner,
        "critic2_owner": pack.critic2_owner,
        "freeze": pack.freeze,
    }


def _save_params(path: Path, params, targets, pack=None) -> None:
    payload = _payload(params, targets)
    if pack is not None:
        payload["pack"] = _pack_payload(pack)
    path.write_bytes(to_bytes(payload))


def _load_params(path: Path, params, targets, pack=None):
    template = _payload(params, targets)
    if pack is not None:
        template["pack"] = _pack_payload(pack)
    loaded = from_bytes(template, path.read_bytes())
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
    if pack is None:
        return params, targets, None
    raw = loaded["pack"]
    pack = pack._replace(
        actor_owner=raw["actor_owner"],
        critic1_owner=raw["critic1_owner"],
        critic2_owner=raw["critic2_owner"],
        freeze=jnp.asarray(raw["freeze"]),
    )
    return params, targets, pack


def _load_experiments() -> list:
    if not _EXPERIMENTS_PATH.exists():
        return []
    text = _EXPERIMENTS_PATH.read_text().strip()
    if not text:
        return []
    rows = json.loads(text)
    if not isinstance(rows, list):
        raise ValueError(f"{_EXPERIMENTS_PATH} must be a JSON list")
    return rows


def _save_experiments(rows: list) -> None:
    tmp = _EXPERIMENTS_PATH.with_name(_EXPERIMENTS_PATH.name + ".tmp")
    tmp.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(_EXPERIMENTS_PATH)


def _begin_experiment(args: argparse.Namespace, log_dir: Path, steps: int) -> str:
    """Append one row. Later checkpoints update this same row."""
    run_id = datetime.now(_MOSCOW).strftime("%Y%m%dT%H%M%S") + f"-{os.getpid()}"
    weights = None if args.resume is None else str(Path(args.resume).resolve())
    rows = _load_experiments()
    rows.append(
        {
            "id": run_id,
            "date": datetime.now(_MOSCOW).isoformat(timespec="seconds"),
            "folder": str(log_dir.resolve()),
            "weights": weights,
            "metrics": str((log_dir / "metrics.json").resolve()),
            "algorithm": args.cl_method,
            "flags": [str(flag) for flag in args.flags],
            "steps": int(steps),
            "tasks_trained": int(args.start_task),
            "comment": args.comment,
        }
    )
    _save_experiments(rows)
    print(f"experiment {run_id} -> {_EXPERIMENTS_PATH}", flush=True)
    return run_id


def _update_experiment(run_id: str, *, weights: Path, steps: int, tasks_trained: int) -> None:
    rows = _load_experiments()
    for row in rows:
        if row.get("id") == run_id:
            row["weights"] = str(Path(weights).resolve())
            row["steps"] = int(steps)
            row["tasks_trained"] = int(tasks_trained)
            _save_experiments(rows)
            return
    raise RuntimeError(f"experiment {run_id} is missing from {_EXPERIMENTS_PATH}")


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
    sequence = TASK_SEQS[args.tasks]
    limit = len(sequence) if args.num_tasks is None else args.num_tasks
    if not 1 <= limit <= len(sequence):
        raise ValueError(f"num_tasks must be in 1..{len(sequence)} for {args.tasks}")
    tasks = list(sequence[:limit])
    num_tasks = len(tasks)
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
    print(f"{args.tasks}: {num_tasks} tasks", flush=True)

    sac_kwargs = dict(
        lr=args.lr,
        gamma=args.gamma,
        polyak=args.polyak,
        target_std=args.target_std,
    )
    pack = None
    if args.cl_method == "packnet":
        agent = PackNetSAC(
            num_tasks,
            retrain_steps=args.packnet_retrain_steps,
            regularize_critic=args.regularize_critic,
            clipnorm=args.clipnorm,
            **sac_kwargs,
        )
        print(
            f"PackNet  retrain {args.packnet_retrain_steps}"
            f"  clipnorm {args.clipnorm}"
            f"  regularize_critic {args.regularize_critic}",
            flush=True,
        )
    else:
        agent = SAC(num_tasks, **sac_kwargs)
    rng = jax.random.PRNGKey(args.seed)
    rng, init_rng = jax.random.split(rng)
    if args.cl_method == "packnet":
        params, targets, opt_state, pack = agent.init(init_rng)
        updater = make_pack_updater(agent, args.batch_size)
    else:
        params, targets, opt_state = agent.init(init_rng)
        updater = make_updater(agent, args.batch_size)
    if args.resume is not None:
        print(f"loading {args.resume}", flush=True)
        params, targets, pack = _load_params(args.resume, params, targets, pack)
    buf = replay.empty(args.replay_size, OBS_BODY + num_tasks)

    # Eval lanes are a separate, small model. The training model is one task
    # at a time. Keeping every 128-lane model resident fills a 16 GB GPU.
    # CW20 repeats each env name with a new head. The one-hot is closed over
    # in the jitted eval, so the cache key is the task index, not the name.
    # The simulator itself is shared across the two passes of one env.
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
    if args.start_task and metrics_path.exists():
        previous = json.loads(metrics_path.read_text())
        matrix = previous.get("matrix", [])
        if len(matrix) != args.start_task:
            raise ValueError(
                f"{metrics_path} has {len(matrix)} finished tasks, expected {args.start_task}"
            )
        previous_sequence = previous.get("sequence", "CW10")
        if previous_sequence != args.tasks:
            raise ValueError(
                f"{metrics_path} is {previous_sequence}, this run is {args.tasks}"
            )
    history = {
        "sequence": args.tasks,
        "tasks": tasks,
        "seed": args.seed,
        "cl_method": args.cl_method,
        "num_envs": args.num_envs,
        "steps_per_task": args.steps_per_task,
        "chunk_steps": args.chunk_steps,
        "matrix": matrix,
    }
    if args.cl_method == "packnet":
        history["packnet_retrain_steps"] = args.packnet_retrain_steps
        history["clipnorm"] = args.clipnorm
        history["regularize_critic"] = args.regularize_critic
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
                if pack is None:
                    params, targets, opt_state, rng, metrics = updater(
                        params, targets, opt_state, buf, rng, jnp.int32(n_updates)
                    )
                else:
                    params, targets, opt_state, rng, metrics = updater(
                        params,
                        targets,
                        opt_state,
                        buf,
                        rng,
                        jnp.int32(n_updates),
                        jnp.int32(task_idx),
                        pack,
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
                # PackNet's boundary eval is after prune and retrain, below.
                if pack is None or task_steps < args.steps_per_task:
                    rng, eval_rng = jax.random.split(rng)
                    actor = params.actor
                    if pack is not None:
                        actor = view_actor(actor, pack.actor_owner, jnp.int32(task_idx))
                    test_success, _test_return = current_eval(actor, eval_rng, False)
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
        )
        _release_gpu({})

        if pack is not None and task_idx < num_tasks - 1:
            print(f"task {task_idx} {name}: packnet prune and retrain", flush=True)
            params, targets, pack, opt_state, rng, prune_perc = agent.finish_task(
                params, targets, pack, opt_state, buf, rng, task_idx, updater
            )
            print(
                f"task {task_idx} {name}: pruned {prune_perc:.3f}"
                f" of this task's kernels, retrained {args.packnet_retrain_steps}",
                flush=True,
            )

        if pack is not None:
            rng, eval_rng = jax.random.split(rng)
            actor = view_actor(params.actor, pack.actor_owner, jnp.int32(task_idx))
            test_success, _test_return = current_eval(actor, eval_rng, False)
            test_success = _block_scalar(test_success)
            _append_curve(curve_path, done_steps, task_steps, task_idx, name, test_success)
            print(
                f"task {task_idx} {name}  steps {task_steps}  test_success {test_success:.3f}",
                flush=True,
            )

        del current_eval, eval_env
        _release_gpu({})

        print(f"task {task_idx} {name}: eval", flush=True)
        row = []
        for eval_idx, eval_name in enumerate(tasks):
            evaluate = eval_fn(eval_name, eval_idx)
            rng, eval_rng = jax.random.split(rng)
            actor = params.actor
            if pack is not None:
                actor = view_actor(actor, pack.actor_owner, jnp.int32(eval_idx))
            success, _mean_return = evaluate(actor, eval_rng, False)
            row.append(_block_scalar(success))
            print(f"  {eval_idx} {eval_name} success {row[-1]:.3f}", flush=True)
        eval_fns.clear()
        _release_gpu(eval_envs)
        matrix.append(row)
        weights_path = log_dir / f"task_{task_idx}.msgpack"
        _save_params(weights_path, params, targets, pack)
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
        "P {average_performance:.3f}  F {forgetting:.3f}  B {backward_transfer:.3f}".format(
            **scores
        ),
        flush=True,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SAC on CW10 or CW20 / MTCWorldMJX")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--tasks",
        choices=tuple(sorted(TASK_SEQS)),
        default="CW10",
        help="CW20 is the CW10 order twice, with a new head on the second pass.",
    )
    parser.add_argument(
        "--cl-method",
        choices=("finetune", "packnet"),
        default="finetune",
        help="finetune keeps one network. packnet prunes the shared MLP after each task.",
    )
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument(
        "--num-tasks",
        type=int,
        default=None,
        help="Use the first N tasks of --tasks. Default is the whole sequence.",
    )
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
    parser.add_argument(
        "--packnet-retrain-steps",
        type=_sci2int,
        default=100_000,
        help="Adam steps on the current replay after each PackNet prune. Paper run is 100000.",
    )
    parser.add_argument(
        "--clipnorm",
        type=float,
        default=2e-5,
        help="PackNet global-norm clip, applied to actor, critics and alpha separately. 0 disables it.",
    )
    parser.add_argument(
        "--regularize-critic",
        action="store_true",
        help="Pack the shared critic trunks as well as the actor. Continual World leaves this off.",
    )
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument(
        "--comment",
        default="",
        help="Note stored with this run in the experiments file.",
    )
    parser.add_argument("--start-task", type=int, default=0)
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Checkpoint to load before --start-task. Optimizer and replay still reset.",
    )
    args = parser.parse_args(argv)
    args.flags = list(sys.argv[1:] if argv is None else argv)
    if args.log_dir is None:
        stem = args.tasks.lower()
        if args.cl_method == "packnet":
            stem += "_packnet"
        args.log_dir = Path("runs") / stem
    if args.cl_method != "packnet" and args.regularize_critic:
        raise ValueError("--regularize-critic applies only with --cl-method packnet")
    return args


if __name__ == "__main__":
    train(parse_args())
