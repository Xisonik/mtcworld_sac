"""Train multi-head SAC on CW10–CW50 with one of the seventeen regularizers.

The network, replay, and Adam step are the finetuning SAC in ``train.py``.
``--regularizer`` selects a subclass that adds a penalty to that loss. After
each task except the last, the penalty's anchor, importance, and replay
slice are refreshed from the task that just finished.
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
from flax.serialization import from_bytes, to_bytes

from MTCWorldMJX.cw_benchmarks import CW_EPISODE_HORIZON, CW_STEPS_PER_TASK, TASK_SEQS

from cw_sac import buffer as replay
from cw_sac.agent import OBS_BODY
from cw_sac.regularize import (
    ACTOR_DIAG_KEYS,
    DEFAULT_COEF,
    REGULARIZERS,
    make_agent,
    make_reg_updater,
    flatten_actor_importance,
    shuffle_actor_importance,
)
from cw_sac.rollout import make_env, make_task_fns
from train import (
    _append_curve,
    _begin_experiment,
    _block_scalar,
    _configure_gpu,
    _open_curve,
    _release_gpu,
    _save_params,
    _sci2int,
    _scores_dict,
    _task_env_steps,
    _update_experiment,
    updates_in_range,
)


# grad_ratio = ||∇(член штрафа)|| / (||∇(потеря актора без штрафа)|| + 1e-8).
# Член штрафа уже умножен на коэффициент. Критик в эти нормы не входит.
_DIAG_HEADER = (
    "env_steps,pi_loss,reg_term,pi_grad_norm,reg_grad_norm,"
    "grad_ratio,grad_cosine,anchor_l2,collect_success,first_success_step"
)


def _append_diag(path: Path, env_steps: int, means: dict, collect_success: float, first_success_step: int) -> None:
    new_file = not path.exists()
    collect = "" if collect_success != collect_success else f"{collect_success:.6f}"
    line = (
        f"{int(env_steps)},{means['pi_loss']:.6f},{means['reg_term']:.6f},"
        f"{means['pi_grad_norm']:.6f},{means['reg_grad_norm']:.6f},{means['grad_ratio']:.6f},"
        f"{means['grad_cosine']:.6f},{means['anchor_l2']:.6f},{collect},{int(first_success_step)}\n"
    )
    with path.open("a", encoding="utf-8") as handle:
        if new_file:
            handle.write(_DIAG_HEADER + "\n")
        handle.write(line)


def _importance_sum(pack, regularizer: str) -> float:
    tree = pack.imp_actor if regularizer != "ewc" else jax.tree.map(lambda leaf: leaf[0], pack.ewc_fisher)
    total = 0.0
    for leaf in jax.tree.leaves(tree):
        total += float(np.sum(np.asarray(jax.device_get(leaf))))
    return total


def _save_reg(path: Path, pack) -> None:
    path.write_bytes(to_bytes(pack))


def _load_reg(path: Path, pack):
    return from_bytes(pack, path.read_bytes())


def _select_tasks(args: argparse.Namespace) -> list[str]:
    sequence = TASK_SEQS[args.tasks]
    limit = len(sequence) if args.num_tasks is None else args.num_tasks
    if not 1 <= limit <= len(sequence):
        raise ValueError(f"num_tasks must be in 1..{len(sequence)} for {args.tasks}")
    tasks = list(sequence[:limit])
    known = set(TASK_SEQS["CW50"])
    if args.anchor_task is not None:
        if args.anchor_task not in known:
            raise ValueError(f"unknown anchor task {args.anchor_task}")
        tasks[0] = args.anchor_task
    if args.next_task is not None:
        if args.next_task not in known:
            raise ValueError(f"unknown next task {args.next_task}")
        if len(tasks) < 2:
            raise ValueError("--next-task needs num-tasks of at least 2")
        tasks[1] = args.next_task
    if args.anchor_task is not None and args.next_task is not None and args.anchor_task == args.next_task:
        raise ValueError("anchor task and next task must differ")
    return tasks


def train(args: argparse.Namespace) -> None:
    tasks = _select_tasks(args)
    num_tasks = len(tasks)
    if args.start_task < 0 or args.start_task >= num_tasks:
        raise ValueError(f"start_task must be in 0..{num_tasks - 1}")
    if args.start_task and args.resume is None:
        raise ValueError("--start-task requires --resume pointing at the previous task checkpoint")
    if args.stop_after_task is not None and not 0 <= args.stop_after_task < num_tasks:
        raise ValueError(f"stop_after_task must be in 0..{num_tasks - 1}")
    if args.shuffle_importance and args.regularizer not in ("si", "mas", "ewc"):
        raise ValueError("--shuffle-importance supports si, mas, and ewc")
    if args.flatten_importance and args.regularizer not in ("si", "mas", "ewc"):
        raise ValueError("--flatten-importance supports si, mas, and ewc")
    if args.shuffle_importance and args.flatten_importance:
        raise ValueError("choose either --shuffle-importance or --flatten-importance")
    if args.success_stop < 0.0 or args.success_stop > 1.0:
        raise ValueError("success_stop must be in [0, 1]")
    if args.floor_steps < 0:
        raise ValueError("floor_steps must be >= 0")
    if args.floor_success < 0.0 or args.floor_success > 1.0:
        raise ValueError("floor_success must be in [0, 1]")
    if args.batch_size > args.replay_size:
        raise ValueError("batch_size cannot exceed replay_size")
    chunk_transitions = args.chunk_steps * args.num_envs
    if chunk_transitions > args.replay_size:
        raise ValueError("chunk_steps * num_envs cannot exceed replay_size")
    if CW_EPISODE_HORIZON % args.chunk_steps != 0:
        raise ValueError(f"chunk_steps must divide the episode horizon ({CW_EPISODE_HORIZON})")

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    print("JAX devices:", jax.devices(), flush=True)
    stop_note = f"  stop at test success {args.success_stop:.2f}" if args.success_stop > 0 else ""
    if args.floor_steps > 0:
        stop_note += (
            f"  leave after {args.floor_steps} if test success < {args.floor_success:.2f}"
        )
    print(
        f"{args.tasks}: {num_tasks} tasks  regularizer {args.regularizer}  coef {args.reg_coef}{stop_note}",
        flush=True,
    )

    agent = make_agent(
        args.regularizer,
        num_tasks,
        coef=args.reg_coef,
        per_task=args.reg_samples,
        num_envs=args.num_envs,
        regularize_critic=True if args.regularize_critic else None,
        lr=args.lr,
        gamma=args.gamma,
        polyak=args.polyak,
        target_std=args.target_std,
    )
    agent.records_diag = args.regularizer in ("si", "mas", "ewc")
    rng = jax.random.PRNGKey(args.seed)
    rng, init_rng = jax.random.split(rng)
    params, targets, opt_state = agent.init(init_rng)
    pack = agent.initial_pack(params)
    updater = make_reg_updater(agent, args.batch_size)
    if args.resume is not None:
        print(f"loading {args.resume}", flush=True)
        params, targets, _pack_unused = _load_params_only(args.resume, params, targets)
        reg_path = Path(args.reg_state) if args.reg_state is not None else args.resume.with_name(
            f"reg_{args.resume.stem}.msgpack"
        )
        print(f"loading {reg_path}", flush=True)
        pack = _load_reg(reg_path, pack)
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
    if args.start_task and metrics_path.exists():
        previous = json.loads(metrics_path.read_text())
        matrix = previous.get("matrix", [])
        if len(matrix) != args.start_task:
            raise ValueError(
                f"{metrics_path} has {len(matrix)} finished tasks, expected {args.start_task}"
            )
        previous_sequence = previous.get("sequence", "CW10")
        if previous_sequence != args.tasks:
            raise ValueError(f"{metrics_path} is {previous_sequence}, this run is {args.tasks}")
    history = {
        "sequence": args.tasks,
        "tasks": tasks,
        "seed": args.seed,
        "cl_method": "reg",
        "regularizer": args.regularizer,
        "reg_coef": args.reg_coef,
        "regularize_critic": args.regularize_critic,
        "shuffle_importance": bool(args.shuffle_importance),
        "flatten_importance": bool(args.flatten_importance),
        "stop_after_task": args.stop_after_task,
        "num_envs": args.num_envs,
        "steps_per_task": args.steps_per_task,
        "chunk_steps": args.chunk_steps,
        "success_stop": args.success_stop,
        "floor_steps": args.floor_steps,
        "floor_success": args.floor_success,
        "task_stops": [],
        "matrix": matrix,
    }
    _configure_gpu()
    curve_path = log_dir / "current_task_success.csv"
    diag_path = log_dir / "diagnostics.csv"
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
        print(f"task {task_idx} {name}: reset", flush=True)
        if args.shuffle_importance and task_idx == 1:
            kind = "ewc_fisher" if args.regularizer == "ewc" else "imp_actor"
            before_sum = _importance_sum(pack, args.regularizer)
            pack = shuffle_actor_importance(
                pack, jax.random.PRNGKey(1000 + int(args.seed)), args.regularizer
            )
            after_sum = _importance_sum(pack, args.regularizer)
            print(
                f"shuffled {kind} key {1000 + int(args.seed)}  sum {before_sum:.6f} -> {after_sum:.6f}",
                flush=True,
            )
        if args.flatten_importance and task_idx == 1:
            kind = "ewc_fisher" if args.regularizer == "ewc" else "imp_actor"
            before_sum = _importance_sum(pack, args.regularizer)
            pack = flatten_actor_importance(pack, args.regularizer)
            after_sum = _importance_sum(pack, args.regularizer)
            print(
                f"flattened {kind}  sum {before_sum:.6f} -> {after_sum:.6f}",
                flush=True,
            )
        rng, reset_rng = jax.random.split(rng)
        state, ep_ret, ep_succ = initial_state(reset_rng)
        buf = replay.reset(buf)
        opt_state = agent.reset_optimizer(params)
        task_steps = 0
        last_log = 0
        wall = time.perf_counter()
        logged_steps = 0
        success_run = 0
        diag_acc = {key: 0.0 for key in ACTOR_DIAG_KEYS}
        diag_n = 0
        win_succ = 0.0
        win_count = 0.0
        first_success_step = -1
        success_reached = False
        floor_cut = False
        floor_checked = False
        solved = False
        last_test = None
        last_rate = 0.0
        if args.success_stop > 0:
            print(
                f"task {task_idx} {name}: leave once test_success >= {args.success_stop:.2f}"
                f"  cap {args.steps_per_task} steps",
                flush=True,
            )
        _publish_status(args, task_idx, num_tasks, name, task_steps)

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
            remain_steps = max(0, args.steps_per_task - task_steps)
            eta_s = remain_steps / last_rate if last_rate > 0 else float("inf")
            _publish_status(args, task_idx, num_tasks, name, task_steps, eta_s)
            metrics = None
            if n_updates:
                params, targets, opt_state, rng, pack, metrics, diag_sum = updater(
                    params,
                    targets,
                    opt_state,
                    buf,
                    rng,
                    jnp.int32(n_updates),
                    jnp.int32(task_idx),
                    pack,
                )
                if agent.records_diag:
                    for key in ACTOR_DIAG_KEYS:
                        diag_acc[key] += _block_scalar(diag_sum[key])
                    diag_n += int(n_updates)
            if (task_steps // args.num_envs) % CW_EPISODE_HORIZON == 0:
                rng, reset_rng = jax.random.split(rng)
                state, ep_ret, ep_succ = initial_state(reset_rng)

            solved = False
            if args.solve_steps > 0:
                success_run, peak = _success_streak(
                    success_run, jax.device_get(transitions["success"])
                )
                solved = peak >= args.solve_steps
            cross_floor = (
                args.floor_steps > 0 and task_steps >= args.floor_steps and not floor_checked
            )
            should_log = (
                task_steps - last_log >= args.log_every
                or task_steps >= args.steps_per_task
                or solved
                or cross_floor
            )
            if agent.records_diag or should_log:
                succ_sum, ret_sum, count, rew_sum = (_block_scalar(x) for x in sums)
            if agent.records_diag:
                win_succ += succ_sum
                win_count += count
                if first_success_step < 0:
                    flags = np.asarray(jax.device_get(transitions["success"]))
                    if flags.size and np.any(flags >= 1.0):
                        step_i = int(np.argmax(np.any(flags >= 1.0, axis=-1)))
                        first_success_step = (task_steps - new_steps) + (step_i + 1) * args.num_envs

            if should_log:
                elapsed = time.perf_counter() - wall
                rate = (task_steps - logged_steps) / elapsed if elapsed > 0 else 0.0
                message = f"task {task_idx} {name}  steps {task_steps}  {rate:.0f} env-steps/s"
                if count > 0:
                    message += f"  ep_success {succ_sum / count:.3f}  ep_return {ret_sum / count:.3f}"
                message += f"  mean_reward {rew_sum / new_steps:.3f}"
                if metrics is not None:
                    message += (
                        f"  pi {_block_scalar(metrics['pi_loss']):.3f}"
                        f"  q1 {_block_scalar(metrics['q1_loss']):.3f}"
                        f"  reg {_block_scalar(metrics['bc_loss']):.3f}"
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
                last_test = test_success
                last_rate = rate
                remain_steps = max(0, args.steps_per_task - task_steps)
                eta_s = remain_steps / rate if rate > 0 else float("inf")
                message += f"  test_success {test_success:.3f}  eta {_format_eta(eta_s)} to cap"
                if args.success_stop > 0 and test_success >= args.success_stop:
                    success_reached = True
                    message += f"  reached {args.success_stop:.2f}"
                if cross_floor and test_success < args.floor_success:
                    floor_cut = True
                    message += (
                        f"  below {args.floor_success:.2f} after {args.floor_steps}"
                    )
                if cross_floor:
                    floor_checked = True
                if solved:
                    message += f"  success held {peak} steps"
                print(message, flush=True)
                _publish_status(args, task_idx, num_tasks, name, task_steps, eta_s)
                if agent.records_diag and diag_n > 0:
                    means = {key: diag_acc[key] / diag_n for key in ACTOR_DIAG_KEYS}
                    collect_success = (win_succ / win_count) if win_count > 0 else float("nan")
                    _append_diag(diag_path, task_steps, means, collect_success, first_success_step)
                    diag_acc = {key: 0.0 for key in ACTOR_DIAG_KEYS}
                    diag_n = 0
                    win_succ = 0.0
                    win_count = 0.0
                last_log = task_steps
                logged_steps = task_steps
                wall = time.perf_counter()

            if solved:
                print(
                    f"task {task_idx} {name}: success stayed at 100% for "
                    f"{args.solve_steps} steps, leaving at {task_steps}",
                    flush=True,
                )
                break
            if success_reached:
                print(
                    f"task {task_idx} {name}: test_success {last_test:.3f} "
                    f">= {args.success_stop:.2f}, leaving at {task_steps}",
                    flush=True,
                )
                break
            if floor_cut:
                print(
                    f"task {task_idx} {name}: test_success {last_test:.3f} "
                    f"< {args.floor_success:.2f} at {task_steps}, leaving",
                    flush=True,
                )
                break

        if success_reached:
            stop_reason = "success"
        elif floor_cut:
            stop_reason = "floor"
        elif solved:
            stop_reason = "solve_steps"
        else:
            stop_reason = "budget"
        history["task_stops"].append(
            {
                "task": name,
                "task_index": task_idx,
                "steps": int(task_steps),
                "reason": stop_reason,
                "test_success": None if last_test is None else round(float(last_test), 6),
            }
        )
        done_steps += task_steps
        del state, ep_ret, ep_succ, transitions, sums, collect, initial_state, _evaluate, env
        _release_gpu({})

        if task_idx < num_tasks - 1 and int(jax.device_get(buf["size"])) > 0:
            print(f"task {task_idx} {name}: consolidate {args.regularizer}", flush=True)
            rng, cons_rng = jax.random.split(rng)
            pack = agent.consolidate(params, buf, pack, cons_rng, task_idx)

        del current_eval, eval_env
        _release_gpu({})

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
        weights_path = log_dir / f"task_{task_idx}.msgpack"
        _save_params(weights_path, params, targets)
        _save_reg(log_dir / f"reg_task_{task_idx}.msgpack", pack)
        history["matrix"] = matrix
        (log_dir / "metrics.json").write_text(json.dumps(history, indent=2))
        _update_experiment(
            experiment_id,
            weights=weights_path,
            steps=done_steps,
            tasks_trained=task_idx + 1,
        )
        if args.stop_after_task is not None and task_idx >= args.stop_after_task:
            print(
                f"stop-after-task {args.stop_after_task}: task {task_idx + 1} does not start",
                flush=True,
            )
            break

    square = bool(matrix) and all(len(row) == len(matrix) for row in matrix)
    if square:
        scores = _scores_dict(matrix)
        history["scores"] = scores
        print(
            "P {average_performance:.3f}  F {forgetting:.3f}  B {backward_transfer:.3f}".format(**scores),
            flush=True,
        )
    else:
        print(f"saved matrix with {len(matrix)} rows", flush=True)
    (log_dir / "metrics.json").write_text(json.dumps(history, indent=2))


def _format_eta(seconds: float) -> str:
    if seconds != seconds or seconds < 0 or seconds == float("inf"):
        return "?"
    whole = int(round(seconds))
    hours, rem = divmod(whole, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}ч {minutes:02d}м"
    return f"{minutes}м {secs:02d}с"


def _publish_status(
    args, task_idx: int, num_tasks: int, task_name: str, task_steps: int, eta_s: float = float("inf")
) -> None:
    """One line for the tmux status bar: method, task, progress, and time left to the step cap."""
    total = int(os.environ.get("MTW_QUEUE_TOTAL", "1"))
    index = int(os.environ.get("MTW_QUEUE_INDEX", "1"))
    budget = max(int(args.steps_per_task), 1)
    task_frac = min(1.0, task_steps / budget)
    overall = ((index - 1) + (task_idx + task_frac) / num_tasks) / total
    line = (
        f"{index}/{total}  {args.regularizer}"
        f"  |  задача {task_idx + 1}/{num_tasks} {task_name}"
        f"  |  {task_frac * 100:.1f}%"
        f"  |  всего {overall * 100:.2f}%"
        f"  |  осталось ~{_format_eta(eta_s)} до потолка"
    )
    if args.success_stop > 0:
        line += f"  |  стоп при успехе {args.success_stop:.2f}"
    if args.floor_steps > 0:
        line += f"  |  обрыв ниже {args.floor_success:.2f} после {args.floor_steps}"
    Path("queues/status.txt").write_text(line + "\n")


def _success_streak(streak: int, flags) -> tuple[int, int]:
    """Continue a run of successes. Returns the run at the end and the peak."""
    run = int(streak)
    peak = run
    for flag in np.asarray(flags).reshape(-1):
        if float(flag) >= 1.0:
            run += 1
            if run > peak:
                peak = run
        else:
            run = 0
    return run, peak


def _load_params_only(path: Path, params, targets):
    from train import _load_params

    return _load_params(path, params, targets, None)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SAC on CW10–CW50 with one continual regularizer")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tasks", choices=tuple(sorted(TASK_SEQS)), default="CW10")
    parser.add_argument("--regularizer", choices=tuple(REGULARIZERS), required=True)
    parser.add_argument(
        "--reg-coef",
        type=float,
        default=None,
        help="Multiplier on the penalty. Default depends on the regularizer.",
    )
    parser.add_argument(
        "--reg-samples",
        type=int,
        default=1024,
        help="Transitions stored from each finished task for behavior and feature penalties.",
    )
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--num-tasks", type=int, default=None)
    parser.add_argument(
        "--anchor-task",
        default=None,
        help="Use this environment as task 0 instead of the first task of the sequence.",
    )
    parser.add_argument(
        "--next-task",
        default=None,
        help="Use this environment as task 1. Task 0 stays the first task of the sequence.",
    )
    parser.add_argument(
        "--success-stop",
        type=float,
        default=0.0,
        help="Leave the task when logged test success reaches this value. 0 disables it.",
    )
    parser.add_argument(
        "--floor-steps",
        type=_sci2int,
        default=0,
        help="After this many steps, leave if logged test success is below --floor-success. 0 disables it.",
    )
    parser.add_argument(
        "--floor-success",
        type=float,
        default=0.05,
        help="Test-success floor used with --floor-steps.",
    )
    parser.add_argument("--steps-per-task", type=_sci2int, default=CW_STEPS_PER_TASK)
    parser.add_argument(
        "--solve-steps",
        type=int,
        default=500,
        help="Leave the task once every env step has succeeded for this many consecutive steps. 0 disables it.",
    )
    parser.add_argument(
        "--regularize-critic",
        action="store_true",
        help="Also apply the weight penalty to the critics. Off by default, as in Continual World.",
    )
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
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--comment", default="")
    parser.add_argument("--start-task", type=int, default=0)
    parser.add_argument(
        "--stop-after-task",
        type=int,
        default=None,
        help="Finish this task index, write its snapshot, and do not start the next task.",
    )
    parser.add_argument(
        "--shuffle-importance",
        action="store_true",
        help="Permute actor importance once at the start of task 2. Key is 1000 + seed.",
    )
    parser.add_argument(
        "--flatten-importance",
        action="store_true",
        help="Replace actor importance with its per-tensor mean at the start of task 2.",
    )
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument(
        "--reg-state",
        type=Path,
        default=None,
        help="Penalty snapshot to load with --resume. Default is reg_<checkpoint stem>.msgpack beside it.",
    )
    args = parser.parse_args(argv)
    if args.reg_coef is None:
        args.reg_coef = DEFAULT_COEF[args.regularizer]
    if args.comment == "":
        args.comment = f"reg:{args.regularizer}."
    if "," in args.comment:
        raise ValueError("comment must not contain a comma")
    args.cl_method = "reg"
    args.flags = list(sys.argv[1:] if argv is None else argv)
    if args.log_dir is None:
        args.log_dir = Path("runs") / f"{args.tasks.lower()}_reg_{args.regularizer}_seed{args.seed}"
    return args


if __name__ == "__main__":
    train(parse_args())
