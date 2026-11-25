"""WAVE on CW10, CW20, CW30, CW40 or CW50 with MTCWorldMJX.

One actor for the whole sequence. Each task turns on its own hidden units
and may read frozen units from earlier tasks, scaled by beta. The critic,
the temperature and Adam start over, and so does the replay buffer. Before
that, the new mask is distilled toward a unit Gaussian on the previous
task's observations. The first 10 000 steps of every later task are actions
from a randomly chosen earlier mask.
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
from cw_sac.rollout import make_env, make_task_fns
from cw_sac.wave import (
    ActorCarry,
    WaveSAC,
    empty_pack,
    freeze_task,
    make_distill_updater,
    make_wave_collect,
    make_wave_updater,
    neuron_masks,
    prepare_task,
    trainable_fraction,
)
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


def _pack_path(log_dir: Path) -> Path:
    return log_dir / "wave_pack.npz"


def _replay_path(log_dir: Path) -> Path:
    return log_dir / "replay.npz"


def _save_pack(path: Path, pack) -> None:
    payload = {name: np.asarray(jax.device_get(value)) for name, value in pack._asdict().items()}
    np.savez(path, **payload)


def _load_pack(path: Path, pack):
    data = np.load(path)
    updates = {name: jnp.asarray(data[name]) for name in pack._fields}
    return pack._replace(**updates)


def _save_replay(path: Path, buf) -> None:
    filled = int(jax.device_get(buf["size"]))
    np.savez(
        path,
        obs=np.asarray(jax.device_get(buf["obs"][:filled])),
        action=np.asarray(jax.device_get(buf["action"][:filled])),
        next_obs=np.asarray(jax.device_get(buf["next_obs"][:filled])),
        reward=np.asarray(jax.device_get(buf["reward"][:filled])),
        done=np.asarray(jax.device_get(buf["done"][:filled])),
        size=np.int32(filled),
    )


def _load_replay(path: Path, buf) -> dict:
    data = np.load(path)
    filled = int(data["size"])
    if filled > int(buf["max_size"]):
        raise ValueError(f"{path} has {filled} rows, replay capacity is {int(buf['max_size'])}")
    return {
        **buf,
        "obs": buf["obs"].at[:filled].set(jnp.asarray(data["obs"])),
        "action": buf["action"].at[:filled].set(jnp.asarray(data["action"])),
        "next_obs": buf["next_obs"].at[:filled].set(jnp.asarray(data["next_obs"])),
        "reward": buf["reward"].at[:filled].set(jnp.asarray(data["reward"])),
        "done": buf["done"].at[:filled].set(jnp.asarray(data["done"])),
        "ptr": jnp.int32(filled % int(buf["max_size"])),
        "size": jnp.int32(filled),
    }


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

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    print("JAX devices:", jax.devices(), flush=True)
    print(
        f"{args.tasks}: {num_tasks} tasks  WAVE  "
        f"adaptive beta {args.adaptive_beta}  distill {args.distill_steps}",
        flush=True,
    )

    agent = WaveSAC(
        num_tasks,
        lr=args.lr,
        gamma=args.gamma,
        polyak=args.polyak,
        target_std=args.target_std,
    )
    rng = jax.random.PRNGKey(args.seed)
    rng, init_rng = jax.random.split(rng)
    params, targets, opt_state = agent.init(init_rng)
    pack = empty_pack(neuron_masks(tasks))
    buf = replay.empty(args.replay_size, OBS_BODY + num_tasks)
    if args.resume is not None:
        print(f"loading {args.resume}", flush=True)
        params, targets, _packnet = _load_params(args.resume, params, targets, None)
        pack_file = _pack_path(log_dir)
        if not pack_file.exists():
            raise FileNotFoundError(f"--resume needs {pack_file}")
        pack = _load_pack(pack_file, pack)
        replay_file = _replay_path(log_dir)
        if args.distill_steps and not replay_file.exists():
            raise FileNotFoundError(f"--resume needs {replay_file}")
        if replay_file.exists():
            buf = _load_replay(replay_file, buf)
        opt_state = agent.tx.init(params)
    updater = make_wave_updater(agent, args.batch_size)
    distill = make_distill_updater(agent, args.batch_size)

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
    betas: list[list[float]] = []
    if args.start_task and metrics_path.exists():
        previous = json.loads(metrics_path.read_text())
        matrix = previous.get("matrix", [])
        betas = previous.get("betas", [])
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
        "cl_method": "wave",
        "num_envs": args.num_envs,
        "steps_per_task": args.steps_per_task,
        "chunk_steps": args.chunk_steps,
        "adaptive_beta": args.adaptive_beta,
        "default_beta": args.default_beta,
        "distill_steps": args.distill_steps,
        "prev_explore": args.prev_explore,
        "matrix": matrix,
        "betas": betas,
    }
    _configure_gpu()
    curve_path = log_dir / "current_task_success.csv"
    _open_curve(curve_path, args.start_task)
    task_env_steps = _task_env_steps(args.steps_per_task, chunk_transitions)
    done_steps = args.start_task * task_env_steps
    experiment_id = _begin_experiment(args, log_dir, done_steps)

    for task_idx, name in enumerate(tasks):
        if task_idx < args.start_task:
            continue
        pack, beta_row = prepare_task(
            pack, task_idx, adaptive=args.adaptive_beta, default_beta=args.default_beta
        )
        print(
            f"task {task_idx} {name}: beta "
            + " ".join(f"{value:.3f}" for value in beta_row),
            flush=True,
        )
        if task_idx > 0:
            # The previous task already filled Adam. Distill must start from
            # zero moments, otherwise frozen weights still step.
            opt_state = jax.tree.map(jnp.zeros_like, opt_state)
        if task_idx > 0 and args.distill_steps:
            print(f"task {task_idx} {name}: distill {args.distill_steps}", flush=True)
            params, opt_state, rng, distill_loss = distill(
                params,
                opt_state,
                buf,
                rng,
                jnp.int32(args.distill_steps),
                jnp.int32(task_idx),
                pack,
            )
            print(f"task {task_idx} {name}: distill loss {_block_scalar(distill_loss):.4f}", flush=True)
        if task_idx > 0:
            rng, reset_rng = jax.random.split(rng)
            params, targets, opt_state = agent.reinit_non_actor(params, reset_rng)
        buf = replay.reset(buf)

        print(f"loading {name}", flush=True)
        env = make_env(name, args.num_envs)
        initial_state, stock_collect, _evaluate = make_task_fns(
            agent, env, task_idx, args.num_envs, args.num_envs
        )
        collect = (
            make_wave_collect(agent, env, args.num_envs, task_idx)
            if task_idx > 0 and args.prev_explore
            else stock_collect
        )
        eval_env = make_env(name, args.eval_episodes)
        _, _, current_eval = make_task_fns(
            agent, eval_env, task_idx, args.eval_episodes, args.eval_episodes
        )
        print(f"task {task_idx} {name}: reset", flush=True)
        rng, reset_rng = jax.random.split(rng)
        state, ep_ret, ep_succ = initial_state(reset_rng)
        learned = 0
        last_log = 0
        wall = time.perf_counter()
        logged_steps = 0
        start_steps = args.start_steps

        while learned < args.steps_per_task:
            carry = ActorCarry(params.actor, pack)
            state, rng, ep_ret, ep_succ, transitions, sums = collect(
                state,
                rng,
                carry,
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
            metrics = None
            if n_updates:
                params, targets, opt_state, rng, metrics = updater(
                    params, targets, opt_state, buf, rng, jnp.int32(n_updates), pack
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
                        f"  q1 {_block_scalar(metrics['q1_loss']):.3f}"
                    )
                rng, eval_rng = jax.random.split(rng)
                test_success = _block_scalar(
                    current_eval(ActorCarry(params.actor, pack), eval_rng, False)[0]
                )
                _append_curve(
                    curve_path, done_steps + learned, learned, task_idx, name, test_success
                )
                message += f"  test_success {test_success:.3f}"
                print(message, flush=True)
                last_log = learned
                logged_steps = learned
                wall = time.perf_counter()

        done_steps += learned
        pack = freeze_task(pack, task_idx)
        print(
            f"task {task_idx} {name}: trainable weights {trainable_fraction(pack):.3f}",
            flush=True,
        )
        del state, ep_ret, ep_succ, transitions, sums, collect, stock_collect, initial_state, _evaluate, env
        del current_eval, eval_env
        _release_gpu({})
        _save_replay(_replay_path(log_dir), buf)
        _save_pack(_pack_path(log_dir), pack)

        print(f"task {task_idx} {name}: eval", flush=True)
        row = []
        carry = ActorCarry(params.actor, pack)
        for eval_idx, eval_name in enumerate(tasks):
            evaluate = eval_fn(eval_name, eval_idx)
            rng, eval_rng = jax.random.split(rng)
            success, _mean_return = evaluate(carry, eval_rng, False)
            row.append(_block_scalar(success))
            print(f"  {eval_idx} {eval_name} success {row[-1]:.3f}", flush=True)
        eval_fns.clear()
        _release_gpu(eval_envs)
        matrix.append(row)
        betas.append(beta_row)
        history["matrix"] = matrix
        history["betas"] = betas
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
    parser = argparse.ArgumentParser(description="WAVE on CW10–CW50 / MTCWorldMJX")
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
    parser.add_argument("--distill-steps", type=_sci2int, default=20_000)
    parser.add_argument("--default-beta", type=float, default=0.3)
    parser.add_argument("--no-adaptive-beta", action="store_false", dest="adaptive_beta")
    parser.add_argument("--no-prev-explore", action="store_false", dest="prev_explore")
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--comment", default="")
    parser.add_argument("--start-task", type=int, default=0)
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args(argv)
    args.flags = list(sys.argv[1:] if argv is None else argv)
    args.cl_method = "wave"
    if args.log_dir is None:
        args.log_dir = Path("runs") / f"{args.tasks.lower()}_wave"
    return args


if __name__ == "__main__":
    train(parse_args())
