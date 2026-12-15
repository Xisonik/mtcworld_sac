#!/usr/bin/env python3
"""Coarse-to-fine lambda search for three continual penalties.

First three CW10 tasks, 600k environment steps each, leave a task when its
test success reaches 0.8. Seed 0. Methods: synaptic intelligence, MAS, EWC.

Stage 1 measures 0.0005, 0.05, 1 and 10. Two later stages measure the still
unmeasured neighbors of the current best on the full grid. A lambda already
saved with three matrix rows is not trained again.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

REPO = Path(__file__).resolve().parents[1]
PYTHON = Path("/home/xiso/miniconda3/envs/mujoco_env/bin/python")
LOCK = REPO / "queues" / ".run_queue.lock"
MOSCOW = ZoneInfo("Europe/Moscow")

METHODS = ("si", "mas", "ewc")
KNOWN = METHODS + (
    "l2",
    "vcl",
    "online-ewc",
    "l2-init",
    "weight-decay",
    "bc",
    "policy-kl",
    "value-clone",
    "feature-distill",
    "feature-replay",
    "parseval",
    "dyn-isometry",
    "policy-churn",
    "value-churn",
)
GRID = (
    "0.0001",
    "0.0005",
    "0.001",
    "0.005",
    "0.01",
    "0.05",
    "0.1",
    "0.5",
    "1",
    "5",
    "10",
)
COARSE = ("0.0005", "0.05", "1", "10")
REFINEMENTS = 2
CLOSE = 0.05
MAX_RUNS = 10
TASKS = 3


def now() -> str:
    return datetime.now(MOSCOW).isoformat(timespec="seconds")


def stamp() -> str:
    return datetime.now(MOSCOW).strftime("%Y%m%d_%H%M%S")


def token(coef: str) -> str:
    return coef.replace(".", "p")


def log_dir(method: str, coef: str) -> Path:
    return Path("runs") / f"cw10_lambda_{method}_seed0_{token(coef)}"


def say(log, text: str) -> None:
    line = text if text.endswith("\n") else text + "\n"
    sys.stdout.write(line)
    sys.stdout.flush()
    log.write(line)
    log.flush()


def acquire_lock() -> None:
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    if LOCK.exists():
        text = LOCK.read_text().strip()
        pid = int(text) if text.isdigit() else None
        if pid is not None and Path(f"/proc/{pid}").exists():
            raise SystemExit(f"another queue is already running, pid {pid}")
    LOCK.write_text(str(os.getpid()))


def release_lock() -> None:
    if LOCK.exists() and LOCK.read_text().strip() == str(os.getpid()):
        LOCK.unlink()


def child_env() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("JAX_PLATFORMS", None)
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    env.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
    return env


def read_metrics(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError:
        return None
    matrix = data.get("matrix") or []
    if len(matrix) != TASKS or any(len(row) != TASKS for row in matrix):
        return None
    scores = data.get("scores") or {}
    performance = scores.get("average_performance")
    if performance is None:
        performance = sum(matrix[-1]) / len(matrix[-1])
    return {
        "average_performance": round(float(performance), 4),
        "forgetting": scores.get("forgetting"),
        "final_success": [round(float(value), 4) for value in matrix[-1]],
        "end_of_training": [
            round(float(value), 4) for value in scores.get("end_of_training_success", [])
        ],
        "task_stops": data.get("task_stops") or [],
    }


def best_coef(scores: dict[str, float]) -> str | None:
    usable = {coef: value for coef, value in scores.items() if value is not None}
    if not usable:
        return None
    return max(usable, key=lambda coef: (usable[coef], float(coef)))


def operating_coef(scores: dict[str, float]) -> str | None:
    """Strongest lambda that stays within CLOSE of the best score."""
    center = best_coef(scores)
    if center is None:
        return None
    best = scores[center]
    near = [coef for coef, value in scores.items() if value is not None and best - value <= CLOSE]
    return max(near, key=float)


def neighbors(coef: str) -> list[str]:
    index = GRID.index(coef)
    found = []
    if index > 0:
        found.append(GRID[index - 1])
    if index + 1 < len(GRID):
        found.append(GRID[index + 1])
    return found


def winning_segment(scores: dict[str, float], coarse: tuple[str, ...]) -> tuple[str, str] | None:
    """Interval from the best coarse lambda to the better adjacent one."""
    ordered = tuple(sorted(coarse, key=float))
    usable = {coef: scores[coef] for coef in ordered if scores.get(coef) is not None}
    if len(usable) < 2:
        return None
    best = max(usable, key=lambda coef: (usable[coef], float(coef)))
    index = ordered.index(best)
    adjacent = []
    if index > 0 and ordered[index - 1] in usable:
        adjacent.append(ordered[index - 1])
    if index + 1 < len(ordered) and ordered[index + 1] in usable:
        adjacent.append(ordered[index + 1])
    if not adjacent:
        return None
    other = max(adjacent, key=lambda coef: (usable[coef], float(coef)))
    return tuple(sorted((best, other), key=float))


def between_points(lo: str, hi: str, count: int, taken: set[str]) -> list[str]:
    """Two probes inside (lo, hi), on the grid when a grid point is close."""
    left, right = sorted((float(lo), float(hi)))
    log_left, log_right = math.log10(left), math.log10(right)
    chosen: list[str] = []
    for step in range(1, count + 1):
        target = 10 ** (log_left + (log_right - log_left) * step / (count + 1))
        inside = [
            item
            for item in GRID
            if left < float(item) < right and item not in taken and item not in chosen
        ]
        pick = None
        if inside:
            nearest = min(inside, key=lambda item: abs(math.log10(float(item)) - math.log10(target)))
            if abs(math.log10(float(nearest)) - math.log10(target)) <= math.log10(2):
                pick = nearest
        if pick is None:
            pick = f"{target:.1g}"
            if not (left < float(pick) < right) or pick in taken or pick in chosen:
                pick = f"{target:.2g}"
        if pick in taken or pick in chosen or not (left < float(pick) < right):
            continue
        chosen.append(pick)
    return chosen


def refinement(scores: dict[str, float], pass_index: int) -> list[str]:
    center = best_coef(scores)
    if center is None:
        return []
    best = scores[center]
    if pass_index == 1:
        centers = [
            coef
            for coef, value in scores.items()
            if value is not None and best - value <= CLOSE
        ]
    else:
        centers = [center]
    todo = []
    for coef in centers:
        for other in neighbors(coef):
            if other not in scores and other not in todo:
                todo.append(other)
    return todo


def train_one(method: str, coef: str, log) -> dict:
    directory = log_dir(method, coef)
    metrics_path = REPO / directory / "metrics.json"
    saved = read_metrics(metrics_path)
    if saved is not None:
        say(log, f"уже есть {method} λ={coef}  P={saved['average_performance']:.3f}")
        return {"coef": coef, "skipped": True, "exit_code": 0, **saved}

    comment = f"lambda-{method}-{token(coef)}"
    argv = [
        str(PYTHON),
        "-u",
        "train_reg.py",
        "--tasks",
        "CW10",
        "--num-tasks",
        str(TASKS),
        "--regularizer",
        method,
        "--seed",
        "0",
        "--reg-coef",
        coef,
        "--steps-per-task",
        "600000",
        "--success-stop",
        "0.8",
        "--solve-steps",
        "0",
        "--eval-episodes",
        "20",
        "--log-every",
        "20000",
        "--log-dir",
        str(directory),
        "--comment",
        comment,
    ]
    say(log, f"\n===== {now()}  {method} λ={coef} =====")
    say(log, "$ " + " ".join(argv))
    started = time.monotonic()
    process = subprocess.Popen(
        argv,
        cwd=REPO,
        env=child_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        log.write(line)
        log.flush()
    code = process.wait()
    seconds = round(time.monotonic() - started, 1)
    saved = read_metrics(metrics_path)
    say(log, f"===== exit {code}  {seconds}s  {method} λ={coef} =====")
    row = {
        "coef": coef,
        "skipped": False,
        "exit_code": code,
        "seconds": seconds,
        "log_dir": str(directory),
    }
    if saved is None:
        row["average_performance"] = None
        say(log, f"нет матрицы из {TASKS} задач")
        return row
    row.update(saved)
    say(log, f"P {saved['average_performance']:.3f}  финал {saved['final_success']}")
    return row


def dump(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def summarize_method(log, method: str, rows: list[dict]) -> None:
    scores = {
        row["coef"]: row.get("average_performance")
        for row in rows
        if row.get("average_performance") is not None
    }
    say(log, f"\n{method}")
    for coef in sorted(scores, key=float):
        row = next(item for item in rows if item["coef"] == coef)
        final = " ".join(f"{value:.2f}" for value in row.get("final_success") or [])
        say(log, f"  λ={coef:<7}  P={scores[coef]:.3f}  финал {final}")
    chosen = operating_coef(scores)
    peak = best_coef(scores)
    if chosen is None:
        say(log, "  около оптимума нет: ни один прогон не дал матрицу")
        return
    say(
        log,
        f"  лучший средний успех λ={peak} P={scores[peak]:.3f}; "
        f"самый сильный в пределах {CLOSE:.2f}: λ={chosen} P={scores[chosen]:.3f}",
    )


def search_method(
    method: str,
    log,
    summary_path: Path,
    payload: dict,
    coarse: tuple[str, ...],
    refinements: int,
    max_runs: int,
    between: int,
) -> None:
    rows: list[dict] = []
    scores: dict[str, float | None] = {}
    batches = [list(coarse)]
    for pass_index, batch in enumerate(batches):
        if len(rows) >= max_runs:
            break
        say(log, f"\n{method}  этап {pass_index + 1}: {', '.join(batch)}")
        for coef in batch:
            if len(rows) >= max_runs:
                say(log, f"достигнут предел {max_runs} прогонов на метод")
                break
            row = train_one(method, coef, log)
            rows.append(row)
            scores[coef] = row.get("average_performance")
            payload["methods"][method] = rows
            dump(summary_path, payload)
        if between and pass_index == 0:
            segment = winning_segment(
                {coef: value for coef, value in scores.items() if value is not None},
                coarse,
            )
            nxt = []
            if segment is not None:
                nxt = between_points(segment[0], segment[1], between, set(scores))
                say(log, f"{method}: участок {segment[0]} … {segment[1]}, внутри {', '.join(nxt) or '—'}")
            if not nxt:
                say(log, f"{method}: внутри участка запускать нечего")
                break
            batches.append(nxt[: max_runs - len(rows)])
            continue
        if pass_index >= refinements:
            break
        nxt = refinement(
            {coef: value for coef, value in scores.items() if value is not None},
            pass_index + 1,
        )
        if not nxt:
            say(log, f"{method}: соседей для уточнения нет")
            break
        room = max_runs - len(rows)
        batches.append(nxt[:room])
    summarize_method(log, method, rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Coarse lambda search on the first three CW10 tasks")
    parser.add_argument("--methods", default=",".join(METHODS), help="Comma-separated regularizer names")
    parser.add_argument("--coefs", default=",".join(COARSE), help="Comma-separated lambdas for the first stage")
    parser.add_argument("--refinements", type=int, default=REFINEMENTS)
    parser.add_argument("--between", type=int, default=0, help="After the coarse stage, run this many lambdas inside the winning interval")
    parser.add_argument("--max-runs", type=int, default=MAX_RUNS)
    args = parser.parse_args()
    args.methods = tuple(part.strip() for part in args.methods.split(",") if part.strip())
    args.coefs = tuple(part.strip() for part in args.coefs.split(",") if part.strip())
    unknown_coef = [name for name in args.coefs if name not in GRID]
    unknown_method = [name for name in args.methods if name not in KNOWN]
    if unknown_coef:
        raise SystemExit(f"lambda not on the grid: {', '.join(unknown_coef)}")
    if unknown_method:
        raise SystemExit(f"unknown regularizer: {', '.join(unknown_method)}")
    if not args.methods or not args.coefs:
        raise SystemExit("need at least one method and one lambda")
    if args.max_runs < 1 or args.refinements < 0 or args.between < 0:
        raise SystemExit("max-runs must be positive; refinements and between must be zero or more")
    return args


def main() -> None:
    args = parse_args()
    acquire_lock()
    name = stamp()
    log_path = REPO / "queues" / f"lambda_search_{name}.log"
    summary_path = REPO / "queues" / f"lambda_search_{name}.json"
    payload = {
        "created": now(),
        "tasks": TASKS,
        "steps_per_task": 600_000,
        "success_stop": 0.8,
        "seed": 0,
        "coarse": list(args.coefs),
        "refinements": args.refinements,
        "between": args.between,
        "max_runs": args.max_runs,
        "grid": list(GRID),
        "method_order": list(args.methods),
        "methods": {},
    }
    try:
        with log_path.open("w", encoding="utf-8") as log:
            say(log, f"поиск лямбды  {now()}")
            say(log, f"журнал {log_path}")
            say(log, f"сводка {summary_path}")
            say(
                log,
                "CW10, первые 3 задачи, 600000 шагов, стоп задачи при тестовом успехе 0.8, "
                f"сид 0. Сначала {' '.join(args.coefs)}.",
            )
            if args.between:
                say(log, f"Потом {args.between} лямбды внутри участка между лучшей и соседней.")
            for method in args.methods:
                search_method(
                    method,
                    log,
                    summary_path,
                    payload,
                    args.coefs,
                    args.refinements,
                    args.max_runs,
                    args.between,
                )
            say(log, "\n===== итог =====")
            for method in args.methods:
                summarize_method(log, method, payload["methods"].get(method, []))
            say(log, f"сводка {summary_path}")
    finally:
        release_lock()


if __name__ == "__main__":
    main()
