#!/usr/bin/env python3
"""Run one MTCWorld queue to the end, then print the comparison table.

The queue is a JSON file. Each entry is one process. The next process starts
only after the previous one exits. A failed command is recorded and the queue
continues. One queue may run at a time.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

REPO = Path(__file__).resolve().parents[1]
SHOW = Path("/home/xiso/.cursor/skills/show-mtcworld-metrics/scripts/show_metrics.py")
LOCK = REPO / "queues" / ".run_queue.lock"
ALGORITHMS = {"finetune", "packnet", "rnd", "clonex", "recall", "wave", "reg"}
SEQUENCES = {"CW10", "CW20", "CW30", "CW40", "CW50"}
MOSCOW = ZoneInfo("Europe/Moscow")


def now() -> str:
    return datetime.now(MOSCOW).isoformat(timespec="seconds")


def load_queue(path: Path) -> list[dict]:
    payload = json.loads(path.read_text())
    runs = payload["runs"] if isinstance(payload, dict) else payload
    if not isinstance(runs, list) or not runs:
        raise SystemExit(f"{path} has no runs")
    for index, run in enumerate(runs, start=1):
        if not isinstance(run, dict):
            raise SystemExit(f"run {index} is not an object")
        argv = run.get("argv")
        if not isinstance(argv, list) or not argv or not all(isinstance(item, str) for item in argv):
            raise SystemExit(f"run {index} needs an argv list of strings")
        if "name" not in run or not isinstance(run["name"], str):
            raise SystemExit(f"run {index} needs a name")
        algorithm = run.get("algorithm")
        if algorithm is not None and algorithm not in ALGORITHMS:
            raise SystemExit(f"run {index} has an unknown algorithm {algorithm}")
        tasks = run.get("tasks")
        if tasks is not None and tasks not in SEQUENCES:
            raise SystemExit(f"run {index} has an unknown sequence {tasks}")
        if "seed" in run and not isinstance(run["seed"], int):
            raise SystemExit(f"run {index} seed must be an integer")
        comment = run.get("comment") or ""
        if "," in comment:
            raise SystemExit(f"run {index} comment must not contain a comma")
    return runs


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


def publish(text: str) -> None:
    (REPO / "queues" / "status.txt").write_text(text + "\n")


def run_one(run: dict, log, env: dict[str, str], index: int, total: int) -> dict:
    argv = [sys.executable, *run["argv"]]
    env = dict(env)
    env["MTW_QUEUE_INDEX"] = str(index)
    env["MTW_QUEUE_TOTAL"] = str(total)
    publish(f"{index}/{total}  {run['name']}  |  старт")
    started = now()
    stamp = time.monotonic()
    banner = f"\n===== {started}  {run['name']} =====\n$ {' '.join(argv)}\n"
    sys.stdout.write(banner)
    sys.stdout.flush()
    log.write(banner)
    log.flush()
    process = subprocess.Popen(
        argv,
        cwd=REPO,
        env=env,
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
    seconds = round(time.monotonic() - stamp, 1)
    footer = f"===== exit {code}  {seconds}s  {run['name']} =====\n"
    sys.stdout.write(footer)
    sys.stdout.flush()
    log.write(footer)
    log.flush()
    return {
        "name": run["name"],
        "algorithm": run.get("algorithm"),
        "tasks": run.get("tasks"),
        "seed": run.get("seed"),
        "comment": run.get("comment") or "",
        "exit_code": code,
        "started": started,
        "finished": now(),
        "seconds": seconds,
    }


def compare(runs: list[dict]) -> None:
    selected = [run for run in runs if run.get("algorithm") and run.get("tasks") and run.get("seed") is not None]
    if not selected or not SHOW.is_file():
        print("сравнивать нечего")
        return
    command = [sys.executable, str(SHOW), "compare"]
    for run in selected:
        fields = [
            f"algorithm={run['algorithm']}",
            f"tasks={run['tasks']}",
            f"seed={run['seed']}",
        ]
        if run.get("comment"):
            fields.append(f"comment={run['comment']}")
        command.extend(["--run", ",".join(fields)])
    print("\n===== сравнение =====")
    subprocess.run(command, cwd=REPO, check=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Прогнать JSON-очередь экспериментов по одной команде")
    parser.add_argument("queue", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="Напечатать команды и выйти")
    args = parser.parse_args()
    path = args.queue.resolve()
    runs = load_queue(path)
    if args.dry_run:
        for run in runs:
            print(f"{run['name']}: {sys.executable} {' '.join(run['argv'])}")
        return

    acquire_lock()
    results: list[dict] = []
    result_path = path.with_suffix(".result.json")
    log_path = path.with_suffix(".log")
    try:
        with log_path.open("w", encoding="utf-8") as log:
            env = child_env()
            for index, run in enumerate(runs, start=1):
                results.append(run_one(run, log, env, index, len(runs)))
                result_path.write_text(
                    json.dumps({"queue": str(path), "results": results}, indent=2, ensure_ascii=False) + "\n"
                )
            log.write("\n===== сравнение =====\n")
            log.flush()
        compare(runs)
    finally:
        release_lock()

    failed = [item["name"] for item in results if item["exit_code"] != 0]
    print(f"журнал: {log_path}")
    print(f"итог: {result_path}")
    if failed:
        print("с ошибкой: " + ", ".join(failed))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
