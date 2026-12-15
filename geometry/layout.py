"""On-disk layout for one geometry experiment.

A finished seed is skipped. An unfinished seed is continued from the last
training-state snapshot. The snapshot is authoritative; ``progress.json`` is
only a human-readable copy.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from geometry.config import ExperimentConfig


def experiment_dir(cfg: ExperimentConfig) -> Path:
    return Path(cfg.root) / cfg.name


def policy_dir(cfg: ExperimentConfig, task: str, seed: int) -> Path:
    return experiment_dir(cfg) / "policies" / task / f"seed_{seed}"


def probe_dir(cfg: ExperimentConfig) -> Path:
    return experiment_dir(cfg) / "probes"


def analysis_dir(cfg: ExperimentConfig) -> Path:
    return experiment_dir(cfg) / "analysis"


def actor_step_path(run_dir: Path, env_steps: int) -> Path:
    return run_dir / f"actor_step_{env_steps:09d}.msgpack"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def meta_path(run_dir: Path) -> Path:
    return run_dir / "meta.json"


def is_complete(run_dir: Path) -> bool:
    meta_file = meta_path(run_dir)
    final = run_dir / "actor_final.msgpack"
    if not meta_file.exists() or not final.exists():
        return False
    meta = read_json(meta_file)
    return meta.get("status") == "complete"


def actor_checkpoints(run_dir: Path) -> list[tuple[int, Path]]:
    """``(env_steps, path)`` sorted by step. The final alias is not included."""
    found = []
    for path in run_dir.glob("actor_step_*.msgpack"):
        step = int(path.stem.split("_")[-1])
        found.append((step, path))
    return sorted(found)


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True
