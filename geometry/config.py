"""Experiment configuration.

The JSON file is the record of choices that are not forced by the SAC actor:
which tasks and seeds, the training budget, checkpoint spacing, probe sizes,
and which extra analyses run. Unknown keys are rejected so a typo cannot
silently change the experiment.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ExperimentConfig:
    name: str
    tasks: list[str]
    seeds: list[int]
    steps: int = 1_000_000
    num_envs: int = 128
    chunk_steps: int = 50
    start_steps: int = 10_000
    update_after: int = 1_000
    update_every: int = 50
    batch_size: int = 128
    replay_size: int = 1_000_000
    lr: float = 1e-3
    gamma: float = 0.99
    polyak: float = 0.995
    target_std: float = 0.089
    eval_episodes: int = 10
    stop_at_success: float | None = 1.0
    log_every: int = 20_000
    checkpoint_every: int = 100_000
    save_critic: bool = True
    root: str = "runs/geometry"
    probe_episodes: int = 10
    probe_stride: int = 10
    probe_num_envs: int = 8
    probe_seed: int = 10_000
    ood_resets: int = 64
    ood_steps: int = 10
    ood_expand: float = 0.25
    cross_task_per_task: int = 256
    weight_matching_iters: int = 100
    weight_matching_restarts: int = 3
    svcca_pairs_per_split: int = 8
    svcca_variance: float = 0.99
    bootstrap_samples: int = 400
    success_threshold: float = 0.8
    match_every_checkpoint: bool = False
    families: list[dict] = field(default_factory=list)

    @staticmethod
    def load(path: Path | str) -> "ExperimentConfig":
        raw = json.loads(Path(path).read_text())
        if not isinstance(raw, dict):
            raise ValueError(f"{path} must contain a JSON object")
        known = set(ExperimentConfig.__dataclass_fields__)
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ValueError(f"unknown config keys in {path}: {unknown}")
        cfg = ExperimentConfig(**raw)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if not self.name or "/" in self.name:
            raise ValueError("name must be a single path segment")
        if not self.tasks:
            raise ValueError("tasks is empty")
        if len(set(self.tasks)) != len(self.tasks):
            raise ValueError("tasks contains a duplicate")
        if not self.seeds:
            raise ValueError("seeds is empty")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds contains a duplicate")
        if self.steps < 1:
            raise ValueError("steps must be positive")
        if self.chunk_steps < 1 or 200 % self.chunk_steps != 0:
            raise ValueError("chunk_steps must be a positive divisor of the horizon 200")
        if self.batch_size > self.replay_size:
            raise ValueError("batch_size cannot exceed replay_size")
        if self.chunk_steps * self.num_envs > self.replay_size:
            raise ValueError("chunk_steps * num_envs cannot exceed replay_size")
        if self.checkpoint_every < 1 or self.log_every < 1:
            raise ValueError("checkpoint_every and log_every must be positive")
        if self.probe_episodes < 2:
            raise ValueError("probe_episodes must be at least 2 so align and eval splits both exist")
        if self.probe_stride < 1:
            raise ValueError("probe_stride must be positive")
        if not 0.0 < self.svcca_variance <= 1.0:
            raise ValueError("svcca_variance must be in (0, 1]")
        if self.success_threshold < 0.0 or self.success_threshold > 1.0:
            raise ValueError("success_threshold must be in [0, 1]")
        if self.stop_at_success is not None and not 0.0 < self.stop_at_success <= 1.0:
            raise ValueError("stop_at_success must be in (0, 1], or null to run the full budget")
        if self.ood_expand < 0.0:
            raise ValueError("ood_expand must be non-negative")

    def fingerprint_payload(self, task: str, seed: int) -> dict:
        """Fields that define one training run. Probe and plot settings are excluded."""
        return {
            "task": task,
            "seed": seed,
            "steps": self.steps,
            "num_envs": self.num_envs,
            "chunk_steps": self.chunk_steps,
            "start_steps": self.start_steps,
            "update_after": self.update_after,
            "update_every": self.update_every,
            "batch_size": self.batch_size,
            "replay_size": self.replay_size,
            "lr": self.lr,
            "gamma": self.gamma,
            "polyak": self.polyak,
            "target_std": self.target_std,
            "eval_episodes": self.eval_episodes,
            "stop_at_success": self.stop_at_success,
            "num_heads": 1,
        }
