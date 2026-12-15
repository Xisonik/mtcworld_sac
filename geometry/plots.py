"""Figures for the geometry report. Distances use one color scale; CKA uses another."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _policies(analysis: Path) -> list[dict]:
    return json.loads((analysis / "policies.json").read_text())


def _labels(policies: list[dict]) -> list[str]:
    return [f"{item['task'].replace('-v3', '')}:{item['seed']}" for item in policies]


def _boundaries(policies: list[dict]) -> list[float]:
    lines = []
    for index in range(1, len(policies)):
        if policies[index]["task"] != policies[index - 1]["task"]:
            lines.append(index - 0.5)
    return lines


def _heatmap(path: Path, matrix: np.ndarray, policies: list[dict], title: str, vmin: float, vmax: float, cmap: str) -> None:
    labels = _labels(policies)
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.35), max(5, len(labels) * 0.35)))
    image = ax.imshow(matrix, vmin=vmin, vmax=vmax, cmap=cmap, interpolation="nearest")
    for line in _boundaries(policies):
        ax.axhline(line, color="white", linewidth=0.6)
        ax.axvline(line, color="white", linewidth=0.6)
    if len(labels) <= 24:
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=90, fontsize=7)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=7)
    ax.set_title(title)
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _task_heatmap(path: Path, matrix: np.ndarray, names: list[str], title: str, vmin: float, vmax: float, cmap: str) -> None:
    if matrix.size == 0:
        return
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, vmin=vmin, vmax=vmax, cmap=cmap, interpolation="nearest")
    shown = [name.replace("-v3", "") for name in names]
    ax.set_xticks(range(len(shown)))
    ax.set_xticklabels(shown, rotation=90, fontsize=8)
    ax.set_yticks(range(len(shown)))
    ax.set_yticklabels(shown, fontsize=8)
    ax.set_title(title)
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _mds(distance: np.ndarray) -> np.ndarray | None:
    if not np.isfinite(distance).all():
        return None
    square = distance**2
    size = square.shape[0]
    centering = np.eye(size) - np.ones((size, size)) / size
    gram = -0.5 * centering @ square @ centering
    values, vectors = np.linalg.eigh(gram)
    order = np.argsort(values)[::-1]
    values = np.clip(values[order][:2], 0, None)
    vectors = vectors[:, order][:, :2]
    return vectors * np.sqrt(values)


def write_figures(analysis: Path) -> list[str]:
    figures = analysis / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    policies = _policies(analysis)
    with np.load(analysis / "matrices.npz") as data:
        matrices = {key: data[key] for key in data.files}
    names = json.loads((analysis / "task_names.json").read_text())["tasks"]
    written = []

    def save_pair(filename: str, matrix: np.ndarray, title: str, vmin: float, vmax: float, cmap: str) -> None:
        _heatmap(figures / filename, matrix, policies, title, vmin, vmax, cmap)
        written.append(f"figures/{filename}")

    finite_l2 = matrices["l2_before"][np.isfinite(matrices["l2_before"])]
    l2_max = float(np.quantile(finite_l2, 0.98)) if finite_l2.size else 1.0
    save_pair("heatmap_l2_before.png", matrices["l2_before"], "Normalized L2 before alignment", 0.0, l2_max, "magma")
    save_pair("heatmap_l2_after.png", matrices["l2_after"], "Normalized L2 after weight matching", 0.0, l2_max, "magma")
    save_pair("heatmap_sym_kl.png", matrices["sym_kl"], "Symmetrized KL on the shared probe", 0.0, float(np.nanmax(matrices["sym_kl"]) or 1.0), "viridis")
    save_pair(
        "heatmap_action_l2.png",
        matrices["deterministic_action_l2"],
        "L2 of tanh(mu) on the shared probe",
        0.0,
        float(np.nanmax(matrices["deterministic_action_l2"]) or 1.0),
        "viridis",
    )
    layer_names = ["ln_tanh", "leaky_1", "leaky_2", "leaky_3"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), layout="constrained")
    for ax, name in zip(axes.ravel(), layer_names):
        image = ax.imshow(matrices[f"cka_{name}"], vmin=0.0, vmax=1.0, cmap="cividis", interpolation="nearest")
        ax.set_title(f"Linear CKA {name}")
        for line in _boundaries(policies):
            ax.axhline(line, color="white", linewidth=0.5)
            ax.axvline(line, color="white", linewidth=0.5)
    fig.colorbar(image, ax=axes, fraction=0.03)
    fig.savefig(figures / "heatmap_cka.png", dpi=140)
    plt.close(fig)
    written.append("figures/heatmap_cka.png")

    _task_heatmap(figures / "task_l2_after.png", matrices["task_l2_after"], names, "Mean aligned L2 between tasks", 0.0, l2_max, "magma")
    _task_heatmap(figures / "task_cka.png", matrices["task_cka"], names, "Mean linear CKA between tasks", 0.0, 1.0, "cividis")
    _task_heatmap(figures / "task_sym_kl.png", matrices["task_sym_kl"], names, "Mean symmetrized KL between tasks", 0.0, float(np.nanmax(matrices["task_sym_kl"]) or 1.0), "viridis")
    written.extend(["figures/task_l2_after.png", "figures/task_cka.png", "figures/task_sym_kl.png"])

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    panels = (
        (matrices["l2_after"], "Aligned L2"),
        (matrices["cka_mean"], "Mean linear CKA"),
        (matrices["sym_kl"], "Symmetrized KL"),
    )
    tasks = [item["task"] for item in policies]
    for ax, (matrix, title) in zip(axes, panels):
        within = [matrix[i, j] for i in range(len(tasks)) for j in range(i + 1, len(tasks)) if tasks[i] == tasks[j] and np.isfinite(matrix[i, j])]
        between = [matrix[i, j] for i in range(len(tasks)) for j in range(i + 1, len(tasks)) if tasks[i] != tasks[j] and np.isfinite(matrix[i, j])]
        if within:
            ax.hist(within, bins=20, alpha=0.7, label="same task", color="#0072B2")
        if between:
            ax.hist(between, bins=20, alpha=0.7, label="different tasks", color="#E69F00")
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "hist_within_between.png", dpi=140)
    plt.close(fig)
    written.append("figures/hist_within_between.png")

    embedding = _mds(matrices["l2_after"])
    if embedding is not None:
        fig, ax = plt.subplots(figsize=(6, 5))
        unique = list(dict.fromkeys(tasks))
        colors = plt.cm.tab10(np.linspace(0, 1, max(len(unique), 1)))
        for color, task in zip(colors, unique):
            mask = np.array([name == task for name in tasks])
            ax.scatter(embedding[mask, 0], embedding[mask, 1], label=task.replace("-v3", ""), color=color, s=28)
        ax.set_title("MDS of aligned weight distance")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(figures / "mds_aligned.png", dpi=140)
        plt.close(fig)
        written.append("figures/mds_aligned.png")

    pca_path = analysis / "pca_xy.npy"
    if pca_path.exists():
        scores = np.load(pca_path)
        fig, ax = plt.subplots(figsize=(6, 5))
        unique = list(dict.fromkeys(tasks))
        colors = plt.cm.tab10(np.linspace(0, 1, max(len(unique), 1)))
        for color, task in zip(colors, unique):
            mask = np.array([name == task for name in tasks])
            ax.scatter(scores[mask, 0], scores[mask, 1], label=task.replace("-v3", ""), color=color, s=28)
        ax.set_title("PCA after alignment to the first actor")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(figures / "pca_aligned.png", dpi=140)
        plt.close(fig)
        written.append("figures/pca_aligned.png")

    trajectory_path = analysis / "trajectory.json"
    if trajectory_path.exists():
        trajectory = json.loads(trajectory_path.read_text())
        steps = trajectory.get("steps", [])
        fig, ax = plt.subplots(figsize=(7, 4))
        for name in layer_names:
            series = trajectory.get("cka_within", {}).get(name, [])
            if series and len(series) == len(steps):
                ax.plot(steps, [np.nan if value is None else value for value in series], label=f"within {name}")
        between = trajectory.get("cka_between", {}).get("leaky_3", [])
        if between and len(between) == len(steps):
            ax.plot(steps, [np.nan if value is None else value for value in between], label="between leaky_3", linestyle="--", color="black")
        ax.set_xlabel("env steps")
        ax.set_ylabel("linear CKA")
        ax.set_title("CKA on the fixed cross-task probe")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(figures / "trajectory_cka.png", dpi=140)
        plt.close(fig)
        written.append("figures/trajectory_cka.png")

        fig, ax = plt.subplots(figsize=(7, 4))
        for item in trajectory.get("to_init", []):
            series = item["series"]
            if not series:
                continue
            ax.plot(
                [row["env_steps"] for row in series],
                [row["l2_after"] for row in series],
                label=f"{item['task'].replace('-v3', '')}:{item['seed']}",
            )
        ax.set_xlabel("env steps")
        ax.set_ylabel("aligned L2 to initialization")
        ax.set_title("Distance from the seed's own initialization")
        if len(trajectory.get("to_init", [])) <= 12:
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(figures / "trajectory_to_init.png", dpi=140)
        plt.close(fig)
        written.append("figures/trajectory_to_init.png")
    return written
