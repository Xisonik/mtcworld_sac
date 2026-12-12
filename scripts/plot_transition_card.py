"""Plots for the coefficient-transition and flat-importance cards.

Missing runs are skipped. Zero is drawn left of the log axis, not on it.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT_TRANSITION = RUNS / "live" / "c-66f50bcd"
OUT_FLAT = RUNS / "live" / "c-b4278bac"
METHODS = ("si", "mas", "ewc")
NAMES = {
    "si": "синаптический интеллект",
    "mas": "накопленная чувствительность",
    "ewc": "эластичное закрепление",
}
KNOWN = {
    "si": (0.0, 0.001, 0.003, 0.005, 0.01, 0.1, 1.0),
    "mas": (0.0, 0.03, 0.1, 0.4, 1.6, 6.0, 8.0, 10.0, 100.0, 1000.0, 10000.0),
    "ewc": (0.0, 10.0, 30.0, 100.0, 1000.0, 10000.0),
}


def coef_token(value: float) -> str:
    return format(float(value), "g")


def matrix_cell(path: Path):
    metrics = json.loads(path.read_text(encoding="utf-8"))
    row = metrics["matrix"][-1]
    return float(row[0]), float(row[1])


def task0_hammer(method: str, seed: int) -> float | None:
    path = RUNS / f"cw10_penalty_{method}_seed{seed}_task0" / "metrics.json"
    if not path.is_file():
        return None
    row = json.loads(path.read_text(encoding="utf-8"))["matrix"][-1]
    return float(row[0])


def continuation(method: str, seed: int, coef: float, flat: bool = False):
    token = coef_token(coef)
    name = f"cw10_penalty_{method}_seed{seed}_coef{token}"
    if flat:
        name += "_flat"
    path = RUNS / name / "metrics.json"
    if not path.is_file():
        return None
    return matrix_cell(path)


def series(method: str, flat: bool = False):
    points = []
    for coef in KNOWN[method]:
        pushes, hammers, forgets = [], [], []
        for seed in (0, 1, 2):
            got = continuation(method, seed, coef, flat=flat)
            if got is None:
                continue
            hammer_after, push = got
            pushes.append(push)
            base = task0_hammer(method, seed)
            if base is not None and base >= 0.5:
                forgets.append(base - hammer_after)
                hammers.append(hammer_after)
        if pushes:
            points.append((coef, pushes, forgets))
    return points


def draw_metric(path: Path, ylabel: str, which: str) -> bool:
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), sharey=True)
    any_row = False
    for ax, method in zip(axes, METHODS):
        points = series(method)
        xs, means, seeds = [], [], []
        for coef, pushes, forgets in points:
            values = pushes if which == "push" else forgets
            if not values:
                continue
            any_row = True
            xs.append(coef)
            means.append(float(np.mean(values)))
            seeds.append(values)
        positive = [(x, m, s) for x, m, s in zip(xs, means, seeds) if x > 0]
        zeros = [(x, m, s) for x, m, s in zip(xs, means, seeds) if x == 0]
        if positive:
            order = np.argsort([item[0] for item in positive])
            px = [positive[i][0] for i in order]
            pm = [positive[i][1] for i in order]
            ax.plot(px, pm, color="C0", marker="o", label="среднее")
            for x, _mean, values in (positive[i] for i in order):
                ax.scatter([x] * len(values), values, color="C0", alpha=0.35, s=18)
        if zeros and positive:
            x0 = min(item[0] for item in positive) / 4
            ax.scatter([x0], [zeros[0][1]], marker="D", color="C1", label="множитель 0", zorder=3)
        ax.axhline(0.50 if which == "push" else 0.30, color="0.4", lw=0.8, ls="--")
        if which == "push":
            ax.axhline(0.15, color="0.6", lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.set_title(NAMES[method])
        ax.set_xlabel("множитель")
        ax.set_ylim(-0.05, 1.05 if which == "push" else 1.2)
        ax.grid(True, which="both", alpha=0.25)
    axes[0].set_ylabel(ylabel)
    if not any_row:
        plt.close(fig)
        return False
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return True


def draw_flat(path: Path) -> bool:
    nominal = series("si")
    flat = series("si", flat=True)
    nom = next((item for item in nominal if abs(item[0] - 0.01) < 1e-12), None)
    if nom is None and not flat:
        return False
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    if nom is not None:
        ax.scatter([0] * len(nom[1]), nom[1], label="обычная важность")
    if flat:
        values = flat[0][1] if flat else []
        # series() walks KNOWN, so pick coef 0.01 explicitly
        hit = next((item for item in flat if abs(item[0] - 0.01) < 1e-12), None)
        if hit is not None:
            ax.scatter([1] * len(hit[1]), hit[1], label="ровная важность")
    ax.set_xticks([0, 1], ["обычная", "ровная"])
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("успех толкания")
    ax.set_title("синаптический интеллект, множитель 0,01")
    ax.legend(frameon=False)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return True


def main() -> None:
    wrote = []
    if draw_metric(OUT_TRANSITION / "success_vs_coef.png", "успех толкания", "push"):
        wrote.append(OUT_TRANSITION / "success_vs_coef.png")
    if draw_metric(OUT_TRANSITION / "forgetting_vs_coef.png", "забывание молотка", "forget"):
        wrote.append(OUT_TRANSITION / "forgetting_vs_coef.png")
    if draw_flat(OUT_FLAT / "success_flat_vs_nominal.png"):
        wrote.append(OUT_FLAT / "success_flat_vs_nominal.png")
    for path in wrote:
        print(path)


if __name__ == "__main__":
    main()
