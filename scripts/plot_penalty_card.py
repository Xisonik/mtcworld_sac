"""Live plots for the second-task penalty card. Skips series that have no rows."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = RUNS / "live" / "c-7c7fa797"
METHODS = ("si", "mas", "ewc")
METHOD_NAME = {
    "si": "синаптический интеллект",
    "mas": "накопленная чувствительность",
    "ewc": "эластичное закрепление",
}
COEFS = {
    "si": (0.0, 0.001, 0.01, 0.1, 1.0),
    "mas": (0.0, 10.0, 100.0, 1000.0, 10000.0),
    "ewc": (0.0, 10.0, 100.0, 1000.0, 10000.0),
}
SEEDS = (0, 1, 2)


def _coef_token(coef: float) -> str:
    return f"{coef:g}"


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _curve(method: str, seed: int, coef: float) -> list[tuple[float, float]]:
    folder = RUNS / f"cw10_penalty_{method}_seed{seed}_coef{_coef_token(coef)}"
    rows = []
    for row in _read_csv(folder / "current_task_success.csv"):
        if row.get("task") != "push-wall-v3" and int(row["task_index"]) != 1:
            continue
        rows.append((float(row["task_steps"]), float(row["stochastic_success"])))
    return rows


def _diag(method: str, seed: int, suffix: str) -> list[dict[str, float]]:
    folder = RUNS / f"cw10_penalty_{method}_seed{seed}_{suffix}"
    parsed = []
    for row in _read_csv(folder / "diagnostics.csv"):
        if not row.get("env_steps"):
            continue
        parsed.append(
            {
                "env_steps": float(row["env_steps"]),
                "reg_term": float(row["reg_term"]),
                "grad_ratio": float(row["grad_ratio"]),
                "collect_success": float(row["collect_success"]) if row.get("collect_success") else float("nan"),
                "first_success_step": float(row["first_success_step"]),
            }
        )
    return parsed


def _mean_curves(series: list[list[tuple[float, float]]]) -> tuple[np.ndarray, np.ndarray]:
    present = [item for item in series if item]
    if not present:
        return np.array([]), np.array([])
    steps = sorted({step for curve in present for step, _value in curve})
    means = []
    kept = []
    for step in steps:
        values = [dict(curve)[step] for curve in present if step in dict(curve)]
        if not values:
            continue
        kept.append(step)
        means.append(float(np.mean(values)))
    return np.asarray(kept), np.asarray(means)


def _empty(path: Path, title: str, xlabel: str, ylabel: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.text(0.5, 0.5, "измерений пока нет", ha="center", va="center", transform=ax.transAxes)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_success() -> bool:
    path = OUT / "success_by_coef.png"
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    any_row = False
    for ax, method in zip(axes, METHODS):
        for coef in COEFS[method]:
            _steps, _values = _mean_curves([_curve(method, seed, coef) for seed in SEEDS])
            if _steps.size == 0:
                continue
            any_row = True
            label = "0, бейзлайн" if coef == 0 else _coef_token(coef)
            ax.plot(_steps, _values, label=label)
        ax.set_title(METHOD_NAME[method])
        ax.set_xlabel("шаг среды второй задачи")
        ax.set_xlim(0, 1_000_000)
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("доля успешных эпизодов оценки")
    if not any_row:
        plt.close(fig)
        _empty(
            path,
            "Успех толкания к стене",
            "шаг среды второй задачи",
            "доля успешных эпизодов оценки",
        )
        return False
    handles, labels = axes[0].get_legend_handles_labels()
    if not handles:
        handles, labels = next(
            (ax.get_legend_handles_labels() for ax in axes if ax.get_legend_handles_labels()[0]),
            ([], []),
        )
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return True


def plot_ratio() -> bool:
    path = OUT / "grad_ratio_by_coef.png"
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=False)
    any_row = False
    for ax, method in zip(axes, METHODS):
        for coef in COEFS[method]:
            curves = []
            for seed in SEEDS:
                rows = _diag(method, seed, f"coef{_coef_token(coef)}")
                curves.append([(row["env_steps"], row["grad_ratio"]) for row in rows])
            steps, values = _mean_curves(curves)
            if steps.size == 0:
                continue
            any_row = True
            label = "0, бейзлайн" if coef == 0 else _coef_token(coef)
            ax.plot(steps, values, label=label)
        ax.set_title(METHOD_NAME[method])
        ax.set_xlabel("шаг среды второй задачи")
        ax.set_xlim(0, 1_000_000)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("||∇штраф|| / (||∇потеря актора|| + 1e-8)")
    if not any_row:
        plt.close(fig)
        _empty(
            path,
            "Отношение норм градиентов",
            "шаг среды второй задачи",
            "||∇штраф|| / (||∇потеря актора|| + 1e-8)",
        )
        return False
    handles, labels = next(
        (ax.get_legend_handles_labels() for ax in axes if ax.get_legend_handles_labels()[0]),
        ([], []),
    )
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return True


def _mean_column(method: str, suffix: str, column: str) -> float | None:
    values = []
    for seed in SEEDS:
        rows = _diag(method, seed, suffix)
        if rows:
            values.append(float(np.mean([row[column] for row in rows])))
    if not values:
        return None
    return float(np.mean(values))


def plot_shuffle() -> bool:
    path = OUT / "shuffle_vs_nominal.png"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    any_row = False
    nominal = {"si": 1.0, "mas": 10000.0, "ewc": 10000.0}
    for method in METHODS:
        nominal_curves = [
            _curve(method, seed, nominal[method]) for seed in SEEDS
        ]
        shuffle_curves = []
        for seed in SEEDS:
            rows = []
            for row in _read_csv(RUNS / f"cw10_penalty_{method}_seed{seed}_shuffle" / "current_task_success.csv"):
                if int(row["task_index"]) != 1:
                    continue
                rows.append((float(row["task_steps"]), float(row["stochastic_success"])))
            shuffle_curves.append(rows)
        for curves, style, label in (
            (nominal_curves, "-", f"{METHOD_NAME[method]}, штатная"),
            (shuffle_curves, "--", f"{METHOD_NAME[method]}, перестановка"),
        ):
            steps, values = _mean_curves(curves)
            if steps.size == 0:
                continue
            any_row = True
            axes[0].plot(steps, values, linestyle=style, label=label)
    axes[0].set_title("Успех второй задачи")
    axes[0].set_xlabel("шаг среды второй задачи")
    axes[0].set_ylabel("доля успешных эпизодов оценки")
    axes[0].set_xlim(0, 1_000_000)
    axes[0].set_ylim(0, 1)
    axes[0].grid(True, alpha=0.3)
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(fontsize=7, frameon=False)

    labels = []
    term_ratios = []
    grad_ratios = []
    for method in METHODS:
        token = _coef_token(nominal[method])
        base_term = _mean_column(method, f"coef{token}", "reg_term")
        shuf_term = _mean_column(method, "shuffle", "reg_term")
        base_grad = _mean_column(method, f"coef{token}", "grad_ratio")
        shuf_grad = _mean_column(method, "shuffle", "grad_ratio")
        if base_term is None or shuf_term is None or base_grad is None or shuf_grad is None:
            continue
        if abs(base_term) < 1e-12 or abs(base_grad) < 1e-12:
            continue
        any_row = True
        labels.append(METHOD_NAME[method])
        term_ratios.append(shuf_term / base_term)
        grad_ratios.append(shuf_grad / base_grad)
    if labels:
        x = np.arange(len(labels))
        axes[1].bar(x - 0.15, term_ratios, width=0.3, label="член штрафа")
        axes[1].bar(x + 0.15, grad_ratios, width=0.3, label="отношение норм")
        axes[1].set_xticks(x, labels, rotation=15, ha="right")
    axes[1].axhline(0.5, color="black", linewidth=0.8, linestyle=":")
    axes[1].axhline(2.0, color="black", linewidth=0.8, linestyle=":")
    axes[1].set_title("Перестановка / штатная важность")
    axes[1].set_ylabel("во сколько раз")
    axes[1].grid(True, axis="y", alpha=0.3)
    if axes[1].get_legend_handles_labels()[0]:
        axes[1].legend(fontsize=8, frameon=False)
    if not any_row:
        plt.close(fig)
        _empty(
            path,
            "Перестановка против штатной важности",
            "шаг среды второй задачи",
            "доля успешных эпизодов оценки",
        )
        return False
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return True


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    wrote = {
        "success": plot_success(),
        "grad_ratio": plot_ratio(),
        "shuffle": plot_shuffle(),
    }
    print(wrote)


if __name__ == "__main__":
    main()
