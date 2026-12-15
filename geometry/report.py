"""Markdown report. The numbers come from ``summary.json``; the caveats are fixed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from geometry.config import ExperimentConfig
from geometry.layout import analysis_dir
from geometry.plots import write_figures


def _num(value) -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if number != number:
        return "—"
    return f"{number:.4f}"


def _block(title: str, lines: list[str]) -> str:
    body = "\n".join(lines)
    return f"## {title}\n\n{body}\n"


def report_command(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Write the geometry report")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    cfg = ExperimentConfig.load(args.config)
    analysis = analysis_dir(cfg)
    summary = json.loads((analysis / "summary.json").read_text())
    figures = write_figures(analysis)
    aligned = summary["aligned_l2"]
    cka = summary["cka_mean_layers"]
    lines = [
        f"# Геометрия независимых SAC-политик: {cfg.name}",
        "",
        f"В анализе {summary['n_actors']} из {summary['expected_actors']} акторов. "
        "Каждый актор — отдельный однозадачный SAC с той же сетью, что и в continual baseline: "
        "четыре слоя по 256, LayerNorm+tanh на первом, leaky ReLU дальше, tanh-squashed Gaussian. "
        "Нормализации наблюдений нет.",
        "",
        "Пары, у которых общий актор, не считаются независимыми наблюдениями. "
        "Средние within/between — это средние по акторам от среднего расстояния этого актора до остальных. "
        "Интервал — бутстреп, который пересобирает сиды внутри задачи.",
        "",
    ]
    gap = aligned["bootstrap_within_minus_between"]
    lines.append(
        _block(
            "H1. Сходство внутри задачи",
            [
                f"Нормированный L2 после weight matching: внутри задачи {_num(aligned['within_mean'])} "
                f"(разброс по акторам {_num(aligned['within_std_across_actors'])}), "
                f"между задачами {_num(aligned['between_mean'])} "
                f"(разброс {_num(aligned['between_std_across_actors'])}).",
                f"Бутстреп разности within − between: медиана {_num(gap.get('p50'))}, "
                f"интервал [{_num(gap.get('p2.5'))}, {_num(gap.get('p97.5'))}], повторов {gap.get('n', 0)}.",
                "Нулевая разность значит, что согласование перестановок не выделило внутризадачный кластер сверх межзадачного.",
                "",
                "По слоям после согласования:",
                "",
                "| слой | within | between |",
                "| --- | --- | --- |",
            ]
            + [
                f"| {name} | {_num(row['within_mean'])} | {_num(row['between_mean'])} |"
                for name, row in summary.get("aligned_l2_by_layer", {}).items()
            ],
        )
    )
    lines.append(
        _block(
            "H2. Межзадачное сходство",
            [
                "Клетки матрицы задач — среднее по парам сидов. Диагональ — пары разных сидов одной задачи.",
                "Родство `push` / `push-back` / `push-wall` задано до измерения и не выбирается по результату.",
                "",
            ]
            + (
                [
                    (
                        f"Семейство {item['name']}: внутри семейства {_num(item['within_family_mean'])} "
                        f"({item['within_family_pairs']} пар), против остальных задач {_num(item['family_vs_other_mean'])} "
                        f"({item['family_vs_other_pairs']} пар)."
                    )
                    for item in summary.get("families_aligned_l2", [])
                ]
                or ["В этой выборке нет семейства, у которого присутствуют хотя бы две задачи."]
            )
            + [
                "",
                "Linear CKA, среднее по четырём скрытым слоям на общем probe:",
                f"внутри задачи {_num(cka['within_mean'])}, между задачами {_num(cka['between_mean'])}.",
            ]
            + [
                (
                    f"CKA семейства {item['name']}: внутри {_num(item['within_family_mean'])}, "
                    f"против остальных {_num(item['family_vs_other_mean'])}."
                )
                for item in summary.get("families_cka", [])
            ],
        )
    )
    spearman_kl = summary["spearman_aligned_l2_vs_sym_kl_within_task"]
    spearman_action = summary["spearman_aligned_l2_vs_action_l2_within_task"]
    lines.append(
        _block(
            "H3. Веса и поведение",
            [
                "Поведение считается на одном и том же наборе состояний. "
                f"Общий probe: `{summary.get('probe')}`.",
                "Симметризованный KL — это KL tanh-squashed политик: tanh общий и взаимно однозначный, "
                "поэтому он совпадает с KL диагональных гауссиан до squash. "
                "`tanh(mu)` — детерминированное действие оценки, а не математическое ожидание squash.",
                "Различие действий на разных задачах не доказывает отсутствие общих представлений: цели разные.",
                "",
                f"Спирмен внутри задачи, по каждому актору отдельно, L2 весов против KL: "
                f"среднее {_num(spearman_kl.get('mean'))} по {spearman_kl.get('n_actors', 0)} акторам.",
                f"То же против L2 детерминированных действий: {_num(spearman_action.get('mean'))}.",
                "",
                "Пары по успешности (порог "
                f"{summary['success_threshold']} по стохастическому success):",
                "",
                "| группа | пары L2 | средний L2 | пары KL | средний KL |",
                "| --- | --- | --- | --- | --- |",
            ]
            + [
                "| {name} | {n_l2} | {l2} | {n_kl} | {kl} |".format(
                    name=name,
                    n_l2=summary["by_success_aligned_l2"][name]["n_pairs"],
                    l2=_num(summary["by_success_aligned_l2"][name]["mean"]),
                    n_kl=summary["by_success_sym_kl"][name]["n_pairs"],
                    kl=_num(summary["by_success_sym_kl"][name]["mean"]),
                )
                for name in summary["by_success_aligned_l2"]
            ],
        )
    )
    lines.append(
        _block(
            "H4. Эволюция",
            [
                summary.get("trajectory_note", ""),
                "Кривые CKA сравнивают чекпоинты на фиксированном cross-task eval probe, а не на состояниях, собранных в этот момент обучения.",
                "Расстояние до инициализации — weight matching чекпоинта к весам того же сида до первого шага Adam.",
            ],
        )
    )
    svcca = summary.get("svcca", [])
    svcca_lines = ["SVCCA посчитан только для выбранных пар последнего слоя `leaky_3`, не для всей матрицы."]
    if not svcca:
        svcca_lines.append("Пар нет: либо probe короче ширины слоя, либо probe ещё не собран.")
    for row in svcca:
        if "error" in row:
            svcca_lines.append(f"- {row['split']} ({row['i']}, {row['j']}): {row['error']}")
        else:
            svcca_lines.append(
                f"- {row['split']} {row['task_i']} seed {row['seed_i']} vs {row['task_j']} seed {row['seed_j']}: {_num(row['svcca'])}"
            )
    lines.append(_block("SVCCA", svcca_lines))
    lines.append(
        _block(
            "H5. Слияние",
            [
                "Интерполяция и success промежуточных политик в этот отчёт не входят. "
                "Их считает `python -m geometry interpolate`. Низкий параметрический барьер сам по себе не сохраняет навык.",
            ],
        )
    )
    lines.append("## Рисунки\n")
    for figure in figures:
        lines.append(f"- `{figure}`")
    lines.append("")
    lines.append(
        "Weight matching — точная перестановка скрытых нейронов. "
        "Канонизация положительного масштаба leaky ReLU считается отдельно и лежит в `l2_after_scale`; "
        "слой с tanh в неё не входит. CKA перестановку не требует."
    )
    lines.append("")
    text = "\n".join(lines) + "\n"
    path = analysis / "report.md"
    path.write_text(text)
    print(path)
    return 0
