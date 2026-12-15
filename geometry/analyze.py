"""Pairwise geometry, representation and behavior statistics.

Weight matching is cached per actor pair. Representation metrics are cached
per probe. A finished cache entry is reused after an interruption. Pairwise
distances are saved as matrices; the summary reports seed-level means because
pairs that share an actor are not independent samples.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from geometry.actor_params import ACTIVATION_LAYERS, LAYER_GROUPS, layer_distances
from geometry.behavior import behavior_distance
from geometry.checkpoints import load_actor_tensors
from geometry.cka import linear_cka_layers
from geometry.config import ExperimentConfig
from geometry.forward import distribution_on_probe
from geometry.layout import actor_checkpoints, analysis_dir, is_complete, policy_dir, probe_dir, read_json, write_json
from geometry.svcca_metric import svcca_similarity
from geometry.weight_matching import (
    apply_permutation,
    canonicalize_leaky_scales,
    weight_matching_restarts,
)


def _runs(cfg: ExperimentConfig) -> list[dict]:
    found = []
    for task in cfg.tasks:
        for seed in cfg.seeds:
            run_dir = policy_dir(cfg, task, seed)
            if not is_complete(run_dir):
                continue
            meta = read_json(run_dir / "meta.json")
            found.append(
                {
                    "task": task,
                    "seed": int(seed),
                    "dir": run_dir,
                    "success": float(meta.get("stochastic_success", float("nan"))),
                    "deterministic_success": meta.get("deterministic_success"),
                    "env_steps": int(meta.get("env_steps", 0)),
                }
            )
    return found


def _pair_id(left: dict, right: dict) -> str:
    return f"{left['task']}__s{left['seed']}__{right['task']}__s{right['seed']}"


def _weight_record(left: dict, right: dict, cfg: ExperimentConfig) -> dict:
    tensors_a = load_actor_tensors(left["dir"] / "actor_final.msgpack")
    tensors_b = load_actor_tensors(right["dir"] / "actor_final.msgpack")
    before = layer_distances(tensors_a, tensors_b)
    perm = weight_matching_restarts(
        tensors_a,
        tensors_b,
        max_iter=cfg.weight_matching_iters,
        seed=0,
        restarts=cfg.weight_matching_restarts,
    )
    aligned = apply_permutation(tensors_b, perm)
    after = layer_distances(tensors_a, aligned)
    canon_a = canonicalize_leaky_scales(tensors_a)
    canon_b = canonicalize_leaky_scales(tensors_b)
    perm_scale = weight_matching_restarts(
        canon_a,
        canon_b,
        max_iter=cfg.weight_matching_iters,
        seed=1,
        restarts=cfg.weight_matching_restarts,
    )
    after_scale = layer_distances(canon_a, apply_permutation(canon_b, perm_scale))
    return {"before": before, "after": after, "after_scale": after_scale}


def _load_or_compute(path: Path, sources: list[Path], compute) -> dict:
    if path.exists() and all(source.exists() and source.stat().st_mtime <= path.stat().st_mtime for source in sources):
        return read_json(path)
    payload = compute()
    write_json(path, payload)
    return payload


def _matrix(n: int, diagonal: float) -> np.ndarray:
    values = np.full((n, n), np.nan, dtype=np.float64)
    np.fill_diagonal(values, diagonal)
    return values


def _put_pair(matrix: np.ndarray, i: int, j: int, value: float) -> None:
    matrix[i, j] = value
    matrix[j, i] = value


def _probe_file(cfg: ExperimentConfig, name: str) -> Path | None:
    path = probe_dir(cfg) / name
    if path.exists():
        return path
    return None


def _task_probe(cfg: ExperimentConfig, task: str) -> Path | None:
    directory = probe_dir(cfg) / task
    for name in ("policy_eval.npy", "random_eval.npy"):
        path = directory / name
        if path.exists():
            return path
    return None


def _shared_probe(cfg: ExperimentConfig) -> tuple[str, Path] | None:
    for name in ("cross_policy_eval.npy", "cross_random_eval.npy"):
        path = probe_dir(cfg) / name
        if path.exists():
            return name, path
    return None


def _forward_cached(actor_path: Path, probe_path: Path, cache_path: Path) -> dict:
    if cache_path.exists() and cache_path.stat().st_mtime >= max(actor_path.stat().st_mtime, probe_path.stat().st_mtime):
        with np.load(cache_path) as data:
            return {key: data[key] for key in data.files}
    obs = np.load(probe_path)
    mu, log_std, activations = distribution_on_probe(load_actor_tensors(actor_path), obs)
    payload = {"mu": mu, "log_std": log_std, **activations}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **payload)
    return payload


def _behavior_and_cka(left: dict, right: dict) -> dict:
    behavior = behavior_distance(left["mu"], left["log_std"], right["mu"], right["log_std"])
    activations_left = {name: left[name] for name in ACTIVATION_LAYERS}
    activations_right = {name: right[name] for name in ACTIVATION_LAYERS}
    return {"behavior": behavior, "cka": linear_cka_layers(activations_left, activations_right)}


def _task_matrix(values: np.ndarray, tasks: list[str], task_of: list[str]) -> np.ndarray:
    names = list(dict.fromkeys(tasks))
    present = [task for task in names if task in task_of]
    matrix = np.full((len(present), len(present)), np.nan, dtype=np.float64)
    groups = {task: [index for index, name in enumerate(task_of) if name == task] for task in present}
    for i, left_task in enumerate(present):
        for j, right_task in enumerate(present):
            samples = []
            for a in groups[left_task]:
                for b in groups[right_task]:
                    if a == b:
                        continue
                    if np.isfinite(values[a, b]):
                        samples.append(values[a, b])
            if samples:
                matrix[i, j] = float(np.mean(samples))
    return matrix, present


def _seed_mean_std(values: np.ndarray, task_of: list[str], *, same_task: bool) -> tuple[float, float, int]:
    """One number per actor: its mean distance to the other actors in the group."""
    per_actor = []
    for index, task in enumerate(task_of):
        if same_task:
            mask = np.array([other == task and other_index != index for other_index, other in enumerate(task_of)])
        else:
            mask = np.array([other != task for other in task_of])
        chosen = values[index, mask]
        chosen = chosen[np.isfinite(chosen)]
        if chosen.size:
            per_actor.append(float(np.mean(chosen)))
    if not per_actor:
        return float("nan"), float("nan"), 0
    return float(np.mean(per_actor)), float(np.std(per_actor, ddof=1) if len(per_actor) > 1 else 0.0), len(per_actor)


def _bootstrap_gap(values: np.ndarray, task_of: list[str], samples: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    groups = {task: np.array([i for i, name in enumerate(task_of) if name == task]) for task in dict.fromkeys(task_of)}
    if any(len(index) < 3 for index in groups.values()):
        return {
            "n": 0,
            "note": "Нужно хотя бы 3 сида в каждой задаче, иначе повторная выборка почти не даёт различных пар.",
        }
    gaps = []
    for _ in range(samples):
        chosen = {task: rng.choice(index, size=len(index), replace=True) for task, index in groups.items()}
        within = []
        between = []
        tasks = list(chosen)
        for task in tasks:
            picks = chosen[task]
            for a_index in range(len(picks)):
                for b_index in range(a_index + 1, len(picks)):
                    left, right = int(picks[a_index]), int(picks[b_index])
                    if left == right or not np.isfinite(values[left, right]):
                        continue
                    within.append(values[left, right])
        for left_pos, left_task in enumerate(tasks):
            for right_task in tasks[left_pos + 1 :]:
                for left in chosen[left_task]:
                    for right in chosen[right_task]:
                        if np.isfinite(values[int(left), int(right)]):
                            between.append(values[int(left), int(right)])
        if within and between:
            gaps.append(float(np.mean(within) - np.mean(between)))
    if not gaps:
        return {"n": 0}
    percentiles = np.percentile(gaps, [2.5, 50, 97.5])
    return {
        "n": len(gaps),
        "p2.5": float(percentiles[0]),
        "p50": float(percentiles[1]),
        "p97.5": float(percentiles[2]),
        "note": "Сиды пересобираются внутри задачи. Попарные расстояния не считаются независимыми.",
    }


def _spearman_by_actor(weight: np.ndarray, behavior: np.ndarray, task_of: list[str], same_task: bool) -> dict:
    scores = []
    for index, task in enumerate(task_of):
        if same_task:
            columns = [other for other, name in enumerate(task_of) if name == task and other != index]
        else:
            columns = [other for other in range(len(task_of)) if other != index]
        if len(columns) < 3:
            continue
        left = weight[index, columns]
        right = behavior[index, columns]
        keep = np.isfinite(left) & np.isfinite(right)
        if int(np.sum(keep)) < 3:
            continue
        rho = spearmanr(left[keep], right[keep]).statistic
        if np.isfinite(rho):
            scores.append(float(rho))
    if not scores:
        return {"n_actors": 0}
    return {
        "n_actors": len(scores),
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores, ddof=1) if len(scores) > 1 else 0.0),
    }


def _group_mean(values: np.ndarray, task_of: list[str], success: np.ndarray, threshold: float) -> dict:
    groups = {
        "same_task_both_success": [],
        "same_task_both_fail": [],
        "same_task_mixed": [],
        "different_task": [],
    }
    for i in range(len(task_of)):
        for j in range(i + 1, len(task_of)):
            if not np.isfinite(values[i, j]):
                continue
            if task_of[i] != task_of[j]:
                groups["different_task"].append(values[i, j])
                continue
            good_i = success[i] >= threshold
            good_j = success[j] >= threshold
            if good_i and good_j:
                groups["same_task_both_success"].append(values[i, j])
            elif not good_i and not good_j:
                groups["same_task_both_fail"].append(values[i, j])
            else:
                groups["same_task_mixed"].append(values[i, j])
    return {
        name: {"n_pairs": len(samples), "mean": float(np.mean(samples)) if samples else None}
        for name, samples in groups.items()
    }


def _family_contrast(values: np.ndarray, task_of: list[str], families: list[dict]) -> list[dict]:
    contrasts = []
    for family in families:
        members = set(family.get("tasks", []))
        present = members & set(task_of)
        if len(present) < 2:
            continue
        inside = []
        outside = []
        for i, left in enumerate(task_of):
            for j in range(i + 1, len(task_of)):
                right = task_of[j]
                if left == right or not np.isfinite(values[i, j]):
                    continue
                left_in = left in present
                right_in = right in present
                if left_in and right_in:
                    inside.append(values[i, j])
                elif left_in != right_in:
                    outside.append(values[i, j])
        contrasts.append(
            {
                "name": family.get("name", "family"),
                "tasks": sorted(present),
                "within_family_mean": float(np.mean(inside)) if inside else None,
                "within_family_pairs": len(inside),
                "family_vs_other_mean": float(np.mean(outside)) if outside else None,
                "family_vs_other_pairs": len(outside),
            }
        )
    return contrasts


def _distance_to_init(run: dict, cfg: ExperimentConfig, cache: Path) -> list[dict]:
    init_path = actor_checkpoints(run["dir"])
    init = load_actor_tensors(init_path[0][1]) if init_path and init_path[0][0] == 0 else None
    rows = []
    if init is None:
        return rows
    for step, path in init_path:
        cache_path = cache / f"to_init_{run['task']}__s{run['seed']}__{step}.json"
        record = _load_or_compute(
            cache_path,
            [path, init_path[0][1]],
            lambda path=path: _weight_record_paths(init, load_actor_tensors(path), cfg),
        )
        rows.append({"env_steps": step, "l2_before": record["before"]["all"], "l2_after": record["after"]["all"]})
    return rows


def _weight_record_paths(tensors_a, tensors_b, cfg: ExperimentConfig) -> dict:
    before = layer_distances(tensors_a, tensors_b)
    perm = weight_matching_restarts(
        tensors_a,
        tensors_b,
        max_iter=cfg.weight_matching_iters,
        seed=0,
        restarts=1,
    )
    after = layer_distances(tensors_a, apply_permutation(tensors_b, perm))
    return {"before": before, "after": after}


def _save_pca(runs: list[dict], cfg: ExperimentConfig, out: Path) -> None:
    from geometry.actor_params import flat_vector

    reference = load_actor_tensors(runs[0]["dir"] / "actor_final.msgpack")
    rows = [flat_vector(reference)]
    for run in runs[1:]:
        tensors = load_actor_tensors(run["dir"] / "actor_final.msgpack")
        perm = weight_matching_restarts(
            reference,
            tensors,
            max_iter=cfg.weight_matching_iters,
            seed=0,
            restarts=1,
        )
        rows.append(flat_vector(apply_permutation(tensors, perm)))
    data = np.stack(rows)
    data = data - data.mean(axis=0, keepdims=True)
    _u, _s, vt = np.linalg.svd(data, full_matrices=False)
    components = min(2, vt.shape[0])
    scores = data @ vt[:components].T
    if components == 1:
        scores = np.pad(scores, ((0, 0), (0, 1)))
    np.save(out / "pca_xy.npy", scores)


def _trajectory(cfg: ExperimentConfig, runs: list[dict], shared_probe: Path | None, cache: Path) -> dict:
    steps = sorted({step for run in runs for step, _path in actor_checkpoints(run["dir"])})
    do_match = cfg.match_every_checkpoint or len(runs) <= 16
    cka_within = {name: [] for name in ACTIVATION_LAYERS}
    cka_between = {name: [] for name in ACTIVATION_LAYERS}
    l2_within = []
    l2_between = []
    used_steps = []
    for step in steps:
        available = []
        for run in runs:
            matches = [path for checkpoint, path in actor_checkpoints(run["dir"]) if checkpoint == step]
            if matches:
                available.append((run, matches[0]))
        if len(available) < 2:
            continue
        used_steps.append(step)
        task_of = [run["task"] for run, _path in available]
        if shared_probe is not None:
            forwards = [
                _forward_cached(path, shared_probe, cache / f"acts_{run['task']}__s{run['seed']}__{step}.npz")
                for run, path in available
            ]
            for name in ACTIVATION_LAYERS:
                within = []
                between = []
                for i in range(len(available)):
                    for j in range(i + 1, len(available)):
                        score = linear_cka_layers(
                            {layer: forwards[i][layer] for layer in ACTIVATION_LAYERS},
                            {layer: forwards[j][layer] for layer in ACTIVATION_LAYERS},
                        )[name]
                        if task_of[i] == task_of[j]:
                            within.append(score)
                        else:
                            between.append(score)
                cka_within[name].append(float(np.mean(within)) if within else None)
                cka_between[name].append(float(np.mean(between)) if between else None)
        if do_match:
            within = []
            between = []
            loaded = [(run, path, load_actor_tensors(path)) for run, path in available]
            for i in range(len(loaded)):
                for j in range(i + 1, len(loaded)):
                    left_run, left_path, left_tensors = loaded[i]
                    right_run, right_path, right_tensors = loaded[j]
                    record = _load_or_compute(
                        cache
                        / (
                            f"traj_{left_run['task']}__s{left_run['seed']}__"
                            f"{right_run['task']}__s{right_run['seed']}__{step}.json"
                        ),
                        [left_path, right_path],
                        lambda a=left_tensors, b=right_tensors: _weight_record_paths(a, b, cfg),
                    )
                    bucket = within if left_run["task"] == right_run["task"] else between
                    bucket.append(record["after"]["all"])
            l2_within.append(float(np.mean(within)) if within else None)
            l2_between.append(float(np.mean(between)) if between else None)
        else:
            l2_within.append(None)
            l2_between.append(None)
    to_init = [_distance_to_init(run, cfg, cache) for run in runs]
    return {
        "steps": used_steps,
        "cka_within": cka_within,
        "cka_between": cka_between,
        "aligned_l2_within": l2_within,
        "aligned_l2_between": l2_between,
        "matched_all_pairs": do_match,
        "to_init": [
            {"task": run["task"], "seed": run["seed"], "series": series}
            for run, series in zip(runs, to_init)
        ],
    }


def analyze_command(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Pairwise geometry analysis")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    cfg = ExperimentConfig.load(args.config)
    runs = _runs(cfg)
    if len(runs) < 2:
        raise RuntimeError(f"need at least two complete actors, found {len(runs)} in {cfg.root}/{cfg.name}")
    out = analysis_dir(cfg)
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    n = len(runs)
    task_of = [run["task"] for run in runs]
    success = np.array([run["success"] for run in runs], dtype=np.float64)
    l2_before = _matrix(n, 0.0)
    l2_after = _matrix(n, 0.0)
    l2_scale = _matrix(n, 0.0)
    l2_after_layers = {name: _matrix(n, 0.0) for name in LAYER_GROUPS}
    print(f"weight matching {n * (n - 1) // 2} pairs", flush=True)
    for i in range(n):
        for j in range(i + 1, n):
            sources = [runs[i]["dir"] / "actor_final.msgpack", runs[j]["dir"] / "actor_final.msgpack"]
            record = _load_or_compute(
                cache / f"weights_{_pair_id(runs[i], runs[j])}.json",
                sources,
                lambda i=i, j=j: _weight_record(runs[i], runs[j], cfg),
            )
            _put_pair(l2_before, i, j, record["before"]["all"])
            _put_pair(l2_after, i, j, record["after"]["all"])
            _put_pair(l2_scale, i, j, record["after_scale"]["all"])
            for name in LAYER_GROUPS:
                _put_pair(l2_after_layers[name], i, j, record["after"][name])
            if (i * n + j) % 10 == 0:
                print(f"  pair {i},{j}  l2 {record['before']['all']:.3f} -> {record['after']['all']:.3f}", flush=True)

    cka = {name: _matrix(n, 1.0) for name in ACTIVATION_LAYERS}
    cka_indist = {name: _matrix(n, 1.0) for name in ACTIVATION_LAYERS}
    sym_kl = _matrix(n, 0.0)
    action_l2 = _matrix(n, 0.0)
    shared = _shared_probe(cfg)
    svcca_rows = []
    if shared is not None:
        probe_name, probe_path = shared
        forwards = []
        for run in runs:
            forwards.append(
                _forward_cached(
                    run["dir"] / "actor_final.msgpack",
                    probe_path,
                    cache / f"final_{probe_name}_{run['task']}__s{run['seed']}.npz",
                )
            )
        for i in range(n):
            for j in range(i + 1, n):
                compared = _behavior_and_cka(forwards[i], forwards[j])
                for name, score in compared["cka"].items():
                    _put_pair(cka[name], i, j, score)
                _put_pair(sym_kl, i, j, compared["behavior"]["sym_kl"])
                _put_pair(action_l2, i, j, compared["behavior"]["deterministic_action_l2"])
        for i in range(n):
            for j in range(i + 1, n):
                if task_of[i] != task_of[j]:
                    continue
                probe = _task_probe(cfg, task_of[i])
                if probe is None:
                    continue
                left = _forward_cached(
                    runs[i]["dir"] / "actor_final.msgpack",
                    probe,
                    cache / f"indist_{task_of[i]}_{runs[i]['seed']}.npz",
                )
                right = _forward_cached(
                    runs[j]["dir"] / "actor_final.msgpack",
                    probe,
                    cache / f"indist_{task_of[j]}_{runs[j]['seed']}.npz",
                )
                for name, score in linear_cka_layers(
                    {layer: left[layer] for layer in ACTIVATION_LAYERS},
                    {layer: right[layer] for layer in ACTIVATION_LAYERS},
                ).items():
                    _put_pair(cka_indist[name], i, j, score)
        pair_list = []
        within = [(i, j) for i in range(n) for j in range(i + 1, n) if task_of[i] == task_of[j]]
        between = [(i, j) for i in range(n) for j in range(i + 1, n) if task_of[i] != task_of[j]]
        for split_name, pairs in (("within", within), ("between", between)):
            for i, j in pairs[: cfg.svcca_pairs_per_split]:
                try:
                    score = svcca_similarity(
                        forwards[i]["leaky_3"],
                        forwards[j]["leaky_3"],
                        variance=cfg.svcca_variance,
                    )
                except ValueError as exc:
                    svcca_rows.append({"split": split_name, "i": i, "j": j, "error": str(exc)})
                    continue
                svcca_rows.append(
                    {
                        "split": split_name,
                        "i": i,
                        "j": j,
                        "task_i": task_of[i],
                        "seed_i": runs[i]["seed"],
                        "task_j": task_of[j],
                        "seed_j": runs[j]["seed"],
                        "layer": "leaky_3",
                        "svcca": score,
                    }
                )
    with np.errstate(all="ignore"):
        cka_mean = np.nanmean(np.stack([cka[name] for name in ACTIVATION_LAYERS], axis=0), axis=0)
    task_l2, task_names = _task_matrix(l2_after, cfg.tasks, task_of)
    task_cka, _names = _task_matrix(cka_mean, cfg.tasks, task_of)
    task_kl, _names = _task_matrix(sym_kl, cfg.tasks, task_of)
    within_mean, within_std, within_n = _seed_mean_std(l2_after, task_of, same_task=True)
    between_mean, between_std, between_n = _seed_mean_std(l2_after, task_of, same_task=False)
    cka_within_mean, cka_within_std, _ = _seed_mean_std(cka_mean, task_of, same_task=True)
    cka_between_mean, cka_between_std, _ = _seed_mean_std(cka_mean, task_of, same_task=False)
    summary = {
        "n_actors": n,
        "expected_actors": len(cfg.tasks) * len(cfg.seeds),
        "probe": None if shared is None else shared[0],
        "success_threshold": cfg.success_threshold,
        "aligned_l2": {
            "within_mean": within_mean,
            "within_std_across_actors": within_std,
            "within_actors": within_n,
            "between_mean": between_mean,
            "between_std_across_actors": between_std,
            "between_actors": between_n,
            "bootstrap_within_minus_between": _bootstrap_gap(l2_after, task_of, cfg.bootstrap_samples, seed=0),
        },
        "cka_mean_layers": {
            "within_mean": cka_within_mean,
            "within_std_across_actors": cka_within_std,
            "between_mean": cka_between_mean,
            "between_std_across_actors": cka_between_std,
            "bootstrap_within_minus_between": _bootstrap_gap(cka_mean, task_of, cfg.bootstrap_samples, seed=1),
        },
        "aligned_l2_by_layer": {
            name: {
                "within_mean": _seed_mean_std(l2_after_layers[name], task_of, same_task=True)[0],
                "between_mean": _seed_mean_std(l2_after_layers[name], task_of, same_task=False)[0],
            }
            for name in l2_after_layers
        },
        "by_success_aligned_l2": _group_mean(l2_after, task_of, success, cfg.success_threshold),
        "by_success_sym_kl": _group_mean(sym_kl, task_of, success, cfg.success_threshold),
        "families_aligned_l2": _family_contrast(l2_after, task_of, cfg.families),
        "families_cka": _family_contrast(cka_mean, task_of, cfg.families),
        "spearman_aligned_l2_vs_sym_kl_within_task": _spearman_by_actor(l2_after, sym_kl, task_of, True),
        "spearman_aligned_l2_vs_action_l2_within_task": _spearman_by_actor(l2_after, action_l2, task_of, True),
        "svcca": svcca_rows,
        "task_names": task_names,
    }
    print("checkpoint trajectory", flush=True)
    summary["trajectory_note"] = (
        "CKA по ходу обучения считается на фиксированном cross-task eval probe. "
        "Попарный согласованный L2 по чекпоинтам считается, если match_every_checkpoint включён "
        "или акторов не больше 16. PCA выравнивает всех к первому актору одним рестартом weight matching. "
        "MDS строится по попарным расстояниям и общего калибра не требует."
    )
    _save_pca(runs, cfg, out)
    trajectory = _trajectory(cfg, runs, None if shared is None else shared[1], cache)
    np.savez(
        out / "matrices.npz",
        l2_before=l2_before,
        l2_after=l2_after,
        l2_after_scale=l2_scale,
        **{f"l2_after_{name}": l2_after_layers[name] for name in l2_after_layers},
        sym_kl=sym_kl,
        deterministic_action_l2=action_l2,
        cka_mean=cka_mean,
        **{f"cka_{name}": cka[name] for name in ACTIVATION_LAYERS},
        **{f"cka_indist_{name}": cka_indist[name] for name in ACTIVATION_LAYERS},
        task_l2_after=task_l2,
        task_cka=task_cka,
        task_sym_kl=task_kl,
        success=success,
    )
    write_json(out / "policies.json", [{key: value for key, value in run.items() if key != "dir"} | {"index": index} for index, run in enumerate(runs)])
    write_json(out / "summary.json", summary)
    write_json(out / "trajectory.json", trajectory)
    write_json(out / "task_names.json", {"tasks": task_names})
    print(f"analysis written to {out}", flush=True)
    print(
        f"aligned L2 within {within_mean:.4f} ± {within_std:.4f}  "
        f"between {between_mean:.4f} ± {between_std:.4f}",
        flush=True,
    )
    return 0
