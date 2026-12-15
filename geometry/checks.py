"""Correctness checks that do not need the simulator.

A hidden-unit permutation of one actor must leave ``mu`` and ``log_std``
unchanged, and weight matching must recover that permutation. Linear CKA must
stay at one under the same permutation. Scale canonicalization is checked
separately and is not used to make the permutation test pass.
"""

from __future__ import annotations

import sys

import jax
import jax.numpy as jnp
import numpy as np

from cw_sac.agent import Actor, OBS_BODY

from geometry.actor_params import ACTIVATION_LAYERS, tensors_from_variables, variables_from_tensors
from geometry.behavior import behavior_distance
from geometry.cka import linear_cka
from geometry.forward import apply_actor, distribution_on_probe, forward_actor
from geometry.svcca_metric import svcca_similarity
from geometry.weight_matching import (
    apply_permutation,
    canonicalize_leaky_scales,
    invert_permutation,
    lerp,
    random_permutation,
    weight_matching,
)


class CheckFailure(AssertionError):
    pass


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CheckFailure(message)


def _max_abs(left, right) -> float:
    return float(np.max(np.abs(np.asarray(left) - np.asarray(right))))


def _init_tensors(seed: int) -> dict[str, np.ndarray]:
    actor = Actor(num_heads=1)
    obs = jnp.zeros((1, OBS_BODY + 1), dtype=jnp.float32)
    variables = actor.init(jax.random.PRNGKey(seed), obs)
    return tensors_from_variables(variables)


def _probe(seed: int, rows: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(rows, OBS_BODY)).astype(np.float32)


def _fill(tensors: dict[str, np.ndarray], seed: int, scale: float = 0.05) -> dict[str, np.ndarray]:
    """Modest Gaussian weights. Unit-scale weights overflow the float32 dots."""
    rng = np.random.default_rng(seed)
    for key in tensors:
        tensors[key] = (rng.normal(size=tensors[key].shape) * scale).astype(np.float32)
    return tensors


def check_forward_matches_apply() -> None:
    tensors = _fill(_init_tensors(0), 1)
    obs = _probe(2, 32)
    mu_manual, log_std_manual, _acts = forward_actor(
        {key: jnp.asarray(value) for key, value in tensors.items()},
        jnp.asarray(obs),
    )
    mu_apply, log_std_apply = apply_actor(variables_from_tensors(tensors), jnp.asarray(obs))
    mu_gap = _max_abs(jax.device_get(mu_manual), jax.device_get(mu_apply))
    std_gap = _max_abs(jax.device_get(log_std_manual), jax.device_get(log_std_apply))
    _require(mu_gap < 1e-5 and std_gap < 1e-5, f"manual forward drifted from Actor.apply ({mu_gap}, {std_gap})")
    print(f"forward matches Actor.apply  max |dmu|={mu_gap:.2e}  max |dlog_std|={std_gap:.2e}")


def check_permutation_is_exact() -> None:
    tensors = _fill(_init_tensors(3), 4)
    perm = random_permutation(tensors, np.random.default_rng(5))
    permuted = apply_permutation(tensors, perm)
    obs = jnp.asarray(_probe(6, 64))
    mu_a, log_std_a = apply_actor(variables_from_tensors(tensors), obs)
    mu_b, log_std_b = apply_actor(variables_from_tensors(permuted), obs)
    mu_a, log_std_a, mu_b, log_std_b = jax.device_get((mu_a, log_std_a, mu_b, log_std_b))
    gap = max(_max_abs(mu_a, mu_b), _max_abs(log_std_a, log_std_b))
    _require(gap < 1e-4, f"permutation changed the actor by {gap}")
    # The same weights without the compensating permutation of the next layer must move.
    broken = {key: np.array(value, copy=True) for key, value in tensors.items()}
    order = perm["P3"]
    broken["MLP_0/Dense_3/kernel"] = np.take(broken["MLP_0/Dense_3/kernel"], order, axis=1)
    broken["MLP_0/Dense_3/bias"] = np.take(broken["MLP_0/Dense_3/bias"], order, axis=0)
    mu_broken, _std_broken = apply_actor(variables_from_tensors(broken), obs)
    moved = _max_abs(mu_a, jax.device_get(mu_broken))
    _require(moved > 1e-3, "a one-sided permutation did not change the actor; the test is vacuous")
    print(f"permutation preserves the actor  max gap={gap:.2e}  one-sided gap={moved:.2e}")


def check_weight_matching_recovers_permutation() -> None:
    tensors = _fill(_init_tensors(7), 8)
    perm = random_permutation(tensors, np.random.default_rng(9))
    permuted = apply_permutation(tensors, perm)
    recovered = weight_matching(tensors, permuted, max_iter=100, seed=0)
    expected = invert_permutation(perm)
    for name in expected:
        _require(
            np.array_equal(recovered[name], expected[name]),
            f"weight matching missed {name}",
        )
    aligned = apply_permutation(permuted, recovered)
    obs = jnp.asarray(_probe(10, 32))
    mu_a, log_std_a = apply_actor(variables_from_tensors(tensors), obs)
    mu_b, log_std_b = apply_actor(variables_from_tensors(aligned), obs)
    gap = max(
        _max_abs(jax.device_get(mu_a), jax.device_get(mu_b)),
        _max_abs(jax.device_get(log_std_a), jax.device_get(log_std_b)),
    )
    _require(gap < 1e-4, f"aligned copy changed the actor by {gap}")
    print("weight matching recovered the planted permutation")


def check_scale_is_separate_and_exact() -> None:
    tensors = _fill(_init_tensors(11), 12, scale=0.2)
    canonical = canonicalize_leaky_scales(tensors)
    # Layer 0 is not a leaky-ReLU scale symmetry.
    _require(
        np.allclose(canonical["MLP_0/Dense_0/kernel"], tensors["MLP_0/Dense_0/kernel"]),
        "scale canonicalization changed the tanh layer",
    )
    obs = jnp.asarray(_probe(13, 32))
    mu_a, log_std_a = apply_actor(variables_from_tensors(tensors), obs)
    mu_b, log_std_b = apply_actor(variables_from_tensors(canonical), obs)
    gap = max(
        _max_abs(jax.device_get(mu_a), jax.device_get(mu_b)),
        _max_abs(jax.device_get(log_std_a), jax.device_get(log_std_b)),
    )
    _require(gap < 1e-4, f"scale canonicalization changed the actor by {gap}")
    column = canonical["MLP_0/Dense_1/kernel"]
    norms = np.linalg.norm(column, axis=0)
    _require(np.allclose(norms, 1.0, atol=1e-5), "leaky columns were not normalized")
    print(f"leaky-ReLU scale canonicalization preserves the actor  max gap={gap:.2e}")


def check_cka_permutation_invariant() -> None:
    rng = np.random.default_rng(14)
    left = rng.normal(size=(80, 30))
    order = rng.permutation(30)
    _require(abs(linear_cka(left, left) - 1.0) < 1e-8, "CKA(X, X) is not 1")
    _require(abs(linear_cka(left, left[:, order]) - 1.0) < 1e-8, "CKA changed under a neuron permutation")
    other = rng.normal(size=(80, 30))
    cross = linear_cka(left, other)
    _require(cross < 0.5, f"independent noise CKA was {cross}, expected a small value")
    tensors = _fill(_init_tensors(15), 15)
    perm = random_permutation(tensors, np.random.default_rng(16))
    obs = _probe(17, 40)
    _mu_a, _std_a, acts_a = distribution_on_probe(tensors, obs)
    _mu_b, _std_b, acts_b = distribution_on_probe(apply_permutation(tensors, perm), obs)
    for name in ACTIVATION_LAYERS:
        score = linear_cka(acts_a[name], acts_b[name])
        _require(abs(score - 1.0) < 1e-5, f"CKA of {name} after a weight permutation was {score}")
    print("linear CKA is unchanged by a neuron permutation")


def check_behavior_self_distance() -> None:
    rng = np.random.default_rng(18)
    mu = rng.normal(size=(20, 4))
    log_std = rng.normal(size=(20, 4))
    noise = rng.normal(size=(8, 20, 4))
    distance = behavior_distance(mu, log_std, mu, log_std, noise=noise)
    for key, value in distance.items():
        _require(abs(value) < 1e-8, f"{key} of a policy with itself was {value}")
    print("behavior distance of a policy with itself is 0")


def check_svcca_permutation_invariant() -> None:
    rng = np.random.default_rng(19)
    left = rng.normal(size=(400, 32))
    order = rng.permutation(32)
    same = svcca_similarity(left, left)
    permuted = svcca_similarity(left, left[:, order])
    _require(same > 0.99, f"SVCCA of identical activations was {same}")
    _require(permuted > 0.99, f"SVCCA after a neuron permutation was {permuted}")
    print(f"SVCCA identical={same:.4f}  permuted={permuted:.4f}")


def check_aligned_interpolation_preserves_function() -> None:
    tensors = _fill(_init_tensors(20), 21)
    perm = random_permutation(tensors, np.random.default_rng(22))
    permuted = apply_permutation(tensors, perm)
    recovered = weight_matching(tensors, permuted, max_iter=100, seed=1)
    aligned = apply_permutation(permuted, recovered)
    obs = jnp.asarray(_probe(23, 24))
    mu_a, log_std_a = apply_actor(variables_from_tensors(tensors), obs)
    mu_naive, _std_naive = apply_actor(variables_from_tensors(lerp(tensors, permuted, 0.5)), obs)
    mu_aligned, log_std_aligned = apply_actor(variables_from_tensors(lerp(tensors, aligned, 0.5)), obs)
    mu_a, log_std_a, mu_naive, mu_aligned, log_std_aligned = jax.device_get(
        (mu_a, log_std_a, mu_naive, mu_aligned, log_std_aligned)
    )
    aligned_gap = max(_max_abs(mu_a, mu_aligned), _max_abs(log_std_a, log_std_aligned))
    naive_gap = _max_abs(mu_a, mu_naive)
    _require(aligned_gap < 1e-4, f"aligned midpoint moved the actor by {aligned_gap}")
    _require(naive_gap > 1e-2, f"naive midpoint barely moved the actor ({naive_gap}); barrier test is weak")
    print(f"aligned midpoint gap={aligned_gap:.2e}  naive midpoint gap={naive_gap:.2e}")


def run_checks() -> int:
    checks = (
        check_forward_matches_apply,
        check_permutation_is_exact,
        check_weight_matching_recovers_permutation,
        check_scale_is_separate_and_exact,
        check_cka_permutation_invariant,
        check_behavior_self_distance,
        check_svcca_permutation_invariant,
        check_aligned_interpolation_preserves_function,
    )
    failed = 0
    for check in checks:
        try:
            check()
        except CheckFailure as exc:
            failed += 1
            print(f"FAIL {check.__name__}: {exc}", file=sys.stderr)
        except Exception as exc:
            failed += 1
            print(f"FAIL {check.__name__}: {type(exc).__name__}: {exc}", file=sys.stderr)
    if failed:
        print(f"{failed} check(s) failed", file=sys.stderr)
        return 1
    print(f"all {len(checks)} geometry checks passed")
    return 0
