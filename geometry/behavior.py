"""Distances between tanh-squashed diagonal Gaussian actors.

``mu`` and ``log_std`` are the parameters after the SAC clip. The deterministic
action used at evaluation is ``tanh(mu)``, which is not the mean of the
squashed Gaussian. ``E[tanh(mu + std * eps)]`` is reported separately and uses
one shared noise tensor so the Monte Carlo error is paired.

KL of the squashed policies equals KL of the pre-squash Gaussians because tanh
is applied identically to both and is a diffeomorphism onto ``(-1, 1)^4``.
"""

from __future__ import annotations

import numpy as np


def gaussian_kl(mu_p, log_std_p, mu_q, log_std_q) -> np.ndarray:
    """KL(p || q) per row, summed over the four action dimensions."""
    var_p = np.exp(2.0 * np.asarray(log_std_p, dtype=np.float64))
    var_q = np.exp(2.0 * np.asarray(log_std_q, dtype=np.float64))
    mu_p = np.asarray(mu_p, dtype=np.float64)
    mu_q = np.asarray(mu_q, dtype=np.float64)
    log_std_p = np.asarray(log_std_p, dtype=np.float64)
    log_std_q = np.asarray(log_std_q, dtype=np.float64)
    per_dim = var_p / var_q + (mu_p - mu_q) ** 2 / var_q - 1.0 + 2.0 * (log_std_q - log_std_p)
    return 0.5 * np.sum(per_dim, axis=-1)


def behavior_distance(mu_a, log_std_a, mu_b, log_std_b, *, noise: np.ndarray | None = None) -> dict[str, float]:
    mu_a = np.asarray(mu_a, dtype=np.float64)
    mu_b = np.asarray(mu_b, dtype=np.float64)
    log_std_a = np.asarray(log_std_a, dtype=np.float64)
    log_std_b = np.asarray(log_std_b, dtype=np.float64)
    kl_ab = gaussian_kl(mu_a, log_std_a, mu_b, log_std_b)
    kl_ba = gaussian_kl(mu_b, log_std_b, mu_a, log_std_a)
    action_a = np.tanh(mu_a)
    action_b = np.tanh(mu_b)
    result = {
        "sym_kl": float(np.mean(0.5 * (kl_ab + kl_ba))),
        "mu_l2": float(np.mean(np.linalg.norm(mu_a - mu_b, axis=-1))),
        "log_std_l2": float(np.mean(np.linalg.norm(log_std_a - log_std_b, axis=-1))),
        "deterministic_action_l2": float(np.mean(np.linalg.norm(action_a - action_b, axis=-1))),
    }
    if noise is not None:
        # noise is (samples, batch, action). The same draws are used for both policies.
        std_a = np.exp(log_std_a)
        std_b = np.exp(log_std_b)
        mean_a = np.mean(np.tanh(mu_a + noise * std_a), axis=0)
        mean_b = np.mean(np.tanh(mu_b + noise * std_b), axis=0)
        result["squashed_mean_l2"] = float(np.mean(np.linalg.norm(mean_a - mean_b, axis=-1)))
    return result
