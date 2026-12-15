"""SVCCA on a few actor pairs, via the archived Google implementation.

``third_party/svcca`` is Apache-2.0. ``get_pca`` and ``get_cca_similarity``
are called, not reimplemented. Their convention is neurons by datapoints, and
they require strictly more datapoints than neurons.

The score is the mean of the leading canonical correlations, using the
repository's own ``threshold`` on the sum of correlations (default 0.98).
Before CCA, each side is reduced by their PCA to the leading components that
explain ``variance`` of the centered activations (the SV step, default 0.99).
This is an extra analysis. Linear CKA remains the metric computed for every pair.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_SVCCA_DIR = Path(__file__).resolve().parents[1] / "third_party" / "svcca"
if str(_SVCCA_DIR) not in sys.path:
    sys.path.insert(0, str(_SVCCA_DIR))

import cca_core  # noqa: E402
import numpy_pca  # noqa: E402


def _scores_from_pca(activations: np.ndarray, variance: float) -> np.ndarray:
    """Return principal-component scores with shape ``(components, datapoints)``."""
    if activations.shape[0] >= activations.shape[1]:
        raise ValueError(
            f"SVCCA needs more observations than neurons, got neurons={activations.shape[0]} "
            f"observations={activations.shape[1]}"
        )
    decomposition = numpy_pca.get_pca(activations, compute_dirns=False)
    singular = np.asarray(decomposition["eigenvals"], dtype=np.float64)
    energy = singular**2
    total = float(np.sum(energy))
    if total <= 0.0:
        raise ValueError("activations have zero variance")
    cumulative = np.cumsum(energy) / total
    keep = int(np.searchsorted(cumulative, variance) + 1)
    keep = max(1, min(keep, singular.shape[0], activations.shape[1] - 1))
    centered = activations - np.mean(activations, axis=1, keepdims=True)
    scores = np.asarray(decomposition["neuron_coefs"][:keep], dtype=np.float64) @ centered
    return scores


def svcca_similarity(
    left: np.ndarray,
    right: np.ndarray,
    *,
    variance: float = 0.99,
    threshold: float = 0.98,
) -> float:
    """``left`` and ``right`` are ``(observations, neurons)``."""
    acts_left = np.asarray(left, dtype=np.float64).T
    acts_right = np.asarray(right, dtype=np.float64).T
    reduced_left = _scores_from_pca(acts_left, variance)
    reduced_right = _scores_from_pca(acts_right, variance)
    result = cca_core.get_cca_similarity(
        reduced_left,
        reduced_right,
        epsilon=1e-10,
        threshold=threshold,
        compute_coefs=True,
        compute_dirns=False,
        verbose=False,
    )
    return float(result["mean"][0])
