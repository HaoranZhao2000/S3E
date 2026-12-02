"""Compression indicators: measure whether representations collapse into
a low-dimensional subspace under semantic stress.

Indicators:
  - PC1 explained variance: fraction of variance along the first principal component
  - Participation Ratio (PR): effective dimensionality = (sum(lambda))^2 / sum(lambda^2)
  - k@90: minimum number of PCs needed to explain 90% of total variance
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA


@dataclass
class CompressionMetrics:
    """Container for compression indicator values."""

    pc1_variance: float  # fraction explained by PC1
    participation_ratio: float  # effective dimensionality
    k_at_90: int  # PCs needed for 90% variance
    eigenvalues: np.ndarray  # full eigenvalue spectrum


@dataclass
class CompressionDelta:
    """Change in compression metrics between agree and stress conditions."""

    delta_pc1: float  # positive = more compressed under stress
    delta_pr: float  # negative = more compressed under stress
    delta_k90: int  # negative = more compressed under stress
    agree_metrics: CompressionMetrics
    stress_metrics: CompressionMetrics


def _fallback_compression_metrics() -> CompressionMetrics:
    return CompressionMetrics(
        pc1_variance=1.0,
        participation_ratio=1.0,
        k_at_90=1,
        eigenvalues=np.array([0.0]),
    )


def _has_sufficient_variance(states: np.ndarray) -> bool:
    if states.shape[0] < 2:
        return False
    if not np.isfinite(states).all():
        return False
    centered = states - states.mean(axis=0, keepdims=True)
    return bool(np.isfinite(centered).all() and np.any(centered != 0))


def pc1_explained_variance(states: np.ndarray) -> float:
    """Compute fraction of variance explained by the first principal component.

    Args:
        states: array of shape (n_samples, hidden_dim).

    Returns:
        Fraction in [0, 1]. Higher = more anisotropic / compressed.
    """
    if not _has_sufficient_variance(states):
        return 1.0
    pca = PCA(n_components=min(states.shape))
    pca.fit(states)
    ratio = pca.explained_variance_ratio_
    if len(ratio) == 0 or not np.isfinite(ratio[0]):
        return 1.0
    return float(ratio[0])


def participation_ratio(states: np.ndarray) -> float:
    """Compute the participation ratio (effective dimensionality).

    PR = (sum(lambda_i))^2 / sum(lambda_i^2)

    Args:
        states: array of shape (n_samples, hidden_dim).

    Returns:
        PR value. Higher = more isotropic, lower = more compressed.
    """
    if not _has_sufficient_variance(states):
        return 1.0
    pca = PCA(n_components=min(states.shape))
    pca.fit(states)
    eigenvalues = pca.explained_variance_
    eigenvalues = eigenvalues[eigenvalues > 0]
    sum_sq = np.sum(eigenvalues) ** 2
    sq_sum = np.sum(eigenvalues**2)
    if sq_sum == 0:
        return 1.0
    return float(sum_sq / sq_sum)


def k_at_90(states: np.ndarray, threshold: float = 0.9) -> int:
    """Compute minimum k such that the top-k PCs explain >= threshold variance.

    Args:
        states: array of shape (n_samples, hidden_dim).
        threshold: cumulative variance threshold (default 0.9).

    Returns:
        k value. Lower = more compressed.
    """
    if not _has_sufficient_variance(states):
        return 1
    pca = PCA(n_components=min(states.shape))
    pca.fit(states)
    ratios = pca.explained_variance_ratio_
    if not np.isfinite(ratios).all():
        return 1
    cumvar = np.cumsum(ratios)
    indices = np.where(cumvar >= threshold)[0]
    if len(indices) == 0:
        return len(cumvar)
    return int(indices[0]) + 1


def compute_compression_metrics(states: np.ndarray) -> CompressionMetrics:
    """Compute all compression indicators for a set of hidden states.

    Args:
        states: array of shape (n_samples, hidden_dim).

    Returns:
        CompressionMetrics with all indicators.
    """
    if not _has_sufficient_variance(states):
        return _fallback_compression_metrics()

    n_components = min(states.shape)
    pca = PCA(n_components=n_components)
    pca.fit(states)

    eigenvalues = pca.explained_variance_
    ratios = pca.explained_variance_ratio_
    if not np.isfinite(eigenvalues).all() or not np.isfinite(ratios).all():
        return _fallback_compression_metrics()

    cumvar = np.cumsum(ratios)

    # k@90
    k90_indices = np.where(cumvar >= 0.9)[0]
    k90 = int(k90_indices[0]) + 1 if len(k90_indices) > 0 else n_components

    # PR
    pos_eig = eigenvalues[eigenvalues > 0]
    pr = float(np.sum(pos_eig) ** 2 / np.sum(pos_eig**2)) if len(pos_eig) > 0 else 1.0

    return CompressionMetrics(
        pc1_variance=float(ratios[0]),
        participation_ratio=pr,
        k_at_90=k90,
        eigenvalues=eigenvalues,
    )


def compute_compression_delta(
    states_agree: np.ndarray,
    states_stress: np.ndarray,
) -> CompressionDelta:
    """Compute the change in compression between agree and stress conditions.

    Args:
        states_agree: hidden states under agree condition, shape (n, d).
        states_stress: hidden states under stress condition, shape (n, d).

    Returns:
        CompressionDelta with per-indicator deltas.
    """
    m_agree = compute_compression_metrics(states_agree)
    m_stress = compute_compression_metrics(states_stress)

    return CompressionDelta(
        delta_pc1=m_stress.pc1_variance - m_agree.pc1_variance,
        delta_pr=m_stress.participation_ratio - m_agree.participation_ratio,
        delta_k90=m_stress.k_at_90 - m_agree.k_at_90,
        agree_metrics=m_agree,
        stress_metrics=m_stress,
    )
