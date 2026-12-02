"""Structural shift indicators: measure whether semantic stress causes
significant internal representation rearrangement.

Indicators:
  - Layerwise cosine similarity: per-layer cosine sim between agree/stress mean reps
  - Crash layer: the layer with the largest cosine similarity drop
  - Representation drift: L2 norm of mean representation difference per layer
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ShiftProfile:
    """Container for structural shift analysis results."""

    cosine_similarities: np.ndarray  # per-layer cosine sim values
    cosine_drops: np.ndarray  # per-layer drop from previous layer
    crash_layer: int  # layer index with max drop
    crash_magnitude: float  # magnitude of the max drop
    drift_magnitudes: np.ndarray  # per-layer L2 drift


@dataclass
class ContrastiveCrashLayerProfile:
    """Crash-layer detection from a stress-vs-preserve contrast profile."""

    layers: list[int]
    contrast_scores: np.ndarray
    smoothed_scores: np.ndarray
    peak_layer: int | None
    peak_value: float | None
    prominence: float | None
    crash_layer: int | None
    salience_threshold: float
    prominence_threshold: float


def layerwise_cosine_similarity(
    states_a: dict[int, np.ndarray],
    states_b: dict[int, np.ndarray],
) -> np.ndarray:
    """Compute cosine similarity between mean representations at each layer.

    Args:
        states_a: dict mapping layer_idx -> (n_tokens, hidden_dim).
        states_b: dict mapping layer_idx -> (n_tokens, hidden_dim).

    Returns:
        Array of cosine similarities, one per layer (sorted by layer index).
    """
    layers = sorted(set(states_a.keys()) & set(states_b.keys()))
    sims = []
    for layer in layers:
        mean_a = states_a[layer].mean(axis=0)
        mean_b = states_b[layer].mean(axis=0)
        norm_a = np.linalg.norm(mean_a)
        norm_b = np.linalg.norm(mean_b)
        if norm_a == 0 or norm_b == 0:
            sims.append(0.0)
        else:
            sims.append(float(np.dot(mean_a, mean_b) / (norm_a * norm_b)))
    return np.array(sims)


def find_crash_layer(cosine_profile: np.ndarray) -> tuple[int, float]:
    """Identify the layer with the maximum cosine similarity drop.

    Args:
        cosine_profile: array of per-layer cosine similarities.

    Returns:
        Tuple of (crash_layer_index, drop_magnitude).
        Drop is computed as difference from the previous layer.
    """
    if len(cosine_profile) < 2:
        return 0, 0.0

    drops = np.diff(cosine_profile)  # negative values = drops
    crash_idx = int(np.argmin(drops))
    crash_magnitude = float(-drops[crash_idx])  # positive = bigger drop

    return crash_idx + 1, crash_magnitude  # +1 because diff shifts index


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) == 0:
        return values.copy()
    if window % 2 == 0:
        raise ValueError("smooth_window must be odd so the peak stays centered")
    radius = window // 2
    smoothed = np.zeros_like(values, dtype=float)
    for idx in range(len(values)):
        start = max(0, idx - radius)
        stop = min(len(values), idx + radius + 1)
        smoothed[idx] = float(np.mean(values[start:stop]))
    return smoothed


def _shared_profile(
    stress_scores: dict[int, float] | np.ndarray | list[float],
    preserve_scores: dict[int, float] | np.ndarray | list[float],
    *,
    layer_indices: list[int] | None = None,
) -> tuple[list[int], np.ndarray, np.ndarray]:
    if isinstance(stress_scores, dict) and isinstance(preserve_scores, dict):
        layers = sorted(set(stress_scores) & set(preserve_scores))
        stress = np.asarray([float(stress_scores[layer]) for layer in layers], dtype=float)
        preserve = np.asarray([float(preserve_scores[layer]) for layer in layers], dtype=float)
        return layers, stress, preserve

    stress = np.asarray(stress_scores, dtype=float)
    preserve = np.asarray(preserve_scores, dtype=float)
    n = min(len(stress), len(preserve))
    stress = stress[:n]
    preserve = preserve[:n]
    if layer_indices is None:
        layers = list(range(n))
    else:
        if len(layer_indices) < n:
            raise ValueError("layer_indices must cover the shared profile length")
        layers = list(layer_indices[:n])
    return layers, stress, preserve


def detect_contrastive_crash_layer(
    stress_scores: dict[int, float] | np.ndarray | list[float],
    preserve_scores: dict[int, float] | np.ndarray | list[float],
    *,
    layer_indices: list[int] | None = None,
    smooth_window: int = 1,
    salience_threshold: float = 0.0,
    prominence_threshold: float = 0.0,
) -> ContrastiveCrashLayerProfile:
    """Detect a crash layer from a stress-minus-preserve layerwise profile.

    The contrast score at layer `l` is:
      mean_instability(stress, l) - mean_instability(preserve, l)

    A layer is accepted as the crash layer only if the contrast peak exceeds
    both a salience threshold and a local-prominence threshold.
    """
    layers, stress, preserve = _shared_profile(
        stress_scores,
        preserve_scores,
        layer_indices=layer_indices,
    )
    if not layers:
        return ContrastiveCrashLayerProfile(
            layers=[],
            contrast_scores=np.asarray([], dtype=float),
            smoothed_scores=np.asarray([], dtype=float),
            peak_layer=None,
            peak_value=None,
            prominence=None,
            crash_layer=None,
            salience_threshold=salience_threshold,
            prominence_threshold=prominence_threshold,
        )

    contrast = stress - preserve
    smoothed = _moving_average(contrast, smooth_window)
    peak_idx = int(np.argmax(smoothed))
    peak_layer = layers[peak_idx]
    peak_value = float(smoothed[peak_idx])
    neighbors: list[float] = []
    if peak_idx > 0:
        neighbors.append(float(smoothed[peak_idx - 1]))
    if peak_idx + 1 < len(smoothed):
        neighbors.append(float(smoothed[peak_idx + 1]))
    neighbor_max = max(neighbors) if neighbors else 0.0
    prominence = float(peak_value - neighbor_max)

    crash_layer: int | None = None
    if peak_value > salience_threshold and prominence > prominence_threshold:
        crash_layer = peak_layer

    return ContrastiveCrashLayerProfile(
        layers=layers,
        contrast_scores=contrast,
        smoothed_scores=smoothed,
        peak_layer=peak_layer,
        peak_value=peak_value,
        prominence=prominence,
        crash_layer=crash_layer,
        salience_threshold=salience_threshold,
        prominence_threshold=prominence_threshold,
    )


def representation_drift(
    states_a: dict[int, np.ndarray],
    states_b: dict[int, np.ndarray],
) -> np.ndarray:
    """Compute L2 norm of mean representation difference at each layer.

    Args:
        states_a: dict mapping layer_idx -> (n_tokens, hidden_dim).
        states_b: dict mapping layer_idx -> (n_tokens, hidden_dim).

    Returns:
        Array of drift magnitudes, one per layer.
    """
    layers = sorted(set(states_a.keys()) & set(states_b.keys()))
    drifts = []
    for layer in layers:
        mean_a = states_a[layer].mean(axis=0)
        mean_b = states_b[layer].mean(axis=0)
        drifts.append(float(np.linalg.norm(mean_a - mean_b)))
    return np.array(drifts)


def compute_shift_profile(
    states_agree: dict[int, np.ndarray],
    states_stress: dict[int, np.ndarray],
) -> ShiftProfile:
    """Compute full structural shift profile between agree and stress conditions.

    Args:
        states_agree: layerwise hidden states under agree condition.
        states_stress: layerwise hidden states under stress condition.

    Returns:
        ShiftProfile with all shift indicators.
    """
    cosines = layerwise_cosine_similarity(states_agree, states_stress)

    # Compute drops (negative diff = similarity decrease)
    if len(cosines) > 1:
        drops = -np.diff(cosines)  # positive = drop
        drops = np.concatenate([[0.0], drops])  # pad first layer
    else:
        drops = np.array([0.0])

    crash_layer, crash_mag = find_crash_layer(cosines)
    drifts = representation_drift(states_agree, states_stress)

    return ShiftProfile(
        cosine_similarities=cosines,
        cosine_drops=drops,
        crash_layer=crash_layer,
        crash_magnitude=crash_mag,
        drift_magnitudes=drifts,
    )
