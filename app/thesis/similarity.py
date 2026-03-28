"""Similarity matrices and matrix visualisation helpers for the thesis app."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np


def _as_array(data: Sequence[Sequence[float]] | Sequence[float] | None, *, ndim: int) -> np.ndarray:
    if data is None:
        return np.zeros((0, 0), dtype=float) if ndim == 2 else np.zeros(0, dtype=float)
    arr = np.asarray(data, dtype=float)
    if ndim == 2:
        if arr.ndim == 1 and arr.size:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2:
            return np.zeros((0, 0), dtype=float)
    return arr


def cosine_similarity_matrix(X: np.ndarray) -> np.ndarray:
    if X.size == 0:
        return np.zeros((X.shape[0], X.shape[0]), dtype=float)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    Xn = X / norms
    S = Xn @ Xn.T
    S = np.nan_to_num(S, nan=0.0, posinf=0.0, neginf=0.0)
    S = np.clip(S, 0.0, 1.0)
    np.fill_diagonal(S, 1.0)
    return S


def jaccard_similarity_matrix(B: np.ndarray) -> np.ndarray:
    if B.size == 0:
        return np.eye(B.shape[0], dtype=float)
    B = (B > 0).astype(int)
    intersection = B @ B.T
    row_sums = B.sum(axis=1)
    union = row_sums[:, None] + row_sums[None, :] - intersection
    with np.errstate(divide="ignore", invalid="ignore"):
        S = np.where(union > 0, intersection / union, 0.0)
    S = np.asarray(S, dtype=float)
    np.fill_diagonal(S, 1.0)
    return np.clip(S, 0.0, 1.0)


def timeline_correlation_similarity(
    series_list: Sequence[Sequence[float]],
    *,
    min_overlap: int = 3,
    neutral_similarity: float = 0.5,
) -> np.ndarray:
    n = len(series_list)
    S = np.full((n, n), neutral_similarity, dtype=float)
    np.fill_diagonal(S, 1.0)
    for i in range(n):
        xi = np.asarray(series_list[i], dtype=float)
        for j in range(i + 1, n):
            xj = np.asarray(series_list[j], dtype=float)
            L = min(xi.size, xj.size)
            if L < min_overlap:
                sij = neutral_similarity
            else:
                ai = xi[-L:]
                aj = xj[-L:]
                mask = np.isfinite(ai) & np.isfinite(aj)
                if mask.sum() < min_overlap:
                    sij = neutral_similarity
                else:
                    vi = ai[mask]
                    vj = aj[mask]
                    vi_centered = vi - vi.mean()
                    vj_centered = vj - vj.mean()
                    denom = float(np.linalg.norm(vi_centered) * np.linalg.norm(vj_centered))
                    if denom <= 1e-12:
                        sij = neutral_similarity
                    else:
                        r = float(np.clip((vi_centered @ vj_centered) / denom, -1.0, 1.0))
                        sij = (r + 1.0) / 2.0
            S[i, j] = sij
            S[j, i] = sij
    return np.clip(S, 0.0, 1.0)


def weighted_average_similarity(mats: Mapping[str, np.ndarray], weights: Mapping[str, float]) -> np.ndarray:
    keys = [key for key, mat in mats.items() if isinstance(mat, np.ndarray) and mat.size]
    if not keys:
        return np.zeros((0, 0), dtype=float)
    shape = mats[keys[0]].shape
    acc = np.zeros(shape, dtype=float)
    total = 0.0
    for key in keys:
        w = float(weights.get(key, 0.0))
        if w <= 0:
            continue
        mat = mats[key]
        if mat.shape != shape:
            continue
        acc += w * mat
        total += w
    if total <= 1e-12:
        acc = sum(mats[key] for key in keys) / max(len(keys), 1)
    else:
        acc /= total
    acc = np.clip(acc, 0.0, 1.0)
    np.fill_diagonal(acc, 1.0)
    return acc


def centered_weights_from_similarity(S: np.ndarray) -> tuple[float, np.ndarray]:
    n = S.shape[0]
    if n <= 1:
        return 0.0, np.zeros_like(S)
    upper = S[np.triu_indices(n, k=1)]
    mu = float(upper.mean()) if upper.size else 0.0
    A = np.asarray(S - mu, dtype=float)
    np.fill_diagonal(A, 0.0)
    return mu, A


def mds_from_similarity(S: np.ndarray, n_components: int = 2) -> np.ndarray:
    n = S.shape[0]
    if n == 0:
        return np.zeros((0, n_components), dtype=float)
    D = np.sqrt(np.clip(1.0 - S, 0.0, 1.0))
    D2 = D ** 2
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ D2 @ J
    eigvals, eigvecs = np.linalg.eigh(B)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    vals = np.maximum(eigvals[:n_components], 0.0)
    coords = eigvecs[:, :n_components] * np.sqrt(vals)
    if coords.shape[1] < n_components:
        pad = np.zeros((n, n_components - coords.shape[1]))
        coords = np.hstack([coords, pad])
    return coords


def compute_similarity_bundle(
    features: Mapping[str, Any],
    *,
    weights: Mapping[str, float] | None = None,
    min_overlap: int = 3,
    neutral_similarity: float = 0.5,
) -> dict[str, Any]:
    phase = _as_array(features.get("phase_profiles_norm"), ndim=2)
    areas = _as_array(features.get("research_area_profiles_norm"), ndim=2)
    status = _as_array(features.get("status_profiles_norm"), ndim=2)
    methodology = _as_array(features.get("methodology_profiles_norm"), ndim=2)
    population = _as_array(features.get("population_profiles_norm"), ndim=2)
    area_binary = np.asarray(features.get("area_binary", []), dtype=float)
    condition_binary = np.asarray(features.get("condition_binary", []), dtype=float)
    timeline_series = features.get("timeline_series", []) or []
    if area_binary.ndim == 1 and area_binary.size:
        area_binary = area_binary.reshape(1, -1)
    if condition_binary.ndim == 1 and condition_binary.size:
        condition_binary = condition_binary.reshape(1, -1)

    n = len(features.get("names", []))
    if phase.shape[0] != n:
        phase = np.zeros((n, max(phase.shape[1] if phase.ndim == 2 else 0, 0)), dtype=float)
    if areas.shape[0] != n:
        areas = np.zeros((n, max(areas.shape[1] if areas.ndim == 2 else 0, 0)), dtype=float)
    if status.shape[0] != n:
        status = np.zeros((n, max(status.shape[1] if status.ndim == 2 else 0, 0)), dtype=float)
    if methodology.shape[0] != n:
        methodology = np.zeros((n, max(methodology.shape[1] if methodology.ndim == 2 else 0, 0)), dtype=float)
    if population.shape[0] != n:
        population = np.zeros((n, max(population.shape[1] if population.ndim == 2 else 0, 0)), dtype=float)
    if area_binary.shape[0] != n:
        area_binary = np.zeros((n, 0), dtype=float)
    if condition_binary.shape[0] != n:
        condition_binary = np.zeros((n, 0), dtype=float)
    if len(timeline_series) != n:
        timeline_series = [[] for _ in range(n)]

    mats: dict[str, np.ndarray] = {
        "phase_cos": cosine_similarity_matrix(phase) if n else np.zeros((0, 0)),
        "area_cos": cosine_similarity_matrix(areas) if n else np.zeros((0, 0)),
        "area_jaccard": jaccard_similarity_matrix(area_binary) if n else np.zeros((0, 0)),
        "condition_jaccard": jaccard_similarity_matrix(condition_binary) if n else np.zeros((0, 0)),
        "timeline_corr": timeline_correlation_similarity(
            timeline_series,
            min_overlap=min_overlap,
            neutral_similarity=neutral_similarity,
        )
        if n
        else np.zeros((0, 0)),
        "status_cos": cosine_similarity_matrix(status) if n else np.zeros((0, 0)),
        "method_cos": cosine_similarity_matrix(methodology) if n else np.zeros((0, 0)),
        "population_cos": cosine_similarity_matrix(population) if n else np.zeros((0, 0)),
    }
    default_weights = {
        "phase_cos": 0.18,
        "area_cos": 0.24,
        "area_jaccard": 0.18,
        "timeline_corr": 0.10,
        "status_cos": 0.10,
        "method_cos": 0.12,
        "population_cos": 0.08,
        "condition_jaccard": 0.0,
    }
    merged_weights = {**default_weights, **(weights or {})}
    mats["weighted"] = weighted_average_similarity(mats, merged_weights)

    mu_by_metric: dict[str, float] = {}
    centered_by_metric: dict[str, list[list[float]]] = {}
    for key, S in mats.items():
        mu, A = centered_weights_from_similarity(S)
        mu_by_metric[key] = mu
        centered_by_metric[key] = A.tolist()

    coords = mds_from_similarity(mats["weighted"], n_components=2) if n else np.zeros((0, 2))

    return {
        "names": list(features.get("names", [])),
        "matrices": {key: value.tolist() for key, value in mats.items()},
        "centered_matrices": centered_by_metric,
        "mu_by_metric": mu_by_metric,
        "mds_coords": coords.tolist(),
        "weights": merged_weights,
        "available_metrics": list(mats.keys()),
        "feature_info": {
            "phase_labels": features.get("phase_labels", []),
            "research_area_labels": features.get("research_area_labels", []),
            "status_labels": features.get("status_labels", []),
            "condition_labels": features.get("condition_labels", []),
            "area_binary_labels": features.get("area_binary_labels", []),
            "condition_binary_source": features.get("condition_binary_source"),
            "methodology_labels": features.get("methodology_labels", []),
            "population_labels": features.get("population_labels", []),
        },
    }


def matrix_from_bundle(bundle: Mapping[str, Any], metric: str, *, centered: bool = False) -> np.ndarray:
    key = "centered_matrices" if centered else "matrices"
    matrices = bundle.get(key, {})
    if not isinstance(matrices, Mapping):
        return np.zeros((0, 0), dtype=float)
    return np.asarray(matrices.get(metric, []), dtype=float)


__all__ = [
    "centered_weights_from_similarity",
    "compute_similarity_bundle",
    "cosine_similarity_matrix",
    "jaccard_similarity_matrix",
    "matrix_from_bundle",
    "mds_from_similarity",
    "timeline_correlation_similarity",
    "weighted_average_similarity",
]
