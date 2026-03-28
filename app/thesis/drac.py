"""DRAC clustering implementation with a detailed execution trace."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def compute_eta(S: np.ndarray) -> np.ndarray:
    if S.size == 0:
        return np.zeros(S.shape[0], dtype=float)
    tmp = np.asarray(S, dtype=float).copy()
    np.fill_diagonal(tmp, 0.0)
    return 0.5 * tmp.sum(axis=1)


def _canonical_clusters(clusters: list[list[int]]) -> list[list[int]]:
    normalised = [sorted(set(cluster)) for cluster in clusters if cluster]
    normalised.sort(key=lambda c: (c[0], len(c), tuple(c)))
    return normalised


def drac_clustering(
    S: np.ndarray,
    *,
    delta: float = 0.75,
    gamma: float = 0.85,
) -> dict[str, Any]:
    n = int(S.shape[0])
    if n == 0:
        return {
            "clusters": [],
            "noise": [],
            "eta": [],
            "g_M": 0.0,
            "trace": [],
        }

    eta = compute_eta(S)
    g_M = float(np.max(eta)) if eta.size else 0.0
    unassigned = set(range(n))
    clusters: list[list[int]] = []
    noise: list[int] = []
    trace: list[dict[str, Any]] = []

    while unassigned:
        ordered = sorted(unassigned)
        center = max(ordered, key=lambda idx: (float(eta[idx]), -idx))
        l_M = float(eta[center])
        beta = float(delta * math.sqrt(l_M / g_M)) if g_M > 1e-12 and l_M > 0 else 0.0
        cluster = [center]
        queue = [center]
        unassigned.remove(center)

        queue_events: list[dict[str, Any]] = []
        while queue:
            q = queue.pop(0)
            attached: list[dict[str, Any]] = []
            for j in sorted(list(unassigned)):
                sij = float(S[q, j])
                if sij + 1e-12 < beta:
                    continue
                unassigned.remove(j)
                cluster.append(j)
                can_expand = bool(float(eta[j]) + 1e-12 >= gamma * l_M)
                if can_expand:
                    queue.append(j)
                attached.append(
                    {
                        "from": q,
                        "added": j,
                        "s_qj": sij,
                        "eta_j": float(eta[j]),
                        "gamma_lM": float(gamma * l_M),
                        "queued": can_expand,
                    }
                )
            queue_events.append({"q": q, "attachments": attached})

        cluster = sorted(cluster)
        is_noise = len(cluster) == 1
        if is_noise:
            noise.extend(cluster)
        clusters.append(cluster)
        trace.append(
            {
                "center": center,
                "l_M": l_M,
                "beta": beta,
                "cluster": cluster,
                "is_noise": is_noise,
                "queue_events": queue_events,
                "remaining_after": sorted(unassigned),
            }
        )

    clusters = _canonical_clusters(clusters)
    noise = sorted(set(noise))
    return {
        "clusters": clusters,
        "noise": noise,
        "eta": eta.tolist(),
        "g_M": g_M,
        "trace": trace,
    }


__all__ = ["compute_eta", "drac_clustering"]
