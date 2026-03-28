"""Comparison metrics for partitions and dynamics traces."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np


def d_pair(partition_a: Sequence[Sequence[int]], partition_b: Sequence[Sequence[int]], n: int) -> float:
    if n <= 1:
        return 0.0

    def membership_map(partition: Sequence[Sequence[int]]) -> dict[int, int]:
        mapping: dict[int, int] = {}
        for cid, cluster in enumerate(partition):
            for p in cluster:
                mapping[int(p)] = cid
        return mapping

    ma = membership_map(partition_a)
    mb = membership_map(partition_b)
    disagree = 0
    total = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += 1
            same_a = ma.get(i) == ma.get(j)
            same_b = mb.get(i) == mb.get(j)
            if same_a != same_b:
                disagree += 1
    return float(disagree / total) if total else 0.0


def cluster_sizes(partition: Sequence[Sequence[int]]) -> list[int]:
    return sorted((len(cluster) for cluster in partition), reverse=True)


def compare_rule_results(
    *,
    initial_partition: Sequence[Sequence[int]],
    trace_ad: Mapping[str, Any],
    trace_es: Mapping[str, Any],
    n_players: int,
) -> dict[str, Any]:
    final_ad = trace_ad.get("final_partition") or []
    final_es = trace_es.get("final_partition") or []
    steps_ad = trace_ad.get("steps") or []
    steps_es = trace_es.get("steps") or []

    def final_V(trace: Mapping[str, Any]) -> float | None:
        steps = trace.get("steps")
        if isinstance(steps, Sequence) and steps:
            last = steps[-1]
            if isinstance(last, Mapping):
                try:
                    return float(last.get("V"))
                except (TypeError, ValueError):
                    return None
        return None

    init_V = None
    if isinstance(steps_ad, Sequence) and steps_ad:
        first = steps_ad[0]
        if isinstance(first, Mapping):
            try:
                init_V = float(first.get("V"))
            except (TypeError, ValueError):
                init_V = None

    return {
        "V_pi0": init_V,
        "V_ad": final_V(trace_ad),
        "V_es": final_V(trace_es),
        "steps_ad": int(trace_ad.get("num_steps", 0) or 0),
        "steps_es": int(trace_es.get("num_steps", 0) or 0),
        "clusters_ad": len(final_ad),
        "clusters_es": len(final_es),
        "d_pair_ad_es": d_pair(final_ad, final_es, n_players),
        "d_pair_pi0_ad": d_pair(initial_partition, final_ad, n_players),
        "d_pair_pi0_es": d_pair(initial_partition, final_es, n_players),
        "sizes_ad": cluster_sizes(final_ad),
        "sizes_es": cluster_sizes(final_es),
        "termination_ad": (trace_ad.get("termination") or {}).get("reason"),
        "termination_es": (trace_es.get("termination") or {}).get("reason"),
    }


def serialise_matrix_for_table(matrix: np.ndarray, names: Sequence[str], decimals: int = 4) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for i, name in enumerate(names):
        row: dict[str, object] = {"row": name}
        for j, col_name in enumerate(names):
            row[col_name] = round(float(matrix[i, j]), decimals)
        rows.append(row)
    return rows


__all__ = ["cluster_sizes", "compare_rule_results", "d_pair", "serialise_matrix_for_table"]
