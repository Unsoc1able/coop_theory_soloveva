"""Utilities for structural comparison and coalition drill-down analytics."""

from __future__ import annotations

import math
from statistics import median
from typing import Any, Mapping, Sequence

import numpy as np

from .game import canonicalize_partition, coalition_value, evaluate_partition_state
from .metrics import d_pair


def build_structure_id(scenario_id: str, kind: str) -> str:
    return f"{str(scenario_id)}::{str(kind)}"


def parse_structure_id(value: str) -> tuple[str | None, str | None]:
    raw = str(value or "")
    if "::" not in raw:
        return None, None
    scenario_id, kind = raw.split("::", 1)
    scenario_id = scenario_id.strip()
    kind = kind.strip()
    if not scenario_id or not kind:
        return None, None
    return scenario_id, kind


def is_compatible_company_universe(a_names: Sequence[str], b_names: Sequence[str]) -> bool:
    if len(a_names) != len(b_names):
        return False
    a = [str(x) for x in a_names]
    b = [str(x) for x in b_names]
    if a == b:
        return True
    if len(set(a)) != len(a) or len(set(b)) != len(b):
        return False
    return set(a) == set(b)


def _reindex_partition(
    partition: Sequence[Sequence[int]],
    source_names: Sequence[str],
    target_names: Sequence[str],
) -> list[list[int]]:
    if list(source_names) == list(target_names):
        return canonicalize_partition(partition)
    index_by_name = {str(name): idx for idx, name in enumerate(target_names)}
    remapped: list[list[int]] = []
    for cluster in partition:
        mapped: list[int] = []
        for raw_idx in cluster:
            idx = int(raw_idx)
            if 0 <= idx < len(source_names):
                player_name = str(source_names[idx])
                if player_name in index_by_name:
                    mapped.append(index_by_name[player_name])
        if mapped:
            remapped.append(sorted(set(mapped)))
    return canonicalize_partition(remapped)


def compare_structures(
    part_a: Sequence[Sequence[int]],
    names_a: Sequence[str],
    part_b: Sequence[Sequence[int]],
    names_b: Sequence[str],
) -> tuple[float | None, str | None, list[list[int]] | None, list[list[int]] | None, list[str] | None]:
    if not is_compatible_company_universe(names_a, names_b):
        return None, "different company universe", None, None, None
    base_names = [str(x) for x in names_a]
    aligned_a = _reindex_partition(part_a, names_a, base_names)
    aligned_b = _reindex_partition(part_b, names_b, base_names)
    value = d_pair(aligned_a, aligned_b, len(base_names))
    return float(value), None, aligned_a, aligned_b, base_names


def _membership(partition: Sequence[Sequence[int]], n: int) -> list[int]:
    mem = [-1] * n
    for cid, cluster in enumerate(partition):
        for raw_idx in cluster:
            idx = int(raw_idx)
            if 0 <= idx < n:
                mem[idx] = cid
    return mem


def company_change_scores(
    part_a: Sequence[Sequence[int]],
    part_b: Sequence[Sequence[int]],
    names: Sequence[str],
) -> list[dict[str, Any]]:
    n = len(names)
    if n <= 1:
        return [{"company": str(names[i]), "score": 0.0, "disagree_pairs_count": 0, "disagree_share": 0.0} for i in range(n)]
    ma = _membership(part_a, n)
    mb = _membership(part_b, n)
    rows: list[dict[str, Any]] = []
    for i, name in enumerate(names):
        disagree = 0
        for j in range(n):
            if i == j:
                continue
            same_a = ma[i] == ma[j]
            same_b = mb[i] == mb[j]
            if same_a != same_b:
                disagree += 1
        share = disagree / float(n - 1)
        rows.append(
            {
                "company": str(name),
                "score": float(share),
                "disagree_pairs_count": int(disagree),
                "disagree_share": float(share),
            }
        )
    rows.sort(key=lambda row: (-float(row["score"]), str(row["company"])))
    return rows


def pair_disagreement_tables(
    part_a: Sequence[Sequence[int]],
    part_b: Sequence[Sequence[int]],
    names: Sequence[str],
) -> dict[str, list[dict[str, Any]]]:
    n = len(names)
    ma = _membership(part_a, n)
    mb = _membership(part_b, n)
    together_apart: list[dict[str, Any]] = []
    apart_together: list[dict[str, Any]] = []
    for i in range(n):
        for j in range(i + 1, n):
            same_a = ma[i] == ma[j]
            same_b = mb[i] == mb[j]
            if same_a and not same_b:
                together_apart.append(
                    {
                        "company_i": str(names[i]),
                        "company_j": str(names[j]),
                        "status_before": "together",
                        "status_after": "apart",
                    }
                )
            elif (not same_a) and same_b:
                apart_together.append(
                    {
                        "company_i": str(names[i]),
                        "company_j": str(names[j]),
                        "status_before": "apart",
                        "status_after": "together",
                    }
                )
    return {
        "together_apart": together_apart,
        "apart_together": apart_together,
    }


def pairwise_dpair_matrix(structures: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    labels = [str(item.get("id", f"s{idx}")) for idx, item in enumerate(structures)]
    n = len(labels)
    matrix = np.full((n, n), np.nan, dtype=float)
    reasons = [["" for _ in range(n)] for _ in range(n)]
    compatibility = [[False for _ in range(n)] for _ in range(n)]
    for i in range(n):
        matrix[i, i] = 0.0
        compatibility[i][i] = True
    for i in range(n):
        left = structures[i]
        left_part = left.get("partition", [])
        left_names = left.get("company_names", [])
        for j in range(i + 1, n):
            right = structures[j]
            right_part = right.get("partition", [])
            right_names = right.get("company_names", [])
            value, reason, *_ = compare_structures(
                left_part if isinstance(left_part, Sequence) else [],
                left_names if isinstance(left_names, Sequence) else [],
                right_part if isinstance(right_part, Sequence) else [],
                right_names if isinstance(right_names, Sequence) else [],
            )
            if value is None:
                reasons[i][j] = str(reason or "incompatible")
                reasons[j][i] = str(reason or "incompatible")
                continue
            matrix[i, j] = float(value)
            matrix[j, i] = float(value)
            compatibility[i][j] = True
            compatibility[j][i] = True
    return {
        "labels": labels,
        "matrix": matrix.tolist(),
        "reason_matrix": reasons,
        "compatibility": compatibility,
    }


def structure_card_metrics(
    partition: Sequence[Sequence[int]],
    A: np.ndarray,
    names: Sequence[str],
    *,
    rule: str,
    steps_to_stable: int,
) -> dict[str, Any]:
    safe_partition = canonicalize_partition(partition)
    state = evaluate_partition_state(str(rule), safe_partition, A, names)
    sizes = [len(cluster) for cluster in safe_partition]
    coalitions = state.get("coalition_values", []) if isinstance(state.get("coalition_values"), Sequence) else []
    payoffs = state.get("payoffs", []) if isinstance(state.get("payoffs"), Sequence) else []
    payoff_by_player: dict[int, float] = {}
    for row in payoffs:
        if not isinstance(row, Mapping):
            continue
        idx = int(row.get("player_idx", -1))
        if idx >= 0:
            payoff_by_player[idx] = float(row.get("u", 0.0) or 0.0)
    coalition_rows: list[dict[str, Any]] = []
    for row in coalitions:
        if not isinstance(row, Mapping):
            continue
        members = [int(x) for x in row.get("members_idx", [])] if isinstance(row.get("members_idx"), Sequence) else []
        values = [float(payoff_by_player.get(idx, 0.0)) for idx in members]
        u_bar = float(sum(values) / len(values)) if values else 0.0
        var_ad = float(row.get("var_ad", 0.0) or 0.0) if str(rule) == "AD" else 0.0
        coalition_rows.append(
            {
                "cluster_id": int(row.get("cluster_id", 0) or 0),
                "cluster": row.get("cluster", ""),
                "size": int(row.get("size", len(members)) or len(members)),
                "v_C": float(row.get("v_C", 0.0) or 0.0),
                "u_bar": u_bar,
                "var_A": var_ad,
            }
        )
    if sizes:
        mean_size = float(sum(sizes) / len(sizes))
        median_size = float(median(sizes))
        max_size = int(max(sizes))
    else:
        mean_size = 0.0
        median_size = 0.0
        max_size = 0
    var_values = [float(row.get("var_A", 0.0) or 0.0) for row in coalition_rows]
    ubar_values = [float(row.get("u_bar", 0.0) or 0.0) for row in coalition_rows]
    return {
        "V": float(state.get("V", 0.0) or 0.0),
        "rule": str(rule),
        "num_coalitions": len(safe_partition),
        "sizes": sorted(sizes, reverse=True),
        "size_mean": mean_size,
        "size_median": median_size,
        "size_max": max_size,
        "steps_to_stable": int(steps_to_stable),
        "u_bar_mean": float(sum(ubar_values) / len(ubar_values)) if ubar_values else 0.0,
        "var_A_mean": float(sum(var_values) / len(var_values)) if var_values else 0.0,
        "coalitions": coalition_rows,
    }


def coalition_drilldown(
    partition: Sequence[Sequence[int]],
    cluster_id: int,
    A: np.ndarray,
    names: Sequence[str],
    *,
    rule: str,
) -> dict[str, Any]:
    safe_partition = canonicalize_partition(partition)
    idx = int(cluster_id) - 1
    if idx < 0 or idx >= len(safe_partition):
        return {
            "summary": {},
            "members": [],
            "internal_links": [],
            "external_links": [],
        }
    cluster = safe_partition[idx]
    others = sorted({i for i in range(A.shape[0]) if i not in set(cluster)})
    state = evaluate_partition_state(str(rule), safe_partition, A, names)
    payoffs = state.get("payoffs", []) if isinstance(state.get("payoffs"), Sequence) else []
    payoff_by_player = {
        int(row.get("player_idx", -1)): float(row.get("u", 0.0) or 0.0)
        for row in payoffs
        if isinstance(row, Mapping) and int(row.get("player_idx", -1)) >= 0
    }
    members_rows: list[dict[str, Any]] = []
    for member in cluster:
        internal_sum = float(sum(float(A[member, j]) for j in cluster if j != member))
        external_sum = float(sum(float(A[member, j]) for j in others))
        members_rows.append(
            {
                "player_idx": int(member),
                "player": str(names[int(member)]) if 0 <= int(member) < len(names) else str(member),
                "u_i": float(payoff_by_player.get(int(member), 0.0)),
                "internal_sum_A": internal_sum,
                "external_sum_A": external_sum,
            }
        )
    values = [float(row.get("u_i", 0.0) or 0.0) for row in members_rows]
    mean_u = float(sum(values) / len(values)) if values else 0.0
    var_u = float(sum((x - mean_u) ** 2 for x in values) / len(values)) if values else 0.0

    internal_links: list[dict[str, Any]] = []
    for i_pos, left in enumerate(cluster):
        for right in cluster[i_pos + 1 :]:
            internal_links.append(
                {
                    "company_i": str(names[int(left)]) if 0 <= int(left) < len(names) else str(left),
                    "company_j": str(names[int(right)]) if 0 <= int(right) < len(names) else str(right),
                    "a_ij": float(A[int(left), int(right)]),
                }
            )
    internal_links.sort(key=lambda row: (-abs(float(row["a_ij"])), row["company_i"], row["company_j"]))

    external_links: list[dict[str, Any]] = []
    for inside in cluster:
        for outside in others:
            external_links.append(
                {
                    "inside_company": str(names[int(inside)]) if 0 <= int(inside) < len(names) else str(inside),
                    "outside_company": str(names[int(outside)]) if 0 <= int(outside) < len(names) else str(outside),
                    "a_ij": float(A[int(inside), int(outside)]),
                }
            )
    external_links.sort(key=lambda row: (-abs(float(row["a_ij"])), row["inside_company"], row["outside_company"]))

    summary = {
        "cluster_id": int(cluster_id),
        "cluster_label": "{" + ", ".join(str(names[int(i)]) for i in cluster if 0 <= int(i) < len(names)) + "}",
        "size": len(cluster),
        "v_C": float(coalition_value(cluster, A)),
        "mean_u": mean_u,
        "var_u": var_u if str(rule) == "AD" else 0.0,
        "rule": str(rule),
    }
    return {
        "summary": summary,
        "members": members_rows,
        "internal_links": internal_links,
        "external_links": external_links,
    }


def borderline_candidates(
    partition: Sequence[Sequence[int]],
    cluster_id: int,
    A: np.ndarray,
    names: Sequence[str],
    *,
    rule: str,
    top_k: int = 15,
) -> dict[str, list[dict[str, Any]]]:
    safe_partition = canonicalize_partition(partition)
    idx = int(cluster_id) - 1
    if idx < 0 or idx >= len(safe_partition):
        return {"incoming": [], "outgoing": []}
    state = evaluate_partition_state(str(rule), safe_partition, A, names)
    rows = state.get("candidates", []) if isinstance(state.get("candidates"), Sequence) else []
    incoming: list[dict[str, Any]] = []
    outgoing: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        source_idx = row.get("source_cluster_index")
        target_idx = row.get("target_cluster_index")
        target_kind = str(row.get("target_kind", "cluster"))
        base = {
            "player": row.get("player"),
            "source_cluster": row.get("source_cluster"),
            "target_cluster": row.get("target_cluster"),
            "delta": float(row.get("delta", 0.0) or 0.0),
            "u_before": float(row.get("u_before", 0.0) or 0.0),
            "u_after": float(row.get("u_after", 0.0) or 0.0),
            "profitable": bool(row.get("profitable", False)),
        }
        if target_kind == "cluster" and isinstance(target_idx, int) and int(target_idx) == idx and source_idx != idx:
            incoming.append(base)
        if isinstance(source_idx, int) and int(source_idx) == idx:
            if target_kind == "singleton" or (isinstance(target_idx, int) and int(target_idx) != idx):
                outgoing.append(base)
    incoming.sort(key=lambda row: (-abs(float(row.get("delta", 0.0) or 0.0)), -float(row.get("delta", 0.0) or 0.0), str(row.get("player", ""))))
    outgoing.sort(key=lambda row: (-abs(float(row.get("delta", 0.0) or 0.0)), -float(row.get("delta", 0.0) or 0.0), str(row.get("player", ""))))
    return {"incoming": incoming[:top_k], "outgoing": outgoing[:top_k]}


def dpair_interpretation(value: float) -> str:
    if not math.isfinite(value):
        return "incompatible"
    if value == 0.0:
        return "идентичная структура"
    if value <= 0.2:
        return "слабая перестройка"
    if value <= 0.5:
        return "умеренная перестройка"
    return "сильная перестройка"


__all__ = [
    "borderline_candidates",
    "build_structure_id",
    "coalition_drilldown",
    "company_change_scores",
    "compare_structures",
    "dpair_interpretation",
    "is_compatible_company_universe",
    "pair_disagreement_tables",
    "pairwise_dpair_matrix",
    "parse_structure_id",
    "structure_card_metrics",
]
