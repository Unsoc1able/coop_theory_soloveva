"""Cooperative-game primitives, payoffs and move evaluation for the thesis model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .types import SharingRule

EPS = 1e-12


@dataclass(frozen=True)
class MoveRef:
    player_idx: int
    target_kind: str  # "cluster" | "singleton"
    target_cluster_index: int | None = None


def canonicalize_partition(partition: Iterable[Iterable[int]]) -> list[list[int]]:
    cleaned = [sorted({int(x) for x in cluster}) for cluster in partition if cluster]
    cleaned.sort(key=lambda c: (c[0], len(c), tuple(c)))
    return cleaned


def partition_signature(partition: Sequence[Sequence[int]]) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(cluster) for cluster in canonicalize_partition(partition))


def cluster_index_by_player(partition: Sequence[Sequence[int]], player_idx: int) -> int:
    for idx, cluster in enumerate(partition):
        if player_idx in cluster:
            return idx
    raise ValueError(f"Player index {player_idx} is not present in partition")


def cluster_membership_map(partition: Sequence[Sequence[int]]) -> dict[int, int]:
    result: dict[int, int] = {}
    for cid, cluster in enumerate(partition):
        for player in cluster:
            result[player] = cid
    return result


def coalition_value(cluster: Sequence[int], A: np.ndarray) -> float:
    members = sorted(cluster)
    total = 0.0
    for idx, i in enumerate(members):
        for j in members[idx + 1 :]:
            total += float(A[i, j])
    return total


def partition_values(partition: Sequence[Sequence[int]], A: np.ndarray) -> list[float]:
    return [coalition_value(cluster, A) for cluster in partition]


def total_partition_value(partition: Sequence[Sequence[int]], A: np.ndarray) -> float:
    return float(sum(partition_values(partition, A)))


def payoffs_ad(partition: Sequence[Sequence[int]], A: np.ndarray) -> list[float]:
    n = A.shape[0]
    u = [0.0] * n
    for cluster in partition:
        for i in cluster:
            s = 0.0
            for j in cluster:
                if j == i:
                    continue
                s += float(A[i, j])
            u[i] = 0.5 * s
    return u


def payoffs_es(partition: Sequence[Sequence[int]], A: np.ndarray) -> list[float]:
    n = A.shape[0]
    u = [0.0] * n
    for cluster in partition:
        value = coalition_value(cluster, A)
        size = len(cluster)
        share = value / size if size else 0.0
        for i in cluster:
            u[i] = share
    return u


def payoffs(rule: SharingRule, partition: Sequence[Sequence[int]], A: np.ndarray) -> list[float]:
    if rule == "AD":
        return payoffs_ad(partition, A)
    if rule == "ES":
        return payoffs_es(partition, A)
    raise ValueError(f"Unsupported rule: {rule}")


def apply_move(partition: Sequence[Sequence[int]], move: MoveRef) -> list[list[int]]:
    part = [list(cluster) for cluster in partition]
    source_idx = cluster_index_by_player(part, move.player_idx)
    source = [p for p in part[source_idx] if p != move.player_idx]

    new_part: list[list[int]] = []
    for idx, cluster in enumerate(part):
        if idx == source_idx:
            if source:
                new_part.append(source)
            continue
        if move.target_kind == "cluster" and idx == move.target_cluster_index:
            new_cluster = sorted(cluster + [move.player_idx])
            new_part.append(new_cluster)
        else:
            new_part.append(sorted(cluster))

    if move.target_kind == "singleton":
        new_part.append([move.player_idx])

    return canonicalize_partition(new_part)


def _cluster_label(cluster: Sequence[int], names: Sequence[str]) -> str:
    return "{" + ", ".join(names[i] for i in cluster) + "}"


def _candidate_target_signature(partition: Sequence[Sequence[int]], target_kind: str, target_idx: int | None) -> tuple[int, ...]:
    if target_kind == "singleton":
        return tuple()
    if target_idx is None:
        return tuple()
    return tuple(sorted(partition[target_idx]))


def enumerate_move_candidates(
    rule: SharingRule,
    partition: Sequence[Sequence[int]],
    A: np.ndarray,
    names: Sequence[str],
) -> list[dict[str, Any]]:
    u = payoffs(rule, partition, A)
    cluster_values = partition_values(partition, A)
    membership = cluster_membership_map(partition)
    candidates: list[dict[str, Any]] = []

    for i in range(A.shape[0]):
        source_idx = membership[i]
        source_cluster = partition[source_idx]
        source_members_excl = [j for j in source_cluster if j != i]
        source_sum = float(sum(float(A[i, j]) for j in source_members_excl))
        source_value = float(cluster_values[source_idx])
        source_size = len(source_cluster)

        for target_idx, target_cluster in enumerate(partition):
            if target_idx == source_idx:
                continue
            target_sum = float(sum(float(A[i, j]) for j in target_cluster))
            target_value = float(cluster_values[target_idx])

            if rule == "AD":
                u_after = 0.5 * target_sum
                delta = u_after - u[i]
                formula_terms = {
                    "source_sum": source_sum,
                    "target_sum": target_sum,
                    "u_before": float(u[i]),
                    "u_after": float(u_after),
                    "delta": float(delta),
                    "formula": "0.5*(sum_target - sum_source)",
                }
            else:
                u_after = (target_value + target_sum) / (len(target_cluster) + 1)
                delta = u_after - u[i]
                formula_terms = {
                    "v_target": target_value,
                    "sum_target_edges": target_sum,
                    "v_target_plus_i": target_value + target_sum,
                    "target_size_plus_i": len(target_cluster) + 1,
                    "v_source": source_value,
                    "source_size": source_size,
                    "u_before": float(u[i]),
                    "u_after": float(u_after),
                    "delta": float(delta),
                    "formula": "v(D∪{i})/(|D|+1) - v(C(i))/|C(i)|",
                }

            candidates.append(
                {
                    "player_idx": i,
                    "player": names[i],
                    "source_cluster_index": source_idx,
                    "source_cluster": _cluster_label(source_cluster, names),
                    "target_kind": "cluster",
                    "target_cluster_index": target_idx,
                    "target_cluster": _cluster_label(target_cluster, names),
                    "target_signature": list(target_cluster),
                    "u_before": float(u[i]),
                    "u_after": float(u_after),
                    "delta": float(delta),
                    "profitable": bool(delta > EPS),
                    "formula_terms": formula_terms,
                }
            )

        # Singleton move
        if rule == "AD":
            u_after_single = 0.0
            delta_single = u_after_single - u[i]
            formula_terms_single = {
                "source_sum": source_sum,
                "u_before": float(u[i]),
                "u_after": 0.0,
                "delta": float(delta_single),
                "formula": "-0.5*sum_source",
            }
        else:
            u_after_single = 0.0
            delta_single = u_after_single - u[i]
            formula_terms_single = {
                "v_source": source_value,
                "source_size": source_size,
                "u_before": float(u[i]),
                "u_after": 0.0,
                "delta": float(delta_single),
                "formula": "-v(C(i))/|C(i)|",
            }

        candidates.append(
            {
                "player_idx": i,
                "player": names[i],
                "source_cluster_index": source_idx,
                "source_cluster": _cluster_label(source_cluster, names),
                "target_kind": "singleton",
                "target_cluster_index": None,
                "target_cluster": "{i}",
                "target_signature": [],
                "u_before": float(u[i]),
                "u_after": float(u_after_single),
                "delta": float(delta_single),
                "profitable": bool(delta_single > EPS),
                "formula_terms": formula_terms_single,
            }
        )

    return candidates


def select_best_response(candidates: Sequence[Mapping[str, Any]]) -> MoveRef | None:
    profitable = [c for c in candidates if bool(c.get("profitable"))]
    if not profitable:
        return None

    def sort_key(c: Mapping[str, Any]) -> tuple[float, int, int, tuple[int, ...]]:
        delta = float(c.get("delta", 0.0))
        player_idx = int(c.get("player_idx", 0))
        target_kind = str(c.get("target_kind", "singleton"))
        target_rank = 0 if target_kind == "cluster" else 1
        raw_sig = c.get("target_signature", [])
        if isinstance(raw_sig, Sequence) and not isinstance(raw_sig, (str, bytes)):
            target_sig = tuple(int(x) for x in raw_sig)
        else:
            target_sig = tuple()
        # Sort ascending: bigger delta first via negative value, then tie-breakers.
        return (-delta, player_idx, target_rank, target_sig)

    chosen = sorted(profitable, key=sort_key)[0]
    target_kind = str(chosen.get("target_kind"))
    target_index = chosen.get("target_cluster_index")
    return MoveRef(
        player_idx=int(chosen.get("player_idx", 0)),
        target_kind=target_kind,
        target_cluster_index=int(target_index) if isinstance(target_index, int) else None,
    )


def _chosen_candidate_row(candidates: Sequence[Mapping[str, Any]], move: MoveRef | None) -> dict[str, Any] | None:
    if move is None:
        return None
    for row in candidates:
        if int(row.get("player_idx", -1)) != move.player_idx:
            continue
        if str(row.get("target_kind")) != move.target_kind:
            continue
        tgt = row.get("target_cluster_index")
        if move.target_kind == "singleton" and tgt is None:
            return dict(row)
        if isinstance(tgt, int) and tgt == move.target_cluster_index:
            return dict(row)
    return None


def evaluate_partition_state(
    rule: SharingRule,
    partition: Sequence[Sequence[int]],
    A: np.ndarray,
    names: Sequence[str],
) -> dict[str, Any]:
    partition = canonicalize_partition(partition)
    cluster_vals = partition_values(partition, A)
    total_V = float(sum(cluster_vals))
    u = payoffs(rule, partition, A)
    candidates = enumerate_move_candidates(rule, partition, A, names)
    best = select_best_response(candidates)
    chosen_row = _chosen_candidate_row(candidates, best)

    profitable_players = sorted({int(c["player_idx"]) for c in candidates if bool(c.get("profitable"))})
    profitable_names = [names[i] for i in profitable_players]
    rho = float(len(profitable_players) / max(len(names), 1))

    payoffs_rows = []
    membership = cluster_membership_map(partition)
    for i, name in enumerate(names):
        cid = membership[i]
        payoffs_rows.append(
            {
                "player_idx": i,
                "player": name,
                "cluster_id": cid + 1,
                "cluster": _cluster_label(partition[cid], names),
                "u": float(u[i]),
                "profitable": i in profitable_players,
            }
        )

    coalition_rows = []
    for cid, cluster in enumerate(partition):
        row = {
            "cluster_id": cid + 1,
            "cluster": _cluster_label(cluster, names),
            "size": len(cluster),
            "v_C": float(cluster_vals[cid]),
            "members_idx": list(cluster),
        }
        if rule == "AD":
            cluster_payoffs = [u[i] for i in cluster]
            mean = float(sum(cluster_payoffs) / len(cluster_payoffs)) if cluster_payoffs else 0.0
            var = float(sum((val - mean) ** 2 for val in cluster_payoffs) / len(cluster_payoffs)) if cluster_payoffs else 0.0
            row["var_ad"] = var
        else:
            row["var_ad"] = 0.0
        coalition_rows.append(row)

    candidate_rows_sorted = sorted(
        candidates,
        key=lambda r: (
            -float(r.get("delta", 0.0)),
            int(r.get("player_idx", 0)),
            0 if str(r.get("target_kind")) == "cluster" else 1,
            tuple(int(x) for x in (r.get("target_signature") or [])),
        ),
    )

    return {
        "partition": [list(cluster) for cluster in partition],
        "partition_signature": [list(cluster) for cluster in partition],
        "V": total_V,
        "payoffs": payoffs_rows,
        "coalition_values": coalition_rows,
        "candidates": candidate_rows_sorted,
        "top_k_candidates": candidate_rows_sorted[:10],
        "profitable_players": profitable_players,
        "profitable_player_names": profitable_names,
        "rho": rho,
        "best_move": {
            "player_idx": best.player_idx,
            "target_kind": best.target_kind,
            "target_cluster_index": best.target_cluster_index,
        }
        if best is not None
        else None,
        "best_move_row": chosen_row,
        "rule": rule,
    }


__all__ = [
    "EPS",
    "MoveRef",
    "apply_move",
    "canonicalize_partition",
    "cluster_membership_map",
    "coalition_value",
    "enumerate_move_candidates",
    "evaluate_partition_state",
    "partition_signature",
    "payoffs",
    "payoffs_ad",
    "payoffs_es",
    "select_best_response",
    "total_partition_value",
]
