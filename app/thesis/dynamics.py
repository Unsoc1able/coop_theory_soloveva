"""Best-response dynamics (BRD) with deterministic tie-breaking and cycle detection."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .game import MoveRef, apply_move, evaluate_partition_state, partition_signature
from .types import SharingRule, TerminationReason


def run_brd(
    rule: SharingRule,
    initial_partition: Sequence[Sequence[int]],
    A: np.ndarray,
    names: Sequence[str],
    *,
    max_steps: int = 200,
) -> dict[str, Any]:
    """Run deterministic best-response dynamics from the given initial partition.

    Trace semantics: ``steps[t]`` describes state ``π^(t)`` and the selected move
    that transitions to ``π^(t+1)`` (if any).
    """

    current_partition = [list(cluster) for cluster in initial_partition]
    visited: dict[tuple[tuple[int, ...], ...], int] = {partition_signature(current_partition): 0}
    steps: list[dict[str, Any]] = []
    termination: TerminationReason = "max_steps"
    termination_info: dict[str, Any] = {"reason": termination}

    for t in range(max_steps + 1):
        state = evaluate_partition_state(rule, current_partition, A, names)
        state["t"] = t
        steps.append(state)

        best_move_payload = state.get("best_move")
        if not isinstance(best_move_payload, dict):
            termination = "stable"
            termination_info = {"reason": termination, "t": t}
            break

        if t >= max_steps:
            termination = "max_steps"
            termination_info = {"reason": termination, "t": t}
            break

        move = MoveRef(
            player_idx=int(best_move_payload["player_idx"]),
            target_kind=str(best_move_payload["target_kind"]),
            target_cluster_index=(
                int(best_move_payload["target_cluster_index"])
                if isinstance(best_move_payload.get("target_cluster_index"), int)
                else None
            ),
        )
        next_partition = apply_move(current_partition, move)
        next_sig = partition_signature(next_partition)
        if next_sig in visited:
            repeated_state = evaluate_partition_state(rule, next_partition, A, names)
            repeated_state["t"] = t + 1
            repeated_state["cycle_revisit"] = True
            repeated_state["cycle_start_t"] = visited[next_sig]
            steps.append(repeated_state)
            termination = "cycle_detected"
            termination_info = {
                "reason": termination,
                "t": t + 1,
                "cycle_start_t": visited[next_sig],
            }
            break

        visited[next_sig] = t + 1
        current_partition = next_partition
    else:
        termination = "max_steps"
        termination_info = {"reason": termination, "t": len(steps) - 1}

    final_state = steps[-1] if steps else None
    return {
        "rule": rule,
        "steps": steps,
        "termination": termination_info,
        "final_partition": final_state.get("partition") if isinstance(final_state, dict) else [],
        "final_V": final_state.get("V") if isinstance(final_state, dict) else None,
        "num_steps": len(steps) - 1 if steps else 0,
        "visited_states": len(visited),
    }


__all__ = ["run_brd"]
