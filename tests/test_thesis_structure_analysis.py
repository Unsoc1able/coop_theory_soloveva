from __future__ import annotations

import math

import numpy as np

from app.thesis.structure_analysis import (
    borderline_candidates,
    company_change_scores,
    pair_disagreement_tables,
    pairwise_dpair_matrix,
    structure_card_metrics,
)


def test_company_change_scores_detects_most_changed_player() -> None:
    names = ["A", "B", "C", "D"]
    pi_a = [[0, 1], [2, 3]]
    pi_b = [[0, 2], [1, 3]]
    rows = company_change_scores(pi_a, pi_b, names)
    assert len(rows) == 4
    assert math.isclose(float(rows[0]["score"]), 2.0 / 3.0, rel_tol=0.0, abs_tol=1e-12)


def test_pair_disagreement_tables_split_categories() -> None:
    names = ["A", "B", "C"]
    pi_a = [[0, 1], [2]]
    pi_b = [[0], [1, 2]]
    tables = pair_disagreement_tables(pi_a, pi_b, names)
    together_apart = tables["together_apart"]
    apart_together = tables["apart_together"]
    assert {"company_i": "A", "company_j": "B", "status_before": "together", "status_after": "apart"} in together_apart
    assert {"company_i": "B", "company_j": "C", "status_before": "apart", "status_after": "together"} in apart_together


def test_pairwise_dpair_matrix_marks_incompatible_structures() -> None:
    structures = [
        {"id": "s1::pi0", "partition": [[0, 1]], "company_names": ["A", "B"]},
        {"id": "s2::pi0", "partition": [[0], [1]], "company_names": ["A", "B"]},
        {"id": "s3::pi0", "partition": [[0, 1]], "company_names": ["A", "C"]},
    ]
    payload = pairwise_dpair_matrix(structures)
    matrix = payload["matrix"]
    reasons = payload["reason_matrix"]
    assert math.isclose(float(matrix[0][1]), 1.0, rel_tol=0.0, abs_tol=1e-12)
    assert math.isnan(float(matrix[0][2]))
    assert reasons[0][2] == "different company universe"


def test_structure_card_metrics_for_es_has_zero_variance() -> None:
    names = ["A", "B", "C"]
    partition = [[0, 1], [2]]
    A = np.array(
        [
            [0.0, 1.0, -0.2],
            [1.0, 0.0, -0.1],
            [-0.2, -0.1, 0.0],
        ],
        dtype=float,
    )
    metrics = structure_card_metrics(partition, A, names, rule="ES", steps_to_stable=4)
    assert metrics["num_coalitions"] == 2
    assert metrics["steps_to_stable"] == 4
    assert math.isclose(float(metrics["var_A_mean"]), 0.0, rel_tol=0.0, abs_tol=1e-12)


def test_borderline_candidates_filters_incoming_and_outgoing() -> None:
    names = ["A", "B", "C", "D"]
    partition = [[0, 1], [2], [3]]
    A = np.array(
        [
            [0.0, 1.0, -0.6, -0.5],
            [1.0, 0.0, -0.5, -0.4],
            [-0.6, -0.5, 0.0, 0.2],
            [-0.5, -0.4, 0.2, 0.0],
        ],
        dtype=float,
    )
    rows = borderline_candidates(partition, cluster_id=1, A=A, names=names, rule="AD", top_k=20)
    incoming = rows["incoming"]
    outgoing = rows["outgoing"]
    assert incoming  # from other clusters to cluster 1
    assert outgoing  # from cluster 1 to other clusters/singleton
    assert all(str(row["target_cluster"]) != "{i}" for row in incoming)
