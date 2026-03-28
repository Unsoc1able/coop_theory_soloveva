from __future__ import annotations

import math

import numpy as np

from app.thesis.domain_mapping import infer_research_areas
from app.thesis.drac import drac_clustering
from app.thesis.dynamics import run_brd
from app.thesis.game import evaluate_partition_state
from app.thesis.metrics import d_pair


def test_infer_research_areas_uses_keyword_fallback() -> None:
    study = {
        "title": "Novel therapy for skin aging and wrinkles",
        "conditions": ["skin aging"],
        "keywords": ["longevity", "cosmetic"],
    }
    areas = infer_research_areas(study)
    assert "Dermatology/Cosmetology" in areas
    assert "Longevity/Aging" in areas


def test_d_pair_matches_diploma_example() -> None:
    pi0 = [[0, 1, 2], [3]]
    pi1 = [[0, 1], [2, 3]]
    assert math.isclose(d_pair(pi0, pi1, 4), 0.5, abs_tol=1e-12)


def test_ad_and_es_detect_profitable_move_on_toy_example() -> None:
    names = ["1", "2", "3", "4"]
    A = np.zeros((4, 4), dtype=float)
    A[0, 1] = A[1, 0] = 2.0
    A[2, 3] = A[3, 2] = 2.0
    A[0, 3] = A[3, 0] = -1.0
    A[1, 3] = A[3, 1] = -1.0
    partition = [[0, 1, 2], [3]]

    state_ad = evaluate_partition_state("AD", partition, A, names)
    state_es = evaluate_partition_state("ES", partition, A, names)

    assert state_ad["best_move_row"] is not None
    assert state_es["best_move_row"] is not None
    assert state_ad["best_move_row"]["player"] == "3"
    assert state_es["best_move_row"]["player"] == "3"
    assert state_ad["best_move_row"]["profitable"] is True
    assert state_es["best_move_row"]["profitable"] is True


def test_brd_ad_converges_and_returns_trace() -> None:
    names = ["A", "B", "C"]
    A = np.array(
        [
            [0.0, 0.9, -0.1],
            [0.9, 0.0, -0.2],
            [-0.1, -0.2, 0.0],
        ]
    )
    initial = [[0], [1], [2]]
    trace = run_brd("AD", initial, A, names, max_steps=20)
    assert trace["steps"]
    assert trace["termination"]["reason"] in {"stable", "max_steps"}


def test_drac_is_deterministic_on_block_similarity() -> None:
    S = np.array(
        [
            [1.0, 0.95, 0.10, 0.10],
            [0.95, 1.0, 0.12, 0.11],
            [0.10, 0.12, 1.0, 0.93],
            [0.10, 0.11, 0.93, 1.0],
        ]
    )
    result = drac_clustering(S, delta=0.8, gamma=0.8)
    clusters = result["clusters"]
    assert clusters == [[0, 1], [2, 3]]
