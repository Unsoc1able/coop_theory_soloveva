from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

from app.thesis.weight_sensitivity import (
    AREA_COS_RATIO,
    AREA_JACCARD_RATIO,
    TARGET_BLOCK_WEIGHT_SUM,
    build_weight_scenarios,
    metric_weights_from_block_weights,
    normalise_block_weights,
    run_weight_block_sensitivity_experiment,
)


def _make_snapshot(tmp_path: Path, n: int = 8) -> Path:
    areas = [
        "Oncology",
        "Infectious",
        "Neurology",
        "Cardiometabolic",
    ]
    sponsors = []
    for idx in range(n):
        sponsors.append(
            {
                "name": f"Company {idx+1}",
                "total_trials": 25 + idx,
                "phase_counts": {
                    "Phase 1": 3 + (idx % 3),
                    "Phase 2": 2 + (idx % 2),
                    "Phase 3": 1 + (idx % 4),
                },
                "status_counts": {
                    "Completed": 10 + idx,
                    "Recruiting": 5 + (idx % 3),
                },
                "study_type_counts": {
                    "Interventional": 15 + (idx % 4),
                    "Observational": 6 + (idx % 3),
                },
                "condition_counts": {
                    f"cond-{idx % 3}": 4 + idx,
                    f"cond-{(idx + 1) % 3}": 2,
                },
                "research_area_counts": {
                    areas[idx % len(areas)]: 10 + idx,
                    areas[(idx + 1) % len(areas)]: 3 + (idx % 2),
                },
                "intervention_type_counts": {
                    "Drug": 8 + idx,
                    "Biological": 2 + (idx % 2),
                },
                "arm_group_type_counts": {"Experimental": 7 + idx},
                "location_status_counts": {"Recruiting": 5 + idx},
                "observational_model_counts": {"Cohort": 2 + (idx % 2)},
                "primary_purpose_counts": {"Treatment": 9 + idx},
                "intervention_model_counts": {"Parallel Assignment": 4 + idx},
                "allocation_counts": {"Randomized": 6 + idx},
                "number_of_arms_counts": {"2": 5 + idx},
                "masking_counts": {"Double": 3 + (idx % 2)},
                "design_who_masked_counts": {"Participant": 2 + (idx % 2)},
                "enrollment_type_counts": {"Actual": 5 + idx},
                "patient_registry_counts": {"No": 6 + idx},
                "endpoint_category_counts": {"Safety": 4 + idx},
                "age_group_counts": {
                    "Child": 2 + (idx % 2),
                    "Adult": 10 + idx,
                    "Older Adult": 5 + (idx % 3),
                },
                "sex_counts": {"All": 12 + idx},
                "healthy_volunteers_counts": {"No": 11 + idx},
                "status_timeline": {
                    "2022": {"started": 2 + idx, "completed": 1 + (idx % 2)},
                    "2023": {"started": 3 + idx, "completed": 2 + (idx % 2)},
                },
            }
        )

    payload = {
        "schema_version": 2,
        "generated_at": "2026-03-22T00:00:00+00:00",
        "fields": [],
        "sponsors": sponsors,
    }
    path = tmp_path / "snapshot.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def test_normalise_block_weights_keeps_sum_6() -> None:
    raw = {
        "phase": 2.0,
        "areas": 1.0,
        "status": 1.0,
        "condition_vocab": 1.0,
        "methodology_vocab": 1.0,
        "population_vocab": 1.0,
    }
    norm = normalise_block_weights(raw)
    assert math.isclose(sum(norm.values()), TARGET_BLOCK_WEIGHT_SUM, rel_tol=0.0, abs_tol=1e-12)


def test_area_mapping_keeps_4_to_3_ratio() -> None:
    weights = metric_weights_from_block_weights(
        {
            "phase": 1.0,
            "areas": 2.5,
            "status": 1.0,
            "condition_vocab": 0.5,
            "methodology_vocab": 0.5,
            "population_vocab": 0.5,
        }
    )
    ratio = float(weights["area_cos"]) / float(weights["area_jaccard"])
    expected = AREA_COS_RATIO / AREA_JACCARD_RATIO
    assert math.isclose(ratio, expected, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(float(weights["timeline_corr"]), 0.0, rel_tol=0.0, abs_tol=1e-12)


def test_build_weight_scenarios_baseline_plus_one_factor() -> None:
    scenarios = build_weight_scenarios([0.5, 1.0, 2.0])
    assert scenarios[0]["scenario_id"] == "baseline"
    assert len(scenarios) == 1 + 6 * 2


def test_run_experiment_produces_required_fields_and_baseline_distance_zero(tmp_path: Path) -> None:
    dataset = _make_snapshot(tmp_path, n=6)
    out_dir = tmp_path / "artifacts"
    payload = run_weight_block_sensitivity_experiment(
        dataset_path=str(dataset),
        out_dir=out_dir,
        metric="weighted",
        delta=0.75,
        gamma=0.85,
        max_steps=30,
        min_overlap=2,
        neutral_similarity=0.5,
        multipliers=[0.5, 1.0],
        limit_companies=6,
    )

    rows = payload["rows"]
    assert rows
    baseline = next(row for row in rows if row["scenario_id"] == "baseline")
    assert math.isclose(float(baseline["d_pair_piA_base"]), 0.0, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(float(baseline["d_pair_piE_base"]), 0.0, rel_tol=0.0, abs_tol=1e-12)

    required_row_keys = {
        "scenario_id",
        "block",
        "multiplier",
        "n_pi0",
        "T_AD",
        "term_AD",
        "n_piA",
        "T_ES",
        "term_ES",
        "n_piE",
        "d_pair_AE",
        "d_pair_pi0_A",
        "d_pair_pi0_E",
    }
    assert required_row_keys.issubset(set(rows[0].keys()))

    traj = payload["trajectory_rows"]
    assert traj
    required_traj_keys = {
        "scenario_id",
        "rule",
        "step_idx",
        "partition_idx",
        "chosen_player",
        "destination",
        "delta_payoff",
        "V",
        "n_coalitions",
        "largest_coalition",
    }
    assert required_traj_keys.issubset(set(traj[0].keys()))


def test_cli_smoke_writes_csv_json_and_rules(tmp_path: Path) -> None:
    dataset = _make_snapshot(tmp_path, n=6)
    out_dir = tmp_path / "cli_artifacts"
    root = Path(__file__).resolve().parents[1]
    cmd = [
        sys.executable,
        str(root / "data_fetch" / "run_weight_block_sensitivity.py"),
        "--dataset-path",
        str(dataset),
        "--out-dir",
        str(out_dir),
        "--max-steps",
        "20",
        "--multiplier",
        "1.0",
        "--limit-companies",
        "6",
    ]
    result = subprocess.run(cmd, cwd=root, check=True, capture_output=True, text=True)
    assert result.returncode == 0

    metrics_csv = out_dir / "weight_sensitivity_metrics.csv"
    metrics_json = out_dir / "weight_sensitivity_metrics.json"
    assert metrics_csv.is_file()
    assert metrics_json.is_file()

    payload = json.loads(metrics_json.read_text(encoding="utf-8"))
    scenarios = payload.get("scenarios", [])
    assert scenarios
    first = scenarios[0]
    assert "trace_ad" in first and "trace_es" in first
    assert "termination" in first["trace_ad"] and "termination" in first["trace_es"]
