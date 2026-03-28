from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

from app.thesis.block_exclusion import build_block_exclusion_scenarios, run_block_exclusion_experiment


def _make_snapshot(tmp_path: Path, n: int = 8) -> Path:
    areas = ["Oncology", "Infectious", "Neurology", "Cardiometabolic"]
    sponsors = []
    for idx in range(n):
        sponsors.append(
            {
                "name": f"Company {idx+1}",
                "total_trials": 20 + idx,
                "phase_counts": {"Phase 1": 3 + (idx % 2), "Phase 2": 2 + (idx % 3), "Phase 3": 1 + (idx % 2)},
                "status_counts": {"Completed": 10 + idx, "Recruiting": 5},
                "study_type_counts": {"Interventional": 10, "Observational": 5},
                "condition_counts": {f"cond-{idx % 3}": 4 + idx},
                "research_area_counts": {areas[idx % len(areas)]: 10 + idx},
                "intervention_type_counts": {"Drug": 6 + idx},
                "arm_group_type_counts": {"Experimental": 6 + idx},
                "location_status_counts": {"Recruiting": 4 + idx},
                "observational_model_counts": {"Cohort": 1 + (idx % 2)},
                "primary_purpose_counts": {"Treatment": 8 + idx},
                "intervention_model_counts": {"Parallel Assignment": 4 + idx},
                "allocation_counts": {"Randomized": 4 + idx},
                "number_of_arms_counts": {"2": 4 + idx},
                "masking_counts": {"Double": 2 + (idx % 2)},
                "design_who_masked_counts": {"Participant": 2},
                "enrollment_type_counts": {"Actual": 3 + idx},
                "patient_registry_counts": {"No": 3 + idx},
                "endpoint_category_counts": {"Safety": 3 + idx},
                "age_group_counts": {"Child": 2, "Adult": 10 + idx, "Older Adult": 4},
                "sex_counts": {"All": 11 + idx},
                "healthy_volunteers_counts": {"No": 10 + idx},
                "status_timeline": {
                    "2022": {"started": 2 + idx, "completed": 1},
                    "2023": {"started": 3 + idx, "completed": 2},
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


def test_build_block_exclusion_scenarios_has_baseline_plus_6() -> None:
    scenarios = build_block_exclusion_scenarios()
    assert len(scenarios) == 7
    assert scenarios[0]["scenario_id"] == "baseline"


def test_run_block_exclusion_experiment_produces_expected_deltas(tmp_path: Path) -> None:
    dataset = _make_snapshot(tmp_path, n=6)
    out_dir = tmp_path / "artifacts"
    payload = run_block_exclusion_experiment(
        dataset_path=str(dataset),
        out_dir=out_dir,
        metric="weighted",
        delta=0.75,
        gamma=0.85,
        max_steps=30,
        min_overlap=2,
        neutral_similarity=0.5,
        limit_companies=6,
    )

    rows = payload["rows"]
    assert len(rows) == 7
    baseline = next(row for row in rows if row["scenario_id"] == "baseline")
    assert math.isclose(float(baseline["d_pair_piA_base"]), 0.0, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(float(baseline["d_pair_piE_base"]), 0.0, rel_tol=0.0, abs_tol=1e-12)
    assert int(baseline["delta_n_piA_vs_base"]) == 0

    assert (out_dir / "block_exclusion_metrics.csv").is_file()
    assert (out_dir / "block_exclusion_metrics.json").is_file()
    assert (out_dir / "block_exclusion_summary_table.tex").is_file()
    assert (out_dir / "block_exclusion_size_profiles_table.tex").is_file()
    assert (out_dir / "block_exclusion_key_findings.tex").is_file()


def test_block_exclusion_cli_smoke(tmp_path: Path) -> None:
    dataset = _make_snapshot(tmp_path, n=6)
    out_dir = tmp_path / "cli_out"
    root = Path(__file__).resolve().parents[1]
    cmd = [
        sys.executable,
        str(root / "data_fetch" / "run_block_exclusion_experiment.py"),
        "--dataset-path",
        str(dataset),
        "--out-dir",
        str(out_dir),
        "--limit-companies",
        "6",
        "--max-steps",
        "20",
    ]
    result = subprocess.run(cmd, cwd=root, check=True, capture_output=True, text=True)
    assert result.returncode == 0
    payload = json.loads((out_dir / "block_exclusion_metrics.json").read_text(encoding="utf-8"))
    assert payload.get("setup", {}).get("design") == "leave_one_block_out"
    assert len(payload.get("rows", [])) == 7
