from __future__ import annotations

import json
from pathlib import Path

from app.thesis.data_loader import load_snapshot
from app.thesis.features import flatten_studies_for_company


def test_load_snapshot_backfills_from_sponsors_and_conditions(tmp_path: Path) -> None:
    path = tmp_path / "snapshot.json"
    payload = {
        "generated_at": "2026-01-01T00:00:00Z",
        "sponsors": [
            {
                "name": "Test Pharma",
                "total_trials": 3,
                "phase_counts": {"Phase 1": 1, "Phase 2": 1, "Phase 3": 1},
                "status_counts": {"Recruiting": 1, "Completed": 2},
                "condition_counts": {"Breast cancer": 2, "Psoriasis": 1},
                "status_timeline": {"2020": {"started": 1, "completed": 0}, "2021": {"started": 1, "completed": 2}},
            }
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")

    snapshot = load_snapshot(path)
    assert snapshot["meta"]["loaded"] is True
    assert len(snapshot["companies"]) == 1
    company = snapshot["companies"][0]
    assert company["n_I"] == 1 and company["n_II"] == 1 and company["n_III"] == 1
    assert company["completed_trials"] == 2
    assert company["active_trials"] >= 1
    assert company["research_area_counts"]


def test_load_snapshot_derives_age_and_method_counts_from_studies(tmp_path: Path) -> None:
    path = tmp_path / "snapshot_v2.json"
    payload = {
        "schema_version": 2,
        "sponsors": [
            {
                "name": "Methods Corp",
                "phase_counts": {"Phase 3": 1},
                "status_counts": {"Completed": 1},
                "studies": [
                    {
                        "id": "NCT1",
                        "phase": ["Phase 3"],
                        "status": "Completed",
                        "study_type": "Interventional",
                        "condition_mesh_terms": ["Breast Neoplasms"],
                        "condition_ancestor_terms": ["Neoplasms"],
                        "condition_browse_branch_terms": ["C04 Neoplasms"],
                        "intervention_types": ["Biological"],
                        "intervention_browse_branch_terms": ["D12 Protein Preparations"],
                        "arm_group_types": ["Experimental"],
                        "location_statuses": ["Recruiting"],
                        "primary_purpose": "Treatment",
                        "observational_model": "",
                        "number_of_arms": "2",
                        "design_who_masked": ["Participant"],
                        "enrollment_type": "Actual",
                        "patient_registry": "No",
                        "target_duration": "12 Months",
                        "primary_outcome_measures": ["Overall survival"],
                        "secondary_outcome_measures": ["Adverse events"],
                        "endpoint_categories": ["Survival", "Safety/Tolerability"],
                        "std_ages": ["Adult", "Older Adult"],
                        "minimum_age": "18 Years",
                        "maximum_age": "75 Years",
                    }
                ],
            }
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    snapshot = load_snapshot(path)
    company = snapshot["companies"][0]
    assert company["intervention_type_counts"] == {"Biological": 1}
    assert company["arm_group_type_counts"] == {"Experimental": 1}
    assert company["location_status_counts"] == {"Recruiting": 1}
    assert company["number_of_arms_counts"] == {"2": 1}
    assert company["primary_purpose_counts"] == {"Treatment": 1}
    assert company["design_who_masked_counts"] == {"Participant": 1}
    assert company["enrollment_type_counts"] == {"Actual": 1}
    assert company["patient_registry_counts"] == {"No": 1}
    assert company["target_duration_counts"] == {"12 Months": 1}
    assert company["age_group_counts"]["Adult"] == 1
    assert company["age_group_counts"]["Older Adult"] == 1
    assert company["minimum_age_counts"] == {"18 Years": 1}
    assert company["maximum_age_counts"] == {"75 Years": 1}
    assert company["condition_mesh_counts"] == {"Breast Neoplasms": 1}
    assert company["condition_ancestor_counts"] == {"Neoplasms": 1}
    assert company["condition_browse_branch_counts"] == {"C04 Neoplasms": 1}
    assert company["intervention_browse_branch_counts"] == {"D12 Protein Preparations": 1}
    assert company["primary_outcome_measure_counts"] == {"Overall survival": 1}
    assert company["secondary_outcome_measure_counts"] == {"Adverse events": 1}
    assert company["endpoint_category_counts"]["Survival"] == 1


def test_load_snapshot_handles_missing_file(tmp_path: Path) -> None:
    snapshot = load_snapshot(tmp_path / "missing.json")
    assert snapshot["meta"]["loaded"] is False
    assert snapshot["companies"] == []


def test_load_snapshot_ignores_non_finite_enrollment_values(tmp_path: Path) -> None:
    path = tmp_path / "snapshot_enrollment.json"
    payload = {
        "schema_version": 2,
        "sponsors": [
            {
                "name": "Enrollment Corp",
                "phase_counts": {"Phase 2": 1},
                "status_counts": {"Completed": 1},
                "studies": [
                    {"id": "NCT-1", "study_type": "Interventional", "enrollment": "NaN"},
                    {"id": "NCT-2", "study_type": "Interventional", "enrollment": "inf"},
                    {"id": "NCT-3", "study_type": "Interventional", "enrollment": "-inf"},
                    {"id": "NCT-4", "study_type": "Interventional", "enrollment": "120"},
                ],
            }
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    snapshot = load_snapshot(path)
    company = snapshot["companies"][0]
    assert company["mean_enrollment"] == 120.0
    assert company["median_enrollment"] == 120.0


def test_flatten_studies_for_company_is_robust_to_mixed_list_values() -> None:
    rows = flatten_studies_for_company(
        {
            "studies": [
                {
                    "id": "NCT-X",
                    "phase": ["Phase 2", 2, None],
                    "condition_mesh_terms": ["Term A", 42, {"x": 1}],
                    "intervention_types": ["Drug", True],
                    "intervention_mesh_terms": ["Mesh 1", None],
                    "arm_group_types": ["Experimental", 1],
                    "design_who_masked": ["Participant", {"masked": "care_provider"}],
                    "std_ages": ["Adult", 65],
                    "research_areas": ["Oncology", {"area": "Other"}],
                }
            ]
        },
        limit=10,
    )
    assert len(rows) == 1
    assert "Term A" in str(rows[0]["condition_mesh_terms"])
    assert "Drug" in str(rows[0]["intervention_types"])
