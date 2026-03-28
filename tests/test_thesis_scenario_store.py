from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from app.thesis import scenario_store


def test_load_scenarios_returns_empty_payload_for_missing_file(tmp_path: Path) -> None:
    path = tmp_path / "scenarios.json"
    payload = scenario_store.load_scenarios(path)
    assert payload["schema_version"] == scenario_store.SCENARIOS_SCHEMA_VERSION
    assert payload["scenarios"] == []
    assert payload["path"] == str(path)


def test_save_load_delete_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "scenarios.json"
    record = {
        "id": "scenario-001",
        "name": "Scenario 1",
        "created_at": "2026-03-22T00:00:00+00:00",
        "updated_at": "2026-03-22T00:00:00+00:00",
        "snapshot_meta": {"signature": "abc"},
        "companies": [{"name": "A", "total_trials": 10, "studies_count": 3}],
        "config": {"metric": "weighted", "delta": 0.75, "gamma": 0.85},
        "artifacts": {"company_names": ["A"], "selected_centered_A": [[0.0]]},
        "structures": {"pi0": [[0]], "pi_star_ad": [[0]], "pi_star_es": [[0]]},
        "traces": {"AD": {"num_steps": 0}, "ES": {"num_steps": 0}},
        "compare_summary": {"V_pi0": 0.0},
    }
    payload = scenario_store.save_scenario(record, path)
    assert Path(payload["path"]).exists()
    assert len(payload["scenarios"]) == 1
    assert payload["scenarios"][0]["id"] == "scenario-001"
    loaded = scenario_store.load_scenarios(path)
    assert len(loaded["scenarios"]) == 1
    deleted = scenario_store.delete_scenario("scenario-001", path)
    assert deleted["scenarios"] == []


def test_build_scenario_id_uses_slug_and_timestamp() -> None:
    dt = datetime(2026, 3, 22, 9, 11, 12, tzinfo=timezone.utc)
    value = scenario_store.build_scenario_id("My Test Scenario", dt=dt)
    assert value == "my-test-scenario-20260322T091112"
