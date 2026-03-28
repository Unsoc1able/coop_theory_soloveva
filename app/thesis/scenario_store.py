"""Persistent storage for thesis dashboard scenarios."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Mapping, Sequence


SCENARIOS_ENV_VAR = "THESIS_SCENARIOS_PATH"
SCENARIOS_SCHEMA_VERSION = 1
DEFAULT_SCENARIOS_PATH = Path(__file__).resolve().parents[2] / "data" / "thesis_scenarios.json"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve_scenarios_path(path: str | Path | None = None) -> Path:
    if path is not None:
        return Path(path).expanduser()
    env_path = os.getenv(SCENARIOS_ENV_VAR)
    if env_path:
        return Path(env_path).expanduser()
    return DEFAULT_SCENARIOS_PATH


def _empty_payload(path: Path) -> dict[str, Any]:
    return {
        "schema_version": SCENARIOS_SCHEMA_VERSION,
        "updated_at": _utc_now_iso(),
        "scenarios": [],
        "path": str(path),
        "error": None,
    }


def _normalise_scenarios(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return []
    seen: set[str] = set()
    result: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        scenario = dict(item)
        sid = str(scenario.get("id", "")).strip()
        if not sid or sid in seen:
            continue
        seen.add(sid)
        result.append(scenario)
    return result


def load_scenarios(path: str | Path | None = None) -> dict[str, Any]:
    scenarios_path = resolve_scenarios_path(path)
    payload = _empty_payload(scenarios_path)
    if not scenarios_path.exists():
        return payload
    try:
        loaded = json.loads(scenarios_path.read_text(encoding="utf-8"))
    except Exception as exc:  # pragma: no cover - defensive path
        payload["error"] = f"Failed to load scenarios: {exc}"
        return payload
    if not isinstance(loaded, Mapping):
        payload["error"] = "Invalid scenarios file format"
        return payload
    payload["schema_version"] = int(loaded.get("schema_version", SCENARIOS_SCHEMA_VERSION) or SCENARIOS_SCHEMA_VERSION)
    payload["updated_at"] = str(loaded.get("updated_at", payload["updated_at"]))
    payload["scenarios"] = _normalise_scenarios(loaded.get("scenarios", []))
    return payload


def _disk_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": int(payload.get("schema_version", SCENARIOS_SCHEMA_VERSION) or SCENARIOS_SCHEMA_VERSION),
        "updated_at": str(payload.get("updated_at", _utc_now_iso())),
        "scenarios": _normalise_scenarios(payload.get("scenarios", [])),
    }


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=str(path.parent), delete=False) as tmp:
        tmp.write(json.dumps(payload, ensure_ascii=False, indent=2))
        tmp_path = Path(tmp.name)
    os.replace(str(tmp_path), str(path))


def save_scenario(record: Mapping[str, Any], path: str | Path | None = None) -> dict[str, Any]:
    scenarios_path = resolve_scenarios_path(path)
    payload = load_scenarios(scenarios_path)
    scenarios = _normalise_scenarios(payload.get("scenarios", []))
    record_dict = dict(record)
    sid = str(record_dict.get("id", "")).strip()
    if not sid:
        raise ValueError("Scenario record must contain non-empty 'id'")
    scenarios = [row for row in scenarios if str(row.get("id", "")).strip() != sid]
    scenarios.append(record_dict)
    payload["scenarios"] = scenarios
    payload["updated_at"] = _utc_now_iso()
    payload["schema_version"] = SCENARIOS_SCHEMA_VERSION
    _atomic_write_json(scenarios_path, _disk_payload(payload))
    return load_scenarios(scenarios_path)


def delete_scenario(scenario_id: str, path: str | Path | None = None) -> dict[str, Any]:
    scenarios_path = resolve_scenarios_path(path)
    payload = load_scenarios(scenarios_path)
    sid = str(scenario_id or "").strip()
    if not sid:
        return payload
    scenarios = _normalise_scenarios(payload.get("scenarios", []))
    filtered = [row for row in scenarios if str(row.get("id", "")).strip() != sid]
    if len(filtered) == len(scenarios):
        return payload
    payload["scenarios"] = filtered
    payload["updated_at"] = _utc_now_iso()
    payload["schema_version"] = SCENARIOS_SCHEMA_VERSION
    _atomic_write_json(scenarios_path, _disk_payload(payload))
    return load_scenarios(scenarios_path)


def slugify_name(value: str) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    text = text.strip("-")
    return text or "scenario"


def build_scenario_id(name: str, *, dt: datetime | None = None) -> str:
    stamp_dt = dt.astimezone(timezone.utc) if dt is not None else datetime.now(timezone.utc)
    stamp = stamp_dt.strftime("%Y%m%dT%H%M%S")
    return f"{slugify_name(name)}-{stamp}"


__all__ = [
    "DEFAULT_SCENARIOS_PATH",
    "SCENARIOS_ENV_VAR",
    "SCENARIOS_SCHEMA_VERSION",
    "build_scenario_id",
    "delete_scenario",
    "load_scenarios",
    "resolve_scenarios_path",
    "save_scenario",
    "slugify_name",
]
