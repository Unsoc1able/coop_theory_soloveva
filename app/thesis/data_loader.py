"""Local snapshot loader and backward-compatible company normalisation."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Mapping, Sequence

from .domain_mapping import (
    aggregate_research_area_counts_from_condition_counts,
    aggregate_research_area_counts_from_studies,
    infer_research_areas,
    primary_research_area,
)
from .types import CompanySnapshot, PHASE_BUCKETS


DATASET_ENV_VAR = "CLINICAL_TRIALS_DATASET_PATH"
DEFAULT_DATASET_PATH = Path(__file__).resolve().parents[2] / "data" / "clinical_trials_by_sponsor.json"


def _safe_int(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return 0
        try:
            return int(value.replace(",", ""))
        except ValueError:
            try:
                return int(float(value))
            except ValueError:
                return 0
    return 0


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        result = float(value)
        return result if math.isfinite(result) else None
    if isinstance(value, str):
        raw = value.strip().replace(",", "")
        if not raw:
            return None
        try:
            result = float(raw)
            return result if math.isfinite(result) else None
        except ValueError:
            return None
    return None


def _coerce_mapping_counts(value: Any) -> dict[str, int]:
    if not isinstance(value, Mapping):
        return {}
    result: dict[str, int] = {}
    for key, raw in value.items():
        count = _safe_int(raw)
        if count:
            result[str(key)] = count
    return result


def _coerce_timeline(value: Any) -> dict[int, dict[str, int]]:
    if not isinstance(value, Mapping):
        return {}
    result: dict[int, dict[str, int]] = {}
    for key, payload in value.items():
        try:
            year = int(key)
        except (TypeError, ValueError):
            continue
        if not isinstance(payload, Mapping):
            continue
        result[year] = {
            "started": _safe_int(payload.get("started", 0)),
            "completed": _safe_int(payload.get("completed", 0)),
        }
    return dict(sorted(result.items()))


def _iter_sponsor_records(dataset: Mapping[str, Any]) -> Iterable[Mapping[str, Any]]:
    sponsors = dataset.get("sponsors")
    if isinstance(sponsors, Sequence) and not isinstance(sponsors, (str, bytes)):
        for item in sponsors:
            if isinstance(item, Mapping):
                yield item
        return

    companies = dataset.get("companies")
    if isinstance(companies, Sequence) and not isinstance(companies, (str, bytes)):
        for item in companies:
            if isinstance(item, Mapping):
                phase_counts = {
                    "Phase 1": _safe_int(item.get("n_I", 0)),
                    "Phase 2": _safe_int(item.get("n_II", 0)),
                    "Phase 3": _safe_int(item.get("n_III", 0)),
                }
                yield {
                    "name": str(item.get("name", "")),
                    "phase_counts": phase_counts,
                    "total_trials": sum(phase_counts.values()),
                    "status_counts": {},
                }


def _normalise_studies(raw: Any) -> list[dict[str, object]]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return []
    studies: list[dict[str, object]] = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        study = dict(item)
        for list_key in (
            "collaborators",
            "phase",
            "conditions",
            "condition_mesh_terms",
            "condition_ancestor_terms",
            "condition_browse_branch_terms",
            "condition_browse_leaf_terms",
            "interventions",
            "intervention_other_names",
            "intervention_types",
            "intervention_mesh_terms",
            "intervention_ancestor_terms",
            "intervention_browse_branch_terms",
            "intervention_browse_leaf_terms",
            "arm_group_types",
            "keywords",
            "countries",
            "location_statuses",
            "std_ages",
            "design_who_masked",
            "primary_outcome_measures",
            "secondary_outcome_measures",
            "other_outcome_measures",
            "endpoint_categories",
            "research_areas",
        ):
            val = study.get(list_key)
            if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
                study[list_key] = [str(x) for x in val if str(x).strip()]
            elif val is None:
                study[list_key] = []
            elif isinstance(val, str) and val.strip():
                study[list_key] = [val.strip()]
        if "research_areas" not in study or not study["research_areas"]:
            study["research_areas"] = infer_research_areas(study)
        if "primary_area" not in study:
            study["primary_area"] = primary_research_area(study)
        studies.append(study)
    return studies


def _phase_counts_from_record(record: Mapping[str, Any]) -> dict[str, int]:
    return _coerce_mapping_counts(record.get("phase_counts"))


def _study_type_counts_from_studies(studies: Sequence[Mapping[str, object]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for study in studies:
        raw = study.get("study_type")
        if isinstance(raw, str) and raw.strip():
            counts[raw.strip()] = counts.get(raw.strip(), 0) + 1
    return counts


def _counts_from_values(studies: Sequence[Mapping[str, object]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for study in studies:
        raw = study.get(key)
        values: list[str] = []
        if isinstance(raw, str) and raw.strip():
            values = [raw.strip()]
        elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            values = [str(v).strip() for v in raw if str(v).strip()]
        for value in values:
            counts[value] = counts.get(value, 0) + 1
    return counts


def _mean_median_enrollment(studies: Sequence[Mapping[str, object]]) -> tuple[float | None, float | None]:
    values: list[float] = []
    for study in studies:
        val = _safe_float(study.get("enrollment"))
        if val is not None:
            values.append(val)
    if not values:
        return None, None
    return sum(values) / len(values), float(median(values))


def _company_from_record(record: Mapping[str, Any]) -> CompanySnapshot:
    name = str(record.get("name", "")).strip()
    if not name:
        raise ValueError("Sponsor record is missing a name")

    phase_counts = _phase_counts_from_record(record)
    status_counts = _coerce_mapping_counts(record.get("status_counts"))
    condition_counts = _coerce_mapping_counts(record.get("condition_counts"))
    condition_mesh_counts = _coerce_mapping_counts(record.get("condition_mesh_counts"))
    condition_ancestor_counts = _coerce_mapping_counts(record.get("condition_ancestor_counts"))
    condition_browse_branch_counts = _coerce_mapping_counts(record.get("condition_browse_branch_counts"))
    condition_browse_leaf_counts = _coerce_mapping_counts(record.get("condition_browse_leaf_counts"))
    study_type_counts = _coerce_mapping_counts(record.get("study_type_counts"))
    intervention_counts = _coerce_mapping_counts(record.get("intervention_counts"))
    intervention_other_name_counts = _coerce_mapping_counts(record.get("intervention_other_name_counts"))
    intervention_type_counts = _coerce_mapping_counts(record.get("intervention_type_counts"))
    intervention_mesh_counts = _coerce_mapping_counts(record.get("intervention_mesh_counts"))
    intervention_ancestor_counts = _coerce_mapping_counts(record.get("intervention_ancestor_counts"))
    intervention_browse_branch_counts = _coerce_mapping_counts(record.get("intervention_browse_branch_counts"))
    intervention_browse_leaf_counts = _coerce_mapping_counts(record.get("intervention_browse_leaf_counts"))
    arm_group_type_counts = _coerce_mapping_counts(record.get("arm_group_type_counts"))
    keyword_counts = _coerce_mapping_counts(record.get("keyword_counts"))
    country_counts = _coerce_mapping_counts(record.get("country_counts"))
    location_status_counts = _coerce_mapping_counts(record.get("location_status_counts"))
    observational_model_counts = _coerce_mapping_counts(record.get("observational_model_counts"))
    primary_purpose_counts = _coerce_mapping_counts(record.get("primary_purpose_counts"))
    intervention_model_counts = _coerce_mapping_counts(record.get("intervention_model_counts"))
    allocation_counts = _coerce_mapping_counts(record.get("allocation_counts"))
    number_of_arms_counts = _coerce_mapping_counts(record.get("number_of_arms_counts"))
    masking_counts = _coerce_mapping_counts(record.get("masking_counts"))
    design_who_masked_counts = _coerce_mapping_counts(record.get("design_who_masked_counts"))
    enrollment_type_counts = _coerce_mapping_counts(record.get("enrollment_type_counts"))
    patient_registry_counts = _coerce_mapping_counts(record.get("patient_registry_counts"))
    target_duration_counts = _coerce_mapping_counts(record.get("target_duration_counts"))
    time_perspective_counts = _coerce_mapping_counts(record.get("time_perspective_counts"))
    sampling_method_counts = _coerce_mapping_counts(record.get("sampling_method_counts"))
    sex_counts = _coerce_mapping_counts(record.get("sex_counts"))
    healthy_volunteers_counts = _coerce_mapping_counts(record.get("healthy_volunteers_counts"))
    age_group_counts = _coerce_mapping_counts(record.get("age_group_counts"))
    minimum_age_counts = _coerce_mapping_counts(record.get("minimum_age_counts"))
    maximum_age_counts = _coerce_mapping_counts(record.get("maximum_age_counts"))
    primary_outcome_measure_counts = _coerce_mapping_counts(record.get("primary_outcome_measure_counts"))
    secondary_outcome_measure_counts = _coerce_mapping_counts(record.get("secondary_outcome_measure_counts"))
    other_outcome_measure_counts = _coerce_mapping_counts(record.get("other_outcome_measure_counts"))
    endpoint_category_counts = _coerce_mapping_counts(record.get("endpoint_category_counts"))
    timeline = _coerce_timeline(record.get("status_timeline"))
    studies = _normalise_studies(record.get("studies"))

    if not study_type_counts and studies:
        study_type_counts = _study_type_counts_from_studies(studies)
    if not intervention_counts and studies:
        intervention_counts = _counts_from_values(studies, "interventions")
    if not intervention_other_name_counts and studies:
        intervention_other_name_counts = _counts_from_values(studies, "intervention_other_names")
    if not keyword_counts and studies:
        keyword_counts = _counts_from_values(studies, "keywords")
    if not country_counts and studies:
        country_counts = _counts_from_values(studies, "countries")
    if not location_status_counts and studies:
        location_status_counts = _counts_from_values(studies, "location_statuses")
    if not intervention_type_counts and studies:
        intervention_type_counts = _counts_from_values(studies, "intervention_types")
    if not arm_group_type_counts and studies:
        arm_group_type_counts = _counts_from_values(studies, "arm_group_types")
    if not condition_mesh_counts and studies:
        condition_mesh_counts = _counts_from_values(studies, "condition_mesh_terms")
    if not condition_ancestor_counts and studies:
        condition_ancestor_counts = _counts_from_values(studies, "condition_ancestor_terms")
    if not condition_browse_branch_counts and studies:
        condition_browse_branch_counts = _counts_from_values(studies, "condition_browse_branch_terms")
    if not condition_browse_leaf_counts and studies:
        condition_browse_leaf_counts = _counts_from_values(studies, "condition_browse_leaf_terms")
    if not intervention_mesh_counts and studies:
        intervention_mesh_counts = _counts_from_values(studies, "intervention_mesh_terms")
    if not intervention_ancestor_counts and studies:
        intervention_ancestor_counts = _counts_from_values(studies, "intervention_ancestor_terms")
    if not intervention_browse_branch_counts and studies:
        intervention_browse_branch_counts = _counts_from_values(studies, "intervention_browse_branch_terms")
    if not intervention_browse_leaf_counts and studies:
        intervention_browse_leaf_counts = _counts_from_values(studies, "intervention_browse_leaf_terms")
    if not observational_model_counts and studies:
        observational_model_counts = _counts_from_values(studies, "observational_model")
    if not primary_purpose_counts and studies:
        primary_purpose_counts = _counts_from_values(studies, "primary_purpose")
    if not intervention_model_counts and studies:
        intervention_model_counts = _counts_from_values(studies, "intervention_model")
    if not allocation_counts and studies:
        allocation_counts = _counts_from_values(studies, "allocation")
    if not number_of_arms_counts and studies:
        number_of_arms_counts = _counts_from_values(studies, "number_of_arms")
    if not masking_counts and studies:
        masking_counts = _counts_from_values(studies, "masking")
    if not design_who_masked_counts and studies:
        design_who_masked_counts = _counts_from_values(studies, "design_who_masked")
    if not enrollment_type_counts and studies:
        enrollment_type_counts = _counts_from_values(studies, "enrollment_type")
    if not patient_registry_counts and studies:
        patient_registry_counts = _counts_from_values(studies, "patient_registry")
    if not target_duration_counts and studies:
        target_duration_counts = _counts_from_values(studies, "target_duration")
    if not time_perspective_counts and studies:
        time_perspective_counts = _counts_from_values(studies, "time_perspective")
    if not sampling_method_counts and studies:
        sampling_method_counts = _counts_from_values(studies, "sampling_method")
    if not sex_counts and studies:
        sex_counts = _counts_from_values(studies, "sex")
    if not healthy_volunteers_counts and studies:
        healthy_volunteers_counts = _counts_from_values(studies, "healthy_volunteers")
    if not age_group_counts and studies:
        age_group_counts = _counts_from_values(studies, "std_ages")
    if not minimum_age_counts and studies:
        minimum_age_counts = _counts_from_values(studies, "minimum_age")
    if not maximum_age_counts and studies:
        maximum_age_counts = _counts_from_values(studies, "maximum_age")
    if not primary_outcome_measure_counts and studies:
        primary_outcome_measure_counts = _counts_from_values(studies, "primary_outcome_measures")
    if not secondary_outcome_measure_counts and studies:
        secondary_outcome_measure_counts = _counts_from_values(studies, "secondary_outcome_measures")
    if not other_outcome_measure_counts and studies:
        other_outcome_measure_counts = _counts_from_values(studies, "other_outcome_measures")
    if not endpoint_category_counts and studies:
        endpoint_category_counts = _counts_from_values(studies, "endpoint_categories")

    research_area_counts = _coerce_mapping_counts(record.get("research_area_counts"))
    if not research_area_counts and studies:
        research_area_counts = aggregate_research_area_counts_from_studies(studies)
    if not research_area_counts and condition_counts:
        research_area_counts = aggregate_research_area_counts_from_condition_counts(condition_counts)

    total_trials = _safe_int(record.get("total_trials", 0)) or len(studies)
    if total_trials <= 0:
        total_trials = sum(phase_counts.values()) or len(studies)

    completed_trials = _safe_int(record.get("completed_trials", 0))
    if completed_trials <= 0:
        completed_trials = sum(
            count for status, count in status_counts.items() if status.lower().startswith("completed")
        )
    active_trials = _safe_int(record.get("active_trials", 0))
    if active_trials <= 0:
        active_trials = sum(
            count
            for status, count in status_counts.items()
            if any(token in status.lower() for token in ("recruiting", "active"))
        )

    mean_enrollment, median_enrollment = _mean_median_enrollment(studies)
    n_i = _safe_int(phase_counts.get("Phase 1", 0))
    n_ii = _safe_int(phase_counts.get("Phase 2", 0))
    n_iii = _safe_int(phase_counts.get("Phase 3", 0))

    company: CompanySnapshot = {
        "name": name,
        "expr": str(record.get("expr", "")),
        "total_trials": total_trials,
        "successes": _safe_int(record.get("successes", completed_trials)),
        "active_trials": active_trials,
        "completed_trials": completed_trials,
        "n_I": n_i,
        "n_II": n_ii,
        "n_III": n_iii,
        "phase_counts": phase_counts,
        "status_counts": status_counts,
        "study_type_counts": study_type_counts,
        "condition_counts": condition_counts,
        "condition_mesh_counts": condition_mesh_counts,
        "condition_ancestor_counts": condition_ancestor_counts,
        "condition_browse_branch_counts": condition_browse_branch_counts,
        "condition_browse_leaf_counts": condition_browse_leaf_counts,
        "intervention_counts": intervention_counts,
        "intervention_other_name_counts": intervention_other_name_counts,
        "intervention_type_counts": intervention_type_counts,
        "intervention_mesh_counts": intervention_mesh_counts,
        "intervention_ancestor_counts": intervention_ancestor_counts,
        "intervention_browse_branch_counts": intervention_browse_branch_counts,
        "intervention_browse_leaf_counts": intervention_browse_leaf_counts,
        "arm_group_type_counts": arm_group_type_counts,
        "keyword_counts": keyword_counts,
        "country_counts": country_counts,
        "location_status_counts": location_status_counts,
        "observational_model_counts": observational_model_counts,
        "primary_purpose_counts": primary_purpose_counts,
        "intervention_model_counts": intervention_model_counts,
        "allocation_counts": allocation_counts,
        "number_of_arms_counts": number_of_arms_counts,
        "masking_counts": masking_counts,
        "design_who_masked_counts": design_who_masked_counts,
        "enrollment_type_counts": enrollment_type_counts,
        "patient_registry_counts": patient_registry_counts,
        "target_duration_counts": target_duration_counts,
        "time_perspective_counts": time_perspective_counts,
        "sampling_method_counts": sampling_method_counts,
        "sex_counts": sex_counts,
        "healthy_volunteers_counts": healthy_volunteers_counts,
        "age_group_counts": age_group_counts,
        "minimum_age_counts": minimum_age_counts,
        "maximum_age_counts": maximum_age_counts,
        "primary_outcome_measure_counts": primary_outcome_measure_counts,
        "secondary_outcome_measure_counts": secondary_outcome_measure_counts,
        "other_outcome_measure_counts": other_outcome_measure_counts,
        "endpoint_category_counts": endpoint_category_counts,
        "status_timeline": timeline,
        "research_area_counts": research_area_counts,
        "studies": studies,
    }
    if mean_enrollment is not None:
        company["mean_enrollment"] = round(mean_enrollment, 3)
    if median_enrollment is not None:
        company["median_enrollment"] = round(median_enrollment, 3)
    return company


def resolve_snapshot_path(path: str | Path | None = None) -> Path:
    if path is not None:
        return Path(path)
    env = os.getenv(DATASET_ENV_VAR)
    if env:
        return Path(env).expanduser()
    return DEFAULT_DATASET_PATH


def load_snapshot(path: str | Path | None = None) -> dict[str, object]:
    snapshot_path = resolve_snapshot_path(path)
    if not snapshot_path.is_file():
        return {
            "meta": {
                "path": str(snapshot_path),
                "loaded": False,
                "error": "Snapshot file not found",
                "schema_version": None,
            },
            "companies": [],
            "phase_buckets": list(PHASE_BUCKETS),
        }

    try:
        payload = json.loads(snapshot_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return {
            "meta": {
                "path": str(snapshot_path),
                "loaded": False,
                "error": f"Invalid JSON: {exc}",
                "schema_version": None,
            },
            "companies": [],
            "phase_buckets": list(PHASE_BUCKETS),
        }

    if not isinstance(payload, Mapping):
        return {
            "meta": {
                "path": str(snapshot_path),
                "loaded": False,
                "error": "Unexpected snapshot structure",
                "schema_version": None,
            },
            "companies": [],
            "phase_buckets": list(PHASE_BUCKETS),
        }

    companies: list[CompanySnapshot] = []
    for record in _iter_sponsor_records(payload):
        try:
            companies.append(_company_from_record(record))
        except ValueError:
            continue

    companies.sort(key=lambda x: x["name"].lower())

    return {
        "meta": {
            "path": str(snapshot_path),
            "loaded": True,
            "error": None,
            "generated_at": payload.get("generated_at"),
            "schema_version": payload.get("schema_version"),
            "fields": payload.get("fields", []),
            "notes": payload.get("notes"),
            "raw_has_sponsors": bool(payload.get("sponsors")),
        },
        "companies": companies,
        "phase_buckets": list(PHASE_BUCKETS),
    }


__all__ = [
    "DATASET_ENV_VAR",
    "DEFAULT_DATASET_PATH",
    "load_snapshot",
    "resolve_snapshot_path",
]
