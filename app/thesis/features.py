"""Feature engineering from sponsor/company snapshot records."""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .types import PHASE_BUCKETS, RESEARCH_AREAS


def _count_vector(counts: Mapping[str, Any] | None, keys: Sequence[str]) -> np.ndarray:
    if not isinstance(counts, Mapping):
        return np.zeros(len(keys), dtype=float)
    return np.asarray([float(_to_int(counts.get(key, 0))) for key in keys], dtype=float)


def _to_int(value: Any) -> int:
    try:
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, (int, float)):
            return int(value)
        if isinstance(value, str):
            return int(float(value))
    except (TypeError, ValueError):
        return 0
    return 0


def _join_values(raw: Any) -> str:
    if isinstance(raw, str):
        return raw
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        values = [str(v).strip() for v in raw if str(v).strip()]
        return ", ".join(values)
    return ""


def _timeline_series(company: Mapping[str, Any]) -> np.ndarray | None:
    timeline = company.get("status_timeline")
    if not isinstance(timeline, Mapping) or not timeline:
        return None
    years: list[int] = []
    for key in timeline:
        try:
            years.append(int(key))
        except (TypeError, ValueError):
            continue
    if not years:
        return None
    years.sort()
    start, end = years[0], years[-1]
    series_completed = np.zeros(end - start + 1, dtype=float)
    series_started = np.zeros(end - start + 1, dtype=float)
    for year in years:
        payload = timeline.get(year)
        if payload is None:
            payload = timeline.get(str(year))
        if not isinstance(payload, Mapping):
            continue
        idx = year - start
        series_started[idx] = float(_to_int(payload.get("started", 0)))
        series_completed[idx] = float(_to_int(payload.get("completed", 0)))
    if np.any(series_completed > 0):
        return series_completed
    return series_started if np.any(series_started > 0) else None


def _normalise_rows(X: np.ndarray) -> np.ndarray:
    if X.size == 0:
        return X.copy()
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return X / norms


def _build_vocab_binary_matrix(
    companies: Sequence[Mapping[str, Any]],
    *,
    count_key: str,
    max_vocab: int = 80,
) -> tuple[list[str], np.ndarray]:
    total: Counter[str] = Counter()
    for company in companies:
        counts = company.get(count_key)
        if isinstance(counts, Mapping):
            for key, value in counts.items():
                total[str(key)] += _to_int(value)

    if not total:
        return [], np.zeros((len(companies), 0), dtype=int)

    vocab = [label for label, _ in total.most_common(max_vocab)]
    matrix = np.zeros((len(companies), len(vocab)), dtype=int)
    for i, company in enumerate(companies):
        counts = company.get(count_key)
        if not isinstance(counts, Mapping):
            continue
        for j, label in enumerate(vocab):
            matrix[i, j] = 1 if _to_int(counts.get(label, 0)) > 0 else 0
    return vocab, matrix


def _build_prefixed_count_matrix(
    companies: Sequence[Mapping[str, Any]],
    *,
    count_keys: Sequence[tuple[str, str]],
    max_vocab: int = 120,
) -> tuple[list[str], np.ndarray]:
    total: Counter[str] = Counter()
    for company in companies:
        for prefix, key in count_keys:
            counts = company.get(key)
            if not isinstance(counts, Mapping):
                continue
            for label, raw in counts.items():
                value = _to_int(raw)
                if value > 0:
                    total[f"{prefix}: {label}"] += value

    if not total:
        return [], np.zeros((len(companies), 0), dtype=float)

    vocab = [label for label, _ in total.most_common(max_vocab)]
    matrix = np.zeros((len(companies), len(vocab)), dtype=float)
    for i, company in enumerate(companies):
        lookup: dict[str, int] = {}
        for prefix, key in count_keys:
            counts = company.get(key)
            if not isinstance(counts, Mapping):
                continue
            for label, raw in counts.items():
                value = _to_int(raw)
                if value > 0:
                    lookup[f"{prefix}: {label}"] = value
        for j, label in enumerate(vocab):
            matrix[i, j] = float(lookup.get(label, 0))
    return vocab, matrix


def build_company_features(companies: Sequence[Mapping[str, Any]]) -> dict[str, object]:
    names = [str(company.get("name", f"Company {idx+1}")) for idx, company in enumerate(companies)]

    phase_vectors = np.vstack([
        _count_vector(company.get("phase_counts"), PHASE_BUCKETS)
        for company in companies
    ]) if companies else np.zeros((0, len(PHASE_BUCKETS)), dtype=float)

    research_area_vectors = np.vstack([
        _count_vector(company.get("research_area_counts"), RESEARCH_AREAS)
        for company in companies
    ]) if companies else np.zeros((0, len(RESEARCH_AREAS)), dtype=float)

    status_vocab = sorted(
        {
            str(key)
            for company in companies
            for key in (company.get("status_counts") or {}).keys()
            if str(key).strip()
        }
    )
    status_vectors = np.vstack([
        _count_vector(company.get("status_counts"), status_vocab)
        for company in companies
    ]) if companies else np.zeros((0, 0), dtype=float)

    has_mesh_terms = any(
        isinstance(company.get("condition_mesh_counts"), Mapping) and bool(company.get("condition_mesh_counts"))
        for company in companies
    )
    if has_mesh_terms:
        condition_count_key = "condition_mesh_counts|condition_counts"
        condition_sim_companies = []
        for company in companies:
            mesh_counts = company.get("condition_mesh_counts")
            raw_counts = company.get("condition_counts")
            chosen = mesh_counts if isinstance(mesh_counts, Mapping) and mesh_counts else raw_counts
            condition_sim_companies.append({"__condition_sim_counts__": chosen if isinstance(chosen, Mapping) else {}})
        condition_vocab, condition_binary = _build_vocab_binary_matrix(
            condition_sim_companies,
            count_key="__condition_sim_counts__",
            max_vocab=120,
        )
    else:
        condition_count_key = "condition_counts"
        condition_vocab, condition_binary = _build_vocab_binary_matrix(companies, count_key=condition_count_key, max_vocab=120)
    area_vocab, area_binary = _build_vocab_binary_matrix(companies, count_key="research_area_counts", max_vocab=len(RESEARCH_AREAS))

    methodology_labels, methodology_vectors = _build_prefixed_count_matrix(
        companies,
        count_keys=(
            ("InterventionType", "intervention_type_counts"),
            ("ArmGroupType", "arm_group_type_counts"),
            ("LocationStatus", "location_status_counts"),
            ("ObservationalModel", "observational_model_counts"),
            ("PrimaryPurpose", "primary_purpose_counts"),
            ("InterventionModel", "intervention_model_counts"),
            ("Allocation", "allocation_counts"),
            ("NumberOfArms", "number_of_arms_counts"),
            ("Masking", "masking_counts"),
            ("WhoMasked", "design_who_masked_counts"),
            ("EnrollmentType", "enrollment_type_counts"),
            ("PatientRegistry", "patient_registry_counts"),
            ("EndpointCategory", "endpoint_category_counts"),
            ("StudyType", "study_type_counts"),
        ),
        max_vocab=160,
    )

    population_labels, population_vectors = _build_prefixed_count_matrix(
        companies,
        count_keys=(
            ("StdAge", "age_group_counts"),
            ("Sex", "sex_counts"),
            ("HealthyVolunteers", "healthy_volunteers_counts"),
        ),
        max_vocab=40,
    )

    timeline_list: list[np.ndarray | None] = [_timeline_series(company) for company in companies]

    return {
        "names": names,
        "phase_labels": list(PHASE_BUCKETS),
        "phase_vectors": phase_vectors.tolist(),
        "phase_profiles_norm": _normalise_rows(phase_vectors).tolist(),
        "research_area_labels": list(RESEARCH_AREAS),
        "research_area_vectors": research_area_vectors.tolist(),
        "research_area_profiles_norm": _normalise_rows(research_area_vectors).tolist(),
        "status_labels": status_vocab,
        "status_vectors": status_vectors.tolist(),
        "status_profiles_norm": _normalise_rows(status_vectors).tolist() if status_vectors.size else [],
        "condition_labels": condition_vocab,
        "condition_binary": condition_binary.tolist(),
        "condition_binary_source": condition_count_key,
        "area_binary_labels": area_vocab,
        "area_binary": area_binary.tolist(),
        "methodology_labels": methodology_labels,
        "methodology_vectors": methodology_vectors.tolist(),
        "methodology_profiles_norm": _normalise_rows(methodology_vectors).tolist() if methodology_vectors.size else [],
        "population_labels": population_labels,
        "population_vectors": population_vectors.tolist(),
        "population_profiles_norm": _normalise_rows(population_vectors).tolist() if population_vectors.size else [],
        "timeline_series": [series.tolist() if series is not None else [] for series in timeline_list],
        "timeline_year_ranges": [
            _timeline_year_range(company.get("status_timeline")) for company in companies
        ],
    }


def _timeline_year_range(raw: Any) -> list[int] | None:
    if not isinstance(raw, Mapping) or not raw:
        return None
    years: list[int] = []
    for key in raw.keys():
        try:
            years.append(int(key))
        except (TypeError, ValueError):
            continue
    if not years:
        return None
    return [min(years), max(years)]


def companies_table_rows(companies: Sequence[Mapping[str, Any]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for company in companies:
        total_trials = _to_int(company.get("total_trials", 0))
        age_counts = company.get("age_group_counts")
        if not isinstance(age_counts, Mapping):
            age_counts = {}
        child = _to_int(age_counts.get("Child", 0))
        adult = _to_int(age_counts.get("Adult", 0))
        older = _to_int(age_counts.get("Older Adult", 0))
        row = {
            "name": company.get("name", ""),
            "total_trials": total_trials,
            "completed_trials": _to_int(company.get("completed_trials", 0)),
            "active_trials": _to_int(company.get("active_trials", 0)),
            "successes": _to_int(company.get("successes", 0)),
            "n_I": _to_int(company.get("n_I", 0)),
            "n_II": _to_int(company.get("n_II", 0)),
            "n_III": _to_int(company.get("n_III", 0)),
            "areas_nonzero": sum(1 for v in (company.get("research_area_counts") or {}).values() if _to_int(v) > 0),
            "child_share": round(child / total_trials, 3) if total_trials else None,
            "adult_share": round(adult / total_trials, 3) if total_trials else None,
            "older_adult_share": round(older / total_trials, 3) if total_trials else None,
        }
        if company.get("mean_enrollment") is not None:
            row["mean_enrollment"] = company.get("mean_enrollment")
        if company.get("median_enrollment") is not None:
            row["median_enrollment"] = company.get("median_enrollment")
        rows.append(row)
    return rows


def aggregate_counts(companies: Sequence[Mapping[str, Any]], key: str) -> dict[str, int]:
    total: dict[str, int] = {}
    for company in companies:
        counts = company.get(key)
        if not isinstance(counts, Mapping):
            continue
        for label, raw in counts.items():
            value = _to_int(raw)
            if value <= 0:
                continue
            total[str(label)] = total.get(str(label), 0) + value
    return dict(sorted(total.items(), key=lambda kv: (-kv[1], kv[0])))


def flatten_studies_for_company(company: Mapping[str, Any], limit: int = 200) -> list[dict[str, object]]:
    studies = company.get("studies")
    if not isinstance(studies, Sequence) or isinstance(studies, (str, bytes)):
        return []
    rows: list[dict[str, object]] = []
    for item in studies[:limit]:
        if not isinstance(item, Mapping):
            continue
        rows.append(
            {
                "id": item.get("id") or item.get("nct_id") or "",
                "title": item.get("title") or item.get("brief_title") or item.get("public_title") or "",
                "phase": _join_values(item.get("phase")) or item.get("phase", ""),
                "status": item.get("status", ""),
                "study_type": item.get("study_type", ""),
                "condition_mesh_terms": _join_values(item.get("condition_mesh_terms")),
                "condition_browse_branch_terms": _join_values(item.get("condition_browse_branch_terms")),
                "condition_browse_leaf_terms": _join_values(item.get("condition_browse_leaf_terms")),
                "intervention_types": _join_values(item.get("intervention_types")),
                "intervention_mesh_terms": _join_values(item.get("intervention_mesh_terms")),
                "intervention_browse_branch_terms": _join_values(item.get("intervention_browse_branch_terms")),
                "intervention_browse_leaf_terms": _join_values(item.get("intervention_browse_leaf_terms")),
                "arm_group_types": _join_values(item.get("arm_group_types")),
                "location_statuses": _join_values(item.get("location_statuses")),
                "primary_purpose": item.get("primary_purpose", ""),
                "observational_model": item.get("observational_model", ""),
                "enrollment_type": item.get("enrollment_type", ""),
                "number_of_arms": item.get("number_of_arms", ""),
                "masking": item.get("masking", ""),
                "design_who_masked": _join_values(item.get("design_who_masked")),
                "patient_registry": item.get("patient_registry", ""),
                "target_duration": item.get("target_duration", ""),
                "std_ages": _join_values(item.get("std_ages")),
                "minimum_age": item.get("minimum_age", ""),
                "maximum_age": item.get("maximum_age", ""),
                "primary_outcome_measures": _join_values(item.get("primary_outcome_measures")),
                "secondary_outcome_measures": _join_values(item.get("secondary_outcome_measures")),
                "other_outcome_measures": _join_values(item.get("other_outcome_measures")),
                "endpoint_categories": _join_values(item.get("endpoint_categories")),
                "primary_area": item.get("primary_area", ""),
                "research_areas": _join_values(item.get("research_areas")),
                "start_date": item.get("start_date", ""),
                "primary_completion_date": item.get("primary_completion_date", ""),
                "enrollment": item.get("enrollment", ""),
            }
        )
    return rows


__all__ = [
    "aggregate_counts",
    "build_company_features",
    "companies_table_rows",
    "flatten_studies_for_company",
]
