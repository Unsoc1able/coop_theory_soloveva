"""Shared constants and lightweight type aliases for the thesis dashboard."""

from __future__ import annotations

from typing import Any, Literal, TypedDict


PHASE_BUCKETS = [
    "Early Phase 1",
    "Phase 1",
    "Phase 1/Phase 2",
    "Phase 2",
    "Phase 2/Phase 3",
    "Phase 3",
    "Phase 4",
    "Not Applicable",
]

RESEARCH_AREAS = [
    "Oncology",
    "Dermatology/Cosmetology",
    "Cardiometabolic",
    "Infectious",
    "Neurology",
    "Immunology",
    "Longevity/Aging",
    "Rare diseases",
    "Respiratory",
    "Gastroenterology",
    "Women Health",
    "Other",
]


TerminationReason = Literal["stable", "cycle_detected", "max_steps"]
SharingRule = Literal["AD", "ES"]
ScenarioStructureKind = Literal["pi0", "pi_star_ad", "pi_star_es"]


class CompanySnapshot(TypedDict, total=False):
    name: str
    expr: str
    total_trials: int
    successes: int
    active_trials: int
    completed_trials: int
    n_I: int
    n_II: int
    n_III: int
    phase_counts: dict[str, int]
    status_counts: dict[str, int]
    study_type_counts: dict[str, int]
    condition_counts: dict[str, int]
    condition_mesh_counts: dict[str, int]
    condition_ancestor_counts: dict[str, int]
    condition_browse_branch_counts: dict[str, int]
    condition_browse_leaf_counts: dict[str, int]
    intervention_counts: dict[str, int]
    intervention_other_name_counts: dict[str, int]
    intervention_type_counts: dict[str, int]
    intervention_mesh_counts: dict[str, int]
    intervention_ancestor_counts: dict[str, int]
    intervention_browse_branch_counts: dict[str, int]
    intervention_browse_leaf_counts: dict[str, int]
    arm_group_type_counts: dict[str, int]
    keyword_counts: dict[str, int]
    country_counts: dict[str, int]
    location_status_counts: dict[str, int]
    observational_model_counts: dict[str, int]
    primary_purpose_counts: dict[str, int]
    intervention_model_counts: dict[str, int]
    allocation_counts: dict[str, int]
    number_of_arms_counts: dict[str, int]
    masking_counts: dict[str, int]
    design_who_masked_counts: dict[str, int]
    enrollment_type_counts: dict[str, int]
    patient_registry_counts: dict[str, int]
    target_duration_counts: dict[str, int]
    time_perspective_counts: dict[str, int]
    sampling_method_counts: dict[str, int]
    sex_counts: dict[str, int]
    healthy_volunteers_counts: dict[str, int]
    age_group_counts: dict[str, int]
    minimum_age_counts: dict[str, int]
    maximum_age_counts: dict[str, int]
    primary_outcome_measure_counts: dict[str, int]
    secondary_outcome_measure_counts: dict[str, int]
    other_outcome_measure_counts: dict[str, int]
    endpoint_category_counts: dict[str, int]
    status_timeline: dict[int, dict[str, int]]
    research_area_counts: dict[str, int]
    mean_enrollment: float
    median_enrollment: float
    studies: list[dict[str, object]]


class StudySnapshot(TypedDict, total=False):
    id: str
    nct_id: str
    lead_sponsor: str
    collaborators: list[str]
    phase: list[str]
    status: str
    study_type: str
    conditions: list[str]
    condition_mesh_terms: list[str]
    condition_ancestor_terms: list[str]
    condition_browse_branch_terms: list[str]
    condition_browse_leaf_terms: list[str]
    interventions: list[str]
    intervention_other_names: list[str]
    intervention_types: list[str]
    intervention_mesh_terms: list[str]
    intervention_ancestor_terms: list[str]
    intervention_browse_branch_terms: list[str]
    intervention_browse_leaf_terms: list[str]
    arm_group_types: list[str]
    keywords: list[str]
    countries: list[str]
    location_statuses: list[str]
    std_ages: list[str]
    observational_model: str
    primary_purpose: str
    intervention_model: str
    allocation: str
    number_of_arms: str
    masking: str
    design_who_masked: list[str]
    enrollment_type: str
    patient_registry: str
    target_duration: str
    time_perspective: str
    sampling_method: str
    minimum_age: str
    maximum_age: str
    sex: str
    healthy_volunteers: str
    enrollment: str | int
    primary_outcome_measures: list[str]
    secondary_outcome_measures: list[str]
    other_outcome_measures: list[str]
    endpoint_categories: list[str]
    start_date: str
    primary_completion_date: str
    last_update_post_date: str
    title: str
    brief_title: str
    official_title: str
    research_areas: list[str]
    primary_area: str


class ScenarioSnapshotMeta(TypedDict, total=False):
    path: str
    generated_at: str
    schema_version: int
    fields: list[str]
    signature: str


class ScenarioConfig(TypedDict, total=False):
    metric: str
    weights: dict[str, float]
    min_overlap: int
    neutral_similarity: float
    delta: float
    gamma: float
    max_steps: int
    selected_rule: SharingRule


class ScenarioArtifacts(TypedDict, total=False):
    selected_similarity: list[list[float]]
    selected_centered_A: list[list[float]]
    company_names: list[str]


class ScenarioRecord(TypedDict, total=False):
    id: str
    name: str
    created_at: str
    updated_at: str
    snapshot_meta: ScenarioSnapshotMeta
    companies: list[dict[str, Any]]
    config: ScenarioConfig
    artifacts: ScenarioArtifacts
    structures: dict[str, list[list[int]]]
    traces: dict[str, Any]
    compare_summary: dict[str, Any]


__all__ = [
    "CompanySnapshot",
    "PHASE_BUCKETS",
    "RESEARCH_AREAS",
    "ScenarioArtifacts",
    "ScenarioConfig",
    "ScenarioRecord",
    "ScenarioSnapshotMeta",
    "ScenarioStructureKind",
    "SharingRule",
    "StudySnapshot",
    "TerminationReason",
]
