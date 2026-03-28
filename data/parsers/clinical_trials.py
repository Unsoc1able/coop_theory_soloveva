"""High level parsers for ClinicalTrials.gov datasets."""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from statistics import median
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Sequence

from dateutil import parser as date_parser

from app.thesis.domain_mapping import infer_research_areas, primary_research_area

from .base import BaseParser
from .clinical_trials_api import ClinicalTrialsClient

# Fields that we will reuse. ``Phase`` and ``OverallStatus`` are critical for
# the R&D modelling. Additional metadata makes the dataset more useful for
# debugging and manual inspection.
FIELDS: Sequence[str] = (
    "NCTId",
    "BriefTitle",
    "OfficialTitle",
    "LeadSponsorName",
    "CollaboratorName",
    "Phase",
    "OverallStatus",
    "StudyType",
    "Condition",
    "ConditionMeshTerm",
    "ConditionAncestorTerm",
    "ConditionBrowseBranchName",
    "ConditionBrowseLeafName",
    "InterventionName",
    "InterventionOtherName",
    "InterventionType",
    "InterventionMeshTerm",
    "InterventionAncestorTerm",
    "InterventionBrowseBranchName",
    "InterventionBrowseLeafName",
    "ArmGroupType",
    "Keyword",
    "LocationCountry",
    "LocationStatus",
    "ObservationalModel",
    "PrimaryPurpose",
    "InterventionModel",
    "Allocation",
    "NumberOfArms",
    "Masking",
    "DesignWhoMasked",
    "EnrollmentType",
    "TargetDuration",
    "PatientRegistry",
    "TimePerspective",
    "SamplingMethod",
    "StdAge",
    "MinimumAge",
    "MaximumAge",
    "Sex",
    "HealthyVolunteers",
    "EnrollmentCount",
    "PrimaryOutcomeMeasure",
    "SecondaryOutcomeMeasure",
    "OtherOutcomeMeasure",
    "StartDate",
    "PrimaryCompletionDate",
    "LastUpdatePostDate",
)

DEFAULT_SPONSORS: Sequence[str] = (
    "Pfizer",
    "BIOCAD",
    "Generium",
    "R-Pharm",
    "Pharmstandard",
    "Geropharm",
    "Petrovax",
    "Valenta",
    "Nanolek",
    "ChemRar",
    "AstraZeneca",
    "Novartis",
    "Johnson & Johnson",
    "Roche",
    "Sanofi",
    "Bayer",
    "AbbVie",
    "Gilead",
    "Moderna",
    "Takeda",
    "Merck",
    "Bristol-Myers Squibb",
    "Eli Lilly and Company",
    "Amgen",
    "GlaxoSmithKline",
    "Boehringer Ingelheim",
    "Astellas Pharma",
    "Daiichi Sankyo",
    "Regeneron Pharmaceuticals",
    "Vertex Pharmaceuticals",
    "Biogen",
    "CSL Behring",
    "Novo Nordisk",
    "UCB",
    "Sumitomo Pharma",
    "Ipsen",
    "Alnylam Pharmaceuticals",
    "Incyte Corporation",
    "BeiGene",
    "Seagen",
    "argenx",
    "Jazz Pharmaceuticals",
    "Otsuka Pharmaceutical",
    "Chugai Pharmaceutical",
    "Teva Pharmaceutical Industries",
    "Sun Pharmaceutical Industries",
    "Dr. Reddy's Laboratories",
    "Lupin Limited",
    "KRKA",
    "Servier",
)

# Keywords used by the API when a study does not contain a standard phase entry.
NON_PHASE_VALUES = {
    "EARLY_PHASE1": "Early Phase 1",
    "NA": "Not Applicable",
    "PHASE1_PHASE2": "Phase 1/Phase 2",
    "PHASE2_PHASE3": "Phase 2/Phase 3",
}


def normalise_phase(value: str) -> Sequence[str]:
    """Split compound phase labels into canonical buckets."""

    value = value.strip()
    if not value:
        return ()

    replacements = {
        "EARLY PHASE 1": "Early Phase 1",
        "PHASE 1/PHASE 2": "Phase 1/Phase 2",
        "PHASE 2/PHASE 3": "Phase 2/Phase 3",
    }
    value = replacements.get(value.upper(), value)
    if value.upper() in NON_PHASE_VALUES:
        return (NON_PHASE_VALUES[value.upper()],)

    separators = ["/", "|", ","]
    for sep in separators:
        if sep in value:
            return tuple(part.strip() for part in value.split(sep) if part.strip())
    return (value,)


def _first_value(record: Mapping[str, List[str]], field: str) -> str:
    values = record.get(field, [])
    return values[0] if values else ""


def _parse_year(raw_value: str) -> int | None:
    """Return a best-effort year extracted from a date-ish string."""

    if not raw_value:
        return None
    try:
        return date_parser.parse(raw_value, default=datetime(1900, 1, 1)).year
    except (ValueError, TypeError, OverflowError):
        return None


ENDPOINT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Efficacy": ("efficacy", "response rate", "improvement", "remission", "clinical response"),
    "Safety/Tolerability": ("safety", "adverse event", "tolerability", "toxicity", "side effect"),
    "Survival": ("survival", "overall survival", "progression-free", "pfs", "os"),
    "Biomarker": ("biomarker", "marker", "expression", "genomic", "mutation"),
    "PK/PD": ("pharmacokinetic", "pharmacodynamic", "pk", "pd", "bioavailability"),
    "Quality of Life": ("quality of life", "qol", "patient-reported", "hrqol"),
    "Functional": ("functional", "mobility", "disability", "activity score"),
}


def infer_endpoint_categories(measures: Sequence[str]) -> list[str]:
    text = " ".join(str(m).lower() for m in measures if isinstance(m, str) and m.strip())
    if not text:
        return []
    categories: list[str] = []
    for category, keywords in ENDPOINT_KEYWORDS.items():
        if any(keyword in text for keyword in keywords):
            categories.append(category)
    return categories


def aggregate_trials(studies: Iterable[Dict[str, List[str]]]) -> Dict[str, object]:
    """Aggregate per-phase/status statistics + history for the studies list."""

    phase_counter: Counter[str] = Counter()
    status_counter: Counter[str] = Counter()
    study_type_counter: Counter[str] = Counter()
    condition_counter: Counter[str] = Counter()
    condition_mesh_counter: Counter[str] = Counter()
    condition_ancestor_counter: Counter[str] = Counter()
    condition_browse_branch_counter: Counter[str] = Counter()
    condition_browse_leaf_counter: Counter[str] = Counter()
    intervention_counter: Counter[str] = Counter()
    intervention_other_name_counter: Counter[str] = Counter()
    intervention_type_counter: Counter[str] = Counter()
    intervention_mesh_counter: Counter[str] = Counter()
    intervention_ancestor_counter: Counter[str] = Counter()
    intervention_browse_branch_counter: Counter[str] = Counter()
    intervention_browse_leaf_counter: Counter[str] = Counter()
    arm_group_type_counter: Counter[str] = Counter()
    keyword_counter: Counter[str] = Counter()
    country_counter: Counter[str] = Counter()
    location_status_counter: Counter[str] = Counter()
    observational_model_counter: Counter[str] = Counter()
    primary_purpose_counter: Counter[str] = Counter()
    intervention_model_counter: Counter[str] = Counter()
    allocation_counter: Counter[str] = Counter()
    number_of_arms_counter: Counter[str] = Counter()
    masking_counter: Counter[str] = Counter()
    design_who_masked_counter: Counter[str] = Counter()
    enrollment_type_counter: Counter[str] = Counter()
    patient_registry_counter: Counter[str] = Counter()
    target_duration_counter: Counter[str] = Counter()
    time_perspective_counter: Counter[str] = Counter()
    sampling_method_counter: Counter[str] = Counter()
    sex_counter: Counter[str] = Counter()
    healthy_volunteers_counter: Counter[str] = Counter()
    age_group_counter: Counter[str] = Counter()
    minimum_age_counter: Counter[str] = Counter()
    maximum_age_counter: Counter[str] = Counter()
    primary_outcome_measure_counter: Counter[str] = Counter()
    secondary_outcome_measure_counter: Counter[str] = Counter()
    other_outcome_measure_counter: Counter[str] = Counter()
    endpoint_category_counter: Counter[str] = Counter()
    research_area_counter: Counter[str] = Counter()
    timeline: Dict[int, Dict[str, int]] = {}
    successes = 0
    active_trials = 0
    completed_trials = 0
    enrollment_values: list[int] = []

    for study in studies:
        phase_values = study.get("Phase", [])
        if phase_values:
            for label in normalise_phase(phase_values[0]):
                phase_counter[label] += 1

        status = _first_value(study, "OverallStatus")
        if status:
            status_counter[status] += 1
            if status.lower().startswith("completed"):
                successes += 1
                completed_trials += 1
            if "recruiting" in status.lower() or "active" in status.lower():
                active_trials += 1

        study_type = _first_value(study, "StudyType")
        if study_type:
            study_type_counter[study_type] += 1

        for condition in study.get("Condition", []) or []:
            if condition:
                condition_counter[condition] += 1
        for term in study.get("ConditionMeshTerm", []) or []:
            if term:
                condition_mesh_counter[term] += 1
        for term in study.get("ConditionAncestorTerm", []) or []:
            if term:
                condition_ancestor_counter[term] += 1
        for term in study.get("ConditionBrowseBranchName", []) or []:
            if term:
                condition_browse_branch_counter[term] += 1
        for term in study.get("ConditionBrowseLeafName", []) or []:
            if term:
                condition_browse_leaf_counter[term] += 1
        for intervention in study.get("InterventionName", []) or []:
            if intervention:
                intervention_counter[intervention] += 1
        for alias in study.get("InterventionOtherName", []) or []:
            if alias:
                intervention_other_name_counter[alias] += 1
        for intervention_type in study.get("InterventionType", []) or []:
            if intervention_type:
                intervention_type_counter[intervention_type] += 1
        for term in study.get("InterventionMeshTerm", []) or []:
            if term:
                intervention_mesh_counter[term] += 1
        for term in study.get("InterventionAncestorTerm", []) or []:
            if term:
                intervention_ancestor_counter[term] += 1
        for term in study.get("InterventionBrowseBranchName", []) or []:
            if term:
                intervention_browse_branch_counter[term] += 1
        for term in study.get("InterventionBrowseLeafName", []) or []:
            if term:
                intervention_browse_leaf_counter[term] += 1
        for arm_type in study.get("ArmGroupType", []) or []:
            if arm_type:
                arm_group_type_counter[arm_type] += 1
        for keyword in study.get("Keyword", []) or []:
            if keyword:
                keyword_counter[keyword] += 1
        for country in study.get("LocationCountry", []) or []:
            if country:
                country_counter[country] += 1
        for loc_status in study.get("LocationStatus", []) or []:
            if loc_status:
                location_status_counter[loc_status] += 1
        for model in study.get("ObservationalModel", []) or []:
            if model:
                observational_model_counter[model] += 1
        for purpose in study.get("PrimaryPurpose", []) or []:
            if purpose:
                primary_purpose_counter[purpose] += 1
        for model in study.get("InterventionModel", []) or []:
            if model:
                intervention_model_counter[model] += 1
        for allocation in study.get("Allocation", []) or []:
            if allocation:
                allocation_counter[allocation] += 1
        number_of_arms = _first_value(study, "NumberOfArms")
        if number_of_arms:
            number_of_arms_counter[number_of_arms] += 1
        for masking in study.get("Masking", []) or []:
            if masking:
                masking_counter[masking] += 1
        for masking_actor in study.get("DesignWhoMasked", []) or []:
            if masking_actor:
                design_who_masked_counter[masking_actor] += 1
        for enrollment_type in study.get("EnrollmentType", []) or []:
            if enrollment_type:
                enrollment_type_counter[enrollment_type] += 1
        for patient_registry in study.get("PatientRegistry", []) or []:
            if patient_registry:
                patient_registry_counter[patient_registry] += 1
        for target_duration in study.get("TargetDuration", []) or []:
            if target_duration:
                target_duration_counter[target_duration] += 1
        for perspective in study.get("TimePerspective", []) or []:
            if perspective:
                time_perspective_counter[perspective] += 1
        for sampling in study.get("SamplingMethod", []) or []:
            if sampling:
                sampling_method_counter[sampling] += 1
        for sex in study.get("Sex", []) or []:
            if sex:
                sex_counter[sex] += 1
        for hv in study.get("HealthyVolunteers", []) or []:
            if hv:
                healthy_volunteers_counter[hv] += 1
        for std_age in study.get("StdAge", []) or []:
            norm_age = _normalise_std_age_label(std_age)
            if norm_age:
                age_group_counter[norm_age] += 1
        min_age = _first_value(study, "MinimumAge")
        if min_age:
            minimum_age_counter[min_age] += 1
        max_age = _first_value(study, "MaximumAge")
        if max_age:
            maximum_age_counter[max_age] += 1
        primary_outcome_measures = [m for m in (study.get("PrimaryOutcomeMeasure", []) or []) if m]
        for outcome in primary_outcome_measures:
            primary_outcome_measure_counter[outcome] += 1
        secondary_outcome_measures = [m for m in (study.get("SecondaryOutcomeMeasure", []) or []) if m]
        for outcome in secondary_outcome_measures:
            secondary_outcome_measure_counter[outcome] += 1
        other_outcome_measures = [m for m in (study.get("OtherOutcomeMeasure", []) or []) if m]
        for outcome in other_outcome_measures:
            other_outcome_measure_counter[outcome] += 1

        for category in infer_endpoint_categories(
            primary_outcome_measures + secondary_outcome_measures + other_outcome_measures
        ):
            endpoint_category_counter[category] += 1

        title_payload = {
            "brief_title": _first_value(study, "BriefTitle"),
            "official_title": _first_value(study, "OfficialTitle"),
            "conditions": study.get("Condition", []) or [],
            "condition_mesh_terms": study.get("ConditionMeshTerm", []) or [],
            "condition_ancestor_terms": study.get("ConditionAncestorTerm", []) or [],
            "condition_browse_branch_terms": study.get("ConditionBrowseBranchName", []) or [],
            "condition_browse_leaf_terms": study.get("ConditionBrowseLeafName", []) or [],
            "interventions": study.get("InterventionName", []) or [],
            "intervention_other_names": study.get("InterventionOtherName", []) or [],
            "intervention_mesh_terms": study.get("InterventionMeshTerm", []) or [],
            "intervention_ancestor_terms": study.get("InterventionAncestorTerm", []) or [],
            "intervention_browse_branch_terms": study.get("InterventionBrowseBranchName", []) or [],
            "intervention_browse_leaf_terms": study.get("InterventionBrowseLeafName", []) or [],
            "keywords": study.get("Keyword", []) or [],
        }
        for area in infer_research_areas(title_payload):
            research_area_counter[area] += 1

        enrollment = _safe_int(_first_value(study, "EnrollmentCount"))
        if enrollment > 0:
            enrollment_values.append(enrollment)

        start_year = _parse_year(_first_value(study, "StartDate"))
        completion_year = _parse_year(_first_value(study, "PrimaryCompletionDate"))

        if start_year:
            timeline.setdefault(start_year, {"started": 0, "completed": 0})["started"] += 1
        if completion_year:
            timeline.setdefault(completion_year, {"started": 0, "completed": 0})["completed"] += 1

    return {
        "phase_counts": phase_counter,
        "status_counts": status_counter,
        "study_type_counts": study_type_counter,
        "condition_counts": condition_counter,
        "condition_mesh_counts": condition_mesh_counter,
        "condition_ancestor_counts": condition_ancestor_counter,
        "condition_browse_branch_counts": condition_browse_branch_counter,
        "condition_browse_leaf_counts": condition_browse_leaf_counter,
        "intervention_counts": intervention_counter,
        "intervention_other_name_counts": intervention_other_name_counter,
        "intervention_type_counts": intervention_type_counter,
        "intervention_mesh_counts": intervention_mesh_counter,
        "intervention_ancestor_counts": intervention_ancestor_counter,
        "intervention_browse_branch_counts": intervention_browse_branch_counter,
        "intervention_browse_leaf_counts": intervention_browse_leaf_counter,
        "arm_group_type_counts": arm_group_type_counter,
        "keyword_counts": keyword_counter,
        "country_counts": country_counter,
        "location_status_counts": location_status_counter,
        "observational_model_counts": observational_model_counter,
        "primary_purpose_counts": primary_purpose_counter,
        "intervention_model_counts": intervention_model_counter,
        "allocation_counts": allocation_counter,
        "number_of_arms_counts": number_of_arms_counter,
        "masking_counts": masking_counter,
        "design_who_masked_counts": design_who_masked_counter,
        "enrollment_type_counts": enrollment_type_counter,
        "patient_registry_counts": patient_registry_counter,
        "target_duration_counts": target_duration_counter,
        "time_perspective_counts": time_perspective_counter,
        "sampling_method_counts": sampling_method_counter,
        "sex_counts": sex_counter,
        "healthy_volunteers_counts": healthy_volunteers_counter,
        "age_group_counts": age_group_counter,
        "minimum_age_counts": minimum_age_counter,
        "maximum_age_counts": maximum_age_counter,
        "primary_outcome_measure_counts": primary_outcome_measure_counter,
        "secondary_outcome_measure_counts": secondary_outcome_measure_counter,
        "other_outcome_measure_counts": other_outcome_measure_counter,
        "endpoint_category_counts": endpoint_category_counter,
        "research_area_counts": research_area_counter,
        "status_timeline": {year: timeline[year] for year in sorted(timeline)},
        "successes": successes,
        "active_trials": active_trials,
        "completed_trials": completed_trials,
        "mean_enrollment": (sum(enrollment_values) / len(enrollment_values)) if enrollment_values else None,
        "median_enrollment": median(enrollment_values) if enrollment_values else None,
    }


def _safe_int(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value.replace(",", ""))
        except ValueError:
            try:
                return int(float(value))
            except ValueError:
                return 0
    return 0


def _normalise_std_age_label(value: str) -> str:
    raw = (value or "").strip()
    if not raw:
        return ""
    upper = raw.upper().replace(" ", "_")
    mapping = {
        "CHILD": "Child",
        "ADULT": "Adult",
        "OLDER_ADULT": "Older Adult",
        "OLDERADULT": "Older Adult",
    }
    return mapping.get(upper, raw.title())


class _ClinicalTrialsBaseParser(BaseParser):
    """Common configuration shared by ClinicalTrials.gov parsers."""

    def __init__(
        self,
        *,
        client: ClinicalTrialsClient | None = None,
        fields: Sequence[str] = FIELDS,
        batch_size: int = 200,
        max_studies: int | None = 1000,
    ) -> None:
        self.client = client or ClinicalTrialsClient()
        self.fields = tuple(fields)
        self.batch_size = batch_size
        self.max_studies = max_studies

    def _collect_studies(self, expr: str) -> List[Dict[str, List[str]]]:
        """Fetch study records for the provided expression."""

        studies: List[Dict[str, List[str]]] = []
        fetch_kwargs = {}
        if self.max_studies is not None:
            fetch_kwargs["max_rank"] = self.max_studies

        for chunk in self.client.fetch_study_fields(
            expr=expr,
            fields=self.fields,
            batch_size=self.batch_size,
            **fetch_kwargs,
        ):
            studies.extend(chunk.studies)
        return studies

    @staticmethod
    def _format_aggregated(
        *,
        expr: str,
        studies: List[Dict[str, List[str]]],
    ) -> Dict[str, object]:
        aggregated = aggregate_trials(studies)
        normalized_studies = []
        for study in studies:
            research_areas = infer_research_areas(
                {
                    "brief_title": _first_value(study, "BriefTitle"),
                    "official_title": _first_value(study, "OfficialTitle"),
                    "conditions": study.get("Condition", []) or [],
                    "condition_mesh_terms": study.get("ConditionMeshTerm", []) or [],
                    "condition_ancestor_terms": study.get("ConditionAncestorTerm", []) or [],
                    "condition_browse_branch_terms": study.get("ConditionBrowseBranchName", []) or [],
                    "condition_browse_leaf_terms": study.get("ConditionBrowseLeafName", []) or [],
                    "interventions": study.get("InterventionName", []) or [],
                    "intervention_other_names": study.get("InterventionOtherName", []) or [],
                    "intervention_mesh_terms": study.get("InterventionMeshTerm", []) or [],
                    "intervention_ancestor_terms": study.get("InterventionAncestorTerm", []) or [],
                    "intervention_browse_branch_terms": study.get("InterventionBrowseBranchName", []) or [],
                    "intervention_browse_leaf_terms": study.get("InterventionBrowseLeafName", []) or [],
                    "keywords": study.get("Keyword", []) or [],
                }
            )
            normalized_studies.append(
                {
                    "id": _first_value(study, "NCTId"),
                    "title": _first_value(study, "BriefTitle") or _first_value(study, "OfficialTitle"),
                    "brief_title": _first_value(study, "BriefTitle"),
                    "official_title": _first_value(study, "OfficialTitle"),
                    "lead_sponsor": _first_value(study, "LeadSponsorName"),
                    "collaborators": study.get("CollaboratorName", []) or [],
                    "phase": list(normalise_phase(_first_value(study, "Phase"))),
                    "status": _first_value(study, "OverallStatus"),
                    "study_type": _first_value(study, "StudyType"),
                    "conditions": study.get("Condition", []) or [],
                    "condition_mesh_terms": study.get("ConditionMeshTerm", []) or [],
                    "condition_ancestor_terms": study.get("ConditionAncestorTerm", []) or [],
                    "condition_browse_branch_terms": study.get("ConditionBrowseBranchName", []) or [],
                    "condition_browse_leaf_terms": study.get("ConditionBrowseLeafName", []) or [],
                    "interventions": study.get("InterventionName", []) or [],
                    "intervention_other_names": study.get("InterventionOtherName", []) or [],
                    "intervention_types": study.get("InterventionType", []) or [],
                    "intervention_mesh_terms": study.get("InterventionMeshTerm", []) or [],
                    "intervention_ancestor_terms": study.get("InterventionAncestorTerm", []) or [],
                    "intervention_browse_branch_terms": study.get("InterventionBrowseBranchName", []) or [],
                    "intervention_browse_leaf_terms": study.get("InterventionBrowseLeafName", []) or [],
                    "arm_group_types": study.get("ArmGroupType", []) or [],
                    "keywords": study.get("Keyword", []) or [],
                    "countries": study.get("LocationCountry", []) or [],
                    "location_statuses": study.get("LocationStatus", []) or [],
                    "observational_model": _first_value(study, "ObservationalModel"),
                    "primary_purpose": _first_value(study, "PrimaryPurpose"),
                    "intervention_model": _first_value(study, "InterventionModel"),
                    "allocation": _first_value(study, "Allocation"),
                    "number_of_arms": _first_value(study, "NumberOfArms"),
                    "masking": _first_value(study, "Masking"),
                    "design_who_masked": study.get("DesignWhoMasked", []) or [],
                    "enrollment_type": _first_value(study, "EnrollmentType"),
                    "patient_registry": _first_value(study, "PatientRegistry"),
                    "target_duration": _first_value(study, "TargetDuration"),
                    "time_perspective": _first_value(study, "TimePerspective"),
                    "sampling_method": _first_value(study, "SamplingMethod"),
                    "std_ages": [_normalise_std_age_label(x) for x in (study.get("StdAge", []) or []) if _normalise_std_age_label(x)],
                    "minimum_age": _first_value(study, "MinimumAge"),
                    "maximum_age": _first_value(study, "MaximumAge"),
                    "sex": _first_value(study, "Sex"),
                    "healthy_volunteers": _first_value(study, "HealthyVolunteers"),
                    "enrollment": _first_value(study, "EnrollmentCount"),
                    "primary_outcome_measures": study.get("PrimaryOutcomeMeasure", []) or [],
                    "secondary_outcome_measures": study.get("SecondaryOutcomeMeasure", []) or [],
                    "other_outcome_measures": study.get("OtherOutcomeMeasure", []) or [],
                    "endpoint_categories": infer_endpoint_categories(
                        (study.get("PrimaryOutcomeMeasure", []) or [])
                        + (study.get("SecondaryOutcomeMeasure", []) or [])
                        + (study.get("OtherOutcomeMeasure", []) or [])
                    ),
                    "start_date": _first_value(study, "StartDate"),
                    "primary_completion_date": _first_value(study, "PrimaryCompletionDate"),
                    "last_update_post_date": _first_value(study, "LastUpdatePostDate"),
                    "research_areas": research_areas,
                    "primary_area": primary_research_area({"research_areas": research_areas}),
                }
            )
        return {
            "expr": expr,
            "total_trials": len(studies),
            "phase_counts": dict(aggregated["phase_counts"]),
            "status_counts": dict(aggregated["status_counts"]),
            "study_type_counts": dict(aggregated["study_type_counts"]),
            "condition_counts": dict(aggregated["condition_counts"]),
            "condition_mesh_counts": dict(aggregated["condition_mesh_counts"]),
            "condition_ancestor_counts": dict(aggregated["condition_ancestor_counts"]),
            "condition_browse_branch_counts": dict(aggregated["condition_browse_branch_counts"]),
            "condition_browse_leaf_counts": dict(aggregated["condition_browse_leaf_counts"]),
            "intervention_counts": dict(aggregated["intervention_counts"]),
            "intervention_other_name_counts": dict(aggregated["intervention_other_name_counts"]),
            "intervention_type_counts": dict(aggregated["intervention_type_counts"]),
            "intervention_mesh_counts": dict(aggregated["intervention_mesh_counts"]),
            "intervention_ancestor_counts": dict(aggregated["intervention_ancestor_counts"]),
            "intervention_browse_branch_counts": dict(aggregated["intervention_browse_branch_counts"]),
            "intervention_browse_leaf_counts": dict(aggregated["intervention_browse_leaf_counts"]),
            "arm_group_type_counts": dict(aggregated["arm_group_type_counts"]),
            "keyword_counts": dict(aggregated["keyword_counts"]),
            "country_counts": dict(aggregated["country_counts"]),
            "location_status_counts": dict(aggregated["location_status_counts"]),
            "observational_model_counts": dict(aggregated["observational_model_counts"]),
            "primary_purpose_counts": dict(aggregated["primary_purpose_counts"]),
            "intervention_model_counts": dict(aggregated["intervention_model_counts"]),
            "allocation_counts": dict(aggregated["allocation_counts"]),
            "number_of_arms_counts": dict(aggregated["number_of_arms_counts"]),
            "masking_counts": dict(aggregated["masking_counts"]),
            "design_who_masked_counts": dict(aggregated["design_who_masked_counts"]),
            "enrollment_type_counts": dict(aggregated["enrollment_type_counts"]),
            "patient_registry_counts": dict(aggregated["patient_registry_counts"]),
            "target_duration_counts": dict(aggregated["target_duration_counts"]),
            "time_perspective_counts": dict(aggregated["time_perspective_counts"]),
            "sampling_method_counts": dict(aggregated["sampling_method_counts"]),
            "sex_counts": dict(aggregated["sex_counts"]),
            "healthy_volunteers_counts": dict(aggregated["healthy_volunteers_counts"]),
            "age_group_counts": dict(aggregated["age_group_counts"]),
            "minimum_age_counts": dict(aggregated["minimum_age_counts"]),
            "maximum_age_counts": dict(aggregated["maximum_age_counts"]),
            "primary_outcome_measure_counts": dict(aggregated["primary_outcome_measure_counts"]),
            "secondary_outcome_measure_counts": dict(aggregated["secondary_outcome_measure_counts"]),
            "other_outcome_measure_counts": dict(aggregated["other_outcome_measure_counts"]),
            "endpoint_category_counts": dict(aggregated["endpoint_category_counts"]),
            "research_area_counts": dict(aggregated["research_area_counts"]),
            "status_timeline": aggregated["status_timeline"],
            "successes": aggregated["successes"],
            "active_trials": aggregated["active_trials"],
            "completed_trials": aggregated["completed_trials"],
            "mean_enrollment": aggregated["mean_enrollment"],
            "median_enrollment": aggregated["median_enrollment"],
            "studies": normalized_studies,
        }


class ClinicalTrialsBySponsorParser(_ClinicalTrialsBaseParser):
    """Parser that aggregates trial statistics per sponsor."""

    source = "clinical_trials_by_sponsor"

    def __init__(
        self,
        sponsors: Sequence[str] | None = None,
        *,
        expr_template: str = 'AREA[LeadSponsorName]"{sponsor}"',
        client: ClinicalTrialsClient | None = None,
        fields: Sequence[str] = FIELDS,
        batch_size: int = 200,
        max_studies: int | None = 1000,
    ) -> None:
        super().__init__(
            client=client,
            fields=fields,
            batch_size=batch_size,
            max_studies=max_studies,
        )
        self.expr_template = expr_template
        self.sponsors = tuple(sponsors or DEFAULT_SPONSORS)

    def fetch(self) -> Iterator[Dict[str, object]]:
        for sponsor in self.sponsors:
            expr = self.expr_template.format(sponsor=sponsor)
            studies = self._collect_studies(expr)
            payload = self._format_aggregated(expr=expr, studies=studies)
            payload["name"] = sponsor
            yield payload


class ClinicalTrialsExpressionParser(_ClinicalTrialsBaseParser):
    """Parser that aggregates statistics for an arbitrary expression."""

    source = "clinical_trials_expression"

    def __init__(
        self,
        expr: str,
        *,
        client: ClinicalTrialsClient | None = None,
        fields: Sequence[str] = FIELDS,
        batch_size: int = 200,
        max_studies: int | None = 1000,
    ) -> None:
        if not expr:
            raise ValueError("ClinicalTrialsExpressionParser requires a non-empty expression")

        super().__init__(
            client=client,
            fields=fields,
            batch_size=batch_size,
            max_studies=max_studies,
        )
        self.expr = expr

    def fetch(self) -> Iterator[Dict[str, object]]:
        studies = self._collect_studies(self.expr)
        yield self._format_aggregated(expr=self.expr, studies=studies)


__all__ = [
    "ClinicalTrialsBySponsorParser",
    "ClinicalTrialsExpressionParser",
    "DEFAULT_SPONSORS",
    "FIELDS",
    "aggregate_trials",
    "normalise_phase",
]
