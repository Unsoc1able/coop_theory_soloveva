"""Integration-style checks for ClinicalTrials.gov parsers."""

from __future__ import annotations

from typing import Dict, Iterable, Iterator, List, Sequence

import pytest

from data.parsers.clinical_trials import (
    ClinicalTrialsBySponsorParser,
    ClinicalTrialsExpressionParser,
)
from data.parsers.clinical_trials_api import StudyFieldsResponse


class _FakeClinicalTrialsClient:
    def __init__(self, responses_by_expr: Dict[str, Sequence[StudyFieldsResponse]]) -> None:
        self._responses = {expr: list(chunks) for expr, chunks in responses_by_expr.items()}
        self.calls: List[Dict[str, object]] = []

    def fetch_study_fields(
        self,
        *,
        expr: str,
        fields: Iterable[str],
        batch_size: int,
        max_rank: int | None = None,
        **kwargs: object,
    ) -> Iterator[StudyFieldsResponse]:
        self.calls.append(
            {
                "expr": expr,
                "fields": tuple(fields),
                "batch_size": batch_size,
                "max_rank": max_rank,
            }
        )
        yield from self._responses.get(expr, [])


@pytest.fixture()
def fake_study_chunks() -> Dict[str, List[StudyFieldsResponse]]:
    def make_study(
        *,
        phase: str,
        status: str,
        sponsor: str,
        name_suffix: str,
        condition: str = "",
        intervention: str = "",
        intervention_other_names: list[str] | None = None,
        intervention_type: str = "Drug",
        arm_group_types: list[str] | None = None,
        keyword: str = "",
        observational_model: str = "",
        primary_purpose: str = "",
        design_who_masked: list[str] | None = None,
        enrollment_type: str = "",
        min_age: str = "",
        max_age: str = "",
        patient_registry: str = "",
        target_duration: str = "",
        condition_mesh_terms: list[str] | None = None,
        condition_ancestor_terms: list[str] | None = None,
        condition_browse_branch_terms: list[str] | None = None,
        condition_browse_leaf_terms: list[str] | None = None,
        intervention_mesh_terms: list[str] | None = None,
        intervention_ancestor_terms: list[str] | None = None,
        intervention_browse_branch_terms: list[str] | None = None,
        intervention_browse_leaf_terms: list[str] | None = None,
        location_statuses: list[str] | None = None,
        number_of_arms: str = "",
        primary_outcome_measures: list[str] | None = None,
        secondary_outcome_measures: list[str] | None = None,
        other_outcome_measures: list[str] | None = None,
        std_ages: list[str] | None = None,
        start: str | None = None,
        completion: str | None = None,
    ) -> Dict[str, List[str]]:
        return {
            "NCTId": [f"NCT-{sponsor}-{name_suffix}"],
            "BriefTitle": [f"{condition or 'General'} study {name_suffix}"],
            "OfficialTitle": [f"Official {name_suffix}"],
            "LeadSponsorName": [sponsor],
            "Phase": [phase],
            "OverallStatus": [status],
            "StudyType": ["Interventional"],
            "Condition": [condition] if condition else [],
            "ConditionMeshTerm": condition_mesh_terms or [],
            "ConditionAncestorTerm": condition_ancestor_terms or [],
            "ConditionBrowseBranchName": condition_browse_branch_terms or [],
            "ConditionBrowseLeafName": condition_browse_leaf_terms or [],
            "InterventionName": [intervention] if intervention else [],
            "InterventionOtherName": intervention_other_names or [],
            "InterventionType": [intervention_type] if intervention_type else [],
            "InterventionMeshTerm": intervention_mesh_terms or [],
            "InterventionAncestorTerm": intervention_ancestor_terms or [],
            "InterventionBrowseBranchName": intervention_browse_branch_terms or [],
            "InterventionBrowseLeafName": intervention_browse_leaf_terms or [],
            "ArmGroupType": arm_group_types or [],
            "Keyword": [keyword] if keyword else [],
            "LocationCountry": ["United States"],
            "LocationStatus": location_statuses or [],
            "ObservationalModel": [observational_model] if observational_model else [],
            "PrimaryPurpose": [primary_purpose] if primary_purpose else [],
            "NumberOfArms": [number_of_arms] if number_of_arms else [],
            "DesignWhoMasked": design_who_masked or [],
            "EnrollmentType": [enrollment_type] if enrollment_type else [],
            "MinimumAge": [min_age] if min_age else [],
            "MaximumAge": [max_age] if max_age else [],
            "PatientRegistry": [patient_registry] if patient_registry else [],
            "TargetDuration": [target_duration] if target_duration else [],
            "StdAge": std_ages or ["Adult"],
            "Sex": ["All"],
            "HealthyVolunteers": ["No"],
            "PrimaryOutcomeMeasure": primary_outcome_measures or [],
            "SecondaryOutcomeMeasure": secondary_outcome_measures or [],
            "OtherOutcomeMeasure": other_outcome_measures or [],
            "StartDate": [start] if start else [],
            "PrimaryCompletionDate": [completion] if completion else [],
        }

    return {
        'AREA[LeadSponsorName]"Pfizer"': [
            StudyFieldsResponse(
                studies=[
                    make_study(
                        phase="Phase 3",
                        status="Recruiting",
                        sponsor="Pfizer",
                        name_suffix="01",
                        condition="Oncology",
                        intervention="Monoclonal antibody",
                        intervention_other_names=["mAb-A"],
                        intervention_type="Biological",
                        arm_group_types=["Experimental", "Placebo Comparator"],
                        condition_mesh_terms=["Breast Neoplasms"],
                        condition_ancestor_terms=["Neoplasms"],
                        condition_browse_branch_terms=["C04 Neoplasms"],
                        condition_browse_leaf_terms=["C04.588 Breast Neoplasms"],
                        intervention_mesh_terms=["Antibodies, Monoclonal"],
                        intervention_ancestor_terms=["Immunologic Factors"],
                        intervention_browse_branch_terms=["D12 Protein Preparations"],
                        intervention_browse_leaf_terms=["D12.776 Monoclonal Antibodies"],
                        location_statuses=["Recruiting"],
                        number_of_arms="2",
                        primary_outcome_measures=["Overall survival"],
                        secondary_outcome_measures=["Adverse events"],
                        other_outcome_measures=["Biomarker expression"],
                        keyword="cancer",
                        primary_purpose="Treatment",
                        design_who_masked=["Participant", "Care Provider"],
                        enrollment_type="Actual",
                        min_age="18 Years",
                        max_age="75 Years",
                        patient_registry="No",
                        target_duration="12 Months",
                        std_ages=["Adult", "Older Adult"],
                        start="2020-01-01",
                    ),
                    make_study(
                        phase="Phase 2",
                        status="Completed",
                        sponsor="Pfizer",
                        name_suffix="02",
                        condition="Metabolic",
                        intervention="Small molecule",
                        intervention_type="Drug",
                        keyword="diabetes",
                        primary_purpose="Treatment",
                        std_ages=["Adult"],
                        start="2018-01-01",
                        completion="2020-06-01",
                    ),
                ],
                total_studies=2,
                next_rank=None,
            )
        ],
        'AREA[LeadSponsorName]"BIOCAD"': [
            StudyFieldsResponse(
                studies=[
                    make_study(
                        phase="Phase 1",
                        status="Recruiting",
                        sponsor="BIOCAD",
                        name_suffix="11",
                        condition="Oncology",
                        intervention="Vaccine",
                        intervention_type="Biological",
                        keyword="tumor",
                        primary_purpose="Prevention",
                        std_ages=["Child", "Adult"],
                        start="2021-02-01",
                    ),
                ],
                total_studies=1,
                next_rank=None,
            )
        ],
        "oncology AND Recruiting": [
            StudyFieldsResponse(
                studies=[
                    make_study(phase="Phase 2", status="Recruiting", sponsor="ACME", name_suffix="100"),
                    make_study(phase="Phase 2", status="Recruiting", sponsor="ACME", name_suffix="101"),
                ],
                total_studies=2,
                next_rank=None,
            )
        ],
    }


def test_clinical_trials_by_sponsor_parser_aggregates_trials(fake_study_chunks: Dict[str, List[StudyFieldsResponse]]) -> None:
    client = _FakeClinicalTrialsClient(fake_study_chunks)
    parser = ClinicalTrialsBySponsorParser(sponsors=["Pfizer", "BIOCAD"], client=client, max_studies=10, batch_size=5)

    result = parser.parse()
    records = result.payload["records"]

    assert len(records) == 2

    pfizer, biocad = records
    assert pfizer["name"] == "Pfizer"
    assert pfizer["expr"] == 'AREA[LeadSponsorName]"Pfizer"'
    assert pfizer["total_trials"] == 2
    assert pfizer["phase_counts"] == {"Phase 3": 1, "Phase 2": 1}
    assert pfizer["status_counts"] == {"Recruiting": 1, "Completed": 1}
    assert pfizer["study_type_counts"] == {"Interventional": 2}
    assert pfizer["condition_counts"] == {"Oncology": 1, "Metabolic": 1}
    assert pfizer["condition_mesh_counts"] == {"Breast Neoplasms": 1}
    assert pfizer["condition_ancestor_counts"] == {"Neoplasms": 1}
    assert pfizer["condition_browse_branch_counts"] == {"C04 Neoplasms": 1}
    assert pfizer["condition_browse_leaf_counts"] == {"C04.588 Breast Neoplasms": 1}
    assert pfizer["intervention_counts"] == {"Monoclonal antibody": 1, "Small molecule": 1}
    assert pfizer["intervention_other_name_counts"] == {"mAb-A": 1}
    assert pfizer["intervention_type_counts"] == {"Biological": 1, "Drug": 1}
    assert pfizer["intervention_mesh_counts"] == {"Antibodies, Monoclonal": 1}
    assert pfizer["intervention_ancestor_counts"] == {"Immunologic Factors": 1}
    assert pfizer["intervention_browse_branch_counts"] == {"D12 Protein Preparations": 1}
    assert pfizer["intervention_browse_leaf_counts"] == {"D12.776 Monoclonal Antibodies": 1}
    assert pfizer["arm_group_type_counts"]["Experimental"] == 1
    assert pfizer["location_status_counts"] == {"Recruiting": 1}
    assert pfizer["number_of_arms_counts"] == {"2": 1}
    assert pfizer["design_who_masked_counts"]["Participant"] == 1
    assert pfizer["enrollment_type_counts"] == {"Actual": 1}
    assert pfizer["minimum_age_counts"] == {"18 Years": 1}
    assert pfizer["maximum_age_counts"] == {"75 Years": 1}
    assert pfizer["patient_registry_counts"] == {"No": 1}
    assert pfizer["target_duration_counts"] == {"12 Months": 1}
    assert pfizer["primary_outcome_measure_counts"] == {"Overall survival": 1}
    assert pfizer["secondary_outcome_measure_counts"] == {"Adverse events": 1}
    assert pfizer["other_outcome_measure_counts"] == {"Biomarker expression": 1}
    assert pfizer["endpoint_category_counts"]["Survival"] == 1
    assert pfizer["endpoint_category_counts"]["Safety/Tolerability"] == 1
    assert pfizer["keyword_counts"] == {"cancer": 1, "diabetes": 1}
    assert pfizer["country_counts"] == {"United States": 2}
    assert pfizer["primary_purpose_counts"] == {"Treatment": 2}
    assert pfizer["age_group_counts"]["Adult"] >= 2
    assert pfizer["age_group_counts"]["Older Adult"] >= 1
    assert pfizer["successes"] == 1
    assert pfizer["completed_trials"] == 1
    assert pfizer["active_trials"] == 1
    assert pfizer["status_timeline"] == {2018: {"started": 1, "completed": 0}, 2020: {"started": 1, "completed": 1}}
    assert pfizer["research_area_counts"]
    assert len(pfizer["studies"]) == 2
    assert pfizer["studies"][0]["id"] == "NCT-Pfizer-01"
    assert pfizer["studies"][1]["status"] == "Completed"
    assert pfizer["studies"][0]["condition_mesh_terms"] == ["Breast Neoplasms"]
    assert pfizer["studies"][0]["design_who_masked"] == ["Participant", "Care Provider"]
    assert pfizer["studies"][0]["enrollment_type"] == "Actual"
    assert "research_areas" in pfizer["studies"][0]
    assert "primary_area" in pfizer["studies"][0]

    assert biocad["name"] == "BIOCAD"
    assert biocad["total_trials"] == 1
    assert biocad["phase_counts"] == {"Phase 1": 1}
    assert biocad["status_counts"] == {"Recruiting": 1}
    assert biocad["study_type_counts"] == {"Interventional": 1}
    assert biocad["condition_counts"] == {"Oncology": 1}
    assert biocad["intervention_type_counts"] == {"Biological": 1}
    assert biocad["primary_purpose_counts"] == {"Prevention": 1}
    assert biocad["age_group_counts"]["Child"] == 1
    assert biocad["successes"] == 0
    assert biocad["status_timeline"] == {2021: {"started": 1, "completed": 0}}

    assert len(client.calls) == 2
    assert client.calls[0]["max_rank"] == 10


def test_clinical_trials_expression_parser_uses_provided_expression(
    fake_study_chunks: Dict[str, List[StudyFieldsResponse]]
) -> None:
    client = _FakeClinicalTrialsClient(fake_study_chunks)
    parser = ClinicalTrialsExpressionParser(
        expr="oncology AND Recruiting",
        client=client,
        max_studies=5,
        batch_size=2,
    )

    result = parser.parse()
    records = result.payload["records"]

    assert len(records) == 1
    record = records[0]
    assert record["expr"] == "oncology AND Recruiting"
    assert record["total_trials"] == 2
    assert record["phase_counts"] == {"Phase 2": 2}
    assert record["status_counts"] == {"Recruiting": 2}
    assert "study_type_counts" in record
    assert "research_area_counts" in record
    assert "age_group_counts" in record
    assert "intervention_type_counts" in record

    assert len(client.calls) == 1
    assert client.calls[0]["expr"] == "oncology AND Recruiting"
