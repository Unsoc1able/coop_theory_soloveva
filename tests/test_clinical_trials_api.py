"""Tests for the ClinicalTrials.gov Data API client."""

from __future__ import annotations

import json
from typing import Dict, List, Sequence

import pytest

from data.parsers.clinical_trials_api import ClinicalTrialsAPIError, ClinicalTrialsClient


class _DummyResponse:
    def __init__(self, payload: Dict[str, object], status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code
        self.text = json.dumps(payload)

    def json(self) -> Dict[str, object]:
        return self._payload


class _DummySession:
    def __init__(self, responses: Sequence[_DummyResponse]) -> None:
        self._responses = list(responses)
        self.calls: List[Dict[str, object]] = []

    def get(self, url: str, *, params: Dict[str, object], timeout: int) -> _DummyResponse:
        if not self._responses:
            raise AssertionError("Unexpected request: no responses queued")
        self.calls.append({"url": url, "params": params, "timeout": timeout})
        return self._responses.pop(0)


def test_fetch_study_fields_streams_pages() -> None:
    session = _DummySession(
        responses=[
            _DummyResponse(
                {
                    "studies": [
                        {"fields": {"NCTId": ["NCT0001"], "Phase": "Phase 1"}},
                        {"fields": {"NCTId": ["NCT0002"], "Phase": ["Phase 2"]}},
                    ],
                    "totalCount": 3,
                    "nextPageToken": "3",
                }
            ),
            _DummyResponse(
                {
                    "studies": [
                        {"fields": {"NCTId": ["NCT0003"], "Phase": ["Phase 3"]}},
                    ],
                    "totalCount": 3,
                }
            ),
        ]
    )

    client = ClinicalTrialsClient(session=session, request_delay=0.0)

    results = list(
        client.fetch_study_fields(
            expr="HEART ATTACK",
            fields=["NCTId", "Phase"],
            batch_size=2,
        )
    )

    assert len(results) == 2
    first, second = results

    assert first.studies[0]["NCTId"] == ["NCT0001"]
    assert first.studies[1]["Phase"] == ["Phase 2"]
    assert first.total_studies == 3
    assert first.next_rank == 3
    assert first.next_page_token == "3"

    assert second.studies[0]["NCTId"] == ["NCT0003"]
    assert second.total_studies == 3
    assert second.next_rank is None

    assert session.calls[0]["url"].endswith("/api/v2/studies")
    assert session.calls[0]["params"] == {
        "format": "json",
        "pageSize": 2,
        "query.term": "HEART ATTACK",
        "countTotal": "true",
    }
    assert session.calls[1]["params"]["pageToken"] == "3"
    assert "countTotal" not in session.calls[1]["params"]


def test_fetch_study_fields_honours_min_and_max_ranks() -> None:
    session = _DummySession(
        responses=[
            _DummyResponse(
                {
                    "studies": [
                        {"fields": {"NCTId": ["NCT1000"]}},
                        {"fields": {"NCTId": ["NCT1001"]}},
                        {"fields": {"NCTId": ["NCT1002"]}},
                    ],
                    "totalCount": 4,
                    "nextPageToken": "4",
                }
            ),
            _DummyResponse(
                {
                    "studies": [
                        {"fields": {"NCTId": ["NCT1003"]}},
                    ],
                    "totalCount": 4,
                }
            ),
        ]
    )

    client = ClinicalTrialsClient(session=session, request_delay=0.0)
    chunks = list(
        client.fetch_study_fields(
            expr="CANCER",
            fields=["NCTId"],
            min_rank=2,
            max_rank=3,
            batch_size=3,
        )
    )

    assert len(chunks) == 1
    chunk = chunks[0]
    assert [study["NCTId"][0] for study in chunk.studies] == ["NCT1001", "NCT1002"]
    assert chunk.next_rank == 4


def test_fetch_study_fields_raises_for_http_errors() -> None:
    session = _DummySession(
        responses=[
            _DummyResponse({"error": "not found"}, status_code=404),
        ]
    )

    client = ClinicalTrialsClient(session=session, request_delay=0.0)

    with pytest.raises(ClinicalTrialsAPIError):
        next(
            client.fetch_study_fields(
                expr="UNKNOWN",
                fields=["NCTId"],
            )
        )


def test_fetch_study_fields_translates_legacy_sponsor_expression() -> None:
    session = _DummySession(
        responses=[
            _DummyResponse(
                {
                    "studies": [],
                    "totalCount": 0,
                }
            )
        ]
    )

    client = ClinicalTrialsClient(session=session, request_delay=0.0)

    list(
        client.fetch_study_fields(
            expr='LEADSPONSOR:"Pfizer"',
            fields=["NCTId"],
            batch_size=1,
        )
    )

    assert session.calls[0]["params"]["query.term"] == 'AREA[LeadSponsorName]"Pfizer"'


def test_fetch_study_fields_handles_v2_payload_shape() -> None:
    session = _DummySession(
        responses=[
            _DummyResponse(
                {
                    "studies": [
                        {
                            "protocolSection": {
                                "identificationModule": {
                                    "nctId": "NCT99999",
                                    "briefTitle": "COVID-19 vaccine trial",
                                    "officialTitle": "Official COVID vaccine trial",
                                },
                                "sponsorCollaboratorsModule": {
                                    "leadSponsor": {"name": "Pfizer"},
                                    "collaborators": [
                                        {"name": "BioNTech"},
                                        {"name": "NIH"},
                                    ],
                                },
                                "designModule": {
                                    "phases": ["PHASE3"],
                                    "studyType": "INTERVENTIONAL",
                                    "enrollmentInfo": {"count": 437},
                                    "designInfo": {
                                        "primaryPurpose": "TREATMENT",
                                        "interventionModel": "PARALLEL",
                                        "observationalModel": "COHORT",
                                        "allocation": "RANDOMIZED",
                                        "maskingInfo": {"masking": "DOUBLE"},
                                    },
                                },
                                "statusModule": {
                                    "overallStatus": "RECRUITING",
                                    "startDateStruct": {"date": "2024-01"},
                                    "primaryCompletionDateStruct": {"date": "2025-06-01"},
                                    "lastUpdatePostDateStruct": {"date": "2024-05-01"},
                                },
                                "conditionsModule": {
                                    "conditions": ["COVID-19", "SARS-CoV-2"],
                                    "keywords": ["vaccine", "virus"],
                                },
                                "armsInterventionsModule": {
                                    "interventions": [
                                        {"name": "mRNA vaccine", "type": "BIOLOGICAL"},
                                    ],
                                },
                                "contactsLocationsModule": {
                                    "locations": [
                                        {"country": "United States"},
                                        {"country": "Germany"},
                                    ],
                                },
                                "eligibilityModule": {
                                    "stdAges": ["ADULT", "OLDER_ADULT"],
                                    "sex": "ALL",
                                    "healthyVolunteers": False,
                                },
                            }
                        }
                    ],
                    "totalCount": 120,
                    "nextPageToken": "token-123",
                }
            ),
            _DummyResponse(
                {
                    "studies": [],
                }
            ),
        ]
    )

    client = ClinicalTrialsClient(session=session, request_delay=0.0)

    chunks = list(
        client.fetch_study_fields(
            expr="COVID",
            fields=[
                "NCTId",
                "BriefTitle",
                "OfficialTitle",
                "LeadSponsorName",
                "CollaboratorName",
                "Phase",
                "OverallStatus",
                "StudyType",
                "InterventionName",
                "InterventionType",
                "Keyword",
                "LocationCountry",
                "PrimaryPurpose",
                "InterventionModel",
                "ObservationalModel",
                "Allocation",
                "Masking",
                "StdAge",
                "Sex",
                "HealthyVolunteers",
                "EnrollmentCount",
                "StartDate",
                "PrimaryCompletionDate",
                "LastUpdatePostDate",
                "Condition",
            ],
            batch_size=5,
        )
    )

    assert len(chunks) == 1
    assert len(session.calls) == 2
    assert session.calls[1]["params"]["pageToken"] == "token-123"
    chunk = chunks[0]
    assert chunk.total_studies == 120
    assert chunk.next_page_token == "token-123"

    study = chunk.studies[0]
    assert study["NCTId"] == ["NCT99999"]
    assert study["BriefTitle"] == ["COVID-19 vaccine trial"]
    assert study["OfficialTitle"] == ["Official COVID vaccine trial"]
    assert study["LeadSponsorName"] == ["Pfizer"]
    assert study["CollaboratorName"] == ["BioNTech", "NIH"]
    assert study["Phase"] == ["Phase 3"]
    assert study["OverallStatus"] == ["Recruiting"]
    assert study["StudyType"] == ["Interventional"]
    assert study["InterventionName"] == ["mRNA vaccine"]
    assert study["InterventionType"] == ["Biological"]
    assert study["Keyword"] == ["vaccine", "virus"]
    assert study["LocationCountry"] == ["United States", "Germany"]
    assert study["PrimaryPurpose"] == ["Treatment"]
    assert study["InterventionModel"] == ["Parallel"]
    assert study["ObservationalModel"] == ["Cohort"]
    assert study["Allocation"] == ["Randomized"]
    assert study["Masking"] == ["Double"]
    assert study["StdAge"] == ["Adult", "Older Adult"]
    assert study["Sex"] == ["All"]
    assert study["HealthyVolunteers"] == ["No"]
    assert study["EnrollmentCount"] == ["437"]
    assert study["StartDate"] == ["2024-01"]
    assert study["PrimaryCompletionDate"] == ["2025-06-01"]
    assert study["LastUpdatePostDate"] == ["2024-05-01"]
    assert study["Condition"] == ["COVID-19", "SARS-CoV-2"]


def test_fetch_study_fields_extracts_derived_mesh_and_design_details() -> None:
    session = _DummySession(
        responses=[
            _DummyResponse(
                {
                    "studies": [
                        {
                            "protocolSection": {
                                "identificationModule": {"nctId": "NCT77777"},
                                "designModule": {
                                    "studyType": "INTERVENTIONAL",
                                    "numberOfArms": 2,
                                    "enrollmentInfo": {"count": 120, "type": "ACTUAL"},
                                    "patientRegistry": False,
                                    "targetDuration": "12 Months",
                                    "designInfo": {
                                        "maskingInfo": {
                                            "masking": "QUADRUPLE",
                                            "whoMasked": ["PARTICIPANT", "CARE_PROVIDER", "OUTCOMES_ASSESSOR"],
                                        }
                                    },
                                },
                                "eligibilityModule": {
                                    "minimumAge": "18 Years",
                                    "maximumAge": "75 Years",
                                },
                                "armsInterventionsModule": {
                                    "armGroups": [
                                        {"type": "EXPERIMENTAL"},
                                        {"type": "PLACEBO_COMPARATOR"},
                                    ],
                                    "interventions": [
                                        {
                                            "name": "Drug A",
                                            "type": "DRUG",
                                            "otherNames": ["Compound A", "A-101"],
                                        }
                                    ],
                                },
                                "contactsLocationsModule": {
                                    "locations": [
                                        {"country": "United States", "status": "RECRUITING"},
                                        {"country": "Germany", "status": "NOT_YET_RECRUITING"},
                                    ]
                                },
                                "outcomesModule": {
                                    "primaryOutcomes": [{"measure": "Overall survival"}],
                                    "secondaryOutcomes": [{"measure": "Adverse events"}],
                                    "otherOutcomes": [{"measure": "Biomarker expression"}],
                                },
                            },
                            "derivedSection": {
                                "conditionBrowseModule": {
                                    "meshes": [{"term": "Breast Neoplasms"}],
                                    "ancestors": [{"term": "Neoplasms"}],
                                    "browseBranches": [{"name": "C04 Neoplasms"}],
                                    "browseLeaves": [{"name": "C04.588 Breast Neoplasms"}],
                                },
                                "interventionBrowseModule": {
                                    "meshes": [{"term": "Antibodies, Monoclonal"}],
                                    "ancestors": [{"term": "Immunologic Factors"}],
                                    "browseBranches": [{"name": "D12 Protein Preparations"}],
                                    "browseLeaves": [{"name": "D12.776 Monoclonal Antibodies"}],
                                },
                            },
                        }
                    ],
                    "totalCount": 1,
                }
            )
        ]
    )
    client = ClinicalTrialsClient(session=session, request_delay=0.0)

    chunks = list(
        client.fetch_study_fields(
            expr="BREAST CANCER",
            fields=[
                "NCTId",
                "ConditionMeshTerm",
                "ConditionAncestorTerm",
                "ConditionBrowseBranchName",
                "ConditionBrowseLeafName",
                "InterventionMeshTerm",
                "InterventionAncestorTerm",
                "InterventionBrowseBranchName",
                "InterventionBrowseLeafName",
                "InterventionOtherName",
                "ArmGroupType",
                "LocationStatus",
                "DesignWhoMasked",
                "EnrollmentType",
                "NumberOfArms",
                "MinimumAge",
                "MaximumAge",
                "PatientRegistry",
                "TargetDuration",
                "PrimaryOutcomeMeasure",
                "SecondaryOutcomeMeasure",
                "OtherOutcomeMeasure",
            ],
            batch_size=10,
        )
    )

    assert len(chunks) == 1
    study = chunks[0].studies[0]
    assert study["NCTId"] == ["NCT77777"]
    assert study["ConditionMeshTerm"] == ["Breast Neoplasms"]
    assert study["ConditionAncestorTerm"] == ["Neoplasms"]
    assert study["ConditionBrowseBranchName"] == ["C04 Neoplasms"]
    assert study["ConditionBrowseLeafName"] == ["C04.588 Breast Neoplasms"]
    assert study["InterventionMeshTerm"] == ["Antibodies, Monoclonal"]
    assert study["InterventionAncestorTerm"] == ["Immunologic Factors"]
    assert study["InterventionBrowseBranchName"] == ["D12 Protein Preparations"]
    assert study["InterventionBrowseLeafName"] == ["D12.776 Monoclonal Antibodies"]
    assert study["InterventionOtherName"] == ["Compound A", "A-101"]
    assert study["ArmGroupType"] == ["Experimental", "Placebo Comparator"]
    assert study["LocationStatus"] == ["Recruiting", "Not Yet Recruiting"]
    assert study["DesignWhoMasked"] == ["Participant", "Care Provider", "Outcomes Assessor"]
    assert study["EnrollmentType"] == ["Actual"]
    assert study["NumberOfArms"] == ["2"]
    assert study["MinimumAge"] == ["18 Years"]
    assert study["MaximumAge"] == ["75 Years"]
    assert study["PatientRegistry"] == ["No"]
    assert study["TargetDuration"] == ["12 Months"]
    assert study["PrimaryOutcomeMeasure"] == ["Overall survival"]
    assert study["SecondaryOutcomeMeasure"] == ["Adverse events"]
    assert study["OtherOutcomeMeasure"] == ["Biomarker expression"]


def test_fetch_study_fields_falls_back_when_fields_parameter_is_invalid() -> None:
    session = _DummySession(
        responses=[
            _DummyResponse(
                {"error": "Parameter 'fields' contains invalid field name: 'ObservationalModel'"},
                status_code=400,
            ),
            _DummyResponse(
                {
                    "studies": [
                        {
                            "protocolSection": {
                                "identificationModule": {"nctId": "NCT123"},
                                "designModule": {"designInfo": {"observationalModel": "COHORT"}},
                            }
                        }
                    ],
                    "totalCount": 1,
                }
            ),
        ]
    )
    client = ClinicalTrialsClient(session=session, request_delay=0.0, use_fields_param=True)

    chunks = list(
        client.fetch_study_fields(
            expr="TEST",
            fields=["NCTId", "ObservationalModel"],
            batch_size=1,
        )
    )

    assert len(chunks) == 1
    assert len(session.calls) == 2
    assert session.calls[0]["params"]["fields"] == "NCTId,ObservationalModel"
    assert "fields" not in session.calls[1]["params"]
    assert chunks[0].studies[0]["ObservationalModel"] == ["Cohort"]
