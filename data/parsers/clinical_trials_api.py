"""Utilities for interacting with the ClinicalTrials.gov API.

This module exposes thin wrappers above the ClinicalTrials.gov Data API.
The helper targets the v2 ``/studies`` endpoint which provides structured
summaries for groups of studies.  The functions are intentionally lightweight so
that they can be reused from notebooks or from other scripts inside the
project.

The implementation respects the public rate limit (10 requests per second as of
May 2024).  Batching is performed automatically using the cursor-based
pagination provided by the Data API.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
import re
from typing import Dict, Iterable, Iterator, List, Optional, Sequence

import requests

# The modern v2 ClinicalTrials.gov API groups study metadata under the
# ``/api/v2/studies`` endpoint.  It replaces the legacy ``study_fields`` query
# API that became unreliable in mid-2024.
BASE_URL = "https://clinicaltrials.gov/api/v2/studies"
# The public documentation suggests keeping requests below 10 per second.
REQUEST_DELAY = 0.12


class ClinicalTrialsAPIError(RuntimeError):
    """Raised when ClinicalTrials.gov returns an error response."""


@dataclass
class StudyFieldsResponse:
    """Container holding the normalised payload returned by the Data API."""

    studies: List[Dict[str, List[str]]]
    total_studies: int
    next_rank: Optional[int]
    next_page_token: Optional[str] = None


class ClinicalTrialsClient:
    """Client for the ClinicalTrials.gov ``/api/v2/studies`` Data API endpoint.

    Parameters
    ----------
    session:
        Optional :class:`requests.Session` that will be reused between calls.
    base_url:
        Alternative URL of the API (kept primarily for testing).
        request_delay:
        Artificial pause between requests so that we respect the public rate
        limit.  The default value (0.12s) keeps us well below 10 requests per
        second.
    """

    def __init__(
        self,
        session: Optional[requests.Session] = None,
        *,
        base_url: str = BASE_URL,
        request_delay: float = REQUEST_DELAY,
        use_fields_param: bool = False,
    ) -> None:
        self.session = session or requests.Session()
        self.base_url = base_url.rstrip("/")
        self.request_delay = request_delay
        # ClinicalTrials.gov v2 validates `fields` against Search Areas.
        # We parse nested modules ourselves, so by default we do not send
        # `fields` and request full studies to avoid brittle 400 errors.
        self.use_fields_param = use_fields_param

    def _build_params(
        self,
        *,
        expr: str,
        fields: Iterable[str],
        fmt: str,
        page_size: int,
        page_token: Optional[str],
    ) -> Dict[str, object]:
        params: Dict[str, object] = {
            "format": fmt,
            "pageSize": page_size,
        }
        if expr:
            params["query.term"] = self._translate_legacy_expression(expr)

        normalised_fields = self._normalise_fields(fields)
        if self.use_fields_param and normalised_fields:
            params["fields"] = ",".join(normalised_fields)

        if page_token:
            params["pageToken"] = page_token
        else:
            # ``countTotal`` is only honoured on the first request; subsequent
            # calls reuse the ``pageToken`` supplied by the API.
            params["countTotal"] = "true"

        return params

    @staticmethod
    def _normalise_fields(fields: Iterable[str]) -> List[str]:
        unique: Dict[str, None] = {}
        for field in fields:
            if not field:
                continue
            unique[str(field)] = None
        return list(unique.keys())

    @staticmethod
    def _translate_legacy_expression(expr: str) -> str:
        pattern = re.compile(r"LEADSPONSOR\s*:\s*(\"[^\"]+\"|[^\s()]+)", re.IGNORECASE)

        def repl(match: re.Match[str]) -> str:
            raw = match.group(1)
            if raw.startswith('"') and raw.endswith('"'):
                inner = raw[1:-1]
                quoted = f'"{inner}"'
            else:
                inner = raw
                quoted = f'"{inner}"' if any(ch.isspace() for ch in inner) else inner
            return f'AREA[LeadSponsorName]{quoted}'

        return pattern.sub(repl, expr)

    def _parse_response(
        self,
        payload: Dict[str, object],
        *,
        fields: Sequence[str],
    ) -> StudyFieldsResponse:
        if not isinstance(payload, dict):
            raise ClinicalTrialsAPIError("Malformed response received from ClinicalTrials.gov")

        studies_raw = payload.get("studies")
        if not isinstance(studies_raw, list):
            raise ClinicalTrialsAPIError("Unexpected response shape: missing 'studies'")

        requested_fields = tuple(fields)
        studies: List[Dict[str, List[str]]] = []
        for entry in studies_raw:
            studies.append(self._convert_study(entry, requested_fields))

        total_studies = self._extract_int(payload, ["totalCount", "count", "totalStudies", "total"])
        if total_studies is None:
            total_studies = len(studies)

        next_page_token = payload.get("nextPageToken")
        if not isinstance(next_page_token, str):
            next_page_token = None

        return StudyFieldsResponse(
            studies=studies,
            total_studies=total_studies,
            next_rank=None,
            next_page_token=next_page_token,
        )

    def _convert_study(
        self,
        entry: object,
        fields: Sequence[str],
    ) -> Dict[str, List[str]]:
        if not isinstance(entry, dict):
            return {}

        if "fields" in entry and isinstance(entry["fields"], dict):
            return self._coerce_fields(entry["fields"])

        protocol_section = entry.get("protocolSection")
        derived_section = entry.get("derivedSection")
        if isinstance(protocol_section, dict) or isinstance(derived_section, dict):
            return self._extract_from_sections(
                protocol_section if isinstance(protocol_section, dict) else {},
                derived_section if isinstance(derived_section, dict) else {},
                fields,
            )

        return self._coerce_fields(entry)

    def _extract_from_protocol(
        self,
        protocol_section: Dict[str, object],
        fields: Sequence[str],
    ) -> Dict[str, List[str]]:
        return self._extract_from_sections(protocol_section, {}, fields)

    def _extract_from_sections(
        self,
        protocol_section: Dict[str, object],
        derived_section: Dict[str, object],
        fields: Sequence[str],
    ) -> Dict[str, List[str]]:
        result: Dict[str, List[str]] = {}
        for field in fields:
            if field == "NCTId":
                values = self._extract_nct_id(protocol_section)
            elif field == "BriefTitle":
                values = self._extract_brief_title(protocol_section)
            elif field == "OfficialTitle":
                values = self._extract_official_title(protocol_section)
            elif field == "LeadSponsorName":
                values = self._extract_lead_sponsor(protocol_section)
            elif field == "CollaboratorName":
                values = self._extract_collaborators(protocol_section)
            elif field == "Phase":
                values = self._extract_phase(protocol_section)
            elif field == "OverallStatus":
                values = self._extract_overall_status(protocol_section)
            elif field == "StudyType":
                values = self._extract_study_type(protocol_section)
            elif field == "Condition":
                values = self._extract_conditions(protocol_section)
            elif field == "InterventionName":
                values = self._extract_interventions(protocol_section)
            elif field == "InterventionOtherName":
                values = self._extract_intervention_other_names(protocol_section)
            elif field == "InterventionType":
                values = self._extract_intervention_types(protocol_section)
            elif field == "ArmGroupType":
                values = self._extract_arm_group_types(protocol_section)
            elif field == "Keyword":
                values = self._extract_keywords(protocol_section)
            elif field == "LocationCountry":
                values = self._extract_location_countries(protocol_section)
            elif field == "ConditionMeshTerm":
                values = self._extract_condition_mesh_terms(derived_section)
            elif field == "ConditionAncestorTerm":
                values = self._extract_condition_ancestor_terms(derived_section)
            elif field == "ConditionBrowseBranchName":
                values = self._extract_condition_browse_branch_names(derived_section)
            elif field == "ConditionBrowseLeafName":
                values = self._extract_condition_browse_leaf_names(derived_section)
            elif field == "InterventionMeshTerm":
                values = self._extract_intervention_mesh_terms(derived_section)
            elif field == "InterventionAncestorTerm":
                values = self._extract_intervention_ancestor_terms(derived_section)
            elif field == "InterventionBrowseBranchName":
                values = self._extract_intervention_browse_branch_names(derived_section)
            elif field == "InterventionBrowseLeafName":
                values = self._extract_intervention_browse_leaf_names(derived_section)
            elif field == "ObservationalModel":
                values = self._extract_design_info_label(protocol_section, "observationalModel")
            elif field == "PrimaryPurpose":
                values = self._extract_design_info_label(protocol_section, "primaryPurpose")
            elif field == "InterventionModel":
                values = self._extract_design_info_label(protocol_section, "interventionModel")
            elif field == "Allocation":
                values = self._extract_design_info_label(protocol_section, "allocation")
            elif field == "NumberOfArms":
                values = self._extract_number_of_arms(protocol_section)
            elif field == "TimePerspective":
                values = self._extract_design_info_label(protocol_section, "timePerspective")
            elif field == "EnrollmentType":
                values = self._extract_enrollment_type(protocol_section)
            elif field == "TargetDuration":
                values = self._extract_target_duration(protocol_section)
            elif field == "PatientRegistry":
                values = self._extract_patient_registry(protocol_section)
            elif field == "SamplingMethod":
                values = self._extract_eligibility_label(protocol_section, "samplingMethod")
            elif field == "Masking":
                values = self._extract_masking(protocol_section)
            elif field == "DesignWhoMasked":
                values = self._extract_design_who_masked(protocol_section)
            elif field == "LocationStatus":
                values = self._extract_location_statuses(protocol_section)
            elif field == "StdAge":
                values = self._extract_std_ages(protocol_section)
            elif field == "MinimumAge":
                values = self._extract_minimum_age(protocol_section)
            elif field == "MaximumAge":
                values = self._extract_maximum_age(protocol_section)
            elif field == "Sex":
                values = self._extract_sex(protocol_section)
            elif field == "HealthyVolunteers":
                values = self._extract_healthy_volunteers(protocol_section)
            elif field == "EnrollmentCount":
                values = self._extract_enrollment(protocol_section)
            elif field == "PrimaryOutcomeMeasure":
                values = self._extract_outcome_measures(protocol_section, "primaryOutcomes")
            elif field == "SecondaryOutcomeMeasure":
                values = self._extract_outcome_measures(protocol_section, "secondaryOutcomes")
            elif field == "OtherOutcomeMeasure":
                values = self._extract_outcome_measures(protocol_section, "otherOutcomes")
            elif field == "StartDate":
                values = self._extract_start_date(protocol_section)
            elif field == "PrimaryCompletionDate":
                values = self._extract_primary_completion_date(protocol_section)
            elif field == "LastUpdatePostDate":
                values = self._extract_last_update_post_date(protocol_section)
            else:
                values = []

            result[field] = [str(value) for value in values if value is not None and value != ""]
        return result

    @staticmethod
    def _extract_brief_title(protocol_section: Dict[str, object]) -> List[str]:
        identification_module = protocol_section.get("identificationModule")
        if isinstance(identification_module, dict):
            value = identification_module.get("briefTitle")
            if isinstance(value, str):
                return [value]
        return []

    @staticmethod
    def _extract_official_title(protocol_section: Dict[str, object]) -> List[str]:
        identification_module = protocol_section.get("identificationModule")
        if isinstance(identification_module, dict):
            value = identification_module.get("officialTitle")
            if isinstance(value, str):
                return [value]
        return []

    @staticmethod
    def _extract_lead_sponsor(protocol_section: Dict[str, object]) -> List[str]:
        sponsor_module = protocol_section.get("sponsorCollaboratorsModule")
        if isinstance(sponsor_module, dict):
            lead = sponsor_module.get("leadSponsor")
            if isinstance(lead, dict):
                name = lead.get("name")
                if isinstance(name, str):
                    return [name]
        return []

    @staticmethod
    def _extract_collaborators(protocol_section: Dict[str, object]) -> List[str]:
        sponsor_module = protocol_section.get("sponsorCollaboratorsModule")
        collaborators: List[str] = []
        if isinstance(sponsor_module, dict):
            raw_collaborators = sponsor_module.get("collaborators")
            if isinstance(raw_collaborators, list):
                for item in raw_collaborators:
                    if isinstance(item, dict):
                        name = item.get("name")
                        if isinstance(name, str):
                            collaborators.append(name)
        return collaborators

    @classmethod
    def _extract_phase(cls, protocol_section: Dict[str, object]) -> List[str]:
        design_module = protocol_section.get("designModule")
        if isinstance(design_module, dict):
            phases = design_module.get("phases")
            if isinstance(phases, list):
                return [cls._normalise_phase_label(phase) for phase in phases if isinstance(phase, str)]
        return []

    @staticmethod
    def _extract_overall_status(protocol_section: Dict[str, object]) -> List[str]:
        status_module = protocol_section.get("statusModule")
        if isinstance(status_module, dict):
            value = status_module.get("overallStatus")
            if isinstance(value, str):
                return [value.replace("_", " ").title()]
        return []

    @staticmethod
    def _extract_study_type(protocol_section: Dict[str, object]) -> List[str]:
        design_module = protocol_section.get("designModule")
        if isinstance(design_module, dict):
            value = design_module.get("studyType")
            if isinstance(value, str):
                return [value.replace("_", " ").title()]
        return []

    @staticmethod
    def _extract_conditions(protocol_section: Dict[str, object]) -> List[str]:
        conditions_module = protocol_section.get("conditionsModule")
        if isinstance(conditions_module, dict):
            conditions = conditions_module.get("conditions")
            if isinstance(conditions, list):
                return [condition for condition in conditions if isinstance(condition, str)]
        return []

    @staticmethod
    def _extract_interventions(protocol_section: Dict[str, object]) -> List[str]:
        interventions: List[str] = []
        arms_module = protocol_section.get("armsInterventionsModule")
        if isinstance(arms_module, dict):
            raw = arms_module.get("interventions")
            if isinstance(raw, list):
                for item in raw:
                    if isinstance(item, dict):
                        name = item.get("name") or item.get("interventionName")
                        if isinstance(name, str) and name:
                            interventions.append(name)
                    elif isinstance(item, str):
                        interventions.append(item)
        return interventions

    @staticmethod
    def _extract_intervention_other_names(protocol_section: Dict[str, object]) -> List[str]:
        values: List[str] = []
        arms_module = protocol_section.get("armsInterventionsModule")
        if isinstance(arms_module, dict):
            raw = arms_module.get("interventions")
            if isinstance(raw, list):
                for item in raw:
                    if not isinstance(item, dict):
                        continue
                    for key in ("otherNames", "interventionOtherNames"):
                        nested = item.get(key)
                        if isinstance(nested, list):
                            values.extend(str(v) for v in nested if isinstance(v, str) and v.strip())
                        elif isinstance(nested, str) and nested.strip():
                            values.append(nested)
                        elif isinstance(nested, dict):
                            values.extend(
                                str(v)
                                for v in ClinicalTrialsClient._extract_strings_from_nested(
                                    nested, target_keys=("otherName", "name")
                                )
                                if str(v).strip()
                            )
        return ClinicalTrialsClient._dedupe_preserve(values)

    @staticmethod
    def _extract_arm_group_types(protocol_section: Dict[str, object]) -> List[str]:
        values: List[str] = []
        arms_module = protocol_section.get("armsInterventionsModule")
        if isinstance(arms_module, dict):
            raw = arms_module.get("armGroups")
            if isinstance(raw, list):
                for item in raw:
                    if isinstance(item, dict):
                        val = item.get("type") or item.get("armGroupType")
                        if isinstance(val, str) and val.strip():
                            values.append(ClinicalTrialsClient._pretty_label(val))
        return ClinicalTrialsClient._dedupe_preserve(values)

    @staticmethod
    def _extract_intervention_types(protocol_section: Dict[str, object]) -> List[str]:
        values: List[str] = []
        arms_module = protocol_section.get("armsInterventionsModule")
        if isinstance(arms_module, dict):
            raw = arms_module.get("interventions")
            if isinstance(raw, list):
                for item in raw:
                    if isinstance(item, dict):
                        val = item.get("type") or item.get("interventionType")
                        if isinstance(val, str) and val.strip():
                            values.append(ClinicalTrialsClient._pretty_label(val))
                    elif isinstance(item, str):
                        values.append(ClinicalTrialsClient._pretty_label(item))
        # preserve order, unique
        result: List[str] = []
        for value in values:
            if value and value not in result:
                result.append(value)
        return result

    @staticmethod
    def _extract_keywords(protocol_section: Dict[str, object]) -> List[str]:
        keywords: List[str] = []
        # Different API versions/nesting styles expose keywords in different modules.
        for module_key in ("conditionsModule", "keywordsModule"):
            module = protocol_section.get(module_key)
            if not isinstance(module, dict):
                continue
            for key in ("keywords", "keywordList", "keyword"):
                raw = module.get(key)
                if isinstance(raw, list):
                    keywords.extend(str(item) for item in raw if isinstance(item, str))
                elif isinstance(raw, dict):
                    for nested_key in ("keyword", "keywords"):
                        nested = raw.get(nested_key)
                        if isinstance(nested, list):
                            keywords.extend(str(item) for item in nested if isinstance(item, str))
                        elif isinstance(nested, str):
                            keywords.append(nested)
                elif isinstance(raw, str):
                    keywords.append(raw)
        # Deduplicate while preserving order.
        result: List[str] = []
        for keyword in keywords:
            if keyword and keyword not in result:
                result.append(keyword)
        return result

    @staticmethod
    def _extract_location_countries(protocol_section: Dict[str, object]) -> List[str]:
        countries: List[str] = []
        contacts_module = protocol_section.get("contactsLocationsModule")
        if isinstance(contacts_module, dict):
            raw_locations = contacts_module.get("locations")
            if isinstance(raw_locations, list):
                for item in raw_locations:
                    if isinstance(item, dict):
                        country = item.get("country") or item.get("locationCountry")
                        if isinstance(country, str):
                            countries.append(country)
            raw_country_list = contacts_module.get("locationCountries")
            if isinstance(raw_country_list, list):
                countries.extend(str(item) for item in raw_country_list if isinstance(item, str))
        # Some responses put countries under a dedicated module.
        country_module = protocol_section.get("contactsLocationsModule")
        if isinstance(country_module, dict):
            raw_country_values = country_module.get("countries")
            if isinstance(raw_country_values, list):
                countries.extend(str(item) for item in raw_country_values if isinstance(item, str))
        result: List[str] = []
        for country in countries:
            if country and country not in result:
                result.append(country)
        return result

    @staticmethod
    def _extract_derived_module(derived_section: Dict[str, object], module_key: str) -> Dict[str, object]:
        module = derived_section.get(module_key)
        if isinstance(module, dict):
            return module
        return {}

    @classmethod
    def _extract_derived_terms(
        cls,
        derived_section: Dict[str, object],
        *,
        module_key: str,
        collection_key: str,
        value_keys: Sequence[str] = ("term",),
    ) -> List[str]:
        module = cls._extract_derived_module(derived_section, module_key)
        if not module:
            return []
        raw = module.get(collection_key)
        values = cls._extract_strings_from_nested(raw, target_keys=value_keys)
        return cls._dedupe_preserve(values)

    @classmethod
    def _extract_condition_mesh_terms(cls, derived_section: Dict[str, object]) -> List[str]:
        return cls._extract_derived_terms(
            derived_section,
            module_key="conditionBrowseModule",
            collection_key="meshes",
            value_keys=("term", "name"),
        )

    @classmethod
    def _extract_condition_ancestor_terms(cls, derived_section: Dict[str, object]) -> List[str]:
        return cls._extract_derived_terms(
            derived_section,
            module_key="conditionBrowseModule",
            collection_key="ancestors",
            value_keys=("term", "name"),
        )

    @classmethod
    def _extract_condition_browse_branch_names(cls, derived_section: Dict[str, object]) -> List[str]:
        return cls._extract_derived_terms(
            derived_section,
            module_key="conditionBrowseModule",
            collection_key="browseBranches",
            value_keys=("name", "abbrev", "term"),
        )

    @classmethod
    def _extract_condition_browse_leaf_names(cls, derived_section: Dict[str, object]) -> List[str]:
        return cls._extract_derived_terms(
            derived_section,
            module_key="conditionBrowseModule",
            collection_key="browseLeaves",
            value_keys=("name", "abbrev", "term"),
        )

    @classmethod
    def _extract_intervention_mesh_terms(cls, derived_section: Dict[str, object]) -> List[str]:
        return cls._extract_derived_terms(
            derived_section,
            module_key="interventionBrowseModule",
            collection_key="meshes",
            value_keys=("term", "name"),
        )

    @classmethod
    def _extract_intervention_ancestor_terms(cls, derived_section: Dict[str, object]) -> List[str]:
        return cls._extract_derived_terms(
            derived_section,
            module_key="interventionBrowseModule",
            collection_key="ancestors",
            value_keys=("term", "name"),
        )

    @classmethod
    def _extract_intervention_browse_branch_names(cls, derived_section: Dict[str, object]) -> List[str]:
        return cls._extract_derived_terms(
            derived_section,
            module_key="interventionBrowseModule",
            collection_key="browseBranches",
            value_keys=("name", "abbrev", "term"),
        )

    @classmethod
    def _extract_intervention_browse_leaf_names(cls, derived_section: Dict[str, object]) -> List[str]:
        return cls._extract_derived_terms(
            derived_section,
            module_key="interventionBrowseModule",
            collection_key="browseLeaves",
            value_keys=("name", "abbrev", "term"),
        )

    @staticmethod
    def _design_info(protocol_section: Dict[str, object]) -> Dict[str, object]:
        design_module = protocol_section.get("designModule")
        if not isinstance(design_module, dict):
            return {}
        design_info = design_module.get("designInfo")
        if isinstance(design_info, dict):
            return design_info
        return {}

    @staticmethod
    def _eligibility_module(protocol_section: Dict[str, object]) -> Dict[str, object]:
        eligibility_module = protocol_section.get("eligibilityModule")
        if isinstance(eligibility_module, dict):
            return eligibility_module
        return {}

    @classmethod
    def _extract_design_info_label(cls, protocol_section: Dict[str, object], key: str) -> List[str]:
        design_info = cls._design_info(protocol_section)
        if isinstance(design_info, dict):
            value = design_info.get(key)
            if isinstance(value, str) and value.strip():
                return [cls._pretty_label(value)]
        return []

    @classmethod
    def _extract_eligibility_label(cls, protocol_section: Dict[str, object], key: str) -> List[str]:
        eligibility_module = cls._eligibility_module(protocol_section)
        value = eligibility_module.get(key)
        if isinstance(value, str) and value.strip():
            return [cls._pretty_label(value)]
        return []

    @classmethod
    def _extract_masking(cls, protocol_section: Dict[str, object]) -> List[str]:
        design_info = cls._design_info(protocol_section)
        if not isinstance(design_info, dict):
            return []
        masking_info = design_info.get("maskingInfo")
        if isinstance(masking_info, dict):
            masking = masking_info.get("masking")
            if isinstance(masking, str) and masking.strip():
                return [cls._pretty_label(masking)]
        masking = design_info.get("masking")
        if isinstance(masking, str) and masking.strip():
            return [cls._pretty_label(masking)]
        return []

    @classmethod
    def _extract_design_who_masked(cls, protocol_section: Dict[str, object]) -> List[str]:
        design_info = cls._design_info(protocol_section)
        masking_info = design_info.get("maskingInfo") if isinstance(design_info, dict) else None
        values: List[str] = []
        if isinstance(masking_info, dict):
            raw = masking_info.get("whoMasked")
            if isinstance(raw, list):
                values.extend(cls._pretty_label(v) for v in raw if isinstance(v, str) and v.strip())
            elif isinstance(raw, str) and raw.strip():
                values.append(cls._pretty_label(raw))
        return cls._dedupe_preserve(values)

    @classmethod
    def _extract_std_ages(cls, protocol_section: Dict[str, object]) -> List[str]:
        eligibility_module = protocol_section.get("eligibilityModule")
        values: List[str] = []
        if isinstance(eligibility_module, dict):
            std_ages = eligibility_module.get("stdAges")
            if isinstance(std_ages, list):
                values.extend(cls._pretty_label(value) for value in std_ages if isinstance(value, str))
            elif isinstance(std_ages, str):
                values.append(cls._pretty_label(std_ages))
        # preserve order, unique
        result: List[str] = []
        for value in values:
            if value and value not in result:
                result.append(value)
        return result

    @classmethod
    def _extract_minimum_age(cls, protocol_section: Dict[str, object]) -> List[str]:
        eligibility_module = protocol_section.get("eligibilityModule")
        if isinstance(eligibility_module, dict):
            value = eligibility_module.get("minimumAge")
            if isinstance(value, str) and value.strip():
                return [value.strip()]
        return []

    @classmethod
    def _extract_maximum_age(cls, protocol_section: Dict[str, object]) -> List[str]:
        eligibility_module = protocol_section.get("eligibilityModule")
        if isinstance(eligibility_module, dict):
            value = eligibility_module.get("maximumAge")
            if isinstance(value, str) and value.strip():
                return [value.strip()]
        return []

    @classmethod
    def _extract_sex(cls, protocol_section: Dict[str, object]) -> List[str]:
        eligibility_module = protocol_section.get("eligibilityModule")
        if isinstance(eligibility_module, dict):
            value = eligibility_module.get("sex")
            if isinstance(value, str) and value.strip():
                return [cls._pretty_label(value)]
        return []

    @classmethod
    def _extract_healthy_volunteers(cls, protocol_section: Dict[str, object]) -> List[str]:
        eligibility_module = protocol_section.get("eligibilityModule")
        if isinstance(eligibility_module, dict):
            value = eligibility_module.get("healthyVolunteers")
            if isinstance(value, bool):
                return ["Yes" if value else "No"]
            if isinstance(value, str) and value.strip():
                return [cls._pretty_label(value)]
        return []

    @staticmethod
    def _extract_enrollment(protocol_section: Dict[str, object]) -> List[str]:
        design_module = protocol_section.get("designModule")
        if isinstance(design_module, dict):
            enrollment = design_module.get("enrollmentInfo")
            if isinstance(enrollment, dict):
                count = enrollment.get("count")
                if isinstance(count, (int, float, str)):
                    return [str(count)]
        return []

    @classmethod
    def _extract_enrollment_type(cls, protocol_section: Dict[str, object]) -> List[str]:
        design_module = protocol_section.get("designModule")
        if isinstance(design_module, dict):
            enrollment = design_module.get("enrollmentInfo")
            if isinstance(enrollment, dict):
                value = enrollment.get("type")
                if isinstance(value, str) and value.strip():
                    return [cls._pretty_label(value)]
        return []

    @classmethod
    def _extract_patient_registry(cls, protocol_section: Dict[str, object]) -> List[str]:
        design_module = protocol_section.get("designModule")
        if isinstance(design_module, dict):
            value = design_module.get("patientRegistry")
            if isinstance(value, bool):
                return ["Yes" if value else "No"]
            if isinstance(value, str) and value.strip():
                return [cls._pretty_label(value)]
        return []

    @staticmethod
    def _extract_target_duration(protocol_section: Dict[str, object]) -> List[str]:
        design_module = protocol_section.get("designModule")
        if isinstance(design_module, dict):
            value = design_module.get("targetDuration")
            if isinstance(value, str) and value.strip():
                return [value.strip()]
        return []

    @classmethod
    def _extract_number_of_arms(cls, protocol_section: Dict[str, object]) -> List[str]:
        design_module = protocol_section.get("designModule")
        if isinstance(design_module, dict):
            value = design_module.get("numberOfArms")
            if isinstance(value, (int, float, str)):
                return [str(value)]
        return []

    @classmethod
    def _extract_location_statuses(cls, protocol_section: Dict[str, object]) -> List[str]:
        statuses: List[str] = []
        contacts_module = protocol_section.get("contactsLocationsModule")
        if isinstance(contacts_module, dict):
            raw_locations = contacts_module.get("locations")
            if isinstance(raw_locations, list):
                for item in raw_locations:
                    if not isinstance(item, dict):
                        continue
                    value = item.get("status")
                    if isinstance(value, str) and value.strip():
                        statuses.append(cls._pretty_label(value))
        return cls._dedupe_preserve(statuses)

    @classmethod
    def _extract_outcome_measures(cls, protocol_section: Dict[str, object], outcomes_key: str) -> List[str]:
        outcomes_module = protocol_section.get("outcomesModule")
        if not isinstance(outcomes_module, dict):
            return []
        collection = outcomes_module.get(outcomes_key)
        values: List[str] = []
        if isinstance(collection, list):
            for item in collection:
                if isinstance(item, dict):
                    measure = item.get("measure")
                    if isinstance(measure, str) and measure.strip():
                        values.append(measure.strip())
                elif isinstance(item, str) and item.strip():
                    values.append(item.strip())
        return cls._dedupe_preserve(values)

    @classmethod
    def _extract_nct_id(cls, protocol_section: Dict[str, object]) -> List[str]:
        identification_module = protocol_section.get("identificationModule")
        if isinstance(identification_module, dict):
            value = identification_module.get("nctId")
            if isinstance(value, str):
                return [value]
        return []

    @staticmethod
    def _extract_date_field(protocol_section: Dict[str, object], key: str) -> List[str]:
        status_module = protocol_section.get("statusModule")
        if isinstance(status_module, dict):
            struct = status_module.get(key)
            if isinstance(struct, dict):
                date_value = struct.get("date")
                if isinstance(date_value, str):
                    return [date_value]
        return []

    @classmethod
    def _extract_start_date(cls, protocol_section: Dict[str, object]) -> List[str]:
        return cls._extract_date_field(protocol_section, "startDateStruct")

    @classmethod
    def _extract_primary_completion_date(cls, protocol_section: Dict[str, object]) -> List[str]:
        return cls._extract_date_field(protocol_section, "primaryCompletionDateStruct")

    @classmethod
    def _extract_last_update_post_date(cls, protocol_section: Dict[str, object]) -> List[str]:
        return cls._extract_date_field(protocol_section, "lastUpdatePostDateStruct")

    @staticmethod
    def _normalise_phase_label(value: str) -> str:
        label_map = {
            "EARLY_PHASE1": "Early Phase 1",
            "PHASE1": "Phase 1",
            "PHASE2": "Phase 2",
            "PHASE3": "Phase 3",
            "PHASE4": "Phase 4",
            "NA": "Not Applicable",
            "PHASE1_PHASE2": "Phase 1/Phase 2",
            "PHASE2_PHASE3": "Phase 2/Phase 3",
        }
        value = value.strip().upper()
        if not value:
            return ""
        return label_map.get(value, value.replace("_", " ").title())

    @staticmethod
    def _pretty_label(value: str) -> str:
        raw = value.strip()
        if not raw:
            return ""
        upper = raw.upper()
        special = {
            "NA": "N/A",
            "N_A": "N/A",
            "NO": "No",
            "YES": "Yes",
        }
        if upper in special:
            return special[upper]
        return raw.replace("_", " ").title()

    @staticmethod
    def _dedupe_preserve(values: Iterable[str]) -> List[str]:
        result: List[str] = []
        for value in values:
            if value and value not in result:
                result.append(value)
        return result

    @classmethod
    def _extract_strings_from_nested(
        cls,
        raw: object,
        *,
        target_keys: Sequence[str] = (),
    ) -> List[str]:
        values: List[str] = []
        target_set = {str(k) for k in target_keys if str(k)}

        def walk(node: object) -> None:
            if node is None:
                return
            if isinstance(node, str):
                if node.strip():
                    values.append(node)
                return
            if isinstance(node, list):
                for item in node:
                    walk(item)
                return
            if isinstance(node, dict):
                if target_set:
                    matched = False
                    for key, value in node.items():
                        if str(key) in target_set:
                            matched = True
                            walk(value)
                    if matched:
                        return
                for value in node.values():
                    if isinstance(value, (list, dict, str)):
                        walk(value)

        walk(raw)
        return cls._dedupe_preserve(values)

    def _coerce_fields(self, entry: object) -> Dict[str, List[str]]:
        if not isinstance(entry, dict):
            return {}

        if "fields" in entry and isinstance(entry["fields"], dict):
            data = entry["fields"]
        else:
            data = entry

        if not isinstance(data, dict):
            return {}

        result: Dict[str, List[str]] = {}
        for key, value in data.items():
            if isinstance(value, list):
                str_values = [str(item) for item in value]
            elif value is None:
                str_values = []
            else:
                str_values = [str(value)]
            result[str(key)] = str_values
        return result

    @staticmethod
    def _extract_int(payload: Dict[str, object], keys: Sequence[str]) -> Optional[int]:
        for key in keys:
            value = payload.get(key)
            if isinstance(value, int):
                return value
            if isinstance(value, str):
                try:
                    return int(value)
                except ValueError:
                    continue
        return None

    @staticmethod
    def _is_invalid_fields_error(status_code: int, text: str) -> bool:
        if status_code != 400:
            return False
        lowered = (text or "").lower()
        return "invalid field name" in lowered and "fields" in lowered

    def fetch_study_fields(
        self,
        *,
        expr: str,
        fields: Iterable[str],
        min_rank: int = 1,
        max_rank: Optional[int] = None,
        batch_size: int = 100,
        fmt: str = "json",
    ) -> Iterator[StudyFieldsResponse]:
        """Stream batched ``study_fields`` responses."""
        field_list = tuple(fields)
        target_min = max(1, min_rank)
        current_rank = 1
        remaining: Optional[int] = None
        if max_rank is not None:
            remaining = max(max_rank - target_min + 1, 0)
            if remaining == 0:
                return

        page_token: Optional[str] = None
        overall_total: Optional[int] = None

        while True:
            if remaining is not None and remaining <= 0:
                break

            page_size = batch_size
            if remaining is not None and current_rank >= target_min and remaining < batch_size:
                page_size = max(1, remaining)

            params = self._build_params(
                expr=expr,
                fields=field_list,
                fmt=fmt,
                page_size=page_size,
                page_token=page_token,
            )

            resp = self.session.get(self.base_url, params=params, timeout=30)
            if self._is_invalid_fields_error(resp.status_code, resp.text) and "fields" in params:
                # Fallback for mixed/legacy aliases: retry once without fields.
                fallback_params = dict(params)
                fallback_params.pop("fields", None)
                resp = self.session.get(self.base_url, params=fallback_params, timeout=30)
            if resp.status_code != 200:
                raise ClinicalTrialsAPIError(
                    f"ClinicalTrials.gov returned HTTP {resp.status_code}: {resp.text[:200]}"
                )

            chunk = self._parse_response(resp.json(), fields=field_list)

            if overall_total is None and chunk.total_studies:
                overall_total = chunk.total_studies
            elif overall_total is not None and chunk.total_studies > overall_total:
                overall_total = chunk.total_studies

            studies = chunk.studies

            if not studies:
                break

            if current_rank < target_min:
                skip = min(target_min - current_rank, len(studies))
                studies = studies[skip:]
                current_rank += skip

            if remaining is not None:
                studies = studies[:remaining]

            fetched = len(studies)

            if not fetched:
                page_token = chunk.next_page_token
                if not page_token:
                    break
                time.sleep(self.request_delay)
                continue

            next_rank = current_rank + fetched
            yield StudyFieldsResponse(
                studies=studies,
                total_studies=overall_total or chunk.total_studies,
                next_rank=(
                    next_rank
                    if (overall_total or chunk.total_studies) >= next_rank
                    else None
                ),
                next_page_token=chunk.next_page_token,
            )

            current_rank = next_rank
            if remaining is not None:
                remaining -= fetched
            if remaining is not None and remaining <= 0:
                break

            page_token = chunk.next_page_token
            if not page_token:
                break

            time.sleep(self.request_delay)

    def fetch_all_study_fields(
        self,
        *,
        expr: str,
        fields: Iterable[str],
        batch_size: int = 100,
    ) -> List[Dict[str, List[str]]]:
        """Convenience helper that materialises the generator into a list."""

        studies: List[Dict[str, List[str]]] = []
        for chunk in self.fetch_study_fields(
            expr=expr,
            fields=fields,
            batch_size=batch_size,
        ):
            studies.extend(chunk.studies)
        return studies


__all__ = [
    "ClinicalTrialsClient",
    "ClinicalTrialsAPIError",
    "StudyFieldsResponse",
]
