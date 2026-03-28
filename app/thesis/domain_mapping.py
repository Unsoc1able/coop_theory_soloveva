"""Rule-based mapping of trial metadata to broad research areas."""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Mapping, Sequence

from .types import RESEARCH_AREAS

AREA_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Oncology": (
        "cancer",
        "oncology",
        "tumor",
        "tumour",
        "carcinoma",
        "melanoma",
        "lymphoma",
        "leukemia",
        "leukaemia",
        "sarcoma",
        "neoplasm",
    ),
    "Dermatology/Cosmetology": (
        "dermat",
        "skin",
        "psoriasis",
        "eczema",
        "alopecia",
        "acne",
        "cosmetic",
        "cosmet",
        "wrinkle",
        "atopic dermatitis",
    ),
    "Cardiometabolic": (
        "cardio",
        "heart",
        "vascular",
        "hypertension",
        "cholesterol",
        "lipid",
        "diabetes",
        "obesity",
        "metabolic",
        "athero",
    ),
    "Infectious": (
        "infection",
        "infectious",
        "virus",
        "viral",
        "bacterial",
        "covid",
        "sars",
        "influenza",
        "hiv",
        "hepatitis",
        "antimicrobial",
        "vaccine",
    ),
    "Neurology": (
        "neuro",
        "alzheimer",
        "parkinson",
        "epilep",
        "stroke",
        "migraine",
        "multiple sclerosis",
        "dementia",
    ),
    "Immunology": (
        "immune",
        "immun",
        "autoimmune",
        "arthritis",
        "lupus",
        "crohn",
        "colitis",
        "biologic",
    ),
    "Longevity/Aging": (
        "aging",
        "ageing",
        "longevity",
        "frailty",
        "geriat",
        "senescence",
        "anti-aging",
        "anti ageing",
        "anti aging",
    ),
    "Rare diseases": (
        "rare disease",
        "orphan",
        "dystrophy",
        "hemophilia",
        "sma",
        "spinal muscular atrophy",
    ),
    "Respiratory": (
        "respir",
        "asthma",
        "copd",
        "pulmonary",
        "lung",
    ),
    "Gastroenterology": (
        "gastro",
        "hepatic",
        "liver",
        "pancrea",
        "ulcerative colitis",
        "colon",
    ),
    "Women Health": (
        "pregnan",
        "endometri",
        "ovar",
        "uter",
        "menop",
        "gyne",
        "contracept",
    ),
}

PRIORITY_ORDER = [area for area in RESEARCH_AREAS if area != "Other"] + ["Other"]


def _tokens_from_study(study: Mapping[str, object]) -> str:
    values: list[str] = []
    for key in (
        "title",
        "brief_title",
        "official_title",
        "public_title",
        "scientific_title",
    ):
        raw = study.get(key)
        if isinstance(raw, str) and raw.strip():
            values.append(raw)
    for key in (
        "conditions",
        "condition_mesh_terms",
        "condition_ancestor_terms",
        "condition_browse_branch_terms",
        "condition_browse_leaf_terms",
        "interventions",
        "intervention_other_names",
        "intervention_mesh_terms",
        "intervention_ancestor_terms",
        "intervention_browse_branch_terms",
        "intervention_browse_leaf_terms",
        "keywords",
        "endpoint_categories",
        "research_terms",
    ):
        raw = study.get(key)
        if isinstance(raw, str):
            values.append(raw)
        elif isinstance(raw, Sequence):
            values.extend(str(item) for item in raw if str(item).strip())
    return " \n".join(values).lower()


def infer_research_areas(study: Mapping[str, object]) -> list[str]:
    """Infer broad research areas for a single study.

    If the study already contains curated areas (``research_areas`` / ``areas``),
    they are reused. Otherwise a rule-based fallback is applied.
    """

    for native_key in ("research_areas", "areas"):
        native = study.get(native_key)
        if isinstance(native, Sequence) and not isinstance(native, (str, bytes)):
            cleaned = [str(item).strip() for item in native if str(item).strip()]
            if cleaned:
                return _dedupe_preserve(cleaned)

    text = _tokens_from_study(study)
    matched: list[str] = []
    if text:
        for area, keywords in AREA_KEYWORDS.items():
            if any(keyword in text for keyword in keywords):
                matched.append(area)

    if not matched:
        return ["Other"]
    return _dedupe_preserve(_sort_by_priority(matched))


def primary_research_area(study: Mapping[str, object]) -> str:
    areas = infer_research_areas(study)
    return areas[0] if areas else "Other"


def aggregate_research_area_counts_from_studies(studies: Iterable[Mapping[str, object]]) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for study in studies:
        for area in infer_research_areas(study):
            counter[area] += 1
    return {area: int(counter.get(area, 0)) for area in RESEARCH_AREAS if counter.get(area, 0)}


def aggregate_research_area_counts_from_condition_counts(
    condition_counts: Mapping[str, object] | None,
) -> dict[str, int]:
    counter: Counter[str] = Counter()
    if not isinstance(condition_counts, Mapping):
        return {}
    for condition, raw_count in condition_counts.items():
        try:
            count = int(raw_count)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        if count <= 0:
            continue
        areas = infer_research_areas({"conditions": [str(condition)]})
        for area in areas:
            counter[area] += count
    return {area: int(counter.get(area, 0)) for area in RESEARCH_AREAS if counter.get(area, 0)}


def _sort_by_priority(areas: Iterable[str]) -> list[str]:
    rank = {area: idx for idx, area in enumerate(PRIORITY_ORDER)}
    return sorted({str(area) for area in areas if str(area).strip()}, key=lambda a: (rank.get(a, 999), a))


def _dedupe_preserve(values: Iterable[str]) -> list[str]:
    result: list[str] = []
    for value in values:
        if value not in result:
            result.append(value)
    return result


__all__ = [
    "AREA_KEYWORDS",
    "PRIORITY_ORDER",
    "aggregate_research_area_counts_from_condition_counts",
    "aggregate_research_area_counts_from_studies",
    "infer_research_areas",
    "primary_research_area",
]
