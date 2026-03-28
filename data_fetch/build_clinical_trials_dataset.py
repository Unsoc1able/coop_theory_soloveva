"""Build reusable datasets from ClinicalTrials.gov for the R&D dashboard.

The goal of the script is to provide a reproducible way of collecting aggregated
statistics about clinical trials directly from the public ClinicalTrials.gov
API.  The dashboard contained in ``cooperative_rnd_model_interactive.html``
focuses on counts of late stage trials (phases I-III) for a list of pharma
companies.  The helper below replicates those numbers based on the actual
registry data.

Example usage from the command line::

    $ python data_fetch/build_clinical_trials_dataset.py \
        --sponsor Pfizer --sponsor BIOCAD --max-studies 500 \
        --out data/clinical_trials_by_sponsor.json

The resulting JSON is structured as follows::

    {
        "generated_at": "2024-05-01T12:00:00Z",
        "expr": "Sponsorship filters used in the query",
        "sponsors": [
            {
                "name": "Pfizer",
                "total_trials": 134,
                "phase_counts": {"Phase 1": 34, "Phase 2": 51, ...},
                "status_counts": {"Recruiting": 24, "Completed": 70, ...}
            },
            ...
        ]
    }

The aggregation makes it easy to align the dashboard inputs with the public
registries and can be re-run periodically to refresh the data.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Dict, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from data.parsers.clinical_trials import (
    ClinicalTrialsBySponsorParser,
    ClinicalTrialsExpressionParser,
    DEFAULT_SPONSORS,
    FIELDS,
)
from data.parsers.clinical_trials_api import ClinicalTrialsClient

DEFAULT_OUTPUT = ROOT / "data" / "clinical_trials_by_sponsor.json"
SCHEMA_VERSION = 2


def resolve_output_path(path: Path) -> Path:
    """Return an absolute path for the dataset output file."""

    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sponsor",
        action="append",
        help="Repeatable sponsor name filter (LeadSponsorName).",
    )
    parser.add_argument(
        "--expr",
        help=(
            "Custom ClinicalTrials.gov expression. Mutually exclusive with --sponsor."
            " When provided the query will be executed verbatim."
        ),
    )
    parser.add_argument(
        "--max-studies",
        type=int,
        default=1000,
        help="Upper bound for the number of studies retrieved per sponsor.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=200,
        help="Number of studies requested per API call (max 1000).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output path for the dataset (JSON).",
    )
    parser.add_argument(
        "--expr-template",
        default='LEADSPONSOR:"{sponsor}"',
        help="Template used to construct the API expression for each sponsor.",
    )
    parser.add_argument(
        "--indent",
        type=int,
        default=2,
        help="Indentation level for the output JSON file.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    client = ClinicalTrialsClient()
    output_path = resolve_output_path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dataset: Dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "fields": list(FIELDS),
        "sponsors": [],
    }

    if args.expr:
        parser = ClinicalTrialsExpressionParser(
            expr=args.expr,
            client=client,
            fields=FIELDS,
            batch_size=args.batch_size,
            max_studies=args.max_studies,
        )
        record = parser.parse().payload["records"][0]
        dataset.update(record)
    else:
        sponsors = args.sponsor or list(DEFAULT_SPONSORS)
        parser = ClinicalTrialsBySponsorParser(
            sponsors=sponsors,
            expr_template=args.expr_template,
            client=client,
            fields=FIELDS,
            batch_size=args.batch_size,
            max_studies=args.max_studies,
        )
        dataset["expr_template"] = args.expr_template
        sponsors_records = parser.parse().payload["records"]
        dataset["sponsors"] = sponsors_records
        dataset["companies"] = [
            {
                "name": record.get("name", ""),
                "n_I": int(record.get("phase_counts", {}).get("Phase 1", 0)),
                "n_II": int(record.get("phase_counts", {}).get("Phase 2", 0)),
                "n_III": int(record.get("phase_counts", {}).get("Phase 3", 0)),
                "total_trials": int(record.get("total_trials", 0) or 0),
                "successes": int(record.get("successes", 0) or 0),
                "active_trials": int(record.get("active_trials", 0) or 0),
                "completed_trials": int(record.get("completed_trials", 0) or 0),
                "research_area_counts": dict(record.get("research_area_counts", {}) or {}),
                "age_group_counts": dict(record.get("age_group_counts", {}) or {}),
                "intervention_type_counts": dict(record.get("intervention_type_counts", {}) or {}),
                "observational_model_counts": dict(record.get("observational_model_counts", {}) or {}),
                "primary_purpose_counts": dict(record.get("primary_purpose_counts", {}) or {}),
                "intervention_model_counts": dict(record.get("intervention_model_counts", {}) or {}),
                "study_type_counts": dict(record.get("study_type_counts", {}) or {}),
                "condition_counts": dict(record.get("condition_counts", {}) or {}),
                "condition_mesh_counts": dict(record.get("condition_mesh_counts", {}) or {}),
                "condition_ancestor_counts": dict(record.get("condition_ancestor_counts", {}) or {}),
                "condition_browse_branch_counts": dict(record.get("condition_browse_branch_counts", {}) or {}),
                "condition_browse_leaf_counts": dict(record.get("condition_browse_leaf_counts", {}) or {}),
                "status_counts": dict(record.get("status_counts", {}) or {}),
                "status_timeline": dict(record.get("status_timeline", {}) or {}),
                "arm_group_type_counts": dict(record.get("arm_group_type_counts", {}) or {}),
                "location_status_counts": dict(record.get("location_status_counts", {}) or {}),
                "design_who_masked_counts": dict(record.get("design_who_masked_counts", {}) or {}),
                "enrollment_type_counts": dict(record.get("enrollment_type_counts", {}) or {}),
                "patient_registry_counts": dict(record.get("patient_registry_counts", {}) or {}),
                "minimum_age_counts": dict(record.get("minimum_age_counts", {}) or {}),
                "maximum_age_counts": dict(record.get("maximum_age_counts", {}) or {}),
                "endpoint_category_counts": dict(record.get("endpoint_category_counts", {}) or {}),
            }
            for record in sponsors_records
        ]
        dataset["notes"] = (
            "Schema v2 includes richer sponsor aggregates and compact per-study records. "
            "The app prefers `sponsors[*]` but keeps `companies[*]` for backward compatibility."
        )

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=args.indent)

    print(f"Dataset written to {output_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
