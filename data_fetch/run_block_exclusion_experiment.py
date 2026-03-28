"""Run leave-one-block-out sensitivity experiment for thesis section 5."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.thesis.block_exclusion import run_block_exclusion_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run leave-one-block-out experiment")
    parser.add_argument("--dataset-path", default=None, help="Path to snapshot JSON")
    parser.add_argument("--out-dir", default="docs/experiments/block_exclusion", help="Output directory")
    parser.add_argument("--metric", default="weighted", help="Similarity metric (must be weighted)")
    parser.add_argument("--delta", type=float, default=0.75, help="DRAC delta")
    parser.add_argument("--gamma", type=float, default=0.85, help="DRAC gamma")
    parser.add_argument("--max-steps", type=int, default=120, help="BRD max steps")
    parser.add_argument("--min-overlap", type=int, default=3, help="Timeline min overlap")
    parser.add_argument("--neutral-similarity", type=float, default=0.5, help="Timeline neutral similarity")
    parser.add_argument("--limit-companies", type=int, default=0, help="Optional company cap for smoke runs")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    payload = run_block_exclusion_experiment(
        dataset_path=args.dataset_path,
        out_dir=Path(args.out_dir),
        metric=str(args.metric),
        delta=float(args.delta),
        gamma=float(args.gamma),
        max_steps=int(args.max_steps),
        min_overlap=int(args.min_overlap),
        neutral_similarity=float(args.neutral_similarity),
        limit_companies=int(args.limit_companies) if int(args.limit_companies) > 0 else None,
    )
    rows = payload.get("rows", [])
    baseline = next((row for row in rows if row.get("scenario_id") == "baseline"), None)
    print(
        json.dumps(
            {
                "rows": len(rows),
                "design": "leave_one_block_out",
                "baseline": {
                    "n_piA": baseline.get("n_piA") if isinstance(baseline, dict) else None,
                    "n_piE": baseline.get("n_piE") if isinstance(baseline, dict) else None,
                    "V_piA": baseline.get("V_piA") if isinstance(baseline, dict) else None,
                    "V_piE": baseline.get("V_piE") if isinstance(baseline, dict) else None,
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
