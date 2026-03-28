"""Extended delta-gamma sweep with d_pair and V metrics for AD/ES comparison."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.thesis.data_loader import load_snapshot
from app.thesis.drac import drac_clustering
from app.thesis.dynamics import run_brd
from app.thesis.features import build_company_features
from app.thesis.game import canonicalize_partition
from app.thesis.metrics import d_pair
from app.thesis.similarity import compute_similarity_bundle, matrix_from_bundle


DEFAULT_WEIGHTS: dict[str, float] = {
    "phase_cos": 0.18,
    "area_cos": 0.24,
    "area_jaccard": 0.18,
    "timeline_corr": 0.10,
    "status_cos": 0.10,
    "method_cos": 0.12,
    "population_cos": 0.08,
    "condition_jaccard": 0.00,
}

DEFAULT_DELTA_GRID = [0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.05]
DEFAULT_GAMMA_GRID = [0.55, 0.65, 0.75, 0.85, 0.95]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _as_float_grid(raw: Sequence[str]) -> list[float]:
    values: list[float] = []
    for item in raw:
        try:
            values.append(float(item))
        except ValueError:
            continue
    return sorted(set(values))


def _distribution(partition: Sequence[Sequence[int]]) -> list[int]:
    return sorted((len(cluster) for cluster in partition), reverse=True)


def _row_to_csv_safe(row: Mapping[str, Any]) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for key, value in row.items():
        if isinstance(value, (list, dict)):
            safe[key] = json.dumps(value, ensure_ascii=False)
        else:
            safe[key] = value
    return safe


def run_sweep(
    *,
    dataset_path: str | None,
    out_dir: Path,
    metric: str,
    max_steps: int,
    min_overlap: int,
    neutral_similarity: float,
    delta_grid: Sequence[float],
    gamma_grid: Sequence[float],
) -> dict[str, Any]:
    snapshot = load_snapshot(dataset_path)
    meta = snapshot.get("meta", {}) if isinstance(snapshot.get("meta"), Mapping) else {}
    companies = snapshot.get("companies", []) if isinstance(snapshot.get("companies"), Sequence) else []
    companies = [dict(row) for row in companies if isinstance(row, Mapping)]
    names = [str(row.get("name", "")) for row in companies]

    features = build_company_features(companies)
    similarity_bundle = compute_similarity_bundle(
        features,
        weights=DEFAULT_WEIGHTS,
        min_overlap=min_overlap,
        neutral_similarity=neutral_similarity,
    )
    if metric not in (similarity_bundle.get("available_metrics") or []):
        raise ValueError(f"Metric '{metric}' is not available")

    S = matrix_from_bundle(similarity_bundle, metric, centered=False)
    A = matrix_from_bundle(similarity_bundle, metric, centered=True)

    rows: list[dict[str, Any]] = []
    for delta in delta_grid:
        for gamma in gamma_grid:
            drac = drac_clustering(S, delta=float(delta), gamma=float(gamma))
            pi0 = canonicalize_partition(drac.get("clusters", []) if isinstance(drac, Mapping) else [])
            if not pi0 and names:
                pi0 = [[i] for i in range(len(names))]

            trace_ad = run_brd("AD", pi0, A, names, max_steps=max_steps)
            trace_es = run_brd("ES", pi0, A, names, max_steps=max_steps)
            pi_ad = canonicalize_partition(trace_ad.get("final_partition", []) if isinstance(trace_ad.get("final_partition"), Sequence) else [])
            pi_es = canonicalize_partition(trace_es.get("final_partition", []) if isinstance(trace_es.get("final_partition"), Sequence) else [])

            row = {
                "delta": round(float(delta), 2),
                "gamma": round(float(gamma), 2),
                "n_pi0": len(pi0),
                "T_AD": int(trace_ad.get("num_steps", 0) or 0),
                "n_piA": len(pi_ad),
                "term_AD": (trace_ad.get("termination") or {}).get("reason"),
                "T_ES": int(trace_es.get("num_steps", 0) or 0),
                "n_piE": len(pi_es),
                "term_ES": (trace_es.get("termination") or {}).get("reason"),
                "d_pair_AE": float(d_pair(pi_ad, pi_es, len(names))),
                "d_pair_pi0_A": float(d_pair(pi0, pi_ad, len(names))),
                "d_pair_pi0_E": float(d_pair(pi0, pi_es, len(names))),
                "V_pi0": float(trace_ad.get("steps", [{}])[0].get("V", 0.0) if trace_ad.get("steps") else 0.0),
                "V_piA": float(trace_ad.get("final_V", 0.0) or 0.0),
                "V_piE": float(trace_es.get("final_V", 0.0) or 0.0),
                "sizes_pi0": _distribution(pi0),
                "sizes_piA": _distribution(pi_ad),
                "sizes_piE": _distribution(pi_es),
            }
            rows.append(row)

    rows.sort(key=lambda r: (float(r["delta"]), float(r["gamma"])))
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "delta_gamma_extended_metrics.csv"
    if rows:
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            for row in rows:
                writer.writerow(_row_to_csv_safe(row))
    else:
        csv_path.write_text("", encoding="utf-8")

    summary = {
        "timestamp_utc": _utc_now(),
        "snapshot": {
            "path": meta.get("path"),
            "generated_at": meta.get("generated_at"),
            "schema_version": meta.get("schema_version"),
            "selected_companies": len(names),
        },
        "setup": {
            "metric": metric,
            "weights": DEFAULT_WEIGHTS,
            "max_steps": int(max_steps),
            "min_overlap": int(min_overlap),
            "neutral_similarity": float(neutral_similarity),
            "delta_grid": [float(x) for x in delta_grid],
            "gamma_grid": [float(x) for x in gamma_grid],
        },
        "rows": rows,
    }
    (out_dir / "delta_gamma_extended_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    latex_lines = []
    latex_lines.append("\\begin{table}[htbp]")
    latex_lines.append("\\centering")
    latex_lines.append("\\scriptsize")
    latex_lines.append("\\resizebox{\\textwidth}{!}{%")
    latex_lines.append("\\begin{tabular}{|c|c|c|c|c|c|c|c|c|c|c|c|c|c|c|}")
    latex_lines.append("\\hline")
    latex_lines.append(
        "\\(\\delta\\) & \\(\\gamma\\) & \\(|\\pi^{(0)}|\\) & \\(T_{AD}\\) & \\(|\\pi_A^*|\\) & term\\(_{AD}\\) & "
        "\\(T_{ES}\\) & \\(|\\pi_E^*|\\) & term\\(_{ES}\\) & \\(d_{pair}(\\pi_A^*,\\pi_E^*)\\) & "
        "\\(d_{pair}(\\pi^{(0)},\\pi_A^*)\\) & \\(d_{pair}(\\pi^{(0)},\\pi_E^*)\\) & "
        "\\(V(\\pi^{(0)})\\) & \\(V(\\pi_A^*)\\) & \\(V(\\pi_E^*)\\) \\\\"
    )
    latex_lines.append("\\hline")
    for row in rows:
        latex_lines.append(
            f"{row['delta']:.2f} & {row['gamma']:.2f} & {row['n_pi0']} & {row['T_AD']} & {row['n_piA']} & {row['term_AD']} & "
            f"{row['T_ES']} & {row['n_piE']} & {row['term_ES']} & {row['d_pair_AE']:.3f} & {row['d_pair_pi0_A']:.3f} & "
            f"{row['d_pair_pi0_E']:.3f} & {row['V_pi0']:.3f} & {row['V_piA']:.3f} & {row['V_piE']:.3f} \\\\"
        )
    latex_lines.append("\\hline")
    latex_lines.append("\\end{tabular}%")
    latex_lines.append("}")
    latex_lines.append(
        "\\caption{Расширенная чувствительность к параметрам \\(\\delta,\\gamma\\): сходимость, d\\_pair и значения \\(V(\\pi)\\)}"
    )
    latex_lines.append("\\label{tab:delta_gamma_convergence_extended}")
    latex_lines.append("\\end{table}")
    (out_dir / "delta_gamma_extended_table.tex").write_text("\n".join(latex_lines) + "\n", encoding="utf-8")

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extended delta-gamma sweep for AD/ES")
    parser.add_argument("--dataset-path", default=None, help="Path to snapshot")
    parser.add_argument("--out-dir", default="docs/experiments/delta_gamma_sweep_extended", help="Output directory")
    parser.add_argument("--metric", default="weighted", help="Similarity metric")
    parser.add_argument("--max-steps", type=int, default=120, help="Max BRD steps")
    parser.add_argument("--min-overlap", type=int, default=3, help="Timeline min overlap")
    parser.add_argument("--neutral-similarity", type=float, default=0.5, help="Timeline neutral similarity")
    parser.add_argument("--delta", action="append", default=[], help="Delta grid value (repeatable)")
    parser.add_argument("--gamma", action="append", default=[], help="Gamma grid value (repeatable)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    delta_grid = _as_float_grid(args.delta) if args.delta else list(DEFAULT_DELTA_GRID)
    gamma_grid = _as_float_grid(args.gamma) if args.gamma else list(DEFAULT_GAMMA_GRID)
    summary = run_sweep(
        dataset_path=args.dataset_path,
        out_dir=Path(args.out_dir),
        metric=str(args.metric),
        max_steps=int(args.max_steps),
        min_overlap=int(args.min_overlap),
        neutral_similarity=float(args.neutral_similarity),
        delta_grid=delta_grid,
        gamma_grid=gamma_grid,
    )
    print(
        json.dumps(
            {
                "rows": len(summary.get("rows", [])),
                "delta_grid": delta_grid,
                "gamma_grid": gamma_grid,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
