"""Run a reproducible AD vs ES experiment from the same fixed pi^(0)."""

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


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _partition_to_name_clusters(partition: Sequence[Sequence[int]], names: Sequence[str]) -> list[list[str]]:
    result: list[list[str]] = []
    for cluster in canonicalize_partition(partition):
        result.append([str(names[i]) for i in cluster])
    return result


def _largest_cluster_size(partition: Sequence[Sequence[int]]) -> int:
    return max((len(cluster) for cluster in partition), default=0)


def _trajectory_rows(trace: Mapping[str, Any], names: Sequence[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for step in trace.get("steps", []) if isinstance(trace.get("steps"), Sequence) else []:
        if not isinstance(step, Mapping):
            continue
        partition = canonicalize_partition(step.get("partition", []))
        best = step.get("best_move_row") if isinstance(step.get("best_move_row"), Mapping) else {}
        rows.append(
            {
                "step": int(step.get("t", 0) or 0),
                "partition_idx": json.dumps(partition, ensure_ascii=False),
                "partition_names": json.dumps(_partition_to_name_clusters(partition, names), ensure_ascii=False),
                "chosen_player": best.get("player"),
                "destination": best.get("target_cluster"),
                "delta_payoff": float(best.get("delta")) if isinstance(best.get("delta"), (int, float)) else None,
                "V": float(step.get("V", 0.0) or 0.0),
                "num_coalitions": len(partition),
                "largest_coalition_size": _largest_cluster_size(partition),
            }
        )
    return rows


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row))


def _write_matrix_csv(path: Path, matrix: np.ndarray, names: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["company", *names])
        for i, name in enumerate(names):
            writer.writerow([name, *[f"{float(x):.10f}" for x in matrix[i, :]]])


def _series_non_decreasing(values: Sequence[float], eps: float = 1e-12) -> tuple[bool, list[int]]:
    bad_steps: list[int] = []
    for idx in range(len(values) - 1):
        if float(values[idx + 1]) + eps < float(values[idx]):
            bad_steps.append(idx + 1)
    return len(bad_steps) == 0, bad_steps


def _distribution(partition: Sequence[Sequence[int]]) -> list[int]:
    return sorted((len(cluster) for cluster in partition), reverse=True)


def run_experiment(
    *,
    dataset_path: str | None,
    out_dir: Path,
    metric: str,
    delta: float,
    gamma: float,
    max_steps: int,
    min_overlap: int,
    neutral_similarity: float,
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

    drac = drac_clustering(S, delta=delta, gamma=gamma)
    pi0 = drac.get("clusters", []) if isinstance(drac, Mapping) else []
    pi0 = canonicalize_partition(pi0)
    if not pi0 and names:
        pi0 = [[i] for i in range(len(names))]

    trace_ad = run_brd("AD", pi0, A, names, max_steps=max_steps)
    trace_es = run_brd("ES", pi0, A, names, max_steps=max_steps)

    pi_ad = canonicalize_partition(trace_ad.get("final_partition", []) if isinstance(trace_ad.get("final_partition"), Sequence) else [])
    pi_es = canonicalize_partition(trace_es.get("final_partition", []) if isinstance(trace_es.get("final_partition"), Sequence) else [])

    rows_ad = _trajectory_rows(trace_ad, names)
    rows_es = _trajectory_rows(trace_es, names)

    v_ad_series = [float(row["V"]) for row in rows_ad]
    v_es_series = [float(row["V"]) for row in rows_es]
    ad_nondec, ad_drops = _series_non_decreasing(v_ad_series)
    es_nondec, es_drops = _series_non_decreasing(v_es_series)

    summary = {
        "timestamp_utc": _utc_now(),
        "snapshot": {
            "path": meta.get("path"),
            "generated_at": meta.get("generated_at"),
            "schema_version": meta.get("schema_version"),
            "loaded": bool(meta.get("loaded", False)),
            "selected_companies": len(names),
            "company_names": names,
        },
        "frozen_setup": {
            "metric": metric,
            "weights": DEFAULT_WEIGHTS,
            "min_overlap": int(min_overlap),
            "neutral_similarity": float(neutral_similarity),
            "delta": float(delta),
            "gamma": float(gamma),
            "max_steps": int(max_steps),
            "tie_break_policy": [
                "max delta",
                "min player index",
                "cluster target before singleton",
                "lexicographic target cluster",
            ],
            "same_pi0_for_ad_es": True,
        },
        "partitions": {
            "pi0_idx": pi0,
            "pi0_names": _partition_to_name_clusters(pi0, names),
            "pi_star_ad_idx": pi_ad,
            "pi_star_ad_names": _partition_to_name_clusters(pi_ad, names),
            "pi_star_es_idx": pi_es,
            "pi_star_es_names": _partition_to_name_clusters(pi_es, names),
        },
        "summary_metrics": {
            "d_pair_ad_es": float(d_pair(pi_ad, pi_es, len(names))),
            "d_pair_pi0_ad": float(d_pair(pi0, pi_ad, len(names))),
            "d_pair_pi0_es": float(d_pair(pi0, pi_es, len(names))),
            "V_pi0": float(rows_ad[0]["V"]) if rows_ad else 0.0,
            "V_pi_star_ad": float(trace_ad.get("final_V", 0.0) or 0.0),
            "V_pi_star_es": float(trace_es.get("final_V", 0.0) or 0.0),
            "n_coalitions_pi0": len(pi0),
            "n_coalitions_pi_star_ad": len(pi_ad),
            "n_coalitions_pi_star_es": len(pi_es),
            "size_distribution_pi0": _distribution(pi0),
            "size_distribution_pi_star_ad": _distribution(pi_ad),
            "size_distribution_pi_star_es": _distribution(pi_es),
            "steps_ad": int(trace_ad.get("num_steps", 0) or 0),
            "steps_es": int(trace_es.get("num_steps", 0) or 0),
            "convergence_ad": (trace_ad.get("termination") or {}).get("reason"),
            "convergence_es": (trace_es.get("termination") or {}).get("reason"),
        },
        "potential_checks": {
            "ad_V_non_decreasing": bool(ad_nondec),
            "ad_drop_steps": ad_drops,
            "es_V_non_decreasing": bool(es_nondec),
            "es_drop_steps": es_drops,
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "drac_trace.json").write_text(
        json.dumps(drac.get("trace", []) if isinstance(drac, Mapping) else [], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "ad_trace.json").write_text(json.dumps(trace_ad, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "es_trace.json").write_text(json.dumps(trace_es, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_csv(out_dir / "ad_trajectory.csv", rows_ad)
    _write_csv(out_dir / "es_trajectory.csv", rows_es)
    _write_matrix_csv(out_dir / "similarity_matrix.csv", S, names)
    _write_matrix_csv(out_dir / "centered_matrix_A.csv", A, names)

    summary_tex = (
        "\\begin{table}[htbp]\n"
        "\\centering\n"
        "\\small\n"
        "\\begin{tabular}{|l|c|}\n"
        "\\hline\n"
        "Показатель & Значение \\\\\n"
        "\\hline\n"
        f"$d_{{pair}}(\\pi_*^{{(A)}},\\pi_*^{{(E)}})$ & {summary['summary_metrics']['d_pair_ad_es']:.6f} \\\\\n"
        f"$d_{{pair}}(\\pi^{{(0)}},\\pi_*^{{(A)}})$ & {summary['summary_metrics']['d_pair_pi0_ad']:.6f} \\\\\n"
        f"$d_{{pair}}(\\pi^{{(0)}},\\pi_*^{{(E)}})$ & {summary['summary_metrics']['d_pair_pi0_es']:.6f} \\\\\n"
        f"$V(\\pi^{{(0)}})$ & {summary['summary_metrics']['V_pi0']:.6f} \\\\\n"
        f"$V(\\pi_*^{{(A)}})$ & {summary['summary_metrics']['V_pi_star_ad']:.6f} \\\\\n"
        f"$V(\\pi_*^{{(E)}})$ & {summary['summary_metrics']['V_pi_star_es']:.6f} \\\\\n"
        f"$|\\pi^{{(0)}}|$ & {summary['summary_metrics']['n_coalitions_pi0']} \\\\\n"
        f"$|\\pi_*^{{(A)}}|$ & {summary['summary_metrics']['n_coalitions_pi_star_ad']} \\\\\n"
        f"$|\\pi_*^{{(E)}}|$ & {summary['summary_metrics']['n_coalitions_pi_star_es']} \\\\\n"
        f"Шаги AD & {summary['summary_metrics']['steps_ad']} ({summary['summary_metrics']['convergence_ad']}) \\\\\n"
        f"Шаги ES & {summary['summary_metrics']['steps_es']} ({summary['summary_metrics']['convergence_es']}) \\\\\n"
        "\\hline\n"
        "\\end{tabular}\n"
        "\\caption{Итоговые метрики эксперимента AD vs ES при фиксированном $\\pi^{(0)}$}\n"
        "\\label{tab:ad_es_fixed_pi0_summary}\n"
        "\\end{table}\n"
    )
    (out_dir / "summary_table.tex").write_text(summary_tex, encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run fixed pi^(0) AD vs ES experiment")
    parser.add_argument("--dataset-path", default=None, help="Path to clinical trials snapshot JSON")
    parser.add_argument("--out-dir", default="docs/experiments/fixed_pi0_ad_es", help="Output directory for artifacts")
    parser.add_argument("--metric", default="weighted", help="Similarity metric key")
    parser.add_argument("--delta", type=float, default=0.75, help="DRAC delta")
    parser.add_argument("--gamma", type=float, default=0.85, help="DRAC gamma")
    parser.add_argument("--max-steps", type=int, default=120, help="Max BRD steps")
    parser.add_argument("--min-overlap", type=int, default=3, help="Timeline min overlap")
    parser.add_argument("--neutral-similarity", type=float, default=0.5, help="Timeline neutral similarity")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = run_experiment(
        dataset_path=args.dataset_path,
        out_dir=Path(args.out_dir),
        metric=str(args.metric),
        delta=float(args.delta),
        gamma=float(args.gamma),
        max_steps=int(args.max_steps),
        min_overlap=int(args.min_overlap),
        neutral_similarity=float(args.neutral_similarity),
    )
    print(json.dumps(summary["summary_metrics"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
