"""Offline experiment: leave-one-block-out structural sensitivity for coalition outcomes."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from .data_loader import load_snapshot
from .drac import drac_clustering
from .dynamics import run_brd
from .features import build_company_features
from .game import canonicalize_partition
from .metrics import d_pair
from .similarity import compute_similarity_bundle, matrix_from_bundle
from .weight_sensitivity import BLOCK_NAMES, metric_weights_from_block_weights, normalise_block_weights


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _distribution(partition: Sequence[Sequence[int]]) -> list[int]:
    return sorted((len(cluster) for cluster in partition), reverse=True)


def _largest_cluster_size(partition: Sequence[Sequence[int]]) -> int:
    return max((len(cluster) for cluster in partition), default=0)


def _row_to_csv_safe(row: Mapping[str, Any]) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for key, value in row.items():
        if isinstance(value, (list, dict)):
            safe[key] = json.dumps(value, ensure_ascii=False)
        else:
            safe[key] = value
    return safe


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(_row_to_csv_safe(row))


def _baseline_block_weights() -> dict[str, float]:
    return {name: 1.0 for name in BLOCK_NAMES}


def build_block_exclusion_scenarios() -> list[dict[str, Any]]:
    scenarios: list[dict[str, Any]] = []
    baseline_blocks = normalise_block_weights(_baseline_block_weights())
    scenarios.append(
        {
            "scenario_id": "baseline",
            "removed_block": None,
            "block_weights": baseline_blocks,
            "metric_weights": metric_weights_from_block_weights(baseline_blocks),
        }
    )
    for block in BLOCK_NAMES:
        weights = _baseline_block_weights()
        weights[block] = 0.0
        norm = normalise_block_weights(weights)
        scenarios.append(
            {
                "scenario_id": f"drop-{block}",
                "removed_block": block,
                "block_weights": norm,
                "metric_weights": metric_weights_from_block_weights(norm),
            }
        )
    return scenarios


def _latex_escape(value: Any) -> str:
    text = str(value)
    return (
        text.replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("_", "\\_")
    )


def _summary_table_tex(rows: Sequence[Mapping[str, Any]]) -> str:
    lines: list[str] = []
    lines.append("\\begin{table}[htbp]")
    lines.append("\\centering")
    lines.append("\\scriptsize")
    lines.append("\\resizebox{\\textwidth}{!}{%")
    lines.append("\\begin{tabular}{|l|c|c|c|c|c|c|c|c|}")
    lines.append("\\hline")
    lines.append(
        "Сценарий & $d_{pair}(\\pi_A^*,\\pi_{A,base}^*)$ & $d_{pair}(\\pi_E^*,\\pi_{E,base}^*)$ & $\\Delta V_A$ & $\\Delta V_E$ & $\\Delta|\\pi_A^*|$ & $\\Delta|\\pi_E^*|$ & term\\(_{AD}\\) & term\\(_{ES}\\) \\\\"
    )
    lines.append("\\hline")
    for row in rows:
        label = "baseline" if row.get("removed_block") is None else f"drop-\\texttt{{{_latex_escape(row.get('removed_block'))}}}"
        lines.append(
            f"{label} & {float(row['d_pair_piA_base']):.3f} & {float(row['d_pair_piE_base']):.3f} & {float(row['delta_VA_vs_base']):.3f} & "
            f"{float(row['delta_VE_vs_base']):.3f} & {int(row['delta_n_piA_vs_base'])} & {int(row['delta_n_piE_vs_base'])} & "
            f"{_latex_escape(row['term_AD'])} & {_latex_escape(row['term_ES'])} \\\\"
        )
    lines.append("\\hline")
    lines.append("\\end{tabular}%")
    lines.append("}")
    lines.append("\\caption{Leave-one-block-out: отклонения финальных структур от baseline}")
    lines.append("\\label{tab:block_exclusion_summary}")
    lines.append("\\end{table}")
    return "\n".join(lines) + "\n"


def _size_profile_table_tex(rows: Sequence[Mapping[str, Any]]) -> str:
    lines: list[str] = []
    lines.append("\\begin{table}[htbp]")
    lines.append("\\centering")
    lines.append("\\scriptsize")
    lines.append("\\resizebox{\\textwidth}{!}{%")
    lines.append("\\begin{tabular}{|l|l|l|c|c|}")
    lines.append("\\hline")
    lines.append(
        "Сценарий & Размерный профиль AD ($|C|$) & Размерный профиль ES ($|C|$) & $\\Delta \\max|C|_{AD}$ & $\\Delta \\max|C|_{ES}$ \\\\"
    )
    lines.append("\\hline")
    for row in rows:
        label = "baseline" if row.get("removed_block") is None else f"drop-\\texttt{{{_latex_escape(row.get('removed_block'))}}}"
        sizes_ad = ",".join(str(int(x)) for x in row.get("sizes_piA", []))
        sizes_es = ",".join(str(int(x)) for x in row.get("sizes_piE", []))
        lines.append(
            f"{label} & [{sizes_ad}] & [{sizes_es}] & {int(row['delta_largest_piA_vs_base'])} & {int(row['delta_largest_piE_vs_base'])} \\\\"
        )
    lines.append("\\hline")
    lines.append("\\end{tabular}%")
    lines.append("}")
    lines.append("\\caption{Leave-one-block-out: изменение размерных профилей коалиций}")
    lines.append("\\label{tab:block_exclusion_sizes}")
    lines.append("\\end{table}")
    return "\n".join(lines) + "\n"


def _key_findings_tex(rows: Sequence[Mapping[str, Any]]) -> str:
    non_base = [row for row in rows if row.get("removed_block") is not None]
    if not non_base:
        return ""

    most_structural = max(non_base, key=lambda row: float(row.get("d_pair_piA_base", 0.0)))
    most_robust = min(non_base, key=lambda row: float(row.get("d_pair_piA_base", 0.0)))
    strongest_v_drop = min(non_base, key=lambda row: float(row.get("delta_VA_vs_base", 0.0)))
    strongest_fragment = max(non_base, key=lambda row: float(row.get("delta_n_piA_vs_base", 0.0)))

    lines: list[str] = []
    lines.append("\\paragraph{Интерпретация leave-one-block-out.}")
    lines.append("\\begin{itemize}")
    lines.append(
        f"\\item Наиболее структурообразующий блок (максимум $d_{{pair}}(\\pi_A^*,\\pi_{{A,base}}^*)$ при исключении): \\texttt{{{_latex_escape(most_structural['removed_block'])}}}."
    )
    lines.append(
        f"\\item Наиболее робастный блок (минимум структурного отклонения при исключении): \\texttt{{{_latex_escape(most_robust['removed_block'])}}}."
    )
    lines.append(
        f"\\item Наибольшее падение $V(\\pi_A^*)$ вызывает исключение блока \\texttt{{{_latex_escape(strongest_v_drop['removed_block'])}}} ("
        f"$\\Delta V_A={float(strongest_v_drop['delta_VA_vs_base']):.3f}$)."
    )
    lines.append(
        f"\\item Наибольшая фрагментация AD-финала наблюдается при исключении \\texttt{{{_latex_escape(strongest_fragment['removed_block'])}}} ("
        f"$\\Delta|\\pi_A^*|={int(strongest_fragment['delta_n_piA_vs_base'])}$)."
    )
    lines.append("\\item Если исключение блока почти не меняет метрики, блок для текущей выборки можно считать второстепенным; сильное отклонение указывает на структурообразующую роль блока.")
    lines.append("\\end{itemize}")
    return "\n".join(lines) + "\n"


def run_block_exclusion_experiment(
    *,
    dataset_path: str | None,
    out_dir: Path,
    metric: str,
    delta: float,
    gamma: float,
    max_steps: int,
    min_overlap: int,
    neutral_similarity: float,
    limit_companies: int | None = None,
) -> dict[str, Any]:
    if str(metric) != "weighted":
        raise ValueError("This experiment supports only metric='weighted'")

    snapshot = load_snapshot(dataset_path)
    meta = snapshot.get("meta", {}) if isinstance(snapshot.get("meta"), Mapping) else {}
    companies = snapshot.get("companies", []) if isinstance(snapshot.get("companies"), Sequence) else []
    companies = [dict(row) for row in companies if isinstance(row, Mapping)]
    if isinstance(limit_companies, int) and limit_companies > 0:
        companies = companies[: int(limit_companies)]
    names = [str(row.get("name", "")) for row in companies]

    features = build_company_features(companies)
    scenarios = build_block_exclusion_scenarios()

    rows: list[dict[str, Any]] = []
    scenario_records: list[dict[str, Any]] = []
    ad_partitions: list[list[list[int]]] = []
    es_partitions: list[list[list[int]]] = []

    for scenario in scenarios:
        scenario_id = str(scenario["scenario_id"])
        removed_block = scenario.get("removed_block")
        metric_weights = dict(scenario["metric_weights"])
        block_weights = dict(scenario["block_weights"])

        similarity_bundle = compute_similarity_bundle(
            features,
            weights=metric_weights,
            min_overlap=int(min_overlap),
            neutral_similarity=float(neutral_similarity),
        )
        S = matrix_from_bundle(similarity_bundle, metric, centered=False)
        A = matrix_from_bundle(similarity_bundle, metric, centered=True)

        drac = drac_clustering(S, delta=float(delta), gamma=float(gamma))
        pi0 = canonicalize_partition(drac.get("clusters", []) if isinstance(drac, Mapping) else [])
        if not pi0 and names:
            pi0 = [[i] for i in range(len(names))]

        trace_ad = run_brd("AD", pi0, A, names, max_steps=int(max_steps))
        trace_es = run_brd("ES", pi0, A, names, max_steps=int(max_steps))
        pi_ad = canonicalize_partition(trace_ad.get("final_partition", []) if isinstance(trace_ad.get("final_partition"), Sequence) else [])
        pi_es = canonicalize_partition(trace_es.get("final_partition", []) if isinstance(trace_es.get("final_partition"), Sequence) else [])

        ad_steps = trace_ad.get("steps", []) if isinstance(trace_ad.get("steps"), Sequence) else []

        row = {
            "scenario_id": scenario_id,
            "removed_block": removed_block,
            "block_weights": block_weights,
            "metric_weights": metric_weights,
            "n_pi0": len(pi0),
            "V_pi0": float(ad_steps[0].get("V", 0.0) if ad_steps and isinstance(ad_steps[0], Mapping) else 0.0),
            "sizes_pi0": _distribution(pi0),
            "largest_pi0": _largest_cluster_size(pi0),
            "T_AD": int(trace_ad.get("num_steps", 0) or 0),
            "term_AD": (trace_ad.get("termination") or {}).get("reason"),
            "n_piA": len(pi_ad),
            "V_piA": float(trace_ad.get("final_V", 0.0) or 0.0),
            "sizes_piA": _distribution(pi_ad),
            "largest_piA": _largest_cluster_size(pi_ad),
            "T_ES": int(trace_es.get("num_steps", 0) or 0),
            "term_ES": (trace_es.get("termination") or {}).get("reason"),
            "n_piE": len(pi_es),
            "V_piE": float(trace_es.get("final_V", 0.0) or 0.0),
            "sizes_piE": _distribution(pi_es),
            "largest_piE": _largest_cluster_size(pi_es),
            "d_pair_AE": float(d_pair(pi_ad, pi_es, len(names))),
            "d_pair_pi0_A": float(d_pair(pi0, pi_ad, len(names))),
            "d_pair_pi0_E": float(d_pair(pi0, pi_es, len(names))),
            "d_pair_piA_base": 0.0,
            "d_pair_piE_base": 0.0,
            "delta_VA_vs_base": 0.0,
            "delta_VE_vs_base": 0.0,
            "delta_n_piA_vs_base": 0,
            "delta_n_piE_vs_base": 0,
            "delta_largest_piA_vs_base": 0,
            "delta_largest_piE_vs_base": 0,
        }
        rows.append(row)

        scenario_records.append(
            {
                "scenario_id": scenario_id,
                "removed_block": removed_block,
                "pi0": pi0,
                "pi_star_ad": pi_ad,
                "pi_star_es": pi_es,
                "termination_ad": row["term_AD"],
                "termination_es": row["term_ES"],
            }
        )
        ad_partitions.append(pi_ad)
        es_partitions.append(pi_es)

    baseline = next((row for row in rows if row.get("scenario_id") == "baseline"), None)
    if baseline is None:
        raise RuntimeError("Baseline scenario missing")
    baseline_ad = ad_partitions[0]
    baseline_es = es_partitions[0]

    for idx, row in enumerate(rows):
        row["d_pair_piA_base"] = float(d_pair(ad_partitions[idx], baseline_ad, len(names)))
        row["d_pair_piE_base"] = float(d_pair(es_partitions[idx], baseline_es, len(names)))
        row["delta_VA_vs_base"] = float(row["V_piA"] - baseline["V_piA"])
        row["delta_VE_vs_base"] = float(row["V_piE"] - baseline["V_piE"])
        row["delta_n_piA_vs_base"] = int(row["n_piA"] - baseline["n_piA"])
        row["delta_n_piE_vs_base"] = int(row["n_piE"] - baseline["n_piE"])
        row["delta_largest_piA_vs_base"] = int(row["largest_piA"] - baseline["largest_piA"])
        row["delta_largest_piE_vs_base"] = int(row["largest_piE"] - baseline["largest_piE"])

    rows.sort(key=lambda r: ("" if r.get("removed_block") is None else str(r.get("removed_block"))))

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "block_exclusion_metrics.csv", rows)

    summary = {
        "timestamp_utc": _utc_now(),
        "snapshot": {
            "path": meta.get("path"),
            "generated_at": meta.get("generated_at"),
            "schema_version": meta.get("schema_version"),
            "selected_companies": len(names),
            "company_names": names,
        },
        "setup": {
            "metric": "weighted",
            "delta": float(delta),
            "gamma": float(gamma),
            "max_steps": int(max_steps),
            "min_overlap": int(min_overlap),
            "neutral_similarity": float(neutral_similarity),
            "design": "leave_one_block_out",
            "blocks": list(BLOCK_NAMES),
        },
        "rows": rows,
        "scenarios": scenario_records,
    }
    (out_dir / "block_exclusion_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    (out_dir / "block_exclusion_summary_table.tex").write_text(_summary_table_tex(rows), encoding="utf-8")
    (out_dir / "block_exclusion_size_profiles_table.tex").write_text(_size_profile_table_tex(rows), encoding="utf-8")
    (out_dir / "block_exclusion_key_findings.tex").write_text(_key_findings_tex(rows), encoding="utf-8")

    return summary


__all__ = [
    "build_block_exclusion_scenarios",
    "run_block_exclusion_experiment",
]
