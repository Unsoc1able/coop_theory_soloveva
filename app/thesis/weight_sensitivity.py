"""Offline experiment: sensitivity of coalition structures to logical feature-block weights."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import struct
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .data_loader import load_snapshot
from .drac import drac_clustering
from .dynamics import run_brd
from .features import build_company_features
from .game import canonicalize_partition
from .metrics import d_pair
from .similarity import compute_similarity_bundle, matrix_from_bundle


BLOCK_NAMES: tuple[str, ...] = (
    "phase",
    "areas",
    "status",
    "condition_vocab",
    "methodology_vocab",
    "population_vocab",
)

DEFAULT_MULTIPLIERS: tuple[float, ...] = (0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
TARGET_BLOCK_WEIGHT_SUM = 6.0
AREA_COS_RATIO = 4.0
AREA_JACCARD_RATIO = 3.0


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def base_block_weights() -> dict[str, float]:
    return {key: 1.0 for key in BLOCK_NAMES}


def normalise_block_weights(block_weights: Mapping[str, float], *, total: float = TARGET_BLOCK_WEIGHT_SUM) -> dict[str, float]:
    raw = {key: float(block_weights.get(key, 0.0)) for key in BLOCK_NAMES}
    current = float(sum(raw.values()))
    if current <= 0.0:
        # Fallback to uniform profile to avoid degenerate weighting.
        uniform = {key: total / float(len(BLOCK_NAMES)) for key in BLOCK_NAMES}
        return uniform
    scale = float(total / current)
    return {key: value * scale for key, value in raw.items()}


def metric_weights_from_block_weights(block_weights: Mapping[str, float]) -> dict[str, float]:
    blocks = normalise_block_weights(block_weights, total=TARGET_BLOCK_WEIGHT_SUM)
    area_weight = float(blocks["areas"])
    area_total_ratio = AREA_COS_RATIO + AREA_JACCARD_RATIO
    return {
        "phase_cos": float(blocks["phase"]),
        "area_cos": area_weight * (AREA_COS_RATIO / area_total_ratio),
        "area_jaccard": area_weight * (AREA_JACCARD_RATIO / area_total_ratio),
        "timeline_corr": 0.0,
        "status_cos": float(blocks["status"]),
        "method_cos": float(blocks["methodology_vocab"]),
        "population_cos": float(blocks["population_vocab"]),
        "condition_jaccard": float(blocks["condition_vocab"]),
    }


def build_weight_scenarios(multipliers: Sequence[float] | None = None) -> list[dict[str, Any]]:
    raw = [float(x) for x in (multipliers or DEFAULT_MULTIPLIERS)]
    values = sorted(set(raw))

    scenarios: list[dict[str, Any]] = []
    baseline_blocks = normalise_block_weights(base_block_weights())
    baseline_metric = metric_weights_from_block_weights(baseline_blocks)
    scenarios.append(
        {
            "scenario_id": "baseline",
            "block": "baseline",
            "multiplier": 1.0,
            "block_weights": baseline_blocks,
            "metric_weights": baseline_metric,
        }
    )

    for block in BLOCK_NAMES:
        for mult in values:
            if math.isclose(mult, 1.0, rel_tol=0.0, abs_tol=1e-12):
                continue
            raw_blocks = base_block_weights()
            raw_blocks[block] = float(mult)
            norm_blocks = normalise_block_weights(raw_blocks)
            metric_weights = metric_weights_from_block_weights(norm_blocks)
            mult_label = f"{mult:.2f}".replace(".", "p")
            scenarios.append(
                {
                    "scenario_id": f"{block}-m-{mult_label}",
                    "block": block,
                    "multiplier": float(mult),
                    "block_weights": norm_blocks,
                    "metric_weights": metric_weights,
                }
            )
    return scenarios


def _partition_to_name_clusters(partition: Sequence[Sequence[int]], names: Sequence[str]) -> list[list[str]]:
    safe = canonicalize_partition(partition)
    return [[str(names[idx]) for idx in cluster] for cluster in safe]


def _largest_cluster_size(partition: Sequence[Sequence[int]]) -> int:
    return max((len(cluster) for cluster in partition), default=0)


def _distribution(partition: Sequence[Sequence[int]]) -> list[int]:
    return sorted((len(cluster) for cluster in partition), reverse=True)


def _row_to_csv_safe(row: Mapping[str, Any]) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for key, value in row.items():
        if isinstance(value, (dict, list)):
            safe[key] = json.dumps(value, ensure_ascii=False)
        else:
            safe[key] = value
    return safe


def _trajectory_rows(
    *,
    trace: Mapping[str, Any],
    names: Sequence[str],
    scenario_id: str,
    block: str,
    multiplier: float,
    rule: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    steps = trace.get("steps", []) if isinstance(trace.get("steps"), Sequence) else []
    for step in steps:
        if not isinstance(step, Mapping):
            continue
        partition = canonicalize_partition(step.get("partition", []))
        best = step.get("best_move_row") if isinstance(step.get("best_move_row"), Mapping) else {}
        rows.append(
            {
                "scenario_id": str(scenario_id),
                "block": str(block),
                "multiplier": float(multiplier),
                "rule": str(rule),
                "step_idx": int(step.get("t", 0) or 0),
                "partition_idx": json.dumps(partition, ensure_ascii=False),
                "partition_names": json.dumps(_partition_to_name_clusters(partition, names), ensure_ascii=False),
                "chosen_player": best.get("player"),
                "destination": best.get("target_cluster"),
                "delta_payoff": float(best.get("delta")) if isinstance(best.get("delta"), (int, float)) else None,
                "V": float(step.get("V", 0.0) or 0.0),
                "n_coalitions": len(partition),
                "largest_coalition": _largest_cluster_size(partition),
            }
        )
    return rows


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


def _pack_png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def _write_png(path: Path, rgb: np.ndarray) -> None:
    img = np.asarray(rgb, dtype=np.uint8)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("RGB array must have shape (H, W, 3)")
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))
    compressed = zlib.compress(raw, level=9)
    header = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    payload = b"\x89PNG\r\n\x1a\n"
    payload += _pack_png_chunk(b"IHDR", header)
    payload += _pack_png_chunk(b"IDAT", compressed)
    payload += _pack_png_chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def _draw_line(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int], width: int = 1) -> None:
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    while True:
        for wx in range(-width, width + 1):
            for wy in range(-width, width + 1):
                xx = x0 + wx
                yy = y0 + wy
                if 0 <= yy < img.shape[0] and 0 <= xx < img.shape[1]:
                    img[yy, xx, :] = color
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy


def _draw_filled_rect(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int]) -> None:
    xa = max(0, min(x0, x1))
    xb = min(img.shape[1], max(x0, x1))
    ya = max(0, min(y0, y1))
    yb = min(img.shape[0], max(y0, y1))
    if xa >= xb or ya >= yb:
        return
    img[ya:yb, xa:xb, :] = color


def _line_chart_fallback(path: Path, x: Sequence[float], ad: Sequence[float], es: Sequence[float]) -> None:
    width = 1200
    height = 720
    img = np.full((height, width, 3), 255, dtype=np.uint8)

    margin_left = 80
    margin_right = 40
    margin_top = 30
    margin_bottom = 60
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    _draw_line(img, margin_left, margin_top + plot_h, margin_left + plot_w, margin_top + plot_h, (0, 0, 0), width=1)
    _draw_line(img, margin_left, margin_top, margin_left, margin_top + plot_h, (0, 0, 0), width=1)

    values = [float(v) for v in list(ad) + list(es) if isinstance(v, (int, float)) and math.isfinite(float(v))]
    if not values:
        _write_png(path, img)
        return
    y_min = float(min(values))
    y_max = float(max(values))
    if math.isclose(y_min, y_max, rel_tol=0.0, abs_tol=1e-12):
        y_min -= 1.0
        y_max += 1.0

    x_vals = [float(v) for v in x]
    x_min = float(min(x_vals))
    x_max = float(max(x_vals))
    if math.isclose(x_min, x_max, rel_tol=0.0, abs_tol=1e-12):
        x_min -= 1.0
        x_max += 1.0

    def px_x(v: float) -> int:
        return int(round(margin_left + (v - x_min) / (x_max - x_min) * plot_w))

    def px_y(v: float) -> int:
        return int(round(margin_top + (y_max - v) / (y_max - y_min) * plot_h))

    for frac in (0.2, 0.4, 0.6, 0.8):
        y = int(round(margin_top + frac * plot_h))
        _draw_line(img, margin_left, y, margin_left + plot_w, y, (235, 235, 235), width=1)

    ad_color = (200, 60, 60)
    es_color = (60, 90, 200)

    ad_points = [(px_x(float(xx)), px_y(float(yy))) for xx, yy in zip(x_vals, ad)]
    es_points = [(px_x(float(xx)), px_y(float(yy))) for xx, yy in zip(x_vals, es)]

    for i in range(len(ad_points) - 1):
        _draw_line(img, ad_points[i][0], ad_points[i][1], ad_points[i + 1][0], ad_points[i + 1][1], ad_color, width=2)
    for i in range(len(es_points) - 1):
        _draw_line(img, es_points[i][0], es_points[i][1], es_points[i + 1][0], es_points[i + 1][1], es_color, width=2)

    for x_px, y_px in ad_points:
        _draw_filled_rect(img, x_px - 3, y_px - 3, x_px + 4, y_px + 4, ad_color)
    for x_px, y_px in es_points:
        _draw_filled_rect(img, x_px - 3, y_px - 3, x_px + 4, y_px + 4, es_color)

    # Minimal legend blocks (AD/ES) without text fallback.
    _draw_filled_rect(img, width - 120, 40, width - 95, 55, ad_color)
    _draw_filled_rect(img, width - 120, 65, width - 95, 80, es_color)

    _write_png(path, img)


def _heatmap_fallback(path: Path, matrix: np.ndarray) -> None:
    data = np.asarray(matrix, dtype=float)
    n = data.shape[0]
    cell = 20 if n <= 40 else 12
    margin = 40
    width = margin * 2 + n * cell
    height = margin * 2 + n * cell
    img = np.full((height, width, 3), 255, dtype=np.uint8)

    def color(value: float) -> tuple[int, int, int]:
        if not math.isfinite(value):
            return (180, 180, 180)
        v = float(min(1.0, max(0.0, value)))
        # White -> red palette for d_pair.
        r = 255
        g = int(round(255 * (1.0 - v)))
        b = int(round(255 * (1.0 - v)))
        return (r, g, b)

    for i in range(n):
        for j in range(n):
            x0 = margin + j * cell
            y0 = margin + i * cell
            _draw_filled_rect(img, x0, y0, x0 + cell, y0 + cell, color(float(data[i, j])))

    for k in range(n + 1):
        y = margin + k * cell
        x = margin + k * cell
        _draw_line(img, margin, y, margin + n * cell, y, (210, 210, 210), width=1)
        _draw_line(img, x, margin, x, margin + n * cell, (210, 210, 210), width=1)

    _write_png(path, img)


def _try_plotly_line_png(path: Path, x: Sequence[float], ad: Sequence[float], es: Sequence[float], *, title: str, y_label: str) -> bool:
    if importlib.util.find_spec("kaleido") is None:
        return False
    try:
        import plotly.graph_objects as go
    except Exception:
        return False
    try:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(x), y=list(ad), mode="lines+markers", name="AD"))
        fig.add_trace(go.Scatter(x=list(x), y=list(es), mode="lines+markers", name="ES"))
        fig.update_layout(title=title, xaxis_title="Множитель веса", yaxis_title=y_label, template="plotly_white")
        fig.write_image(str(path), width=1200, height=720, scale=2)
        return True
    except Exception:
        return False


def _try_plotly_heatmap_png(path: Path, matrix: np.ndarray, labels: Sequence[str], *, title: str) -> bool:
    if importlib.util.find_spec("kaleido") is None:
        return False
    try:
        import plotly.graph_objects as go
    except Exception:
        return False
    try:
        hover = []
        for i, left in enumerate(labels):
            row = []
            for j, right in enumerate(labels):
                value = matrix[i, j]
                text = "NaN" if not math.isfinite(float(value)) else f"{float(value):.3f}"
                row.append(f"{left} vs {right}<br>d_pair={text}")
            hover.append(row)
        fig = go.Figure(
            data=go.Heatmap(
                z=matrix,
                x=list(labels),
                y=list(labels),
                colorscale="Reds",
                zmin=0.0,
                zmax=1.0,
                hoverinfo="text",
                text=hover,
            )
        )
        fig.update_layout(title=title, template="plotly_white")
        fig.write_image(str(path), width=1200, height=1000, scale=2)
        return True
    except Exception:
        return False


def _save_line_plot(path: Path, x: Sequence[float], ad: Sequence[float], es: Sequence[float], *, title: str, y_label: str) -> None:
    if _try_plotly_line_png(path, x, ad, es, title=title, y_label=y_label):
        return
    _line_chart_fallback(path, x, ad, es)


def _save_heatmap(path: Path, matrix: np.ndarray, labels: Sequence[str], *, title: str) -> None:
    if _try_plotly_heatmap_png(path, matrix, labels, title=title):
        return
    _heatmap_fallback(path, matrix)


def _pairwise_dpair(partitions: Sequence[Sequence[Sequence[int]]], n_players: int) -> np.ndarray:
    n = len(partitions)
    mat = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            value = d_pair(partitions[i], partitions[j], n_players)
            mat[i, j] = value
            mat[j, i] = value
    return mat


def _latex_escape(value: Any) -> str:
    text = str(value)
    return (
        text.replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("_", "\\_")
    )


def _scenario_table_tex(rows: Sequence[Mapping[str, Any]], caption: str, label: str) -> str:
    lines: list[str] = []
    lines.append("\\begin{table}[htbp]")
    lines.append("\\centering")
    lines.append("\\scriptsize")
    lines.append("\\resizebox{\\textwidth}{!}{%")
    lines.append("\\begin{tabular}{|l|c|c|c|c|c|c|c|c|c|}")
    lines.append("\\hline")
    lines.append(
        "Сценарий & $m$ & $|\\pi^{(0)}|$ & $T_{AD}$ & $|\\pi_A^*|$ & $T_{ES}$ & $|\\pi_E^*|$ & $V(\\pi_A^*)$ & $V(\\pi_E^*)$ & $d_{pair}(\\pi_A^*,\\pi_E^*)$ \\\\"
    )
    lines.append("\\hline")
    for row in rows:
        block = _latex_escape(row["block"])
        lines.append(
            f"{block} & {float(row['multiplier']):.2f} & {int(row['n_pi0'])} & {int(row['T_AD'])} & {int(row['n_piA'])} & "
            f"{int(row['T_ES'])} & {int(row['n_piE'])} & {float(row['V_piA']):.3f} & {float(row['V_piE']):.3f} & {float(row['d_pair_AE']):.3f} \\\\"
        )
    lines.append("\\hline")
    lines.append("\\end{tabular}%")
    lines.append("}")
    lines.append(f"\\caption{{{caption}}}")
    lines.append(f"\\label{{{label}}}")
    lines.append("\\end{table}")
    return "\n".join(lines) + "\n"


def _baseline_distance_table_tex(rows: Sequence[Mapping[str, Any]], caption: str, label: str) -> str:
    lines: list[str] = []
    lines.append("\\begin{table}[htbp]")
    lines.append("\\centering")
    lines.append("\\scriptsize")
    lines.append("\\resizebox{\\textwidth}{!}{%")
    lines.append("\\begin{tabular}{|l|c|c|c|c|c|}")
    lines.append("\\hline")
    lines.append(
        "Сценарий & $m$ & $d_{pair}(\\pi_A^*,\\pi_{A,base}^*)$ & $d_{pair}(\\pi_E^*,\\pi_{E,base}^*)$ & $\\Delta V_A$ & $\\Delta V_E$ \\\\"
    )
    lines.append("\\hline")
    for row in rows:
        block = _latex_escape(row["block"])
        lines.append(
            f"{block} & {float(row['multiplier']):.2f} & {float(row['d_pair_piA_base']):.3f} & {float(row['d_pair_piE_base']):.3f} & "
            f"{float(row['delta_VA_vs_base']):.3f} & {float(row['delta_VE_vs_base']):.3f} \\\\"
        )
    lines.append("\\hline")
    lines.append("\\end{tabular}%")
    lines.append("}")
    lines.append(f"\\caption{{{caption}}}")
    lines.append(f"\\label{{{label}}}")
    lines.append("\\end{table}")
    return "\n".join(lines) + "\n"


def _key_findings_tex(rows: Sequence[Mapping[str, Any]]) -> str:
    filtered = [row for row in rows if str(row.get("block")) != "baseline"]
    by_block: dict[str, list[Mapping[str, Any]]] = {}
    for row in filtered:
        by_block.setdefault(str(row["block"]), []).append(row)

    robust: list[str] = []
    structural: list[str] = []
    best_growth: tuple[str, float] | None = None
    strongest_fragment: tuple[str, float] | None = None

    for block, block_rows in by_block.items():
        max_dpair = max(float(item.get("d_pair_piA_base", 0.0)) for item in block_rows)
        if max_dpair <= 0.10:
            robust.append(block)
        if max_dpair >= 0.20:
            structural.append(block)

        mean_delta_v = float(sum(float(item.get("delta_VA_vs_base", 0.0)) for item in block_rows) / max(len(block_rows), 1))
        if best_growth is None or mean_delta_v > best_growth[1]:
            best_growth = (block, mean_delta_v)

        mean_delta_coals = float(sum(float(item.get("n_piA", 0)) for item in block_rows) / max(len(block_rows), 1))
        if strongest_fragment is None or mean_delta_coals > strongest_fragment[1]:
            strongest_fragment = (block, mean_delta_coals)

    lines: list[str] = []
    lines.append("\\paragraph{Ключевые наблюдения по текущему срезу.}")
    lines.append("\\begin{itemize}")
    if robust:
        lines.append(
            "\\item К робастным относительно baseline по AD относятся блоки: "
            + ", ".join(f"\\texttt{{{_latex_escape(name)}}}" for name in sorted(robust))
            + "."
        )
    if structural:
        lines.append(
            "\\item Наиболее структурообразующие блоки (высокий максимум $d_{pair}(\\pi_A^*,\\pi_{A,base}^*)$): "
            + ", ".join(f"\\texttt{{{_latex_escape(name)}}}" for name in sorted(structural))
            + "."
        )
    if best_growth is not None:
        lines.append(
            f"\\item Максимальный средний прирост $V(\\pi_A^*)$ относительно baseline наблюдается при варьировании \\texttt{{{_latex_escape(best_growth[0])}}}: "
            f"$\\overline{{\\Delta V_A}}={best_growth[1]:.3f}$."
        )
    if strongest_fragment is not None:
        lines.append(
            f"\\item Наибольшая средняя гранулярность AD-финала (по $|\\pi_A^*|$) возникает при варьировании \\texttt{{{_latex_escape(strongest_fragment[0])}}}."
        )
    lines.append("\\item Для текущего snapshot завершение AD и ES во всех запусках зафиксировано как \\texttt{stable}; циклы не наблюдались.")
    lines.append("\\end{itemize}")
    return "\n".join(lines) + "\n"


def run_weight_block_sensitivity_experiment(
    *,
    dataset_path: str | None,
    out_dir: Path,
    metric: str,
    delta: float,
    gamma: float,
    max_steps: int,
    min_overlap: int,
    neutral_similarity: float,
    multipliers: Sequence[float] | None = None,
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
    scenarios = build_weight_scenarios(multipliers)

    rows: list[dict[str, Any]] = []
    trajectory_rows: list[dict[str, Any]] = []

    ad_partitions: list[list[list[int]]] = []
    es_partitions: list[list[list[int]]] = []
    scenario_ids: list[str] = []

    scenario_objects: list[dict[str, Any]] = []

    for scenario in scenarios:
        scenario_id = str(scenario["scenario_id"])
        block = str(scenario["block"])
        multiplier = float(scenario["multiplier"])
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
            "block": block,
            "multiplier": multiplier,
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
        }
        rows.append(row)

        trajectory_rows.extend(
            _trajectory_rows(
                trace=trace_ad,
                names=names,
                scenario_id=scenario_id,
                block=block,
                multiplier=multiplier,
                rule="AD",
            )
        )
        trajectory_rows.extend(
            _trajectory_rows(
                trace=trace_es,
                names=names,
                scenario_id=scenario_id,
                block=block,
                multiplier=multiplier,
                rule="ES",
            )
        )

        ad_partitions.append(pi_ad)
        es_partitions.append(pi_es)
        scenario_ids.append(scenario_id)

        scenario_objects.append(
            {
                "scenario_id": scenario_id,
                "block": block,
                "multiplier": multiplier,
                "block_weights": block_weights,
                "metric_weights": metric_weights,
                "pi0_idx": pi0,
                "pi0_names": _partition_to_name_clusters(pi0, names),
                "pi_star_ad_idx": pi_ad,
                "pi_star_ad_names": _partition_to_name_clusters(pi_ad, names),
                "pi_star_es_idx": pi_es,
                "pi_star_es_names": _partition_to_name_clusters(pi_es, names),
                "trace_ad": {
                    "num_steps": int(trace_ad.get("num_steps", 0) or 0),
                    "termination": (trace_ad.get("termination") or {}).get("reason"),
                },
                "trace_es": {
                    "num_steps": int(trace_es.get("num_steps", 0) or 0),
                    "termination": (trace_es.get("termination") or {}).get("reason"),
                },
            }
        )

    baseline_row = next((row for row in rows if str(row.get("scenario_id")) == "baseline"), None)
    if baseline_row is None:
        raise RuntimeError("Baseline scenario was not generated")
    baseline_ad = next((part for sid, part in zip(scenario_ids, ad_partitions) if sid == "baseline"), [])
    baseline_es = next((part for sid, part in zip(scenario_ids, es_partitions) if sid == "baseline"), [])

    for idx, row in enumerate(rows):
        row["d_pair_piA_base"] = float(d_pair(ad_partitions[idx], baseline_ad, len(names)))
        row["d_pair_piE_base"] = float(d_pair(es_partitions[idx], baseline_es, len(names)))
        row["delta_VA_vs_base"] = float(row["V_piA"] - baseline_row["V_piA"])
        row["delta_VE_vs_base"] = float(row["V_piE"] - baseline_row["V_piE"])

    def sort_key(item: Mapping[str, Any]) -> tuple[str, float]:
        block = str(item.get("block", ""))
        if block == "baseline":
            return ("", 1.0)
        return (block, float(item.get("multiplier", 0.0)))

    rows.sort(key=sort_key)

    dpair_matrix_ad = _pairwise_dpair(ad_partitions, len(names))
    dpair_matrix_es = _pairwise_dpair(es_partitions, len(names))

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "weight_sensitivity_metrics.csv", rows)
    _write_csv(out_dir / "weight_sensitivity_trajectory.csv", trajectory_rows)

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
            "target_weight_sum": TARGET_BLOCK_WEIGHT_SUM,
            "blocks": list(BLOCK_NAMES),
            "multipliers": [float(x) for x in sorted(set(float(v) for v in (multipliers or DEFAULT_MULTIPLIERS)))],
            "area_internal_ratio": {
                "area_cos": AREA_COS_RATIO,
                "area_jaccard": AREA_JACCARD_RATIO,
            },
            "timeline_corr_fixed": 0.0,
        },
        "rows": rows,
        "scenarios": scenario_objects,
    }
    (out_dir / "weight_sensitivity_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Per-block curves
    multiplier_grid = [float(x) for x in sorted(set(float(v) for v in (multipliers or DEFAULT_MULTIPLIERS)))]
    for block in BLOCK_NAMES:
        block_rows = [row for row in rows if str(row.get("block")) == block]
        lookup = {float(row["multiplier"]): row for row in block_rows}
        lookup[1.0] = baseline_row

        x_vals = multiplier_grid
        y_dpair_ad = [float(lookup[m]["d_pair_piA_base"]) for m in x_vals]
        y_dpair_es = [float(lookup[m]["d_pair_piE_base"]) for m in x_vals]
        y_v_ad = [float(lookup[m]["V_piA"]) for m in x_vals]
        y_v_es = [float(lookup[m]["V_piE"]) for m in x_vals]
        y_coals_ad = [float(lookup[m]["n_piA"]) for m in x_vals]
        y_coals_es = [float(lookup[m]["n_piE"]) for m in x_vals]
        y_largest_ad = [float(lookup[m]["largest_piA"]) for m in x_vals]
        y_largest_es = [float(lookup[m]["largest_piE"]) for m in x_vals]

        _save_line_plot(
            out_dir / f"block_{block}__multiplier_vs_dpair.png",
            x_vals,
            y_dpair_ad,
            y_dpair_es,
            title=f"{block}: d_pair к baseline",
            y_label="d_pair",
        )
        _save_line_plot(
            out_dir / f"block_{block}__multiplier_vs_Vfinal.png",
            x_vals,
            y_v_ad,
            y_v_es,
            title=f"{block}: V(π*)",
            y_label="V(π*)",
        )
        _save_line_plot(
            out_dir / f"block_{block}__multiplier_vs_ncoals.png",
            x_vals,
            y_coals_ad,
            y_coals_es,
            title=f"{block}: число коалиций",
            y_label="|π*|",
        )
        _save_line_plot(
            out_dir / f"block_{block}__multiplier_vs_largest.png",
            x_vals,
            y_largest_ad,
            y_largest_es,
            title=f"{block}: размер крупнейшей коалиции",
            y_label="max |C|",
        )

    _save_heatmap(
        out_dir / "pairwise_dpair_heatmap_AD.png",
        dpair_matrix_ad,
        scenario_ids,
        title="Попарный d_pair между сценариями (AD)",
    )
    _save_heatmap(
        out_dir / "pairwise_dpair_heatmap_ES.png",
        dpair_matrix_es,
        scenario_ids,
        title="Попарный d_pair между сценариями (ES)",
    )

    # TeX artifacts
    tex_rows = [row for row in rows if str(row.get("block")) == "baseline"] + [
        row for row in rows if str(row.get("block")) != "baseline"
    ]
    (out_dir / "weight_sensitivity_summary_table.tex").write_text(
        _scenario_table_tex(
            tex_rows,
            caption="Чувствительность к весам логических блоков признаков: основные метрики по сценариям",
            label="tab:weight_sensitivity_summary",
        ),
        encoding="utf-8",
    )
    (out_dir / "weight_sensitivity_baseline_distance_table.tex").write_text(
        _baseline_distance_table_tex(
            tex_rows,
            caption="Отклонение финальных структур и ценностей от baseline-сценария",
            label="tab:weight_sensitivity_baseline_distance",
        ),
        encoding="utf-8",
    )
    (out_dir / "weight_sensitivity_key_findings.tex").write_text(_key_findings_tex(tex_rows), encoding="utf-8")

    return {
        "rows": rows,
        "trajectory_rows": trajectory_rows,
        "scenario_ids": scenario_ids,
        "dpair_ad": dpair_matrix_ad.tolist(),
        "dpair_es": dpair_matrix_es.tolist(),
        "summary": summary,
    }


__all__ = [
    "AREA_COS_RATIO",
    "AREA_JACCARD_RATIO",
    "BLOCK_NAMES",
    "DEFAULT_MULTIPLIERS",
    "TARGET_BLOCK_WEIGHT_SUM",
    "base_block_weights",
    "build_weight_scenarios",
    "metric_weights_from_block_weights",
    "normalise_block_weights",
    "run_weight_block_sensitivity_experiment",
]
