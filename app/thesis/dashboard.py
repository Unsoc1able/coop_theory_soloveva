"""Single-page Plotly Dash UI for the thesis clustering and coalition dynamics workflow."""

from __future__ import annotations

import hashlib
import json
import math
import traceback
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

import numpy as np
import plotly.graph_objects as go
from dash import Input, Output, State, callback_context, dcc, html, dash_table
from dash.exceptions import PreventUpdate

from .data_loader import load_snapshot
from .drac import drac_clustering
from .dynamics import run_brd
from .features import aggregate_counts, build_company_features, companies_table_rows, flatten_studies_for_company
from .game import evaluate_partition_state
from .metrics import compare_rule_results, serialise_matrix_for_table
from .scenario_store import build_scenario_id, delete_scenario, load_scenarios, save_scenario
from .similarity import compute_similarity_bundle, matrix_from_bundle
from .structure_analysis import (
    borderline_candidates,
    build_structure_id,
    coalition_drilldown,
    compare_structures,
    company_change_scores,
    dpair_interpretation,
    pair_disagreement_tables,
    pairwise_dpair_matrix,
    parse_structure_id,
    structure_card_metrics,
)
from .types import RESEARCH_AREAS


METRIC_OPTIONS = [
    ("Weighted aggregate", "weighted"),
    ("Cosine (phase profile)", "phase_cos"),
    ("Cosine (research area vector)", "area_cos"),
    ("Jaccard (research areas)", "area_jaccard"),
    ("Jaccard (conditions)", "condition_jaccard"),
    ("Timeline correlation", "timeline_corr"),
    ("Status-profile similarity", "status_cos"),
    ("Cosine (methodology profile)", "method_cos"),
    ("Cosine (population profile)", "population_cos"),
]

DEFAULT_WEIGHTS = {
    "phase_cos": 0.18,
    "area_cos": 0.24,
    "area_jaccard": 0.18,
    "timeline_corr": 0.10,
    "status_cos": 0.10,
    "method_cos": 0.12,
    "population_cos": 0.08,
    "condition_jaccard": 0.00,
}

STRUCTURE_KIND_OPTIONS = [
    ("π^(0)", "pi0"),
    ("π*_AD", "pi_star_ad"),
    ("π*_ES", "pi_star_es"),
]


def _patch_plotly_pandas_guard() -> None:
    """Harden Plotly validators against partially initialized pandas imports."""
    try:
        from _plotly_utils import basevalidators as bv
    except Exception:
        return
    pd_module = getattr(bv, "pd", None)
    if pd_module is not None and not hasattr(pd_module, "Series"):
        setattr(bv, "pd", None)


_patch_plotly_pandas_guard()


def _empty_figure(title: str) -> Any:
    fig = go.Figure()
    fig.update_layout(template="plotly_white", title=title, height=380, margin=dict(l=20, r=20, t=60, b=40))
    fig.add_annotation(text="Нет данных", x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def _empty_heatmap(title: str) -> Any:
    fig = go.Figure(data=go.Heatmap(z=[[0.0]], showscale=False, colorscale="Greys"))
    fig.update_layout(template="plotly_white", title=title, height=420, margin=dict(l=20, r=20, t=60, b=40))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def _build_slider(id_: str, label: str, min_: float, max_: float, step: float, value: float) -> html.Div:
    return html.Div(
        [
            html.Div(label, className="slider-label"),
            dcc.Slider(id=id_, min=min_, max=max_, step=step, value=value, tooltip={"placement": "bottom", "always_visible": True}),
        ],
        className="slider-card",
    )


def _table(columns: Sequence[dict[str, str]], data: Sequence[Mapping[str, Any]], *, page_size: int = 10, sort_action: str = "native") -> dash_table.DataTable:
    safe_rows: list[dict[str, Any]] = []
    for row in data if isinstance(data, Sequence) else []:
        if not isinstance(row, Mapping):
            continue
        safe_row: dict[str, Any] = {}
        for key, value in row.items():
            safe_value = value
            if isinstance(value, np.generic):
                safe_value = value.item()
            if isinstance(safe_value, float) and not math.isfinite(safe_value):
                safe_value = None
            elif isinstance(safe_value, Mapping):
                safe_value = json.dumps(safe_value, ensure_ascii=False)
            elif isinstance(safe_value, Sequence) and not isinstance(safe_value, (str, bytes)):
                safe_value = ", ".join(str(v) for v in safe_value)
            safe_row[str(key)] = safe_value
        safe_rows.append(safe_row)
    return dash_table.DataTable(
        columns=list(columns),
        data=safe_rows,
        page_size=page_size,
        sort_action=sort_action,
        filter_action="native",
        style_table={"overflowX": "auto"},
        style_cell={"textAlign": "left", "padding": "6px", "fontSize": 12, "maxWidth": 360, "whiteSpace": "normal"},
        style_header={"fontWeight": "600", "backgroundColor": "#f8fafc"},
    )


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _company_universe_signature(names: Sequence[str]) -> str:
    canon = "\n".join(sorted(str(name) for name in names))
    return hashlib.sha1(canon.encode("utf-8")).hexdigest()


def _compact_scenario_companies(companies: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    compact: list[dict[str, Any]] = []
    for company in companies:
        if not isinstance(company, Mapping):
            continue
        row = dict(company)
        if "studies" in row:
            row["studies_count"] = len(row.get("studies") or [])
            row.pop("studies", None)
        compact.append(row)
    return compact


def _structure_kind_label(kind: str) -> str:
    mapping = {value: label for label, value in STRUCTURE_KIND_OPTIONS}
    return mapping.get(str(kind), str(kind))


def _structure_option_sort_key(value: str) -> tuple[str, int]:
    scenario_id, kind = parse_structure_id(value)
    kind_order = {"pi0": 0, "pi_star_ad": 1, "pi_star_es": 2}
    return (str(scenario_id or ""), kind_order.get(str(kind), 99))


def _scenario_record_label(scenario: Mapping[str, Any]) -> str:
    sid = str(scenario.get("id", ""))
    name = str(scenario.get("name", sid))
    return f"{name} [{sid}]"


def _scenario_structures_payload(scenarios: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for scenario in scenarios:
        if not isinstance(scenario, Mapping):
            continue
        sid = str(scenario.get("id", "")).strip()
        if not sid:
            continue
        name = str(scenario.get("name", sid))
        structures = scenario.get("structures", {})
        artifacts = scenario.get("artifacts", {})
        company_names = artifacts.get("company_names", []) if isinstance(artifacts, Mapping) else []
        if not isinstance(company_names, Sequence):
            company_names = []
        for _, kind in STRUCTURE_KIND_OPTIONS:
            part = structures.get(kind) if isinstance(structures, Mapping) else None
            if not isinstance(part, Sequence):
                continue
            structure_id = build_structure_id(sid, kind)
            rows.append(
                {
                    "id": structure_id,
                    "label": f"{name} :: {_structure_kind_label(kind)}",
                    "scenario_id": sid,
                    "scenario_name": name,
                    "kind": kind,
                    "partition": [list(cluster) for cluster in part if isinstance(cluster, Sequence)],
                    "company_names": [str(x) for x in company_names],
                }
            )
    rows.sort(key=lambda row: _structure_option_sort_key(str(row.get("id", ""))))
    return rows


def _dpair_heatmap(matrix: Sequence[Sequence[float]], labels: Sequence[str], reasons: Sequence[Sequence[str]] | None = None) -> Any:
    if not matrix:
        return _empty_heatmap("Матрица d_pair")
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim != 2 or arr.size == 0:
        return _empty_heatmap("Матрица d_pair")
    n = arr.shape[0]
    text = np.empty_like(arr, dtype=object)
    custom = np.empty_like(arr, dtype=object)
    for i in range(n):
        for j in range(n):
            val = arr[i, j]
            if math.isfinite(float(val)):
                text[i, j] = f"{float(val):.3f}"
                custom[i, j] = ""
            else:
                text[i, j] = "NA"
                reason = ""
                if isinstance(reasons, Sequence) and i < len(reasons) and isinstance(reasons[i], Sequence) and j < len(reasons[i]):
                    reason = str(reasons[i][j] or "")
                custom[i, j] = reason or "different company universe"
    fig = go.Figure(
        data=go.Heatmap(
            z=np.where(np.isfinite(arr), arr, np.nan),
            x=list(labels),
            y=list(labels),
            zmin=0.0,
            zmax=1.0,
            colorscale="YlOrRd",
            text=text,
            customdata=custom,
            texttemplate="%{text}",
            hovertemplate="x=%{x}<br>y=%{y}<br>d_pair=%{z}<br>%{customdata}<extra></extra>",
        )
    )
    fig.update_layout(template="plotly_white", height=500, margin=dict(l=20, r=20, t=60, b=90), title="Попарная матрица d_pair")
    return fig


def _build_layout(initial_dataset: Mapping[str, Any], initial_scenarios: Mapping[str, Any]) -> html.Div:
    companies = initial_dataset.get("companies", []) if isinstance(initial_dataset, Mapping) else []
    company_options = [{"label": c.get("name", ""), "value": c.get("name", "")} for c in companies if isinstance(c, Mapping)]
    default_company_values = [opt["value"] for opt in company_options[:20]]

    return html.Div(
        [
            dcc.Store(id="thesis-dataset-store", data=initial_dataset),
            dcc.Store(id="thesis-analysis-store", data=None),
            dcc.Store(id="thesis-playback-store", data={"playing": False, "step": 0}),
            dcc.Store(id="thesis-scenarios-store", data=initial_scenarios),
            dcc.Store(id="thesis-scenario-ui-store", data={"kind_filter": "all"}),
            dcc.Interval(id="thesis-play-interval", interval=800, n_intervals=0, disabled=True),
            html.Header(
                [
                    html.H1("Диплом: кооперативно-игровая кластеризация клинических исследований"),
                    html.P(
                        "Локальный Dash-интерфейс: данные ClinicalTrials.gov -> матрицы сходства -> DRAC -> BRD (AD/ES).",
                        className="note",
                    ),
                ],
                className="app-header",
            ),
            html.Main(
                [
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Div("Компании", className="slider-label"),
                                    dcc.Dropdown(
                                        id="thesis-company-select",
                                        options=company_options,
                                        value=default_company_values,
                                        multi=True,
                                        placeholder="Выберите компании",
                                    ),
                                ],
                                className="slider-card flex-grow",
                            ),
                            html.Div(
                                [
                                    html.Div("Матрица для DRAC/игры", className="slider-label"),
                                    dcc.Dropdown(
                                        id="thesis-metric-select",
                                        options=[{"label": label, "value": value} for label, value in METRIC_OPTIONS],
                                        value="weighted",
                                        clearable=False,
                                    ),
                                ],
                                className="slider-card",
                            ),
                            html.Div(
                                [
                                    html.Div("Правило дележа", className="slider-label"),
                                    dcc.Dropdown(
                                        id="thesis-rule-select",
                                        options=[{"label": "Aumann-Dreze (AD)", "value": "AD"}, {"label": "Equal Surplus (ES)", "value": "ES"}],
                                        value="AD",
                                        clearable=False,
                                    ),
                                ],
                                className="slider-card",
                            ),
                            html.Div(
                                [
                                    html.Div("Лимит шагов BRD", className="slider-label"),
                                    dcc.Input(id="thesis-max-steps", type="number", min=1, step=1, value=120, className="nav-link"),
                                ],
                                className="slider-card",
                            ),
                        ],
                        className="controls-row",
                    ),
                    html.Div(
                        [
                            _build_slider("thesis-weight-phase", "Вес phase cosine", 0.0, 1.0, 0.01, DEFAULT_WEIGHTS["phase_cos"]),
                            _build_slider("thesis-weight-area-cos", "Вес area cosine", 0.0, 1.0, 0.01, DEFAULT_WEIGHTS["area_cos"]),
                            _build_slider("thesis-weight-area-jaccard", "Вес area jaccard", 0.0, 1.0, 0.01, DEFAULT_WEIGHTS["area_jaccard"]),
                            _build_slider("thesis-weight-status", "Вес status cosine", 0.0, 1.0, 0.01, DEFAULT_WEIGHTS["status_cos"]),
                            _build_slider("thesis-weight-method", "Вес methodology cosine", 0.0, 1.0, 0.01, DEFAULT_WEIGHTS["method_cos"]),
                            _build_slider("thesis-weight-population", "Вес population cosine", 0.0, 1.0, 0.01, DEFAULT_WEIGHTS["population_cos"]),
                            _build_slider("thesis-weight-timeline", "Вес timeline corr", 0.0, 1.0, 0.01, DEFAULT_WEIGHTS["timeline_corr"]),
                            _build_slider("thesis-weight-conditions", "Вес condition jaccard", 0.0, 1.0, 0.01, DEFAULT_WEIGHTS["condition_jaccard"]),
                            _build_slider("thesis-drac-delta", "DRAC δ", 0.05, 1.2, 0.01, 0.75),
                            _build_slider("thesis-drac-gamma", "DRAC γ", 0.05, 1.2, 0.01, 0.85),
                            _build_slider("thesis-timeline-min-overlap", "Timeline min overlap", 2, 20, 1, 3),
                            _build_slider("thesis-timeline-neutral", "Timeline neutral similarity", 0.0, 1.0, 0.01, 0.5),
                        ],
                        className="controls-grid",
                        style={"marginTop": "12px"},
                    ),
                    html.Div(id="thesis-status-banner", className="note", style={"marginTop": "8px"}),
                    dcc.Tabs(
                        id="thesis-tabs",
                        value="data",
                        className="coop-tabs",
                        children=[
                            dcc.Tab(
                                label="Данные",
                                value="data",
                                children=[
                                    html.Div(
                                        [
                                            html.Div(id="thesis-dataset-meta", className="note"),
                                            html.Div(id="thesis-company-table-wrap", style={"marginTop": "10px"}),
                                            html.Div(
                                                [
                                                    dcc.Graph(id="thesis-phase-dist"),
                                                    dcc.Graph(id="thesis-status-dist"),
                                                    dcc.Graph(id="thesis-area-dist"),
                                                    dcc.Graph(id="thesis-studytype-dist"),
                                                    dcc.Graph(id="thesis-age-dist"),
                                                    dcc.Graph(id="thesis-interventiontype-dist"),
                                                    dcc.Graph(id="thesis-observationalmodel-dist"),
                                                    dcc.Graph(id="thesis-primarypurpose-dist"),
                                                ],
                                                className="section-grid",
                                            ),
                                            html.H3("Исследования выбранной компании", style={"marginTop": "12px"}),
                                            html.Div(
                                                [
                                                    dcc.Dropdown(id="thesis-company-preview-select", options=company_options, value=default_company_values[0] if default_company_values else None, clearable=False),
                                                    html.Div(id="thesis-studies-table-wrap", style={"marginTop": "10px"}),
                                                ],
                                                className="section-card",
                                                style={"marginTop": "8px"},
                                            ),
                                        ],
                                        className="section-card",
                                    )
                                ],
                            ),
                            dcc.Tab(
                                label="Матрицы сходства",
                                value="similarity",
                                children=[
                                    html.Div(
                                        [
                                            html.Div(id="thesis-sim-summary", className="note"),
                                            html.Div(
                                                [
                                                    dcc.Graph(id="thesis-sim-heatmap"),
                                                    dcc.Graph(id="thesis-a-heatmap"),
                                                ],
                                                className="section-grid",
                                            ),
                                            dcc.Graph(id="thesis-mds-scatter"),
                                            html.Details(
                                                [
                                                    html.Summary("Показать таблицу матрицы A"),
                                                    html.Div(id="thesis-a-table-wrap", style={"marginTop": "8px"}),
                                                ],
                                                style={"marginTop": "12px"},
                                            ),
                                        ],
                                        className="section-card",
                                    )
                                ],
                            ),
                            dcc.Tab(
                                label="DRAC",
                                value="drac",
                                children=[
                                    html.Div(
                                        [
                                            html.Div(id="thesis-drac-summary", className="note"),
                                            dcc.Graph(id="thesis-drac-scatter"),
                                            html.Div(className="section-grid", children=[html.Div(id="thesis-eta-table-wrap"), html.Div(id="thesis-drac-trace-table-wrap")]),
                                            html.Div(id="thesis-drac-cluster-list", className="note", style={"marginTop": "12px"}),
                                        ],
                                        className="section-card",
                                    )
                                ],
                            ),
                            dcc.Tab(
                                label="Динамика AD/ES",
                                value="dynamics",
                                children=[
                                    html.Div(
                                        [
                                            html.Div(
                                                [
                                                    html.Button("Run / Reset Playback", id="thesis-run-reset-btn", className="nav-link", n_clicks=0),
                                                    html.Button("Play", id="thesis-play-btn", className="nav-link", n_clicks=0),
                                                    html.Button("Pause", id="thesis-pause-btn", className="nav-link", n_clicks=0),
                                                    html.Button("Step -", id="thesis-step-prev-btn", className="nav-link", n_clicks=0),
                                                    html.Button("Step +", id="thesis-step-next-btn", className="nav-link", n_clicks=0),
                                                    html.Div(
                                                        [
                                                            html.Span("Autoplay, ms", className="slider-label"),
                                                            dcc.Input(id="thesis-autoplay-ms", type="number", min=100, step=100, value=800, className="nav-link"),
                                                        ],
                                                        className="flex-row",
                                                    ),
                                                ],
                                                className="controls-row",
                                            ),
                                            dcc.Slider(id="thesis-step-slider", min=0, max=0, step=1, value=0, marks={0: "0"}, tooltip={"placement": "bottom", "always_visible": True}),
                                            html.Div(id="thesis-dyn-summary", className="note", style={"marginTop": "8px"}),
                                            dcc.Graph(id="thesis-dyn-scatter"),
                                            html.Div(className="section-grid", children=[dcc.Graph(id="thesis-V-trace"), dcc.Graph(id="thesis-rho-trace")]),
                                            html.H3("Текущие выплаты и коалиции", style={"marginTop": "12px"}),
                                            html.Div(className="section-grid", children=[html.Div(id="thesis-payoffs-table-wrap"), html.Div(id="thesis-coalitions-table-wrap")]),
                                            html.H3("Кандидаты ходов M(π)", style={"marginTop": "12px"}),
                                            html.Div(className="section-grid", children=[html.Div(id="thesis-topk-table-wrap"), html.Div(id="thesis-formula-block")]),
                                            html.Div(id="thesis-candidates-table-wrap", style={"marginTop": "10px"}),
                                        ],
                                        className="section-card",
                                    )
                                ],
                            ),
                            dcc.Tab(
                                label="Сравнение правил",
                                value="compare",
                                children=[
                                    html.Div(
                                        [
                                            html.Div(id="thesis-compare-summary", className="note"),
                                            html.Div(id="thesis-compare-table-wrap", style={"marginTop": "10px"}),
                                            html.Div(className="section-grid", children=[dcc.Graph(id="thesis-compare-sizes"), dcc.Graph(id="thesis-compare-V")]),
                                        ],
                                        className="section-card",
                                    )
                                ],
                            ),
                            dcc.Tab(
                                label="Сценарии",
                                value="scenarios",
                                children=[
                                    html.Div(
                                        [
                                            html.Div(
                                                [
                                                    html.Div(
                                                        [
                                                            html.Div("Название сценария", className="slider-label"),
                                                            dcc.Input(id="thesis-scenario-name-input", type="text", value="", className="nav-link", debounce=True),
                                                        ],
                                                        className="slider-card",
                                                    ),
                                                    html.Button("Save Scenario", id="thesis-scenario-save-btn", className="nav-link", n_clicks=0),
                                                    html.Div(
                                                        [
                                                            html.Div("Удалить сценарий", className="slider-label"),
                                                            dcc.Dropdown(id="thesis-scenario-delete-select", options=[], value=None, clearable=False),
                                                        ],
                                                        className="slider-card",
                                                    ),
                                                    html.Button("Delete", id="thesis-scenario-delete-btn", className="nav-link", n_clicks=0),
                                                    dcc.ConfirmDialog(id="thesis-scenario-delete-confirm", message="Удалить выбранный сценарий?"),
                                                ],
                                                className="controls-row",
                                            ),
                                            html.Div(id="thesis-scenario-status", className="note", style={"marginTop": "8px"}),
                                            html.H3("Реестр сценариев", style={"marginTop": "12px"}),
                                            html.Div(id="thesis-scenarios-table-wrap"),
                                            html.H3("Структурное сравнение d_pair", style={"marginTop": "12px"}),
                                            html.Div(
                                                [
                                                    html.Div(
                                                        [
                                                            html.Div("Фильтр структур", className="slider-label"),
                                                            dcc.Dropdown(
                                                                id="thesis-structure-kind-filter",
                                                                options=[
                                                                    {"label": "Все", "value": "all"},
                                                                    *[
                                                                        {"label": label, "value": value}
                                                                        for label, value in STRUCTURE_KIND_OPTIONS
                                                                    ],
                                                                ],
                                                                value="all",
                                                                clearable=False,
                                                            ),
                                                        ],
                                                        className="slider-card",
                                                    ),
                                                    html.Div(
                                                        [
                                                            html.Div("Структура A", className="slider-label"),
                                                            dcc.Dropdown(id="thesis-structure-a-select", options=[], value=None, clearable=False),
                                                        ],
                                                        className="slider-card",
                                                    ),
                                                    html.Div(
                                                        [
                                                            html.Div("Структура B", className="slider-label"),
                                                            dcc.Dropdown(id="thesis-structure-b-select", options=[], value=None, clearable=False),
                                                        ],
                                                        className="slider-card",
                                                    ),
                                                ],
                                                className="controls-row",
                                            ),
                                            html.Div(id="thesis-dpair-summary", className="note", style={"marginTop": "10px"}),
                                            dcc.Graph(id="thesis-dpair-matrix"),
                                            html.Div(
                                                className="section-grid",
                                                children=[
                                                    html.Div(
                                                        [
                                                            html.H4("Наиболее изменившиеся компании"),
                                                            html.Div(id="thesis-dpair-company-changes-wrap"),
                                                        ],
                                                        className="section-card",
                                                    ),
                                                    html.Div(
                                                        [
                                                            html.H4("Пары: together -> apart"),
                                                            html.Div(id="thesis-dpair-together-apart-wrap"),
                                                        ],
                                                        className="section-card",
                                                    ),
                                                    html.Div(
                                                        [
                                                            html.H4("Пары: apart -> together"),
                                                            html.Div(id="thesis-dpair-apart-together-wrap"),
                                                        ],
                                                        className="section-card",
                                                    ),
                                                ],
                                            ),
                                        ],
                                        className="section-card",
                                    )
                                ],
                            ),
                            dcc.Tab(
                                label="Структурный анализ",
                                value="structure-analysis",
                                children=[
                                    html.Div(
                                        [
                                            html.Div(
                                                [
                                                    html.Div(
                                                        [
                                                            html.Div("Сценарий", className="slider-label"),
                                                            dcc.Dropdown(id="thesis-struct-scenario-select", options=[], value="__current__", clearable=False),
                                                        ],
                                                        className="slider-card",
                                                    ),
                                                    html.Div(
                                                        [
                                                            html.Div("Структура", className="slider-label"),
                                                            dcc.Dropdown(
                                                                id="thesis-struct-base-structure-select",
                                                                options=[{"label": label, "value": value} for label, value in STRUCTURE_KIND_OPTIONS],
                                                                value="pi0",
                                                                clearable=False,
                                                            ),
                                                        ],
                                                        className="slider-card",
                                                    ),
                                                    html.Div(
                                                        [
                                                            html.Div("Коалиция", className="slider-label"),
                                                            dcc.Dropdown(id="thesis-drill-cluster-select", options=[], value=None, clearable=False),
                                                        ],
                                                        className="slider-card",
                                                    ),
                                                ],
                                                className="controls-row",
                                            ),
                                            html.Div(id="thesis-struct-summary", className="note", style={"marginTop": "8px"}),
                                            html.Div(id="thesis-structure-cards-wrap", style={"marginTop": "10px"}),
                                            html.Div(className="section-grid", children=[dcc.Graph(id="thesis-structure-size-fig"), dcc.Graph(id="thesis-structure-v-fig")]),
                                            html.H3("Коалиционный drill-down", style={"marginTop": "12px"}),
                                            html.Div(id="thesis-drill-summary", className="note"),
                                            html.Div(
                                                className="section-grid",
                                                children=[
                                                    html.Div([html.H4("Состав и вклады"), html.Div(id="thesis-drill-members-wrap")], className="section-card"),
                                                    html.Div([html.H4("Внутренние связи A"), html.Div(id="thesis-drill-internal-wrap")], className="section-card"),
                                                    html.Div([html.H4("Внешние связи A"), html.Div(id="thesis-drill-external-wrap")], className="section-card"),
                                                    html.Div([html.H4("Пограничные (AD)"), html.Div(id="thesis-drill-borderline-ad-wrap")], className="section-card"),
                                                    html.Div([html.H4("Пограничные (ES)"), html.Div(id="thesis-drill-borderline-es-wrap")], className="section-card"),
                                                ],
                                            ),
                                        ],
                                        className="section-card",
                                    )
                                ],
                            ),
                        ],
                    ),
                ],
                className="app-main",
            ),
        ],
        className="app",
    )


def _subset_companies(dataset: Mapping[str, Any], selected_names: Sequence[str] | None) -> list[dict[str, Any]]:
    companies = dataset.get("companies", []) if isinstance(dataset, Mapping) else []
    if not isinstance(companies, Sequence):
        return []
    valid = [dict(c) for c in companies if isinstance(c, Mapping)]
    if not selected_names:
        return valid
    selected = {str(name) for name in selected_names}
    subset = [c for c in valid if str(c.get("name", "")) in selected]
    return subset or valid


def _compact_trace(trace: Mapping[str, Any]) -> dict[str, Any]:
    steps_in = trace.get("steps", [])
    compact_steps: list[dict[str, Any]] = []
    for step in steps_in if isinstance(steps_in, Sequence) else []:
        if not isinstance(step, Mapping):
            continue
        best = step.get("best_move_row") if isinstance(step.get("best_move_row"), Mapping) else None
        compact_steps.append(
            {
                "t": int(step.get("t", len(compact_steps))),
                "partition": step.get("partition", []),
                "V": float(step.get("V", 0.0) or 0.0),
                "rho": float(step.get("rho", 0.0) or 0.0),
                "profitable_players": list(step.get("profitable_players", [])),
                "num_candidates": len(step.get("candidates", [])) if isinstance(step.get("candidates"), Sequence) else 0,
                "num_profitable_candidates": sum(1 for c in step.get("candidates", []) if isinstance(c, Mapping) and c.get("profitable")) if isinstance(step.get("candidates"), Sequence) else 0,
                "best_move_row": {
                    "player": best.get("player"),
                    "target_cluster": best.get("target_cluster"),
                    "target_kind": best.get("target_kind"),
                    "delta": float(best.get("delta", 0.0) or 0.0),
                    "u_before": float(best.get("u_before", 0.0) or 0.0),
                    "u_after": float(best.get("u_after", 0.0) or 0.0),
                    "formula_terms": best.get("formula_terms"),
                }
                if best is not None
                else None,
            }
        )
    return {
        "rule": trace.get("rule"),
        "steps": compact_steps,
        "termination": trace.get("termination", {}),
        "final_partition": trace.get("final_partition", []),
        "final_V": trace.get("final_V"),
        "num_steps": trace.get("num_steps", 0),
        "visited_states": trace.get("visited_states", 0),
    }


def _compute_analysis_payload(
    dataset: Mapping[str, Any],
    selected_names: Sequence[str] | None,
    metric: str,
    weights: Mapping[str, float],
    min_overlap: int,
    neutral_similarity: float,
    delta: float,
    gamma: float,
    max_steps: int,
) -> dict[str, Any]:
    companies = _subset_companies(dataset, selected_names)
    names = [str(c.get("name", "")) for c in companies]
    warnings: list[str] = []
    if not companies:
        return {
            "warnings": ["Нет доступных компаний в snapshot"],
            "companies": [],
            "company_rows": [],
            "similarity": {},
            "drac": {},
            "initial_partition": [],
            "traces": {"AD": None, "ES": None},
            "compare": None,
            "analysis_config": {},
        }

    if not any((c.get("research_area_counts") or {}) for c in companies):
        warnings.append("В snapshot нет расширенных research_area_counts — графики/метрики по областям могут быть пустыми. Обновите выгрузку данных.")
    if not any((c.get("condition_counts") or {}) for c in companies):
        warnings.append("В snapshot нет condition_counts — часть similarity-метрик будет менее информативной.")
    if not any((c.get("studies") or []) for c in companies):
        warnings.append("В snapshot нет per-study записей. Приложение работает в режиме агрегатов; для полного спектра признаков обновите выгрузку.")

    feature_bundle = build_company_features(companies)
    similarity_bundle = compute_similarity_bundle(
        feature_bundle,
        weights=weights,
        min_overlap=min_overlap,
        neutral_similarity=neutral_similarity,
    )
    if metric not in (similarity_bundle.get("available_metrics") or []):
        metric = "weighted"
    S = matrix_from_bundle(similarity_bundle, metric, centered=False)
    A = matrix_from_bundle(similarity_bundle, metric, centered=True)
    drac_result = drac_clustering(S, delta=delta, gamma=gamma)
    initial_partition = drac_result.get("clusters", []) if isinstance(drac_result, Mapping) else []
    if not initial_partition and names:
        initial_partition = [[i] for i in range(len(names))]
    trace_ad = run_brd("AD", initial_partition, A, names, max_steps=max_steps)
    trace_es = run_brd("ES", initial_partition, A, names, max_steps=max_steps)
    compare = compare_rule_results(initial_partition=initial_partition, trace_ad=trace_ad, trace_es=trace_es, n_players=len(names))

    companies_light: list[dict[str, Any]] = []
    for company in companies:
        c = dict(company)
        if "studies" in c:
            c["studies_count"] = len(c.get("studies") or [])
            c.pop("studies", None)
        companies_light.append(c)

    return {
        "warnings": warnings,
        "companies": companies_light,
        "company_rows": companies_table_rows(companies),
        "features": feature_bundle,
        "similarity": similarity_bundle,
        "selected_metric": metric,
        "selected_similarity": S.tolist(),
        "selected_centered_A": A.tolist(),
        "drac": drac_result,
        "initial_partition": initial_partition,
        "traces": {"AD": _compact_trace(trace_ad), "ES": _compact_trace(trace_es)},
        "compare": compare,
        "analysis_config": {
            "metric": metric,
            "weights": {str(k): float(v) for k, v in weights.items()},
            "min_overlap": int(min_overlap),
            "neutral_similarity": float(neutral_similarity),
            "delta": float(delta),
            "gamma": float(gamma),
            "max_steps": int(max_steps),
            "company_names": list(names),
            "snapshot_meta": dict(dataset.get("meta", {})) if isinstance(dataset.get("meta"), Mapping) else {},
        },
    }


def _cluster_labels_for_partition(partition: Sequence[Sequence[int]], n: int) -> list[str]:
    labels = ["NA"] * n
    for cid, cluster in enumerate(partition, start=1):
        for idx in cluster:
            if 0 <= int(idx) < n:
                labels[int(idx)] = str(cid)
    return labels


def _cluster_label_to_id(label: str) -> int | None:
    raw = str(label or "").strip()
    if raw.isdigit():
        return int(raw)
    upper = raw.upper()
    if upper.startswith("C") and upper[1:].isdigit():
        return int(upper[1:])
    return None


def _cluster_sort_key(label: str) -> tuple[int, int | str]:
    idx = _cluster_label_to_id(label)
    if idx is not None:
        return (0, idx)
    return (1, str(label))


def _scatter_from_coords(coords: Sequence[Sequence[float]], names: Sequence[str], labels: Sequence[str], title: str) -> Any:
    if not coords:
        return _empty_figure(title)
    fig = go.Figure()
    groups: dict[str, list[tuple[float, float, str]]] = {}
    for idx, point in enumerate(coords):
        x = float(point[0]) if len(point) > 0 else 0.0
        y = float(point[1]) if len(point) > 1 else 0.0
        name = names[idx] if idx < len(names) else f"Player {idx}"
        cluster = labels[idx] if idx < len(labels) else "NA"
        groups.setdefault(str(cluster), []).append((x, y, str(name)))
    for cluster, items in sorted(groups.items(), key=lambda kv: _cluster_sort_key(kv[0])):
        cluster_id = _cluster_label_to_id(cluster)
        fig.add_trace(
            go.Scatter(
                x=[x for x, _, _ in items],
                y=[y for _, y, _ in items],
                mode="markers",
                name=str(cluster_id) if cluster_id is not None else str(cluster),
                customdata=[name for _, _, name in items],
                hovertemplate="%{customdata}<extra>%{fullData.name}</extra>",
            )
        )
    fig.update_layout(template="plotly_white", height=470, margin=dict(l=10, r=10, t=60, b=40), legend_title_text="Кластер")
    fig.update_xaxes(title="MDS-1")
    fig.update_yaxes(title="MDS-2")
    fig.update_layout(title=title)
    return fig


def _heatmap(matrix: Sequence[Sequence[float]], names: Sequence[str], title: str) -> Any:
    if not matrix:
        return _empty_heatmap(title)
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim != 2 or arr.size == 0:
        return _empty_heatmap(title)
    x_labels = list(names) if len(names) == arr.shape[1] else [str(i) for i in range(arr.shape[1])]
    y_labels = list(names) if len(names) == arr.shape[0] else [str(i) for i in range(arr.shape[0])]
    colorscale = "RdBu" if float(np.nanmin(arr)) < 0 else "Viridis"
    heatmap_kwargs: dict[str, Any] = {
        "z": np.round(arr, 3),
        "x": x_labels,
        "y": y_labels,
        "colorscale": colorscale,
        "colorbar": {"title": "value"},
        "hovertemplate": "x=%{x}<br>y=%{y}<br>value=%{z}<extra></extra>",
    }
    if colorscale == "RdBu":
        heatmap_kwargs["zmid"] = 0.0
    fig = go.Figure(data=go.Heatmap(**heatmap_kwargs))
    fig.update_layout(template="plotly_white", height=480, margin=dict(l=20, r=20, t=60, b=40))
    fig.update_layout(title=title)
    return fig


def _bar_counts(counts: Mapping[str, int], title: str, *, top_n: int | None = None) -> Any:
    if not counts:
        return _empty_figure(title)
    items = [(k, int(v)) for k, v in counts.items() if isinstance(v, (int, float)) and math.isfinite(float(v))]
    if top_n is not None:
        items = items[:top_n]
    if not items:
        return _empty_figure(title)
    labels = [str(k) for k, _ in items]
    values = [int(v) for _, v in items]
    fig = go.Figure(
        data=go.Bar(
            x=list(reversed(values)),
            y=list(reversed(labels)),
            orientation="h",
        )
    )
    fig.update_layout(template="plotly_white", height=420, margin=dict(l=20, r=20, t=60, b=40))
    fig.update_layout(title=title)
    fig.update_xaxes(title="Count")
    fig.update_yaxes(title="")
    return fig


def _line_trace(rows: Sequence[Mapping[str, Any]], y_key: str, title: str, y_label: str) -> Any:
    if not rows:
        return _empty_figure(title)
    x = [int(r.get("t", i)) for i, r in enumerate(rows)]
    y = [float(r.get(y_key, 0.0) or 0.0) for r in rows]
    fig = go.Figure(
        data=go.Scatter(
            x=x,
            y=y,
            mode="lines+markers",
            name=y_key,
        )
    )
    fig.update_layout(template="plotly_white", height=340, margin=dict(l=20, r=20, t=60, b=40))
    fig.update_layout(title=title)
    fig.update_xaxes(title="Шаг t")
    fig.update_yaxes(title=y_label)
    return fig


def _format_meta_text(dataset: Mapping[str, Any], analysis: Mapping[str, Any]) -> str:
    if not isinstance(dataset, Mapping):
        dataset = {}
    if not isinstance(analysis, Mapping):
        analysis = {}
    meta = dataset.get("meta", {}) if isinstance(dataset, Mapping) else {}
    if not isinstance(meta, Mapping):
        meta = {}
    parts = [
        f"Snapshot: {meta.get('path', 'n/a')}",
        f"loaded={meta.get('loaded', False)}",
    ]
    if meta.get("generated_at"):
        parts.append(f"generated_at={meta.get('generated_at')}")
    if meta.get("schema_version") is not None:
        parts.append(f"schema_version={meta.get('schema_version')}")
    if analysis.get("companies"):
        parts.append(f"selected_companies={len(analysis.get('companies', []))}")
    return " | ".join(parts)


def _as_mapping_list(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return []
    return [dict(item) for item in raw if isinstance(item, Mapping)]


def _build_scenario_record_from_analysis(
    *,
    scenario_name: str,
    selected_rule: str,
    analysis: Mapping[str, Any],
    dataset_meta: Mapping[str, Any],
) -> dict[str, Any]:
    now = _utc_now_iso()
    scenario_id = build_scenario_id(scenario_name)
    companies = _compact_scenario_companies(_as_mapping_list(analysis.get("companies", [])))
    company_names = [str(row.get("name", "")) for row in companies]
    cfg = analysis.get("analysis_config", {}) if isinstance(analysis.get("analysis_config"), Mapping) else {}
    snapshot_meta = {
        "path": str(dataset_meta.get("path", "")),
        "generated_at": dataset_meta.get("generated_at"),
        "schema_version": dataset_meta.get("schema_version"),
        "fields": dataset_meta.get("fields", []),
        "signature": _company_universe_signature(company_names),
    }
    return {
        "id": scenario_id,
        "name": str(scenario_name),
        "created_at": now,
        "updated_at": now,
        "snapshot_meta": snapshot_meta,
        "companies": companies,
        "config": {
            "metric": str(analysis.get("selected_metric", cfg.get("metric", "weighted"))),
            "weights": dict(cfg.get("weights", {})) if isinstance(cfg.get("weights"), Mapping) else {},
            "min_overlap": int(cfg.get("min_overlap", 3) or 3),
            "neutral_similarity": float(cfg.get("neutral_similarity", 0.5) or 0.5),
            "delta": float(cfg.get("delta", 0.75) or 0.75),
            "gamma": float(cfg.get("gamma", 0.85) or 0.85),
            "max_steps": int(cfg.get("max_steps", 120) or 120),
            "selected_rule": str(selected_rule or "AD"),
        },
        "artifacts": {
            "selected_similarity": analysis.get("selected_similarity", []),
            "selected_centered_A": analysis.get("selected_centered_A", []),
            "company_names": company_names,
        },
        "structures": {
            "pi0": analysis.get("initial_partition", []),
            "pi_star_ad": ((analysis.get("traces", {}) or {}).get("AD", {}) or {}).get("final_partition", []),
            "pi_star_es": ((analysis.get("traces", {}) or {}).get("ES", {}) or {}).get("final_partition", []),
        },
        "traces": analysis.get("traces", {}),
        "compare_summary": analysis.get("compare", {}),
    }


def _runtime_scenario_from_analysis(analysis: Mapping[str, Any], dataset: Mapping[str, Any]) -> dict[str, Any]:
    companies = _compact_scenario_companies(_as_mapping_list(analysis.get("companies", [])))
    company_names = [str(row.get("name", "")) for row in companies]
    dataset_meta = dataset.get("meta", {}) if isinstance(dataset, Mapping) and isinstance(dataset.get("meta"), Mapping) else {}
    return {
        "id": "__current__",
        "name": "Текущий расчет",
        "created_at": _utc_now_iso(),
        "updated_at": _utc_now_iso(),
        "snapshot_meta": {
            "path": str(dataset_meta.get("path", "")),
            "generated_at": dataset_meta.get("generated_at"),
            "schema_version": dataset_meta.get("schema_version"),
            "fields": dataset_meta.get("fields", []),
            "signature": _company_universe_signature(company_names),
        },
        "companies": companies,
        "config": dict(analysis.get("analysis_config", {})) if isinstance(analysis.get("analysis_config"), Mapping) else {},
        "artifacts": {
            "selected_similarity": analysis.get("selected_similarity", []),
            "selected_centered_A": analysis.get("selected_centered_A", []),
            "company_names": company_names,
        },
        "structures": {
            "pi0": analysis.get("initial_partition", []),
            "pi_star_ad": ((analysis.get("traces", {}) or {}).get("AD", {}) or {}).get("final_partition", []),
            "pi_star_es": ((analysis.get("traces", {}) or {}).get("ES", {}) or {}).get("final_partition", []),
        },
        "traces": analysis.get("traces", {}),
        "compare_summary": analysis.get("compare", {}),
    }


def _resolve_scenario_record(
    scenario_id: str | None,
    scenarios_payload: Mapping[str, Any],
    analysis: Mapping[str, Any],
    dataset: Mapping[str, Any],
) -> dict[str, Any] | None:
    sid = str(scenario_id or "__current__")
    if sid == "__current__":
        return _runtime_scenario_from_analysis(analysis if isinstance(analysis, Mapping) else {}, dataset if isinstance(dataset, Mapping) else {})
    scenarios = _as_mapping_list(scenarios_payload.get("scenarios", [])) if isinstance(scenarios_payload, Mapping) else []
    for scenario in scenarios:
        if str(scenario.get("id", "")) == sid:
            return scenario
    return None


def register_callbacks(app: Any) -> None:
    @app.callback(
        Output("thesis-analysis-store", "data"),
        Output("thesis-status-banner", "children"),
        Input("thesis-dataset-store", "data"),
        Input("thesis-company-select", "value"),
        Input("thesis-metric-select", "value"),
        Input("thesis-weight-phase", "value"),
        Input("thesis-weight-area-cos", "value"),
        Input("thesis-weight-area-jaccard", "value"),
        Input("thesis-weight-status", "value"),
        Input("thesis-weight-method", "value"),
        Input("thesis-weight-population", "value"),
        Input("thesis-weight-timeline", "value"),
        Input("thesis-weight-conditions", "value"),
        Input("thesis-drac-delta", "value"),
        Input("thesis-drac-gamma", "value"),
        Input("thesis-timeline-min-overlap", "value"),
        Input("thesis-timeline-neutral", "value"),
        Input("thesis-max-steps", "value"),
    )
    def recompute_analysis(
        dataset,
        selected_names,
        metric,
        w_phase,
        w_area_cos,
        w_area_jaccard,
        w_status,
        w_method,
        w_population,
        w_timeline,
        w_conditions,
        delta,
        gamma,
        min_overlap,
        neutral,
        max_steps,
    ):
        dataset = dataset or {"companies": [], "meta": {}}
        weights = {
            "phase_cos": float(w_phase or 0.0),
            "area_cos": float(w_area_cos or 0.0),
            "area_jaccard": float(w_area_jaccard or 0.0),
            "status_cos": float(w_status or 0.0),
            "method_cos": float(w_method or 0.0),
            "population_cos": float(w_population or 0.0),
            "timeline_corr": float(w_timeline or 0.0),
            "condition_jaccard": float(w_conditions or 0.0),
        }
        payload = _compute_analysis_payload(
            dataset,
            selected_names if isinstance(selected_names, Sequence) else None,
            str(metric or "weighted"),
            weights,
            int(min_overlap or 3),
            float(neutral if neutral is not None else 0.5),
            float(delta if delta is not None else 0.75),
            float(gamma if gamma is not None else 0.85),
            int(max_steps or 120),
        )
        warnings = payload.get("warnings", [])
        banner = " | ".join(str(x) for x in warnings) if warnings else "Готово: пересчитаны признаки, сходство, DRAC и динамики AD/ES."
        return payload, banner

    @app.callback(
        Output("thesis-scenario-delete-confirm", "displayed"),
        Input("thesis-scenario-delete-btn", "n_clicks"),
        State("thesis-scenario-delete-select", "value"),
        prevent_initial_call=True,
    )
    def show_delete_confirmation(n_clicks, selected_scenario_id):
        if not n_clicks or not selected_scenario_id:
            raise PreventUpdate
        return True

    @app.callback(
        Output("thesis-scenario-ui-store", "data"),
        Input("thesis-structure-kind-filter", "value"),
        State("thesis-scenario-ui-store", "data"),
        prevent_initial_call=False,
    )
    def sync_scenario_ui_state(kind_filter, prev_state):
        state = dict(prev_state or {})
        state["kind_filter"] = str(kind_filter or "all")
        return state

    @app.callback(
        Output("thesis-scenarios-store", "data"),
        Output("thesis-scenario-status", "children"),
        Input("thesis-scenario-save-btn", "n_clicks"),
        Input("thesis-scenario-delete-confirm", "submit_n_clicks"),
        State("thesis-scenario-name-input", "value"),
        State("thesis-scenario-delete-select", "value"),
        State("thesis-analysis-store", "data"),
        State("thesis-dataset-store", "data"),
        State("thesis-rule-select", "value"),
        State("thesis-scenarios-store", "data"),
        prevent_initial_call=True,
    )
    def mutate_scenarios(
        save_clicks,
        delete_submit_clicks,
        scenario_name,
        selected_delete_id,
        analysis,
        dataset,
        selected_rule,
        current_store,
    ):
        trigger = callback_context.triggered[0]["prop_id"].split(".")[0] if callback_context.triggered else ""
        current_payload = current_store if isinstance(current_store, Mapping) else {"scenarios": []}
        try:
            if trigger == "thesis-scenario-save-btn":
                if not isinstance(analysis, Mapping) or not _as_mapping_list(analysis.get("companies", [])):
                    return current_payload, "Не удалось сохранить сценарий: отсутствуют рассчитанные данные."
                name = str((scenario_name or "").strip() or f"Scenario {_utc_now_iso()[:19]}")
                dataset_meta = dataset.get("meta", {}) if isinstance(dataset, Mapping) and isinstance(dataset.get("meta"), Mapping) else {}
                scenario_record = _build_scenario_record_from_analysis(
                    scenario_name=name,
                    selected_rule=str(selected_rule or "AD"),
                    analysis=analysis,
                    dataset_meta=dataset_meta,
                )
                saved_payload = save_scenario(scenario_record)
                return saved_payload, f"Сценарий сохранён: {scenario_record['id']}."
            if trigger == "thesis-scenario-delete-confirm":
                sid = str(selected_delete_id or "").strip()
                if not sid:
                    return current_payload, "Удаление пропущено: сценарий не выбран."
                updated = delete_scenario(sid)
                return updated, f"Сценарий удалён: {sid}."
        except Exception as exc:  # pragma: no cover - defensive UI fallback
            return current_payload, f"Ошибка операции со сценариями: {exc}"
        raise PreventUpdate

    @app.callback(
        Output("thesis-scenarios-table-wrap", "children"),
        Output("thesis-scenario-delete-select", "options"),
        Output("thesis-scenario-delete-select", "value"),
        Output("thesis-structure-a-select", "options"),
        Output("thesis-structure-a-select", "value"),
        Output("thesis-structure-b-select", "options"),
        Output("thesis-structure-b-select", "value"),
        Output("thesis-dpair-summary", "children"),
        Output("thesis-dpair-company-changes-wrap", "children"),
        Output("thesis-dpair-together-apart-wrap", "children"),
        Output("thesis-dpair-apart-together-wrap", "children"),
        Output("thesis-dpair-matrix", "figure"),
        Output("thesis-struct-scenario-select", "options"),
        Output("thesis-struct-scenario-select", "value"),
        Input("thesis-scenarios-store", "data"),
        Input("thesis-analysis-store", "data"),
        Input("thesis-dataset-store", "data"),
        Input("thesis-structure-a-select", "value"),
        Input("thesis-structure-b-select", "value"),
        Input("thesis-scenario-ui-store", "data"),
        Input("thesis-struct-scenario-select", "value"),
    )
    def render_scenarios_and_dpair(
        scenarios_store,
        analysis,
        dataset,
        selected_a,
        selected_b,
        scenario_ui_store,
        selected_struct_scenario,
    ):
        scenarios_payload = scenarios_store if isinstance(scenarios_store, Mapping) else {"scenarios": []}
        scenarios = _as_mapping_list(scenarios_payload.get("scenarios", []))
        scenario_rows = []
        for scenario in scenarios:
            config = scenario.get("config", {})
            companies = scenario.get("companies", [])
            scenario_rows.append(
                {
                    "id": scenario.get("id"),
                    "name": scenario.get("name"),
                    "created_at": scenario.get("created_at"),
                    "updated_at": scenario.get("updated_at"),
                    "companies": len(companies) if isinstance(companies, Sequence) else 0,
                    "metric": config.get("metric") if isinstance(config, Mapping) else None,
                    "delta": config.get("delta") if isinstance(config, Mapping) else None,
                    "gamma": config.get("gamma") if isinstance(config, Mapping) else None,
                    "max_steps": config.get("max_steps") if isinstance(config, Mapping) else None,
                }
            )
        scenarios_table = _table(
            [
                {"name": "id", "id": "id"},
                {"name": "name", "id": "name"},
                {"name": "created_at", "id": "created_at"},
                {"name": "updated_at", "id": "updated_at"},
                {"name": "companies", "id": "companies"},
                {"name": "metric", "id": "metric"},
                {"name": "delta", "id": "delta"},
                {"name": "gamma", "id": "gamma"},
                {"name": "max_steps", "id": "max_steps"},
            ],
            scenario_rows,
            page_size=8,
        ) if scenario_rows else html.Div("Сценарии пока не сохранены.", className="note")

        delete_options = [{"label": _scenario_record_label(s), "value": s.get("id")} for s in scenarios]
        delete_values = {str(opt.get("value")) for opt in delete_options}
        delete_value = str(delete_options[0]["value"]) if delete_options else None

        structure_rows_all = _scenario_structures_payload(scenarios)
        filter_kind = "all"
        if isinstance(scenario_ui_store, Mapping):
            filter_kind = str(scenario_ui_store.get("kind_filter", "all"))
        if filter_kind != "all":
            structure_rows = [row for row in structure_rows_all if str(row.get("kind")) == filter_kind]
        else:
            structure_rows = structure_rows_all
        structure_options = [{"label": str(row.get("label", row.get("id", ""))), "value": str(row.get("id", ""))} for row in structure_rows]
        structure_value_set = {str(opt["value"]) for opt in structure_options}
        value_a = str(selected_a) if str(selected_a) in structure_value_set else (structure_options[0]["value"] if structure_options else None)
        fallback_b = structure_options[1]["value"] if len(structure_options) > 1 else value_a
        value_b = str(selected_b) if str(selected_b) in structure_value_set else fallback_b
        if value_a == value_b and len(structure_options) > 1:
            value_b = next((opt["value"] for opt in structure_options if opt["value"] != value_a), value_b)

        by_id = {str(row.get("id", "")): row for row in structure_rows}
        left = by_id.get(str(value_a or ""))
        right = by_id.get(str(value_b or ""))
        if left is None or right is None:
            dpair_summary = "Выберите две структуры для сравнения."
            company_changes = html.Div("Нет данных для сравнения.", className="note")
            together_apart = html.Div("Нет данных.", className="note")
            apart_together = html.Div("Нет данных.", className="note")
        else:
            value, reason, part_a, part_b, names = compare_structures(
                left.get("partition", []),
                left.get("company_names", []),
                right.get("partition", []),
                right.get("company_names", []),
            )
            if value is None or part_a is None or part_b is None or names is None:
                dpair_summary = f"d_pair недоступен: {reason or 'incompatible'}."
                company_changes = html.Div("Сравнение невозможно для несовместимых множеств компаний.", className="warn")
                together_apart = html.Div("incompatible", className="warn")
                apart_together = html.Div("incompatible", className="warn")
            else:
                interpretation = dpair_interpretation(float(value))
                dpair_summary = f"d_pair({left.get('label')}, {right.get('label')}) = {float(value):.6f} ({interpretation})."
                changes_rows = company_change_scores(part_a, part_b, names)
                company_changes = _table(
                    [
                        {"name": "company", "id": "company"},
                        {"name": "score", "id": "score"},
                        {"name": "disagree_pairs_count", "id": "disagree_pairs_count"},
                        {"name": "disagree_share", "id": "disagree_share"},
                    ],
                    changes_rows[:25],
                    page_size=10,
                )
                pair_tables = pair_disagreement_tables(part_a, part_b, names)
                together_apart = _table(
                    [
                        {"name": "company_i", "id": "company_i"},
                        {"name": "company_j", "id": "company_j"},
                        {"name": "before", "id": "status_before"},
                        {"name": "after", "id": "status_after"},
                    ],
                    pair_tables.get("together_apart", [])[:120],
                    page_size=8,
                )
                apart_together = _table(
                    [
                        {"name": "company_i", "id": "company_i"},
                        {"name": "company_j", "id": "company_j"},
                        {"name": "before", "id": "status_before"},
                        {"name": "after", "id": "status_after"},
                    ],
                    pair_tables.get("apart_together", [])[:120],
                    page_size=8,
                )

        matrix_bundle = pairwise_dpair_matrix(structure_rows)
        dpair_matrix_fig = _dpair_heatmap(
            matrix_bundle.get("matrix", []),
            matrix_bundle.get("labels", []),
            reasons=matrix_bundle.get("reason_matrix", []),
        )

        struct_scenario_options = [{"label": "Текущий расчет [__current__]", "value": "__current__"}]
        struct_scenario_options.extend({"label": _scenario_record_label(s), "value": s.get("id")} for s in scenarios)
        valid_struct_values = {str(opt["value"]) for opt in struct_scenario_options}
        struct_scenario_value = str(selected_struct_scenario) if str(selected_struct_scenario) in valid_struct_values else "__current__"

        return (
            scenarios_table,
            delete_options,
            delete_value if delete_value in delete_values else None,
            structure_options,
            value_a,
            structure_options,
            value_b,
            dpair_summary,
            company_changes,
            together_apart,
            apart_together,
            dpair_matrix_fig,
            struct_scenario_options,
            struct_scenario_value,
        )

    @app.callback(
        Output("thesis-playback-store", "data"),
        Output("thesis-play-interval", "disabled"),
        Output("thesis-play-interval", "interval"),
        Output("thesis-step-slider", "max"),
        Output("thesis-step-slider", "value"),
        Output("thesis-step-slider", "marks"),
        Input("thesis-analysis-store", "data"),
        Input("thesis-rule-select", "value"),
        Input("thesis-run-reset-btn", "n_clicks"),
        Input("thesis-play-btn", "n_clicks"),
        Input("thesis-pause-btn", "n_clicks"),
        Input("thesis-step-prev-btn", "n_clicks"),
        Input("thesis-step-next-btn", "n_clicks"),
        Input("thesis-step-slider", "value"),
        Input("thesis-play-interval", "n_intervals"),
        Input("thesis-autoplay-ms", "value"),
        State("thesis-playback-store", "data"),
        prevent_initial_call=False,
    )
    def sync_playback(
        analysis,
        rule,
        run_reset_clicks,
        play_clicks,
        pause_clicks,
        prev_clicks,
        next_clicks,
        slider_value,
        n_intervals,
        autoplay_ms,
        playback_state,
    ):
        analysis = analysis or {}
        traces = analysis.get("traces", {}) if isinstance(analysis, Mapping) else {}
        trace = traces.get(rule or "AD") if isinstance(traces, Mapping) else None
        steps = trace.get("steps", []) if isinstance(trace, Mapping) else []
        max_idx = max(len(steps) - 1, 0)

        state = dict(playback_state or {})
        state.setdefault("playing", False)
        state.setdefault("step", 0)
        state.setdefault("rule", rule or "AD")

        trigger = callback_context.triggered[0]["prop_id"].split(".")[0] if callback_context.triggered else None
        if trigger in {"thesis-analysis-store", "thesis-rule-select", "thesis-run-reset-btn"}:
            state["step"] = 0
            state["playing"] = False
            state["rule"] = rule or "AD"
        elif trigger == "thesis-play-btn":
            state["playing"] = True
        elif trigger == "thesis-pause-btn":
            state["playing"] = False
        elif trigger == "thesis-step-prev-btn":
            state["playing"] = False
            state["step"] = max(0, int(state.get("step", 0)) - 1)
        elif trigger == "thesis-step-next-btn":
            state["playing"] = False
            state["step"] = min(max_idx, int(state.get("step", 0)) + 1)
        elif trigger == "thesis-step-slider":
            state["playing"] = False
            state["step"] = min(max_idx, max(0, int(slider_value or 0)))
        elif trigger == "thesis-play-interval":
            if state.get("playing"):
                if int(state.get("step", 0)) < max_idx:
                    state["step"] = int(state.get("step", 0)) + 1
                else:
                    state["playing"] = False

        state["step"] = min(max_idx, max(0, int(state.get("step", 0))))
        disabled = not bool(state.get("playing"))
        interval_ms = int(autoplay_ms or 800)
        marks = {0: "0", max_idx: str(max_idx)} if max_idx else {0: "0"}
        return state, disabled, max(100, interval_ms), max_idx, state["step"], marks

    @app.callback(
        Output("thesis-dataset-meta", "children"),
        Output("thesis-company-table-wrap", "children"),
        Output("thesis-phase-dist", "figure"),
        Output("thesis-status-dist", "figure"),
        Output("thesis-area-dist", "figure"),
        Output("thesis-studytype-dist", "figure"),
        Output("thesis-age-dist", "figure"),
        Output("thesis-interventiontype-dist", "figure"),
        Output("thesis-observationalmodel-dist", "figure"),
        Output("thesis-primarypurpose-dist", "figure"),
        Output("thesis-studies-table-wrap", "children"),
        Input("thesis-dataset-store", "data"),
        Input("thesis-analysis-store", "data"),
        Input("thesis-company-preview-select", "value"),
    )
    def render_data_tab(dataset, analysis, preview_company):
        try:
            dataset = dataset if isinstance(dataset, Mapping) else {"meta": {}}
            analysis = analysis if isinstance(analysis, Mapping) else {"companies": [], "company_rows": []}
            companies = _as_mapping_list(analysis.get("companies", []))
            rows = _as_mapping_list(analysis.get("company_rows", []))
            meta_text = _format_meta_text(dataset, analysis)

            company_table = _table(
                [
                    {"name": "Company", "id": "name"},
                    {"name": "Total", "id": "total_trials"},
                    {"name": "Completed", "id": "completed_trials"},
                    {"name": "Active", "id": "active_trials"},
                    {"name": "Successes", "id": "successes"},
                    {"name": "n_I", "id": "n_I"},
                    {"name": "n_II", "id": "n_II"},
                    {"name": "n_III", "id": "n_III"},
                    {"name": "Areas>0", "id": "areas_nonzero"},
                    {"name": "Child share", "id": "child_share"},
                    {"name": "Adult share", "id": "adult_share"},
                    {"name": "Older adult share", "id": "older_adult_share"},
                    {"name": "Mean enrollment", "id": "mean_enrollment"},
                    {"name": "Median enrollment", "id": "median_enrollment"},
                ],
                rows,
                page_size=10,
            )

            phase_counts = aggregate_counts(companies, "phase_counts")
            status_counts = aggregate_counts(companies, "status_counts")
            area_counts = aggregate_counts(companies, "research_area_counts")
            study_type_counts = aggregate_counts(companies, "study_type_counts")
            age_counts = aggregate_counts(companies, "age_group_counts")
            intervention_type_counts = aggregate_counts(companies, "intervention_type_counts")
            observational_model_counts = aggregate_counts(companies, "observational_model_counts")
            primary_purpose_counts = aggregate_counts(companies, "primary_purpose_counts")

            phase_fig = _bar_counts(phase_counts, "Распределение по фазам", top_n=15)
            status_fig = _bar_counts(status_counts, "Распределение по статусам", top_n=20)
            area_fig = _bar_counts(area_counts, "Распределение по областям исследований", top_n=len(RESEARCH_AREAS))
            study_type_fig = _bar_counts(study_type_counts, "Распределение по типам исследований", top_n=20)
            age_fig = _bar_counts(age_counts, "Возрастные группы (StdAge)", top_n=10)
            intervention_type_fig = _bar_counts(intervention_type_counts, "InterventionType", top_n=20)
            observational_model_fig = _bar_counts(observational_model_counts, "ObservationalModel", top_n=20)
            primary_purpose_fig = _bar_counts(primary_purpose_counts, "PrimaryPurpose", top_n=20)

            preview_company_record = None
            for company in companies:
                if str(company.get("name", "")) == str(preview_company):
                    preview_company_record = company
                    break
            if preview_company_record is None and companies:
                preview_company_record = companies[0]

            dataset_companies = _as_mapping_list(dataset.get("companies", []))
            preview_company_full = None
            for company in dataset_companies:
                if str(company.get("name", "")) == str(preview_company):
                    preview_company_full = company
                    break
            if preview_company_full is None and dataset_companies:
                preview_company_full = dataset_companies[0]

            studies_rows = flatten_studies_for_company(preview_company_full or preview_company_record or {}, limit=150)
            if studies_rows:
                studies_table = _table(
                    [
                        {"name": "ID", "id": "id"},
                        {"name": "Title", "id": "title"},
                        {"name": "Phase", "id": "phase"},
                        {"name": "Status", "id": "status"},
                        {"name": "Type", "id": "study_type"},
                        {"name": "ConditionMesh", "id": "condition_mesh_terms"},
                        {"name": "ConditionBranch", "id": "condition_browse_branch_terms"},
                        {"name": "InterventionType", "id": "intervention_types"},
                        {"name": "InterventionMesh", "id": "intervention_mesh_terms"},
                        {"name": "ArmGroupType", "id": "arm_group_types"},
                        {"name": "LocationStatus", "id": "location_statuses"},
                        {"name": "PrimaryPurpose", "id": "primary_purpose"},
                        {"name": "ObservationalModel", "id": "observational_model"},
                        {"name": "EnrollmentType", "id": "enrollment_type"},
                        {"name": "NumberOfArms", "id": "number_of_arms"},
                        {"name": "Masking", "id": "masking"},
                        {"name": "WhoMasked", "id": "design_who_masked"},
                        {"name": "StdAge", "id": "std_ages"},
                        {"name": "MinAge", "id": "minimum_age"},
                        {"name": "MaxAge", "id": "maximum_age"},
                        {"name": "PatientRegistry", "id": "patient_registry"},
                        {"name": "TargetDuration", "id": "target_duration"},
                        {"name": "EndpointCategories", "id": "endpoint_categories"},
                        {"name": "Primary area", "id": "primary_area"},
                        {"name": "Research areas", "id": "research_areas"},
                        {"name": "Start", "id": "start_date"},
                        {"name": "Primary completion", "id": "primary_completion_date"},
                        {"name": "Enrollment", "id": "enrollment"},
                    ],
                    studies_rows,
                    page_size=8,
                )
            else:
                studies_table = html.Div("В snapshot нет per-study записей для выбранной компании.", className="note")

            return (
                meta_text,
                company_table,
                phase_fig,
                status_fig,
                area_fig,
                study_type_fig,
                age_fig,
                intervention_type_fig,
                observational_model_fig,
                primary_purpose_fig,
                studies_table,
            )
        except Exception as exc:  # pragma: no cover - defensive UI fallback
            err = f"Ошибка рендера вкладки данных: {exc}"
            print("render_data_tab failed:\n" + traceback.format_exc())
            empty = _empty_figure("Ошибка рендера")
            return (
                err,
                html.Div(err, className="note"),
                empty,
                empty,
                empty,
                empty,
                empty,
                empty,
                empty,
                empty,
                html.Div("Не удалось отобразить таблицу исследований.", className="note"),
            )

    @app.callback(
        Output("thesis-sim-summary", "children"),
        Output("thesis-sim-heatmap", "figure"),
        Output("thesis-a-heatmap", "figure"),
        Output("thesis-mds-scatter", "figure"),
        Output("thesis-a-table-wrap", "children"),
        Output("thesis-drac-summary", "children"),
        Output("thesis-drac-scatter", "figure"),
        Output("thesis-eta-table-wrap", "children"),
        Output("thesis-drac-trace-table-wrap", "children"),
        Output("thesis-drac-cluster-list", "children"),
        Input("thesis-analysis-store", "data"),
    )
    def render_similarity_and_drac(analysis):
        analysis = analysis or {}
        names = [str(c.get("name", "")) for c in _as_mapping_list(analysis.get("companies", []))] if isinstance(analysis, Mapping) else []
        similarity = analysis.get("similarity", {}) if isinstance(analysis, Mapping) else {}
        metric = str(analysis.get("selected_metric", "weighted")) if isinstance(analysis, Mapping) else "weighted"
        drac = analysis.get("drac", {}) if isinstance(analysis, Mapping) else {}
        if not names or not isinstance(similarity, Mapping):
            empty = html.Div("Нет данных для расчёта сходства.", className="note")
            return (
                "Нет данных",
                _empty_heatmap("Матрица сходства"),
                _empty_heatmap("Матрица A"),
                _empty_figure("MDS"),
                empty,
                "DRAC не рассчитан",
                _empty_figure("DRAC"),
                empty,
                empty,
                "",
            )

        S = similarity.get("matrices", {}).get(metric, []) if isinstance(similarity.get("matrices"), Mapping) else []
        A = similarity.get("centered_matrices", {}).get(metric, []) if isinstance(similarity.get("centered_matrices"), Mapping) else []
        mu = None
        if isinstance(similarity.get("mu_by_metric"), Mapping):
            mu = similarity.get("mu_by_metric", {}).get(metric)
        sim_summary = f"Метрика: {metric}. n={len(names)}. μ={mu:.4f}" if isinstance(mu, (int, float)) else f"Метрика: {metric}. n={len(names)}"

        sim_fig = _heatmap(S, names, f"Матрица сходства S ({metric})")
        a_fig = _heatmap(A, names, f"Центрированная матрица A = S - μ ({metric})")

        coords = similarity.get("mds_coords", []) if isinstance(similarity, Mapping) else []
        drac_clusters = drac.get("clusters", []) if isinstance(drac, Mapping) else []
        labels = _cluster_labels_for_partition(drac_clusters if isinstance(drac_clusters, Sequence) else [], len(names))
        mds_fig = _scatter_from_coords(coords if isinstance(coords, Sequence) else [], names, labels, "MDS проекция (цвет = DRAC кластер)")

        A_arr = np.asarray(A, dtype=float)
        a_table_data = serialise_matrix_for_table(A_arr, names, decimals=4) if A_arr.size else []
        a_table = _table([{"name": "row", "id": "row"}] + [{"name": n, "id": n} for n in names], a_table_data, page_size=8)

        eta_values = drac.get("eta", []) if isinstance(drac, Mapping) else []
        eta_rows = [
            {"player_idx": i, "player": names[i], "eta_i": round(float(eta_values[i]), 6)}
            for i in range(min(len(names), len(eta_values)))
        ]
        eta_table = _table(
            [{"name": "i", "id": "player_idx"}, {"name": "Игрок", "id": "player"}, {"name": "η_i", "id": "eta_i"}],
            eta_rows,
            page_size=8,
        )

        trace_rows = []
        for t, row in enumerate(drac.get("trace", []) if isinstance(drac, Mapping) and isinstance(drac.get("trace"), Sequence) else []):
            if not isinstance(row, Mapping):
                continue
            cluster = row.get("cluster", [])
            cluster_names = [names[i] for i in cluster] if isinstance(cluster, Sequence) else []
            trace_rows.append(
                {
                    "step": t,
                    "center": names[int(row.get("center", 0))] if names else row.get("center"),
                    "l_M": round(float(row.get("l_M", 0.0) or 0.0), 6),
                    "beta": round(float(row.get("beta", 0.0) or 0.0), 6),
                    "cluster": "{" + ", ".join(cluster_names) + "}",
                    "is_noise": bool(row.get("is_noise", False)),
                    "queue_events": len(row.get("queue_events", [])) if isinstance(row.get("queue_events"), Sequence) else 0,
                }
            )
        drac_trace_table = _table(
            [
                {"name": "step", "id": "step"},
                {"name": "center", "id": "center"},
                {"name": "l_M", "id": "l_M"},
                {"name": "beta", "id": "beta"},
                {"name": "cluster", "id": "cluster"},
                {"name": "noise", "id": "is_noise"},
                {"name": "queue events", "id": "queue_events"},
            ],
            trace_rows,
            page_size=8,
        )

        cluster_list_items = []
        for cid, cluster in enumerate(drac_clusters if isinstance(drac_clusters, Sequence) else [], start=1):
            if isinstance(cluster, Sequence):
                cluster_list_items.append(html.Li(f"C{cid}: " + ", ".join(names[int(i)] for i in cluster)))
        noise = drac.get("noise", []) if isinstance(drac, Mapping) else []
        noise_names = [names[int(i)] for i in noise] if isinstance(noise, Sequence) else []
        drac_summary = f"Кластеров: {len(drac_clusters)}. Шумовых точек: {len(noise_names)}. g_M={float(drac.get('g_M', 0.0) or 0.0):.4f}" if isinstance(drac_clusters, Sequence) else "DRAC не рассчитан"
        drac_list = html.Div([
            html.Ul(cluster_list_items) if cluster_list_items else html.Span("Нет кластеров"),
            html.Div("Шумовые точки: " + (", ".join(noise_names) if noise_names else "нет"), className="note"),
        ])

        return sim_summary, sim_fig, a_fig, mds_fig, a_table, drac_summary, mds_fig, eta_table, drac_trace_table, drac_list

    @app.callback(
        Output("thesis-dyn-summary", "children"),
        Output("thesis-dyn-scatter", "figure"),
        Output("thesis-V-trace", "figure"),
        Output("thesis-rho-trace", "figure"),
        Output("thesis-payoffs-table-wrap", "children"),
        Output("thesis-coalitions-table-wrap", "children"),
        Output("thesis-topk-table-wrap", "children"),
        Output("thesis-formula-block", "children"),
        Output("thesis-candidates-table-wrap", "children"),
        Input("thesis-analysis-store", "data"),
        Input("thesis-rule-select", "value"),
        Input("thesis-playback-store", "data"),
    )
    def render_dynamics(analysis, rule, playback):
        analysis = analysis or {}
        if not isinstance(analysis, Mapping):
            empty = html.Div("Нет анализа", className="note")
            return "Нет данных", _empty_figure("Dynamics"), _empty_figure("V(t)"), _empty_figure("rho(t)"), empty, empty, empty, empty, empty

        companies = _as_mapping_list(analysis.get("companies", []))
        names = [str(c.get("name", "")) for c in companies]
        traces = analysis.get("traces", {}) if isinstance(analysis.get("traces"), Mapping) else {}
        trace = traces.get(rule or "AD") if isinstance(traces, Mapping) else None
        if not isinstance(trace, Mapping):
            empty = html.Div("Trace не рассчитан", className="note")
            return "Trace не рассчитан", _empty_figure("Dynamics"), _empty_figure("V(t)"), _empty_figure("rho(t)"), empty, empty, empty, empty, empty

        steps = trace.get("steps", []) if isinstance(trace.get("steps"), Sequence) else []
        step_idx = 0
        if isinstance(playback, Mapping):
            step_idx = int(playback.get("step", 0) or 0)
        if not steps:
            empty = html.Div("Пустой trace", className="note")
            return "Пустой trace", _empty_figure("Dynamics"), _empty_figure("V(t)"), _empty_figure("rho(t)"), empty, empty, empty, empty, empty
        step_idx = max(0, min(step_idx, len(steps) - 1))
        step_meta = steps[step_idx]
        partition = step_meta.get("partition", []) if isinstance(step_meta, Mapping) else []

        A = np.asarray(analysis.get("selected_centered_A", []), dtype=float)
        state = evaluate_partition_state(str(rule or "AD"), partition, A, names)
        state["t"] = int(step_meta.get("t", step_idx)) if isinstance(step_meta, Mapping) else step_idx

        similarity = analysis.get("similarity", {}) if isinstance(analysis.get("similarity"), Mapping) else {}
        coords = similarity.get("mds_coords", []) if isinstance(similarity, Mapping) else []
        labels = _cluster_labels_for_partition(state.get("partition", []), len(names))
        dyn_scatter = _scatter_from_coords(coords if isinstance(coords, Sequence) else [], names, labels, f"Текущее разбиение π^({state['t']})")

        V_fig = _line_trace(steps, "V", f"V(π^(t)) ({rule})", "V")
        rho_fig = _line_trace(steps, "rho", f"ρ^(r)(π^(t)) ({rule})", "ρ")

        payoffs_rows = state.get("payoffs", []) if isinstance(state.get("payoffs"), Sequence) else []
        payoffs_table = _table(
            [
                {"name": "i", "id": "player_idx"},
                {"name": "Игрок", "id": "player"},
                {"name": "Cluster", "id": "cluster"},
                {"name": "u_i", "id": "u"},
                {"name": "Profitable?", "id": "profitable"},
            ],
            payoffs_rows,
            page_size=10,
        )

        coalition_rows = state.get("coalition_values", []) if isinstance(state.get("coalition_values"), Sequence) else []
        coalition_table = _table(
            [
                {"name": "Cluster ID", "id": "cluster_id"},
                {"name": "Cluster", "id": "cluster"},
                {"name": "|C|", "id": "size"},
                {"name": "v(C)", "id": "v_C"},
                {"name": "Var_A", "id": "var_ad"},
            ],
            coalition_rows,
            page_size=10,
        )

        topk_rows = state.get("top_k_candidates", []) if isinstance(state.get("top_k_candidates"), Sequence) else []
        topk_table = _table(
            [
                {"name": "Игрок", "id": "player"},
                {"name": "Из", "id": "source_cluster"},
                {"name": "В", "id": "target_cluster"},
                {"name": "delta", "id": "delta"},
                {"name": "u_before", "id": "u_before"},
                {"name": "u_after", "id": "u_after"},
                {"name": "profitable", "id": "profitable"},
            ],
            topk_rows,
            page_size=8,
        )

        best_row = state.get("best_move_row") if isinstance(state.get("best_move_row"), Mapping) else None
        chosen_meta = step_meta.get("best_move_row") if isinstance(step_meta, Mapping) and isinstance(step_meta.get("best_move_row"), Mapping) else None
        formula_obj = best_row if best_row is not None else chosen_meta
        if formula_obj is None:
            formula_block = html.Div(
                [
                    html.H4("Выбранный ход"),
                    html.Div("Выгодных ходов нет: достигнута индивидуальная устойчивость.", className="ok"),
                    html.Pre(json.dumps({
                        "t": state.get("t"),
                        "V": state.get("V"),
                        "rho": state.get("rho"),
                        "U_players": state.get("profitable_player_names"),
                    }, ensure_ascii=False, indent=2)),
                ],
                className="section-card",
            )
        else:
            formula_block = html.Div(
                [
                    html.H4("Выбранный best-response"),
                    html.Div(f"Игрок: {formula_obj.get('player')} -> {formula_obj.get('target_cluster')} (delta={float(formula_obj.get('delta', 0.0) or 0.0):.6f})"),
                    html.Div(f"Шаг t={state.get('t')} | V(π)={float(state.get('V', 0.0) or 0.0):.6f} | ρ={float(state.get('rho', 0.0) or 0.0):.4f}"),
                    html.Pre(json.dumps(formula_obj.get("formula_terms", {}), ensure_ascii=False, indent=2), style={"maxHeight": "260px", "overflow": "auto"}),
                    html.H4("Численные величины (текущий шаг)"),
                    html.Pre(json.dumps({
                        "rule": rule,
                        "t": state.get("t"),
                        "V": state.get("V"),
                        "rho": state.get("rho"),
                        "U_players": state.get("profitable_player_names"),
                        "best_move": state.get("best_move"),
                    }, ensure_ascii=False, indent=2), style={"maxHeight": "220px", "overflow": "auto"}),
                ],
                className="section-card",
            )

        candidate_rows = state.get("candidates", []) if isinstance(state.get("candidates"), Sequence) else []
        candidate_table = _table(
            [
                {"name": "player", "id": "player"},
                {"name": "source_cluster", "id": "source_cluster"},
                {"name": "target_cluster", "id": "target_cluster"},
                {"name": "target_kind", "id": "target_kind"},
                {"name": "u_before", "id": "u_before"},
                {"name": "u_after", "id": "u_after"},
                {"name": "delta", "id": "delta"},
                {"name": "profitable", "id": "profitable"},
            ],
            candidate_rows,
            page_size=12,
        )

        term = trace.get("termination", {}) if isinstance(trace.get("termination"), Mapping) else {}
        dyn_summary = (
            f"Rule={rule}. Trace steps={len(steps)}. Current t={state['t']}. "
            f"Termination={term.get('reason')}. Profitable players={len(state.get('profitable_players', []))}."
        )

        return dyn_summary, dyn_scatter, V_fig, rho_fig, payoffs_table, coalition_table, topk_table, formula_block, candidate_table

    @app.callback(
        Output("thesis-compare-summary", "children"),
        Output("thesis-compare-table-wrap", "children"),
        Output("thesis-compare-sizes", "figure"),
        Output("thesis-compare-V", "figure"),
        Input("thesis-analysis-store", "data"),
    )
    def render_compare(analysis):
        analysis = analysis or {}
        compare = analysis.get("compare") if isinstance(analysis, Mapping) else None
        traces = analysis.get("traces", {}) if isinstance(analysis, Mapping) and isinstance(analysis.get("traces"), Mapping) else {}
        if not isinstance(compare, Mapping):
            empty = html.Div("Нет данных сравнения", className="note")
            return "Нет данных сравнения", empty, _empty_figure("Cluster sizes"), _empty_figure("V compare")

        compare_row = {
            "V(pi0)": compare.get("V_pi0"),
            "V(AD)": compare.get("V_ad"),
            "V(ES)": compare.get("V_es"),
            "steps_AD": compare.get("steps_ad"),
            "steps_ES": compare.get("steps_es"),
            "clusters_AD": compare.get("clusters_ad"),
            "clusters_ES": compare.get("clusters_es"),
            "d_pair(AD,ES)": round(float(compare.get("d_pair_ad_es", 0.0) or 0.0), 6),
            "d_pair(pi0,AD)": round(float(compare.get("d_pair_pi0_ad", 0.0) or 0.0), 6),
            "d_pair(pi0,ES)": round(float(compare.get("d_pair_pi0_es", 0.0) or 0.0), 6),
            "term_AD": compare.get("termination_ad"),
            "term_ES": compare.get("termination_es"),
        }
        compare_table = _table([{"name": k, "id": k} for k in compare_row.keys()], [compare_row], page_size=1)

        rows_sizes = []
        for rule_name, key in (("AD", "sizes_ad"), ("ES", "sizes_es")):
            for idx, size in enumerate(compare.get(key, []) or [], start=1):
                rows_sizes.append({"rule": rule_name, "cluster_rank": f"#{idx}", "size": int(size)})
        if rows_sizes:
            sizes_fig = go.Figure()
            ranks = sorted({str(row["cluster_rank"]) for row in rows_sizes})
            for rule_name in ("AD", "ES"):
                rule_rows = [row for row in rows_sizes if row["rule"] == rule_name]
                size_by_rank = {str(row["cluster_rank"]): int(row["size"]) for row in rule_rows}
                sizes_fig.add_trace(
                    go.Bar(
                        name=rule_name,
                        x=ranks,
                        y=[size_by_rank.get(rank, 0) for rank in ranks],
                    )
                )
            sizes_fig.update_layout(barmode="group", title="Размеры кластеров в финальных разбиениях")
            sizes_fig.update_layout(template="plotly_white", height=360)
        else:
            sizes_fig = _empty_figure("Размеры кластеров")

        V_rows = [
            {"state": "pi0", "V": compare.get("V_pi0"), "rule": "both"},
            {"state": "pi*_AD", "V": compare.get("V_ad"), "rule": "AD"},
            {"state": "pi*_ES", "V": compare.get("V_es"), "rule": "ES"},
        ]
        V_fig = go.Figure(
            data=go.Bar(
                x=[str(row["state"]) for row in V_rows],
                y=[float(row.get("V", 0.0) or 0.0) for row in V_rows],
                marker_color=["#6c8ebf", "#4f81bd", "#c0504d"],
                customdata=[str(row["rule"]) for row in V_rows],
                hovertemplate="state=%{x}<br>V=%{y}<br>rule=%{customdata}<extra></extra>",
            )
        )
        V_fig.update_layout(title="Сравнение V(π)")
        V_fig.update_layout(template="plotly_white", height=360)

        compare_summary = (
            f"AD: {traces.get('AD', {}).get('termination', {}).get('reason') if isinstance(traces.get('AD'), Mapping) else 'n/a'}, "
            f"ES: {traces.get('ES', {}).get('termination', {}).get('reason') if isinstance(traces.get('ES'), Mapping) else 'n/a'}."
        )
        return compare_summary, compare_table, sizes_fig, V_fig

    @app.callback(
        Output("thesis-struct-summary", "children"),
        Output("thesis-structure-cards-wrap", "children"),
        Output("thesis-structure-size-fig", "figure"),
        Output("thesis-structure-v-fig", "figure"),
        Output("thesis-drill-cluster-select", "options"),
        Output("thesis-drill-cluster-select", "value"),
        Output("thesis-drill-summary", "children"),
        Output("thesis-drill-members-wrap", "children"),
        Output("thesis-drill-internal-wrap", "children"),
        Output("thesis-drill-external-wrap", "children"),
        Output("thesis-drill-borderline-ad-wrap", "children"),
        Output("thesis-drill-borderline-es-wrap", "children"),
        Input("thesis-dataset-store", "data"),
        Input("thesis-analysis-store", "data"),
        Input("thesis-scenarios-store", "data"),
        Input("thesis-struct-scenario-select", "value"),
        Input("thesis-struct-base-structure-select", "value"),
        Input("thesis-drill-cluster-select", "value"),
    )
    def render_structure_analysis(
        dataset,
        analysis,
        scenarios_store,
        selected_scenario_id,
        selected_structure_kind,
        selected_cluster_id,
    ):
        dataset = dataset if isinstance(dataset, Mapping) else {"meta": {}}
        analysis = analysis if isinstance(analysis, Mapping) else {}
        scenarios_store = scenarios_store if isinstance(scenarios_store, Mapping) else {"scenarios": []}
        scenario = _resolve_scenario_record(str(selected_scenario_id or "__current__"), scenarios_store, analysis, dataset)
        if not isinstance(scenario, Mapping):
            empty = html.Div("Нет данных сценария", className="note")
            return (
                "Нет данных сценария",
                empty,
                _empty_figure("Cluster sizes"),
                _empty_figure("V"),
                [],
                None,
                "Нет данных для drill-down",
                empty,
                empty,
                empty,
                empty,
                empty,
            )

        artifacts = scenario.get("artifacts", {}) if isinstance(scenario.get("artifacts"), Mapping) else {}
        structures = scenario.get("structures", {}) if isinstance(scenario.get("structures"), Mapping) else {}
        traces = scenario.get("traces", {}) if isinstance(scenario.get("traces"), Mapping) else {}
        names = [str(x) for x in artifacts.get("company_names", [])] if isinstance(artifacts.get("company_names"), Sequence) else []
        A = np.asarray(artifacts.get("selected_centered_A", []), dtype=float)
        n = len(names)
        if A.ndim != 2 or A.shape[0] != n or A.shape[1] != n:
            A = np.zeros((n, n), dtype=float)
        if n == 0:
            empty = html.Div("В сценарии нет компаний для структурного анализа.", className="note")
            return (
                f"Сценарий: {scenario.get('name')} [{scenario.get('id')}]",
                empty,
                _empty_figure("Cluster sizes"),
                _empty_figure("V"),
                [],
                None,
                "Нет данных для drill-down",
                empty,
                empty,
                empty,
                empty,
                empty,
            )

        pi0 = structures.get("pi0", []) if isinstance(structures.get("pi0"), Sequence) else []
        pi_ad = structures.get("pi_star_ad", []) if isinstance(structures.get("pi_star_ad"), Sequence) else []
        pi_es = structures.get("pi_star_es", []) if isinstance(structures.get("pi_star_es"), Sequence) else []
        steps_ad = int(((traces.get("AD", {}) or {}).get("num_steps", 0) or 0)) if isinstance(traces.get("AD"), Mapping) else 0
        steps_es = int(((traces.get("ES", {}) or {}).get("num_steps", 0) or 0)) if isinstance(traces.get("ES"), Mapping) else 0

        metric_rows: list[dict[str, Any]] = []
        structure_specs = [
            ("π^(0)", "pi0", pi0, 0),
            ("π*_AD", "pi_star_ad", pi_ad, steps_ad),
            ("π*_ES", "pi_star_es", pi_es, steps_es),
        ]
        for label, kind, partition, steps in structure_specs:
            part = partition if isinstance(partition, Sequence) else []
            ad_metrics = structure_card_metrics(part, A, names, rule="AD", steps_to_stable=steps)
            es_metrics = structure_card_metrics(part, A, names, rule="ES", steps_to_stable=steps)
            metric_rows.append(
                {
                    "structure": label,
                    "kind": kind,
                    "V": round(float(ad_metrics.get("V", 0.0) or 0.0), 6),
                    "num_coalitions": int(ad_metrics.get("num_coalitions", 0) or 0),
                    "sizes": ad_metrics.get("sizes", []),
                    "size_mean": round(float(ad_metrics.get("size_mean", 0.0) or 0.0), 3),
                    "size_median": round(float(ad_metrics.get("size_median", 0.0) or 0.0), 3),
                    "size_max": int(ad_metrics.get("size_max", 0) or 0),
                    "steps_to_stable": int(steps),
                    "u_bar_AD": round(float(ad_metrics.get("u_bar_mean", 0.0) or 0.0), 6),
                    "Var_A_AD": round(float(ad_metrics.get("var_A_mean", 0.0) or 0.0), 6),
                    "u_bar_ES": round(float(es_metrics.get("u_bar_mean", 0.0) or 0.0), 6),
                    "Var_ES": round(float(es_metrics.get("var_A_mean", 0.0) or 0.0), 6),
                }
            )

        cards_table = _table(
            [
                {"name": "structure", "id": "structure"},
                {"name": "V(π)", "id": "V"},
                {"name": "#coalitions", "id": "num_coalitions"},
                {"name": "sizes", "id": "sizes"},
                {"name": "size_mean", "id": "size_mean"},
                {"name": "size_median", "id": "size_median"},
                {"name": "size_max", "id": "size_max"},
                {"name": "steps_to_stable", "id": "steps_to_stable"},
                {"name": "ū_AD", "id": "u_bar_AD"},
                {"name": "Var_A(AD)", "id": "Var_A_AD"},
                {"name": "ū_ES", "id": "u_bar_ES"},
                {"name": "Var_ES", "id": "Var_ES"},
            ],
            metric_rows,
            page_size=6,
        )

        sizes_fig = go.Figure()
        max_rank = 0
        for row in metric_rows:
            sizes = row.get("sizes", [])
            if isinstance(sizes, Sequence):
                max_rank = max(max_rank, len(sizes))
        ranks = [f"#{idx}" for idx in range(1, max_rank + 1)] if max_rank else []
        for row in metric_rows:
            sizes = row.get("sizes", [])
            size_values = [int(sizes[idx]) if isinstance(sizes, Sequence) and idx < len(sizes) else 0 for idx in range(max_rank)]
            sizes_fig.add_trace(go.Bar(name=str(row.get("structure")), x=ranks, y=size_values))
        sizes_fig.update_layout(template="plotly_white", height=360, title="Распределение размеров коалиций", barmode="group")

        v_fig = go.Figure(
            data=go.Bar(
                x=[str(row.get("structure")) for row in metric_rows],
                y=[float(row.get("V", 0.0) or 0.0) for row in metric_rows],
            )
        )
        v_fig.update_layout(template="plotly_white", height=360, title="Сравнение V(π)")

        kind_to_partition = {
            "pi0": pi0,
            "pi_star_ad": pi_ad,
            "pi_star_es": pi_es,
        }
        chosen_kind = str(selected_structure_kind or "pi0")
        partition = kind_to_partition.get(chosen_kind, pi0)
        partition = partition if isinstance(partition, Sequence) else []
        cluster_options = [
            {"label": f"C{idx} (size={len(cluster)})", "value": idx}
            for idx, cluster in enumerate(partition, start=1)
            if isinstance(cluster, Sequence)
        ]
        cluster_values = {int(opt["value"]) for opt in cluster_options}
        selected_cluster = int(selected_cluster_id) if isinstance(selected_cluster_id, (int, float, str)) and str(selected_cluster_id).isdigit() else None
        if selected_cluster not in cluster_values:
            selected_cluster = cluster_options[0]["value"] if cluster_options else None

        if selected_cluster is None:
            drill_summary = "Выберите структуру с непустыми коалициями."
            empty = html.Div("Нет данных для drill-down.", className="note")
            struct_summary = f"Сценарий: {scenario.get('name')} | компаний={len(names)}"
            return (
                struct_summary,
                cards_table,
                sizes_fig,
                v_fig,
                cluster_options,
                selected_cluster,
                drill_summary,
                empty,
                empty,
                empty,
                empty,
                empty,
            )

        drill_rule = "ES" if chosen_kind == "pi_star_es" else "AD"
        drill = coalition_drilldown(partition, int(selected_cluster), A, names, rule=drill_rule)
        summary = drill.get("summary", {}) if isinstance(drill, Mapping) else {}
        border_ad = borderline_candidates(partition, int(selected_cluster), A, names, rule="AD", top_k=15)
        border_es = borderline_candidates(partition, int(selected_cluster), A, names, rule="ES", top_k=15)

        members_table = _table(
            [
                {"name": "player_idx", "id": "player_idx"},
                {"name": "player", "id": "player"},
                {"name": "u_i", "id": "u_i"},
                {"name": "internal_sum_A", "id": "internal_sum_A"},
                {"name": "external_sum_A", "id": "external_sum_A"},
            ],
            drill.get("members", []) if isinstance(drill.get("members"), Sequence) else [],
            page_size=10,
        )
        internal_table = _table(
            [
                {"name": "company_i", "id": "company_i"},
                {"name": "company_j", "id": "company_j"},
                {"name": "a_ij", "id": "a_ij"},
            ],
            (drill.get("internal_links", []) if isinstance(drill.get("internal_links"), Sequence) else [])[:120],
            page_size=8,
        )
        external_table = _table(
            [
                {"name": "inside_company", "id": "inside_company"},
                {"name": "outside_company", "id": "outside_company"},
                {"name": "a_ij", "id": "a_ij"},
            ],
            (drill.get("external_links", []) if isinstance(drill.get("external_links"), Sequence) else [])[:120],
            page_size=8,
        )

        ad_rows = []
        for direction, items in (("incoming", border_ad.get("incoming", [])), ("outgoing", border_ad.get("outgoing", []))):
            if not isinstance(items, Sequence):
                continue
            for row in items:
                if not isinstance(row, Mapping):
                    continue
                ad_rows.append({"direction": direction, **dict(row)})
        es_rows = []
        for direction, items in (("incoming", border_es.get("incoming", [])), ("outgoing", border_es.get("outgoing", []))):
            if not isinstance(items, Sequence):
                continue
            for row in items:
                if not isinstance(row, Mapping):
                    continue
                es_rows.append({"direction": direction, **dict(row)})

        border_columns = [
            {"name": "direction", "id": "direction"},
            {"name": "player", "id": "player"},
            {"name": "source_cluster", "id": "source_cluster"},
            {"name": "target_cluster", "id": "target_cluster"},
            {"name": "delta", "id": "delta"},
            {"name": "u_before", "id": "u_before"},
            {"name": "u_after", "id": "u_after"},
            {"name": "profitable", "id": "profitable"},
        ]
        border_ad_table = _table(border_columns, ad_rows, page_size=10)
        border_es_table = _table(border_columns, es_rows, page_size=10)

        drill_summary = (
            f"{summary.get('cluster_label', '')} | v(C)={float(summary.get('v_C', 0.0) or 0.0):.6f} | "
            f"mean_u={float(summary.get('mean_u', 0.0) or 0.0):.6f} | var={float(summary.get('var_u', 0.0) or 0.0):.6f} | "
            f"rule={summary.get('rule', drill_rule)}"
        )
        struct_summary = f"Сценарий: {scenario.get('name')} [{scenario.get('id')}] | компаний={len(names)} | структуры: π0 / π*_AD / π*_ES"
        return (
            struct_summary,
            cards_table,
            sizes_fig,
            v_fig,
            cluster_options,
            selected_cluster,
            drill_summary,
            members_table,
            internal_table,
            external_table,
            border_ad_table,
            border_es_table,
        )


def create_layout_and_register(app: Any) -> None:
    dataset = load_snapshot()
    scenarios = load_scenarios()
    app.layout = _build_layout(dataset, scenarios)
    register_callbacks(app)


__all__ = ["create_layout_and_register", "register_callbacks"]
