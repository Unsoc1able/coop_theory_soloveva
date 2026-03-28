from __future__ import annotations

"""Smoke-тесты утилит визуализации thesis-dashboard.

Как визуализируется кластеризация в приложении:
- каждая компания отображается точкой на 2D scatter-графике;
- цвет/trace точки соответствует номеру кластера (из DRAC или текущего шага BRD);
- легенда показывает номера кластеров в возрастающем порядке.

Что такое MDS:
- MDS (Multidimensional Scaling, многомерное шкалирование) — способ уложить
  объекты в 2D так, чтобы попарные расстояния между точками максимально
  соответствовали расстояниям, вычисленным из матрицы сходства.

Почему выбран MDS:
- работает с любой симметричной матрицей сходства;
- детерминированен в текущей реализации (классический MDS через спектральное
  разложение), что удобно для воспроизводимых сравнений между вкладками;
- даёт интерпретируемую 2D-карту близости компаний.

Как считается в проекте:
- сначала из сходства S строится матрица расстояний D, где
  D_ij = sqrt(max(0, 1 - S_ij));
- затем используется классический MDS:
  B = -1/2 * J * D^2 * J, где J — центрирующая матрица;
- далее берутся две главные неотрицательные собственные компоненты B для 2D
  координат точек.
"""

import plotly.graph_objects as go

from app.thesis import dashboard


class _DummyPandas:
    pass


def test_patch_plotly_pandas_guard_handles_partial_module() -> None:
    from _plotly_utils import basevalidators as bv

    original_pd = getattr(bv, "pd", None)
    try:
        bv.pd = _DummyPandas()
        dashboard._patch_plotly_pandas_guard()
        assert getattr(bv, "pd", None) is None
    finally:
        bv.pd = original_pd


def test_bar_counts_builds_figure_without_plotly_express() -> None:
    fig = dashboard._bar_counts({"A": 3, "B": 1}, "Test")
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1


def test_empty_figure_is_renderable() -> None:
    fig = dashboard._empty_figure("Title")
    assert isinstance(fig, go.Figure)
    assert fig.layout.title.text == "Title"


def test_scatter_from_coords_sorts_clusters_and_sets_legend_title() -> None:
    fig = dashboard._scatter_from_coords(
        coords=[[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]],
        names=["A", "B", "C"],
        labels=["10", "2", "1"],
        title="Scatter",
    )
    assert [str(trace.name) for trace in fig.data] == ["1", "2", "10"]
    assert fig.layout.legend.title.text == "Кластер"


def test_structure_option_sort_key_orders_pi0_then_ad_then_es() -> None:
    values = [
        "s2::pi_star_es",
        "s1::pi_star_ad",
        "s1::pi0",
        "s1::pi_star_es",
    ]
    sorted_values = sorted(values, key=dashboard._structure_option_sort_key)
    assert sorted_values == ["s1::pi0", "s1::pi_star_ad", "s1::pi_star_es", "s2::pi_star_es"]


def test_dpair_heatmap_handles_nan_cells() -> None:
    fig = dashboard._dpair_heatmap(
        matrix=[
            [0.0, 0.2],
            [0.2, float("nan")],
        ],
        labels=["A", "B"],
        reasons=[
            ["", ""],
            ["", "different company universe"],
        ],
    )
    assert isinstance(fig, go.Figure)
    assert fig.layout.title.text == "Попарная матрица d_pair"
