"""Dash application factory for the thesis dashboard."""

from __future__ import annotations


def create_app():
    """Create and configure the single-page Dash application instance."""

    from dash import Dash

    from .thesis.dashboard import create_layout_and_register

    app = Dash(
        __name__,
        suppress_callback_exceptions=True,
        title="Диплом: кооперативно-игровая кластеризация",
    )
    create_layout_and_register(app)
    return app


app = None  # pragma: no cover - instantiated lazily by `app.app`
server = None  # pragma: no cover
