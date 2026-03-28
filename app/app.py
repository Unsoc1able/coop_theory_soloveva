"""Convenience entry-point for running the thesis Dash development server."""

from . import app, create_app


if __name__ == "__main__":
    dash_app = app or create_app()
    dash_app.run(debug=True, host="0.0.0.0", port=8050)
