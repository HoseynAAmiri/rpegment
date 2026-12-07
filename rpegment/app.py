import argparse

from dash import Dash
from dash_bootstrap_components.themes import BOOTSTRAP

from .src.components.layout import create_layout


def create_app(data_dir: str | None = None) -> Dash:
    app = Dash(__name__, external_stylesheets=[BOOTSTRAP])
    app.title = "RPEgment"
    app.layout = create_layout(app, initial_data_dir=data_dir)
    return app


def run(
    debug: bool = False,
    port: int = 8050,
    host: str = "127.0.0.1",
    data_dir: str | None = None,
) -> None:
    app = create_app(data_dir=data_dir)
    app.run(debug=debug, port=port, host=host)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the RPEgment web application.")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind.")
    parser.add_argument("--port", type=int, default=8001, help="Port to listen on.")
    parser.add_argument("--debug", action="store_true", help="Enable Dash debug mode.")
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Initial dataset directory for the header file selector.",
    )
    args = parser.parse_args()
    run(debug=args.debug, port=args.port, host=args.host, data_dir=args.data_dir)
