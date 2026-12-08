import argparse
import logging

from dash import Dash
from dash_bootstrap_components.themes import BOOTSTRAP

from .logging_utils import configure_logging, get_logger
from .src.components import image
from .src.components.layout import create_layout, default_data_dir

logger = get_logger("app")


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
    verbose: bool = False,
) -> None:
    configure_logging(
        level=logging.DEBUG if verbose else logging.INFO,
        include_cellpose=verbose,
    )
    resolved_dir = default_data_dir(data_dir)
    device_type, _ = image.resolve_device("auto")
    logger.info(
        "Starting RPEgment web app on http://%s:%d (data_dir=%s, device=%s)",
        host,
        port,
        resolved_dir,
        device_type,
    )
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
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose debug logging in the terminal.",
    )
    args = parser.parse_args()
    run(
        debug=args.debug,
        port=args.port,
        host=args.host,
        data_dir=args.data_dir,
        verbose=args.verbose,
    )
