import time

from dash import Dash, Input, Output, State, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate

from ...logging_utils import format_duration, get_logger
from . import ids, image

logger = get_logger("ui.raw")

CHANNEL_OPTIONS = [
    {"label": "Auto", "value": "auto"},
    {"label": "Red", "value": "red"},
    {"label": "Green", "value": "green"},
    {"label": "Blue", "value": "blue"},
    {"label": "Orange", "value": "orange"},
    {"label": "Yellow", "value": "yellow"},
    {"label": "Cyan", "value": "cyan"},
    {"label": "Magenta", "value": "magenta"},
    {"label": "Violet", "value": "violet"},
    {"label": "Grayscale", "value": "gray"},
    {"label": "Custom…", "value": "custom"},
]


def render(app: Dash) -> html.Section:
    @app.callback(
        [
            Output(ids.STORE_RAW, "data", allow_duplicate=True),
            Output(ids.BACKUP_SEGMENT, "data", allow_duplicate=True),
            Output(ids.STORE_UNDO, "data", allow_duplicate=True),
            Output(ids.UPLOAD_RAW, "contents"),
            Output(ids.UPLOAD_RAW_DROP, "contents"),
            Output(ids.UPLOAD_RAW_OVERLAY, "contents"),
        ],
        [
            Input(ids.UPLOAD_RAW, "contents"),
            Input(ids.UPLOAD_RAW_DROP, "contents"),
            Input(ids.UPLOAD_RAW_OVERLAY, "contents"),
        ],
        [
            State(ids.UPLOAD_RAW, "filename"),
            State(ids.UPLOAD_RAW_DROP, "filename"),
            State(ids.UPLOAD_RAW_OVERLAY, "filename"),
        ],
        prevent_initial_call=True,
    )
    def handle_raw_upload(
        btn_contents: str | None,
        drop_contents: str | None,
        overlay_contents: str | None,
        btn_name: str | None,
        drop_name: str | None,
        overlay_name: str | None,
    ):
        trigger = ctx.triggered_id
        if trigger == ids.UPLOAD_RAW:
            contents, filename = btn_contents, btn_name
        elif trigger == ids.UPLOAD_RAW_DROP:
            contents, filename = drop_contents, drop_name
        elif trigger == ids.UPLOAD_RAW_OVERLAY:
            contents, filename = overlay_contents, overlay_name
        else:
            raise PreventUpdate

        if contents is None:
            raise PreventUpdate

        t0 = time.perf_counter()
        rgb = image.decode(contents, filename=filename)
        height, width = rgb.shape[:2]
        raw_store = {
            "uri": image.encode(rgb),
            "width": width,
            "height": height,
            "name": filename or "uploaded",
        }
        logger.info(
            "Uploaded raw image %s (%dx%d) in %s",
            raw_store["name"],
            width,
            height,
            format_duration(time.perf_counter() - t0),
        )
        return raw_store, None, [], None, None, None

    @app.callback(
        [
            Output(ids.IMAGE_RAW, "figure"),
            Output(ids.EMPTY_OVERLAY_RAW, "className"),
        ],
        Input(ids.STORE_RAW, "data"),
        prevent_initial_call=True,
    )
    def render_raw_figure(raw_store: dict | None):
        if not raw_store:
            return image.make_empty(""), "plot-empty-overlay"
        fig = image.plot_uri(
            raw_store["uri"],
            raw_store["width"],
            raw_store["height"],
            draw_tools=False,
        )
        return fig, "plot-empty-overlay plot-empty-overlay--hidden"

    @app.callback(
        Output(ids.INPUT_CHANNEL_COLOR, "style"),
        Input(ids.DROPDOWN_CHANNEL, "value"),
    )
    def toggle_custom_color(channel: str | None) -> dict[str, str]:
        if channel == "custom":
            return {"display": "inline-block"}
        return {"display": "none"}

    @app.callback(
        [
            Output(ids.BACKUP_SEGMENT, "data", allow_duplicate=True),
            Output(ids.STORE_UNDO, "data", allow_duplicate=True),
            Output(ids.BUTTON_SEGMENT, "children"),
        ],
        Input(ids.BUTTON_SEGMENT, "n_clicks"),
        [
            State(ids.STORE_RAW, "data"),
            State(ids.INPUT_DIAMETER, "value"),
            State(ids.DROPDOWN_CHANNEL, "value"),
            State(ids.INPUT_CHANNEL_COLOR, "value"),
        ],
        prevent_initial_call=True,
    )
    def run_segmentation(
        _,
        raw_store: dict | None,
        diameter: float | None,
        channel: str | None,
        custom_hex: str | None,
    ):
        if not raw_store:
            raise PreventUpdate
        t0 = time.perf_counter()
        name = raw_store.get("name", "image")
        logger.info(
            "Segment button clicked for %s (%sx%s, channel=%s, diameter=%s)",
            name,
            raw_store.get("width", "?"),
            raw_store.get("height", "?"),
            channel or "auto",
            diameter if diameter else "auto",
        )
        raw_rgb = image.decode(raw_store["uri"])
        segment_rgb = image.segment(
            raw_rgb,
            diameter=diameter,
            channel=channel or "auto",
            custom_hex=custom_hex,
        )
        encoded = image.encode(segment_rgb)
        logger.info(
            "Segmentation request completed for %s in %s",
            name,
            format_duration(time.perf_counter() - t0),
        )
        return encoded, [], no_update

    return html.Section(
        className="panel-card",
        children=[
            html.Div(
                className="panel-header panel-header--compact",
                children=[
                    html.H2("Raw Confocal", className="panel-title"),
                    html.Div(
                        className="toolbar",
                        children=[
                            html.Div(
                                className="field-group",
                                children=[
                                    html.Label(
                                        "Signal",
                                        htmlFor=ids.DROPDOWN_CHANNEL,
                                        className="field-label",
                                    ),
                                    dcc.Dropdown(
                                        id=ids.DROPDOWN_CHANNEL,
                                        className="channel-dropdown",
                                        options=CHANNEL_OPTIONS,
                                        value="auto",
                                        clearable=False,
                                    ),
                                    dcc.Input(
                                        id=ids.INPUT_CHANNEL_COLOR,
                                        type="color",
                                        value="#ff8000",
                                        className="color-swatch-input",
                                        style={"display": "none"},
                                    ),
                                ],
                            ),
                            dcc.Input(
                                id=ids.INPUT_DIAMETER,
                                className="dash-input dash-input--compact",
                                type="number",
                                min=5,
                                max=500,
                                step=1,
                                placeholder="Dia: Auto",
                            ),
                            dcc.Upload(
                                id=ids.UPLOAD_RAW,
                                multiple=False,
                                children=html.Button(
                                    "Upload",
                                    className="rpe-btn rpe-btn--secondary",
                                    type="button",
                                ),
                            ),
                            dcc.Loading(
                                id=ids.LOADING_SEGMENT,
                                type="circle",
                                children=html.Button(
                                    "Segment",
                                    id=ids.BUTTON_SEGMENT,
                                    className="rpe-btn rpe-btn--primary",
                                    type="button",
                                ),
                            ),
                        ],
                    ),
                ],
            ),
            html.Div(
                className="plot-drop-wrapper",
                children=[
                    dcc.Upload(
                        id=ids.UPLOAD_RAW_DROP,
                        disable_click=True,
                        multiple=False,
                        className="plot-drop-zone",
                        className_active="plot-drop-zone--active",
                        children=[
                            html.Div(
                                className="graph-frame",
                                children=[
                                    image.render(
                                        ids.IMAGE_RAW,
                                        height="420px",
                                        empty_message="",
                                    )
                                ],
                            )
                        ],
                    ),
                    html.Div(
                        id=ids.EMPTY_OVERLAY_RAW,
                        className="plot-empty-overlay",
                        children=[
                            dcc.Upload(
                                id=ids.UPLOAD_RAW_OVERLAY,
                                multiple=False,
                                className="overlay-drop-card",
                                className_active="overlay-drop-card--active",
                                children=html.Div(
                                    className="overlay-drop-content",
                                    children=[
                                        html.Span(
                                            "Drop confocal image here or click to browse",
                                            className="overlay-drop-title",
                                        ),
                                        html.Span(
                                            ".tif · .png · .jpg · .czi — or select a sample above",
                                            className="overlay-drop-sub",
                                        ),
                                    ],
                                ),
                            )
                        ],
                    ),
                ],
            ),
        ],
    )
