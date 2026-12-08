import time

from dash import Dash, Input, Output, State, ctx, dcc, html
from dash.exceptions import PreventUpdate
import dash_bootstrap_components as dbc

from ...logging_utils import format_duration, get_logger
from . import ids, image

logger = get_logger("ui.segment")


def render(app: Dash) -> html.Section:
    @app.callback(
        [
            Output(ids.BACKUP_SEGMENT, "data", allow_duplicate=True),
            Output(ids.STORE_UNDO, "data", allow_duplicate=True),
            Output(ids.UPLOAD_SEGMENT, "contents"),
            Output(ids.UPLOAD_SEGMENT_DROP, "contents"),
            Output(ids.UPLOAD_SEGMENT_OVERLAY, "contents"),
        ],
        [
            Input(ids.UPLOAD_SEGMENT, "contents"),
            Input(ids.UPLOAD_SEGMENT_DROP, "contents"),
            Input(ids.UPLOAD_SEGMENT_OVERLAY, "contents"),
        ],
        [
            State(ids.UPLOAD_SEGMENT, "filename"),
            State(ids.UPLOAD_SEGMENT_DROP, "filename"),
            State(ids.UPLOAD_SEGMENT_OVERLAY, "filename"),
        ],
        prevent_initial_call=True,
    )
    def handle_segment_upload(
        btn_contents: str | None,
        drop_contents: str | None,
        overlay_contents: str | None,
        btn_name: str | None,
        drop_name: str | None,
        overlay_name: str | None,
    ):
        trigger = ctx.triggered_id
        if trigger == ids.UPLOAD_SEGMENT:
            contents, filename = btn_contents, btn_name
        elif trigger == ids.UPLOAD_SEGMENT_DROP:
            contents, filename = drop_contents, drop_name
        elif trigger == ids.UPLOAD_SEGMENT_OVERLAY:
            contents, filename = overlay_contents, overlay_name
        else:
            raise PreventUpdate

        if contents is None:
            raise PreventUpdate

        t0 = time.perf_counter()
        segment_rgb = image.decode(contents, filename=filename)
        height, width = segment_rgb.shape[:2]
        encoded = image.encode(segment_rgb)
        logger.info(
            "Uploaded segmentation mask %s (%dx%d) in %s",
            filename or "uploaded",
            width,
            height,
            format_duration(time.perf_counter() - t0),
        )
        return encoded, [], None, None, None

    @app.callback(
        [
            Output(ids.IMAGE_SEGMENT, "figure"),
            Output(ids.EMPTY_OVERLAY_SEGMENT, "className"),
        ],
        [
            Input(ids.BACKUP_SEGMENT, "data"),
            Input(ids.CHECKLIST_OVERLAP, "value"),
            Input(ids.DROPDOWN_CHANNEL, "value"),
            Input(ids.INPUT_CHANNEL_COLOR, "value"),
        ],
        State(ids.STORE_RAW, "data"),
        prevent_initial_call=True,
    )
    def render_segment_figure(
        backup: str | None,
        overlap_vals: list[str] | None,
        channel: str | None,
        custom_hex: str | None,
        raw_store: dict | None,
    ):
        if not backup:
            return image.make_empty(""), "plot-empty-overlay"

        segment_rgb = image.decode(backup)
        height, width = segment_rgb.shape[:2]

        if overlap_vals and raw_store:
            raw_rgb = image.decode(raw_store["uri"])
            blended = image.overlap(
                raw_rgb,
                segment_rgb,
                channel=channel or "auto",
                custom_hex=custom_hex,
            )
            display_uri = image.encode(blended)
        else:
            display_uri = backup

        fig = image.plot_uri(display_uri, width, height, draw_tools=True)
        return fig, "plot-empty-overlay plot-empty-overlay--hidden"

    @app.callback(
        [
            Output(ids.BACKUP_SEGMENT, "data", allow_duplicate=True),
            Output(ids.STORE_UNDO, "data", allow_duplicate=True),
            Output(ids.IMAGE_SEGMENT, "clickData"),
        ],
        [
            Input(ids.BUTTON_APPLY_SHAPES, "n_clicks"),
            Input(ids.IMAGE_SEGMENT, "clickData"),
        ],
        [
            State(ids.BACKUP_SEGMENT, "data"),
            State(ids.IMAGE_SEGMENT, "figure"),
            State(ids.STORE_UNDO, "data"),
        ],
        prevent_initial_call=True,
    )
    def apply_drawn_shapes(
        _,
        __,
        backup: str | None,
        segment_fig: dict | None,
        undo_stack: list[str] | None,
    ):
        if not backup:
            raise PreventUpdate

        shapes = (segment_fig or {}).get("layout", {}).get("shapes") or []
        paths = [s["path"] for s in shapes if isinstance(s, dict) and s.get("path")]
        if not paths:
            raise PreventUpdate

        t0 = time.perf_counter()
        segment_rgb = image.decode(backup)
        for path in paths:
            segment_rgb = image.modify_segmentation(segment_rgb, path)

        new_backup = image.encode(segment_rgb)
        history = list(undo_stack or [])
        history.append(backup)
        logger.info(
            "Applied %d drawn shape(s) to mask in %s",
            len(paths),
            format_duration(time.perf_counter() - t0),
        )
        return new_backup, history[-20:], None

    @app.callback(
        [
            Output(ids.BACKUP_SEGMENT, "data", allow_duplicate=True),
            Output(ids.STORE_UNDO, "data", allow_duplicate=True),
        ],
        Input(ids.BUTTON_UNDO, "n_clicks"),
        State(ids.STORE_UNDO, "data"),
        prevent_initial_call=True,
    )
    def undo_last_edit(_, undo_stack: list[str] | None):
        if not undo_stack:
            raise PreventUpdate
        history = list(undo_stack)
        previous = history.pop()
        logger.info("Reverted mask edit (%d undo step(s) remaining)", len(history))
        return previous, history

    @app.callback(
        Output(ids.BUTTON_UNDO, "disabled"),
        Input(ids.STORE_UNDO, "data"),
    )
    def sync_undo_disabled(undo_stack: list[str] | None) -> bool:
        return not bool(undo_stack)

    @app.callback(
        Output(ids.DOWNLOAD, "data", allow_duplicate=True),
        Input(ids.BUTTON_DOWNLOAD, "n_clicks"),
        State(ids.BACKUP_SEGMENT, "data"),
        prevent_initial_call=True,
    )
    def download_segment(_, backup: str | None):
        if not backup:
            raise PreventUpdate
        image_bytes = image._decode(backup)
        logger.info("Downloading segmentation mask PNG (%.1f KB)", len(image_bytes) / 1024.0)
        return dcc.send_bytes(
            lambda buf: buf.write(image_bytes),
            filename="rpegment_segment.png",
            type="image/png",
        )

    return html.Section(
        className="panel-card",
        children=[
            html.Div(
                className="panel-header panel-header--compact",
                children=[
                    html.Div(
                        className="panel-title-group",
                        children=[
                            html.H2("Segmentation Mask", className="panel-title"),
                            html.Button(
                                "i",
                                id=ids.BUTTON_SEGMENT_INFO,
                                className="icon-btn",
                                type="button",
                                title="Mask editing tips",
                                **{"aria-label": "Mask editing tips"},
                            ),
                            dbc.Popover(
                                id=ids.POPOVER_SEGMENT_INFO,
                                target=ids.BUTTON_SEGMENT_INFO,
                                trigger="legacy",
                                placement="bottom-start",
                                children=[
                                    dbc.PopoverHeader("Interactive Mask Editing"),
                                    dbc.PopoverBody(
                                        html.Ul(
                                            className="tip-list",
                                            children=[
                                                html.Li(
                                                    "Select Draw closed freeform in the plot toolbar to outline or split cells."
                                                ),
                                                html.Li(
                                                    "Click Apply (or click inside the image) to commit drawn boundaries."
                                                ),
                                                html.Li(
                                                    "Use Undo to revert edits (up to 20 steps), or toggle Overlap to inspect against the signal channel."
                                                ),
                                            ],
                                        )
                                    ),
                                ],
                            ),
                        ],
                    ),
                    html.Div(
                        className="toolbar",
                        children=[
                            dcc.Checklist(
                                id=ids.CHECKLIST_OVERLAP,
                                className="overlap-checklist",
                                options=[{"label": html.Span("Overlap"), "value": "overlap"}],
                                value=[],
                            ),
                            dcc.Upload(
                                id=ids.UPLOAD_SEGMENT,
                                multiple=False,
                                children=html.Button(
                                    "Upload",
                                    className="rpe-btn rpe-btn--secondary",
                                    type="button",
                                ),
                            ),
                            html.Button(
                                "Apply",
                                id=ids.BUTTON_APPLY_SHAPES,
                                className="rpe-btn rpe-btn--secondary",
                                type="button",
                                title="Apply drawn closed paths to the mask",
                            ),
                            html.Button(
                                "Undo",
                                id=ids.BUTTON_UNDO,
                                className="rpe-btn rpe-btn--secondary",
                                type="button",
                                disabled=True,
                            ),
                            dcc.Loading(
                                id=ids.LOADING_DOWNLOAD,
                                type="circle",
                                children=html.Button(
                                    "PNG",
                                    id=ids.BUTTON_DOWNLOAD,
                                    className="rpe-btn rpe-btn--secondary",
                                    type="button",
                                    title="Download segmentation mask as PNG",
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
                        id=ids.UPLOAD_SEGMENT_DROP,
                        disable_click=True,
                        multiple=False,
                        className="plot-drop-zone",
                        className_active="plot-drop-zone--active",
                        children=[
                            html.Div(
                                className="graph-frame",
                                children=[
                                    image.render(
                                        ids.IMAGE_SEGMENT,
                                        height="420px",
                                        empty_message="",
                                    )
                                ],
                            )
                        ],
                    ),
                    html.Div(
                        id=ids.EMPTY_OVERLAY_SEGMENT,
                        className="plot-empty-overlay",
                        children=[
                            dcc.Upload(
                                id=ids.UPLOAD_SEGMENT_OVERLAY,
                                multiple=False,
                                className="overlay-drop-card",
                                className_active="overlay-drop-card--active",
                                children=html.Div(
                                    className="overlay-drop-content",
                                    children=[
                                        html.Span(
                                            "Drop segmentation mask here or click to browse",
                                            className="overlay-drop-title",
                                        ),
                                        html.Span(
                                            "Or click Segment on the raw confocal panel",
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
