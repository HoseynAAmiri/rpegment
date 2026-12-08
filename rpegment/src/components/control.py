import hashlib
import time

from dash import Dash, Input, Output, State, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate
import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd

from ...cell import Cell
from ...logging_utils import format_duration, get_logger
from . import ids, image

logger = get_logger("ui.analysis")

METRIC_LABELS: dict[str, str] = {
    "Label": "Cell Label (ID)",
    "X": "Centroid X (px)",
    "Y": "Centroid Y (px)",
    "Area": "Area (px²)",
    "Peri": "Perimeter (px)",
    "Feret": "Max Feret Diameter (px)",
    "MinFeret": "Min Feret Diameter (px)",
    "EllipMaj": "Ellipse Major Axis (px)",
    "Width": "Bounding Width (px)",
    "Height": "Bounding Height (px)",
    "Solidity": "Solidity",
    "Neighbors": "Neighbor Count",
    "AoP": "Area / Perimeter (AoP)",
    "FeretAR": "Feret Aspect Ratio (FeretAR)",
    "Compactness": "Compactness",
    "Extent": "Extent",
    "A_hull": "Convex Hull Area (A_hull)",
    "P_hull": "Hexagon Perimeter from Hull (P_hull)",
    "PoN": "Perimeter / Neighbors (PoN)",
    "Poly_SR": "Polygonality Side Ratio (Poly_SR)",
    "Poly_AR": "Polygonality Area Ratio (Poly_AR)",
    "Poly_Ave": "Polygonality Average (Poly_Ave)",
    "Hex_SR": "Hexagonality Side Ratio (Hex_SR)",
    "Hex_AR": "Hexagonality Area Ratio (Hex_AR)",
    "Hex_Ave": "Hexagonality Average (Hex_Ave)",
}

COLORSCALES = ["Turbo", "Viridis", "Plasma", "Cividis", "Rainbow"]


def _stat_card(label: str, value: str) -> html.Div:
    return html.Div(
        className="stat-card",
        children=[
            html.Span(label, className="stat-label"),
            html.Span(value, className="stat-value"),
        ],
    )


def _build_stats_cards(
    total_cells: int,
    kept_cells: int,
    values: np.ndarray,
) -> list[html.Div]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return [
            _stat_card("Cells Kept", f"{kept_cells} / {total_cells}"),
            _stat_card("Valid", "0"),
            _stat_card("Mean", "—"),
            _stat_card("Median", "—"),
            _stat_card("Std Dev", "—"),
            _stat_card("Range", "—"),
        ]

    return [
        _stat_card("Cells Kept", f"{kept_cells} / {total_cells}"),
        _stat_card("Valid", f"{finite.size}"),
        _stat_card("Mean", f"{np.mean(finite):.3g}"),
        _stat_card("Median", f"{np.median(finite):.3g}"),
        _stat_card("Std Dev", f"{np.std(finite):.3g}"),
        _stat_card("Range", f"{np.min(finite):.3g} – {np.max(finite):.3g}"),
    ]


def resolve_histogram_selection(
    selected_data: dict | None,
    cells: list[Cell],
    metric: str,
) -> list[int]:
    if not selected_data:
        return []

    finite_items: list[tuple[int, float]] = []
    for cell in cells:
        val = float(getattr(cell, metric))
        if np.isfinite(val):
            finite_items.append((cell.Label, val))

    if not finite_items:
        return []

    labels_out: set[int] = set()
    for pt in selected_data.get("points") or []:
        if not isinstance(pt, dict):
            continue
        point_nums = pt.get("pointNumbers")
        if isinstance(point_nums, list):
            for idx in point_nums:
                if isinstance(idx, int) and 0 <= idx < len(finite_items):
                    labels_out.add(finite_items[idx][0])
        elif isinstance(pt.get("pointNumber"), int):
            idx = pt["pointNumber"]
            if 0 <= idx < len(finite_items):
                labels_out.add(finite_items[idx][0])

    if not labels_out:
        x_range = (selected_data.get("range") or {}).get("x")
        if isinstance(x_range, (list, tuple)) and len(x_range) == 2:
            lo, hi = sorted((float(x_range[0]), float(x_range[1])))
            for lbl, val in finite_items:
                if lo <= val <= hi:
                    labels_out.add(lbl)

    return sorted(labels_out)


def resolve_heatmap_selection(
    selected_data: dict | None,
    kept_label_set: set[int],
) -> list[int]:
    if not selected_data:
        return []

    labels_out: set[int] = set()
    for pt in selected_data.get("points") or []:
        if not isinstance(pt, dict):
            continue
        cdata = pt.get("customdata")
        if cdata is None:
            continue
        try:
            lbl = int(cdata)
        except (TypeError, ValueError):
            continue
        if lbl in kept_label_set:
            labels_out.add(lbl)

    return sorted(labels_out)


def resolve_heatmap_click(
    click_data: dict | None,
    analysis: image.SegmentationAnalysis,
    kept_label_set: set[int],
) -> int | None:
    if not click_data:
        return None
    points = click_data.get("points") or []
    if not points or not isinstance(points[0], dict):
        return None

    pt = points[0]
    candidate: int | None = None
    if pt.get("customdata") is not None:
        try:
            candidate = int(pt["customdata"])
        except (TypeError, ValueError):
            candidate = None
    elif pt.get("x") is not None and pt.get("y") is not None:
        col = int(round(float(pt["x"])))
        row = analysis.height - 1 - int(round(float(pt["y"])))
        if 0 <= row < analysis.height and 0 <= col < analysis.width:
            candidate = int(analysis.labels[row, col])

    if candidate is not None and candidate in kept_label_set:
        return candidate
    return None


def render(app: Dash) -> html.Div:
    @app.callback(
        Output(ids.STORE_SELECTION, "data"),
        [
            Input(ids.ANALYSIS_HISTOGRAM, "selectedData"),
            Input(ids.IMAGE_ANALYSIS, "selectedData"),
            Input(ids.IMAGE_ANALYSIS, "clickData"),
            Input(ids.BUTTON_CLEAR_FILTER, "n_clicks"),
            Input(ids.BACKUP_SEGMENT, "data"),
            Input(ids.DROPDOWN_ANALYSIS, "value"),
            Input(ids.INPUT_PIXEL, "value"),
        ],
        [
            State(ids.STORE_SELECTION, "data"),
            State(ids.BACKUP_SEGMENT, "data"),
            State(ids.DROPDOWN_ANALYSIS, "value"),
            State(ids.INPUT_PIXEL, "value"),
        ],
        prevent_initial_call=True,
    )
    def update_selection(
        hist_selected: dict | None,
        map_selected: dict | None,
        map_click: dict | None,
        _clear_clicks,
        _backup_in: str | None,
        _metric_in: str,
        _pixel_in: int | None,
        current_selection: dict | None,
        backup: str | None,
        metric: str,
        pixel: int | None,
    ):
        trigger = ctx.triggered_id
        if trigger in (
            ids.BACKUP_SEGMENT,
            ids.DROPDOWN_ANALYSIS,
            ids.INPUT_PIXEL,
            ids.BUTTON_CLEAR_FILTER,
        ):
            return None

        if not backup:
            return None

        analysis = image.analyze_segmentation_cached(backup)
        cells = image.filter_border_cells(analysis, pixel)
        kept_label_set = {c.Label for c in cells}

        if trigger == ids.ANALYSIS_HISTOGRAM:
            labels = resolve_histogram_selection(hist_selected, cells, metric)
            if labels:
                return {"source": "histogram", "mode": "box", "labels": labels}
            if current_selection and current_selection.get("source") == "histogram":
                return None
            raise PreventUpdate

        if trigger == ids.IMAGE_ANALYSIS:
            # Distinguish selectedData vs clickData via triggered property
            prop_id = ctx.triggered[0]["prop_id"] if ctx.triggered else ""
            if prop_id.endswith(".selectedData"):
                labels = resolve_heatmap_selection(map_selected, kept_label_set)
                if labels:
                    return {"source": "heatmap", "mode": "box", "labels": labels}
                if (
                    current_selection
                    and current_selection.get("source") == "heatmap"
                    and current_selection.get("mode") == "box"
                ):
                    return None
                raise PreventUpdate

            clicked = resolve_heatmap_click(map_click, analysis, kept_label_set)
            if clicked is None:
                if current_selection:
                    return None
                raise PreventUpdate
            if current_selection and current_selection.get("labels") == [clicked]:
                return None
            return {"source": "heatmap", "mode": "click", "labels": [clicked]}

        raise PreventUpdate

    @app.callback(
        [
            Output(ids.IMAGE_ANALYSIS, "figure"),
            Output(ids.ANALYSIS_HISTOGRAM, "figure"),
            Output(ids.ANALYSIS_STATS, "children"),
            Output(ids.BUTTON_STATS, "children"),
            Output(ids.BUTTON_CLEAR_FILTER, "style"),
            Output(ids.BUTTON_CLEAR_FILTER, "children"),
        ],
        [
            Input(ids.BACKUP_SEGMENT, "data"),
            Input(ids.DROPDOWN_ANALYSIS, "value"),
            Input(ids.DROPDOWN_COLORSCALE, "value"),
            Input(ids.INPUT_PIXEL, "value"),
            Input(ids.STORE_SELECTION, "data"),
        ],
        prevent_initial_call=True,
    )
    def update_analysis(
        backup: str | None,
        metric: str,
        colorscale: str,
        pixel: int | None,
        selection: dict | None,
    ):
        if not backup:
            return (
                image.make_empty("Load a sample or segment an image to inspect morphology"),
                image.make_empty("Metric distribution will appear here"),
                _build_stats_cards(0, 0, np.array([], dtype=np.float64)),
                "Stats ▾",
                {"display": "none"},
                "Clear",
            )

        t0 = time.perf_counter()
        analysis = image.analyze_segmentation_cached(backup)
        cells = image.filter_border_cells(analysis, pixel)
        metric_label = METRIC_LABELS.get(metric, metric)
        all_values = np.array([getattr(cell, metric) for cell in cells], dtype=np.float64)
        finite_all = all_values[np.isfinite(all_values)]
        zmin = float(np.min(finite_all)) if finite_all.size > 0 else None
        zmax = float(np.max(finite_all)) if finite_all.size > 0 else None

        backup_hash = hashlib.blake2b(backup.encode("ascii"), digest_size=8).hexdigest()
        base_rev = f"{backup_hash}:{metric}:{pixel}"

        selected_labels_list = (
            selection.get("labels") if isinstance(selection, dict) else None
        )
        if selected_labels_list:
            selected_set = set(int(lbl) for lbl in selected_labels_list)
            active_cells = [c for c in cells if c.Label in selected_set]
        else:
            selected_set = None
            active_cells = cells

        if selected_set and active_cells:
            sel_source = (
                selection.get("source", "active")
                if isinstance(selection, dict)
                else "active"
            )
            sel_mode = (
                selection.get("mode", "box")
                if isinstance(selection, dict)
                else "box"
            )
            rev_state = f"{base_rev}:{sel_source}:{sel_mode}"
            if (
                ctx.triggered_id == ids.STORE_SELECTION
                and sel_source == "heatmap"
                and sel_mode == "box"
            ):
                heatmap_fig = no_update
            else:
                silhouette_uri = image.build_silhouette_uri(analysis.labels, cells)
                label_map_uri = image.build_label_map_uri(analysis.labels, active_cells)
                heatmap_array = image.get_image_by(metric, analysis.labels, active_cells)
                heatmap_fig = image.plot_heatmap(
                    heatmap_array,
                    colorscale=colorscale or "Turbo",
                    metric_label=metric_label,
                    zmin=zmin,
                    zmax=zmax,
                    cells=cells,
                    active_cells=active_cells,
                    metric_name=metric,
                    silhouette_uri=silhouette_uri,
                    label_map_uri=label_map_uri,
                    uirevision=rev_state,
                )

            active_values = np.array(
                [getattr(cell, metric) for cell in active_cells],
                dtype=np.float64,
            )
            if (
                ctx.triggered_id == ids.STORE_SELECTION
                and sel_source == "histogram"
            ):
                hist_fig = no_update
            else:
                hist_fig = image.plot_histogram(
                    all_values,
                    metric_label=metric_label,
                    selected_values=active_values,
                    uirevision=rev_state,
                )

            stats_cards = _build_stats_cards(len(analysis.cells), len(active_cells), active_values)
            stats_btn_label = f"Stats · {len(active_cells)} / {len(cells)} ▾"
            clear_style = {"display": "inline-flex"}
            clear_label = f"Clear ({len(active_cells)})"
            logger.debug(
                "Updated filtered analysis view (metric=%s, active=%d/%d) in %s",
                metric,
                len(active_cells),
                len(cells),
                format_duration(time.perf_counter() - t0),
            )
            return (
                heatmap_fig,
                hist_fig,
                stats_cards,
                stats_btn_label,
                clear_style,
                clear_label,
            )

        rev_none = f"{base_rev}:none"
        label_map_uri = image.build_label_map_uri(analysis.labels, cells)
        heatmap_array = image.get_image_by(metric, analysis.labels, cells)
        heatmap_fig = image.plot_heatmap(
            heatmap_array,
            colorscale=colorscale or "Turbo",
            metric_label=metric_label,
            zmin=zmin,
            zmax=zmax,
            cells=cells,
            active_cells=cells,
            metric_name=metric,
            label_map_uri=label_map_uri,
            uirevision=rev_none,
        )
        hist_fig = image.plot_histogram(
            all_values,
            metric_label=metric_label,
            selected_values=None,
            uirevision=rev_none,
        )
        stats_cards = _build_stats_cards(len(analysis.cells), len(cells), all_values)
        stats_btn_label = f"Stats · {len(cells)} cells ▾"
        logger.debug(
            "Updated analysis view (metric=%s, cells=%d) in %s",
            metric,
            len(cells),
            format_duration(time.perf_counter() - t0),
        )
        return (
            heatmap_fig,
            hist_fig,
            stats_cards,
            stats_btn_label,
            {"display": "none"},
            "Clear",
        )

    @app.callback(
        Output(ids.DOWNLOAD, "data", allow_duplicate=True),
        Input(ids.BUTTON_DOWNLOADCSV, "n_clicks"),
        [
            State(ids.BACKUP_SEGMENT, "data"),
            State(ids.INPUT_PIXEL, "value"),
            State(ids.STORE_SELECTION, "data"),
        ],
        prevent_initial_call=True,
    )
    def download_csv(
        _,
        backup: str | None,
        pixel: int | None,
        selection: dict | None,
    ):
        if not backup:
            raise PreventUpdate

        analysis = image.analyze_segmentation_cached(backup)
        cells = image.filter_border_cells(analysis, pixel)
        selected_labels = selection.get("labels") if isinstance(selection, dict) else None
        if selected_labels:
            selected_set = set(int(lbl) for lbl in selected_labels)
            cells = [c for c in cells if c.Label in selected_set]
            filename = "rpegment_filtered.csv"
        else:
            filename = "rpegment.csv"

        df = pd.DataFrame([cell.__dict__ for cell in cells])
        logger.info(
            "Downloading morphology CSV %s (%d cells, filtered=%s)",
            filename,
            len(cells),
            bool(selected_labels),
        )
        return dcc.send_data_frame(df.to_csv, filename, index=False)

    metric_options = [
        {"label": METRIC_LABELS.get(attr, attr), "value": attr}
        for attr in Cell.__annotations__.keys()
    ]

    return html.Div(
        className="panel-header panel-header--compact analysis-toolbar",
        children=[
            html.Div(
                className="panel-title-group",
                children=[
                    html.H2("Morphology Analysis", className="panel-title"),
                    html.Button(
                        "i",
                        id=ids.BUTTON_ANALYSIS_INFO,
                        className="icon-btn",
                        type="button",
                        title="Interactive filtering tips",
                        **{"aria-label": "Interactive filtering tips"},
                    ),
                    dbc.Popover(
                        id=ids.POPOVER_ANALYSIS_INFO,
                        target=ids.BUTTON_ANALYSIS_INFO,
                        trigger="legacy",
                        placement="bottom-start",
                        children=[
                            dbc.PopoverHeader("Linked Filtering"),
                            dbc.PopoverBody(
                                html.Ul(
                                    className="tip-list",
                                    children=[
                                        html.Li(
                                            "Drag across bars on the histogram (or click a bar) to highlight matching cells on the map."
                                        ),
                                        html.Li(
                                            "Box/lasso-select or click a cell on the map to highlight its metric on the histogram."
                                        ),
                                        html.Li(
                                            "Double-click empty space, click background, or press Clear to unfilter."
                                        ),
                                    ],
                                )
                            ),
                        ],
                    ),
                    html.Span(
                        "Hover a cell to inspect",
                        id=ids.ANALYSIS_HOVER_INFO,
                        className="hover-readout hover-readout--idle",
                    ),
                ],
            ),
            html.Div(
                className="analysis-controls",
                children=[
                    html.Div(
                        className="field-group",
                        children=[
                            html.Label(
                                "Metric",
                                htmlFor=ids.DROPDOWN_ANALYSIS,
                                className="field-label",
                            ),
                            dcc.Dropdown(
                                id=ids.DROPDOWN_ANALYSIS,
                                className="metric-dropdown",
                                options=metric_options,
                                value="Area",
                                clearable=False,
                            ),
                        ],
                    ),
                    html.Div(
                        className="field-group",
                        children=[
                            html.Label(
                                "Colorscale",
                                htmlFor=ids.DROPDOWN_COLORSCALE,
                                className="field-label",
                            ),
                            dcc.Dropdown(
                                id=ids.DROPDOWN_COLORSCALE,
                                className="colorscale-dropdown",
                                options=[{"label": cs, "value": cs} for cs in COLORSCALES],
                                value="Turbo",
                                clearable=False,
                            ),
                        ],
                    ),
                    html.Div(
                        className="field-group",
                        children=[
                            html.Label(
                                "Border (px)",
                                htmlFor=ids.INPUT_PIXEL,
                                className="field-label",
                            ),
                            dcc.Input(
                                id=ids.INPUT_PIXEL,
                                className="dash-input dash-input--narrow",
                                type="number",
                                min=0,
                                max=100,
                                step=1,
                                value=1,
                            ),
                        ],
                    ),
                    html.Button(
                        "Stats ▾",
                        id=ids.BUTTON_STATS,
                        className="rpe-btn rpe-btn--secondary",
                        type="button",
                    ),
                    dbc.Popover(
                        id=ids.POPOVER_STATS,
                        target=ids.BUTTON_STATS,
                        trigger="legacy",
                        placement="bottom-end",
                        className="stats-popover",
                        children=[
                            dbc.PopoverHeader("Summary Statistics"),
                            dbc.PopoverBody(
                                html.Div(
                                    id=ids.ANALYSIS_STATS,
                                    className="stats-grid",
                                    children=_build_stats_cards(
                                        0, 0, np.array([], dtype=np.float64)
                                    ),
                                )
                            ),
                        ],
                    ),
                    html.Button(
                        "Clear",
                        id=ids.BUTTON_CLEAR_FILTER,
                        className="rpe-btn rpe-btn--accent-soft",
                        type="button",
                        style={"display": "none"},
                    ),
                    html.Button(
                        "Download CSV",
                        id=ids.BUTTON_DOWNLOADCSV,
                        className="rpe-btn rpe-btn--primary",
                        type="button",
                    ),
                ],
            ),
        ],
    )
