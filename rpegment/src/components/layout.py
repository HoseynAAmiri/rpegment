from pathlib import Path
import time

from dash import ALL, Dash, Input, Output, State, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate
import dash_bootstrap_components as dbc

from ...logging_utils import format_duration, get_logger
from . import analysis, control, ids, image, raw, segment

logger = get_logger("ui.layout")

SUPPORTED_IMAGE_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".czi"}
MASK_EXTS = (".tif", ".tiff", ".png", ".jpg", ".jpeg")


def default_data_dir(explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        candidate = Path(explicit).expanduser()
        if candidate.is_dir():
            return candidate.resolve()

    for candidate in (
        Path.cwd() / "data",
        Path(__file__).resolve().parents[3] / "data",
    ):
        if candidate.is_dir():
            return candidate.resolve()

    return Path.cwd().resolve()


def find_matching_segment(data_dir: Path, raw_filename: str) -> Path | None:
    if not data_dir.is_dir():
        return None
    target_stem = f"{Path(raw_filename).stem}_segment".lower()
    try:
        entries = list(data_dir.iterdir())
    except OSError:
        return None

    for entry in sorted(entries, key=lambda p: p.name.lower()):
        if (
            entry.is_file()
            and entry.stem.lower() == target_stem
            and entry.suffix.lower() in MASK_EXTS
        ):
            return entry
    return None


def list_dataset_entries(data_dir: Path) -> list[dict[str, str]]:
    if not data_dir.is_dir():
        return []
    try:
        entries = sorted(data_dir.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        return []

    options: list[dict[str, str]] = []
    for path in entries:
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
            continue
        stem_lower = path.stem.lower()
        if stem_lower.endswith("_segment") or stem_lower.endswith("_overlap"):
            continue
        has_mask = find_matching_segment(data_dir, path.name) is not None
        label = f"{path.name} (+mask)" if has_mask else path.name
        options.append({"label": label, "value": path.name})
    return options


def list_subdirectories(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    try:
        subdirs = [
            p
            for p in folder.iterdir()
            if p.is_dir() and not p.name.startswith(".")
        ]
    except OSError:
        return []
    return sorted(subdirs, key=lambda p: p.name.lower())


def create_layout(
    app: Dash,
    initial_data_dir: str | Path | None = None,
) -> html.Div:
    init_dir = default_data_dir(initial_data_dir)
    initial_options = list_dataset_entries(init_dir)

    @app.callback(
        [
            Output(ids.MODAL_FOLDER_BROWSER, "is_open"),
            Output(ids.STORE_BROWSE_DIR, "data"),
        ],
        [
            Input(ids.BUTTON_BROWSE_FOLDER, "n_clicks"),
            Input(ids.BUTTON_FOLDER_CANCEL, "n_clicks"),
            Input(ids.BUTTON_FOLDER_SELECT, "n_clicks"),
            Input(ids.BUTTON_FOLDER_UP, "n_clicks"),
            Input(ids.BUTTON_FOLDER_GO, "n_clicks"),
            Input(ids.INPUT_FOLDER_PATH, "n_submit"),
            Input({"type": "folder-entry", "path": ALL}, "n_clicks"),
        ],
        [
            State(ids.STORE_DATA_DIR, "data"),
            State(ids.STORE_BROWSE_DIR, "data"),
            State(ids.INPUT_FOLDER_PATH, "value"),
        ],
        prevent_initial_call=True,
    )
    def toggle_and_navigate_folder(
        _open_clicks,
        _cancel_clicks,
        _select_clicks,
        _up_clicks,
        _go_clicks,
        _path_submit,
        entry_clicks,
        current_data_dir: str | None,
        browse_dir: str | None,
        path_input: str | None,
    ):
        trigger = ctx.triggered_id
        if trigger == ids.BUTTON_BROWSE_FOLDER:
            return True, current_data_dir or str(init_dir)

        if trigger in (ids.BUTTON_FOLDER_CANCEL, ids.BUTTON_FOLDER_SELECT):
            return False, no_update

        if trigger == ids.BUTTON_FOLDER_UP:
            current = Path(browse_dir or str(init_dir)).expanduser()
            parent = current.resolve().parent if current.exists() else current.parent
            return True, str(parent)

        if trigger in (ids.BUTTON_FOLDER_GO, ids.INPUT_FOLDER_PATH):
            raw_path = (path_input or "").strip()
            if not raw_path:
                return True, no_update
            return True, str(Path(raw_path).expanduser())

        if isinstance(trigger, dict) and trigger.get("type") == "folder-entry":
            if not any(c for c in (entry_clicks or []) if c):
                raise PreventUpdate
            return True, trigger["path"]

        raise PreventUpdate

    @app.callback(
        [
            Output(ids.INPUT_FOLDER_PATH, "value"),
            Output(ids.FOLDER_BROWSER_STATUS, "children"),
            Output(ids.FOLDER_BROWSER_LIST, "children"),
            Output(ids.FOLDER_IMAGE_PREVIEW, "children"),
            Output(ids.BUTTON_FOLDER_SELECT, "disabled"),
        ],
        Input(ids.STORE_BROWSE_DIR, "data"),
    )
    def render_folder_browser(browse_dir: str | None):
        folder = Path(browse_dir or str(init_dir)).expanduser()
        if not folder.is_dir():
            return (
                str(folder),
                f"Folder not found: {folder}",
                [],
                [],
                True,
            )

        resolved = folder.resolve()
        subdirs = list_subdirectories(resolved)
        images = list_dataset_entries(resolved)

        if subdirs:
            folder_items: list = [
                html.Button(
                    f"📁 {sub.name}",
                    id={"type": "folder-entry", "path": str(sub)},
                    className="folder-entry-btn",
                    type="button",
                )
                for sub in subdirs
            ]
        else:
            folder_items = [
                html.Span("No subfolders in this directory", className="folder-empty-note")
            ]

        if images:
            preview_items: list = [
                html.Span(item["label"], className="folder-preview-chip")
                for item in images[:24]
            ]
            if len(images) > 24:
                preview_items.append(
                    html.Span(
                        f"+{len(images) - 24} more",
                        className="folder-preview-chip folder-preview-chip--muted",
                    )
                )
        else:
            preview_items = [
                html.Span(
                    "No supported images (.tif, .png, .jpg, .czi) here",
                    className="folder-empty-note",
                )
            ]

        status = f"{len(images)} image(s) · {len(subdirs)} subfolder(s)"
        return str(resolved), status, folder_items, preview_items, False

    @app.callback(
        [
            Output(ids.STORE_DATA_DIR, "data"),
            Output(ids.BUTTON_BROWSE_FOLDER, "children"),
            Output(ids.BUTTON_BROWSE_FOLDER, "title"),
            Output(ids.DROPDOWN_SAMPLE, "options"),
            Output(ids.DROPDOWN_SAMPLE, "value"),
        ],
        Input(ids.BUTTON_FOLDER_SELECT, "n_clicks"),
        State(ids.STORE_BROWSE_DIR, "data"),
        prevent_initial_call=True,
    )
    def commit_selected_folder(_, browse_dir: str | None):
        if not browse_dir:
            raise PreventUpdate
        folder = Path(browse_dir).expanduser()
        if not folder.is_dir():
            raise PreventUpdate

        resolved = folder.resolve()
        folder_label = resolved.name or str(resolved)
        entries = list_dataset_entries(resolved)
        logger.info("Selected dataset folder %s (%d image(s))", resolved, len(entries))
        return (
            str(resolved),
            f"Folder: {folder_label}",
            str(resolved),
            entries,
            None,
        )

    @app.callback(
        [
            Output(ids.STORE_RAW, "data", allow_duplicate=True),
            Output(ids.BACKUP_SEGMENT, "data", allow_duplicate=True),
            Output(ids.STORE_UNDO, "data", allow_duplicate=True),
        ],
        Input(ids.DROPDOWN_SAMPLE, "value"),
        State(ids.STORE_DATA_DIR, "data"),
        prevent_initial_call=True,
    )
    def load_sample(filename: str | None, data_dir_str: str | None):
        if not filename:
            raise PreventUpdate

        data_dir = Path(data_dir_str or str(init_dir))
        raw_path = data_dir / filename
        if not raw_path.is_file():
            raise PreventUpdate

        t0 = time.perf_counter()
        raw_uri, width, height = image.load_file_as_data_uri(raw_path)
        raw_store = {
            "uri": raw_uri,
            "width": width,
            "height": height,
            "name": raw_path.name,
        }

        seg_path = find_matching_segment(data_dir, raw_path.name)
        seg_uri = image.load_file_as_data_uri(seg_path)[0] if seg_path else None
        logger.info(
            "Loaded sample %s (%dx%d, mask=%s) in %s",
            raw_path.name,
            width,
            height,
            seg_path.name if seg_path else "none",
            format_duration(time.perf_counter() - t0),
        )
        return raw_store, seg_uri, []

    @app.callback(
        Output(ids.STATUS_BADGE, "children"),
        [
            Input(ids.STORE_RAW, "data"),
            Input(ids.BACKUP_SEGMENT, "data"),
            Input(ids.INPUT_PIXEL, "value"),
        ],
    )
    def update_status_badge(
        raw_store: dict | None,
        backup: str | None,
        pixel: int | None,
    ) -> str:
        parts: list[str] = []
        if raw_store:
            parts.append(
                f"{raw_store.get('name', 'Image')} ({raw_store['width']}×{raw_store['height']})"
            )
        if backup:
            seg_analysis = image.analyze_segmentation_cached(backup)
            kept = len(image.filter_border_cells(seg_analysis, pixel))
            total = len(seg_analysis.cells)
            excluded = total - kept
            parts.append(f"{kept} cells ({excluded} border excluded)")
        if not parts:
            return "Ready — upload an image or pick from folder"
        return " · ".join(parts)

    return html.Div(
        className="app-shell",
        children=[
            dcc.Store(id=ids.STORE_RAW, data=None),
            dcc.Store(id=ids.BACKUP_SEGMENT, data=None),
            dcc.Store(id=ids.STORE_UNDO, data=[]),
            dcc.Store(id=ids.STORE_SELECTION, data=None),
            dcc.Store(id=ids.STORE_DATA_DIR, data=str(init_dir)),
            dcc.Store(id=ids.STORE_BROWSE_DIR, data=str(init_dir)),
            dcc.Download(id=ids.DOWNLOAD),
            dbc.Modal(
                id=ids.MODAL_FOLDER_BROWSER,
                is_open=False,
                centered=True,
                scrollable=True,
                size="md",
                children=[
                    dbc.ModalHeader(dbc.ModalTitle("Select Dataset Folder")),
                    dbc.ModalBody(
                        className="folder-modal-body",
                        children=[
                            html.Div(
                                className="folder-path-bar",
                                children=[
                                    html.Button(
                                        "↑ Up",
                                        id=ids.BUTTON_FOLDER_UP,
                                        className="rpe-btn rpe-btn--secondary",
                                        type="button",
                                    ),
                                    dcc.Input(
                                        id=ids.INPUT_FOLDER_PATH,
                                        className="dash-input folder-path-input",
                                        type="text",
                                        value=str(init_dir),
                                        debounce=False,
                                    ),
                                    html.Button(
                                        "Go",
                                        id=ids.BUTTON_FOLDER_GO,
                                        className="rpe-btn rpe-btn--secondary",
                                        type="button",
                                    ),
                                ],
                            ),
                            html.Div(
                                id=ids.FOLDER_BROWSER_STATUS,
                                className="folder-status-line",
                            ),
                            html.Div(
                                id=ids.FOLDER_BROWSER_LIST,
                                className="folder-list",
                            ),
                            html.Div(
                                className="folder-preview-section",
                                children=[
                                    html.Span(
                                        "Images in folder",
                                        className="field-label",
                                    ),
                                    html.Div(
                                        id=ids.FOLDER_IMAGE_PREVIEW,
                                        className="folder-preview-chips",
                                    ),
                                ],
                            ),
                        ],
                    ),
                    dbc.ModalFooter(
                        children=[
                            html.Button(
                                "Cancel",
                                id=ids.BUTTON_FOLDER_CANCEL,
                                className="rpe-btn rpe-btn--secondary",
                                type="button",
                            ),
                            html.Button(
                                "Use This Folder",
                                id=ids.BUTTON_FOLDER_SELECT,
                                className="rpe-btn rpe-btn--primary",
                                type="button",
                            ),
                        ]
                    ),
                ],
            ),
            html.Header(
                className="app-header",
                children=[
                    html.Div(
                        className="brand-block",
                        children=[
                            html.Div("RP", className="brand-mark"),
                            html.Div(
                                children=[
                                    html.H1("RPEgment", className="brand-title"),
                                    html.P(
                                        "RPE Confocal Segmentation & Single-Cell Morphology",
                                        className="brand-subtitle",
                                    ),
                                ]
                            ),
                        ],
                    ),
                    html.Div(
                        className="header-actions",
                        children=[
                            html.Div(
                                className="sample-picker",
                                children=[
                                    html.Button(
                                        f"Folder: {init_dir.name or str(init_dir)}",
                                        id=ids.BUTTON_BROWSE_FOLDER,
                                        className="rpe-btn rpe-btn--secondary folder-btn",
                                        type="button",
                                        title=str(init_dir),
                                    ),
                                    dcc.Dropdown(
                                        id=ids.DROPDOWN_SAMPLE,
                                        className="sample-dropdown",
                                        options=initial_options,
                                        placeholder="Select image...",
                                        clearable=True,
                                    ),
                                ],
                            ),
                            html.Div(
                                "Ready — upload an image or pick from folder",
                                id=ids.STATUS_BADGE,
                                className="status-badge",
                            ),
                        ],
                    ),
                ],
            ),
            html.Main(
                className="app-main",
                children=[
                    html.Div(
                        className="workspace-grid",
                        children=[
                            raw.render(app),
                            segment.render(app),
                        ],
                    ),
                    html.Section(
                        className="panel-card analysis-section",
                        children=[
                            control.render(app),
                            analysis.render(app),
                        ],
                    ),
                ],
            ),
        ],
    )
