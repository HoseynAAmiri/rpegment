import base64
from collections import OrderedDict
from dataclasses import dataclass
import functools
import gc
import hashlib
import inspect
import io
import math
from pathlib import Path
import threading
import time
import warnings

import cv2
import czifile
import feret
import numpy as np
import numpy.typing as npt
import plotly.colors as plotly_colors
import plotly.graph_objects as go
import tifffile
import torch
from cellpose import models
from dash import dcc
from skimage import measure, morphology, segmentation as sk_segmentation

from ...cell import Cell
from ...logging_utils import format_duration, get_logger

warnings.simplefilter("ignore", category=FutureWarning)

logger = get_logger("image")

_ANALYSIS_CACHE_MAX = 3
_ANALYSIS_CACHE: OrderedDict[str, "SegmentationAnalysis"] = OrderedDict()
_ANALYSIS_CACHE_LOCK = threading.Lock()
_ANALYSIS_INFLIGHT: dict[str, threading.Event] = {}
_MODEL_LOCK = threading.Lock()
_SEGMENT_LOCK = threading.Lock()
_MODEL_CACHE: dict[tuple[str, str], object] = {}


@dataclass
class SegmentationAnalysis:
    labels: npt.NDArray[np.int32]
    cells: list[Cell]
    border_dists: list[int]
    height: int
    width: int


def render(
    id: str,
    modebar: bool | str = "hover",
    height: str = "440px",
    empty_message: str = "No image loaded",
) -> dcc.Graph:
    config = {
        "toImageButtonOptions": {
            "format": "png",
            "scale": 4,
        },
        "displayModeBar": modebar,
        "responsive": True,
    }
    return dcc.Graph(
        id=id,
        figure=make_empty(empty_message),
        config=config,
        style={"height": height, "width": "100%"},
    )


def make(draw_tools: bool = False) -> go.Figure:
    fig = go.Figure()
    layout_kwargs: dict = dict(
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        xaxis=dict(visible=False, constrain="domain"),
        yaxis=dict(visible=False, constrain="domain"),
        margin=dict(l=4, r=4, t=4, b=4),
        dragmode="drawclosedpath" if draw_tools else "zoom",
    )
    if draw_tools:
        layout_kwargs.update(
            newshape=dict(
                line=dict(color="#0f766e", width=2),
                fillcolor="rgba(15, 118, 110, 0.15)",
                opacity=0.85,
            ),
            modebar_add=["drawclosedpath", "eraseshape"],
        )
    fig.update_layout(**layout_kwargs)
    return fig


def make_empty(message: str = "") -> go.Figure:
    fig = make(draw_tools=False)
    layout_updates: dict = dict(plot_bgcolor="#f8fafc")
    if message:
        layout_updates["annotations"] = [
            dict(
                text=message,
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=14, color="#64748b"),
            )
        ]
    fig.update_layout(**layout_updates)
    return fig


def plot_uri(
    data_uri: str,
    width: int,
    height: int,
    draw_tools: bool = False,
) -> go.Figure:
    fig = make(draw_tools=draw_tools)
    fig.add_trace(
        go.Image(
            source=data_uri,
            hovertemplate="x: %{x}<br>y: %{y}<extra></extra>",
        )
    )
    fig.update_xaxes(visible=False, range=[0, width], constrain="domain")
    fig.update_yaxes(
        visible=False,
        range=[height, 0],
        scaleanchor="x",
        scaleratio=1.0,
        constrain="domain",
    )
    return fig


def plot(
    img: go.Figure,
    image_array: npt.NDArray[np.uint8 | np.int_ | np.float64],
) -> go.Figure:
    if len(image_array.shape) == 3:
        height, width = image_array.shape[:2]
        uri = encode(image_array.astype(np.uint8))
        img.add_trace(
            go.Image(
                source=uri,
                hovertemplate="x: %{x}<br>y: %{y}<extra></extra>",
            )
        )
        img.update_xaxes(visible=False, range=[0, width], constrain="domain")
        img.update_yaxes(
            visible=False,
            range=[height, 0],
            scaleanchor="x",
            scaleratio=1.0,
            constrain="domain",
        )
    else:
        height, width = image_array.shape
        img.add_trace(
            go.Heatmap(
                z=np.flipud(image_array),
                colorscale="Turbo",
                y=list(range(height)),
                x=list(range(width)),
            )
        )
        img.update_xaxes(range=[-0.5, width - 0.5], constrain="domain")
        img.update_yaxes(
            range=[-0.5, height - 0.5],
            scaleanchor="x",
            scaleratio=1.0,
            constrain="domain",
        )
    return img


def build_silhouette_uri(
    labels: npt.NDArray[np.int_],
    cells: list[Cell],
) -> str:
    max_label = int(labels.max())
    lut = np.zeros(max_label + 1, dtype=bool)
    for cell in cells:
        if 0 < cell.Label <= max_label:
            lut[cell.Label] = True
    mask = lut[labels]
    rgb = np.full(
        (labels.shape[0], labels.shape[1], 3),
        (255, 255, 255),
        dtype=np.uint8,
    )
    rgb[mask] = (226, 232, 240)
    return encode(rgb)


def build_label_map_uri(
    labels: npt.NDArray[np.int_],
    cells: list[Cell],
) -> str:
    max_label = int(labels.max())
    lut = np.zeros(max_label + 1, dtype=np.int32)
    for cell in cells:
        if 0 < cell.Label <= max_label:
            lut[cell.Label] = int(cell.Label)
    mapped = lut[labels]
    rgb = np.zeros((labels.shape[0], labels.shape[1], 3), dtype=np.uint8)
    rgb[:, :, 0] = (mapped >> 8) & 0xFF
    rgb[:, :, 1] = mapped & 0xFF
    return encode(rgb)


@functools.lru_cache(maxsize=16)
def _colorscale_lut(colorscale: str) -> npt.NDArray[np.uint8]:
    sample_points = np.linspace(0.0, 1.0, 256).tolist()
    try:
        colors = plotly_colors.sample_colorscale(
            colorscale, sample_points, colortype="tuple"
        )
    except Exception:
        colors = plotly_colors.sample_colorscale(
            "Turbo", sample_points, colortype="tuple"
        )
    rgb = np.clip(np.rint(np.asarray(colors, dtype=np.float64) * 255.0), 0, 255)
    return rgb.astype(np.uint8)


def encode_rgba(image_rgba: npt.NDArray[np.uint8]) -> str:
    bgra = cv2.cvtColor(image_rgba, cv2.COLOR_RGBA2BGRA)
    ok, buffer = cv2.imencode(".png", bgra)
    if not ok:
        raise ValueError("Failed to encode RGBA image as PNG.")
    encoded_image = base64.b64encode(buffer.tobytes()).decode("ascii")
    return f"data:image/png;base64,{encoded_image}"


def build_heatmap_uri(
    image_array: npt.NDArray[np.float64],
    colorscale: str = "Turbo",
    zmin: float | None = None,
    zmax: float | None = None,
) -> tuple[str, float, float]:
    height, width = image_array.shape
    valid = np.isfinite(image_array)

    if zmin is not None and zmax is not None and np.isfinite(zmin) and np.isfinite(zmax):
        vmin, vmax = float(zmin), float(zmax)
    elif np.any(valid):
        valid_vals = image_array[valid]
        vmin, vmax = float(np.min(valid_vals)), float(np.max(valid_vals))
    else:
        vmin, vmax = 0.0, 1.0

    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    if np.any(valid):
        if vmax > vmin:
            norm = np.clip((image_array[valid] - vmin) / (vmax - vmin), 0.0, 1.0)
        else:
            norm = np.full(int(np.count_nonzero(valid)), 0.5, dtype=np.float64)
        idx = np.rint(norm * 255.0).astype(np.int32)
        rgba[valid, :3] = _colorscale_lut(colorscale)[idx]
        rgba[valid, 3] = 255

    # Flip vertically so row 0 sits at y=0 and row height-1 sits at y=height-1.
    return encode_rgba(np.flipud(rgba)), vmin, vmax


def plot_heatmap(
    image_array: npt.NDArray[np.float64],
    colorscale: str = "Turbo",
    metric_label: str = "Value",
    zmin: float | None = None,
    zmax: float | None = None,
    cells: list[Cell] | None = None,
    active_cells: list[Cell] | None = None,
    metric_name: str | None = None,
    silhouette_uri: str | None = None,
    label_map_uri: str | None = None,
    uirevision: str | None = None,
) -> go.Figure:
    height, width = image_array.shape
    heatmap_uri, cmin, cmax = build_heatmap_uri(
        image_array,
        colorscale=colorscale,
        zmin=zmin,
        zmax=zmax,
    )

    fig = go.Figure()
    fig.add_trace(
        go.Image(
            source=heatmap_uri,
            x0=0,
            y0=0,
            dx=1,
            dy=1,
            colormodel="rgba256",
            hoverinfo="none",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[None, None],
            y=[None, None],
            mode="markers",
            marker=dict(
                size=0.1,
                opacity=0.0,
                color=[cmin, cmax],
                colorscale=colorscale,
                cmin=cmin,
                cmax=cmax,
                showscale=True,
                colorbar=dict(
                    title=dict(text=metric_label, side="right"),
                    thickness=14,
                    len=0.9,
                ),
            ),
            hoverinfo="none",
            showlegend=False,
        )
    )

    if silhouette_uri:
        fig.add_layout_image(
            dict(
                source=silhouette_uri,
                xref="x",
                yref="y",
                x=-0.5,
                y=height - 0.5,
                sizex=width,
                sizey=height,
                xanchor="left",
                yanchor="top",
                sizing="stretch",
                layer="below",
            )
        )

    if cells:
        fig.add_trace(
            go.Scatter(
                x=[c.X for c in cells],
                y=[c.Y - 1.0 for c in cells],
                customdata=[c.Label for c in cells],
                mode="markers",
                marker=dict(size=8, color="rgba(0,0,0,0)"),
                selected=dict(
                    marker=dict(
                        size=7,
                        color="#0f172a",
                        opacity=0.85,
                    )
                ),
                unselected=dict(marker=dict(color="rgba(0,0,0,0)", opacity=0.0)),
                hoverinfo="none",
                showlegend=False,
            )
        )

    layout_kwargs: dict = dict(
        plot_bgcolor="rgba(0,0,0,0)" if silhouette_uri else "#ffffff",
        paper_bgcolor="#ffffff",
        margin=dict(l=6, r=12, t=8, b=6),
        dragmode="select",
        clickmode="event",
        hoverdistance=1,
        xaxis=dict(visible=False, range=[-0.5, width - 0.5], constrain="domain"),
        yaxis=dict(
            visible=False,
            range=[-0.5, height - 0.5],
            scaleanchor="x",
            scaleratio=1.0,
            constrain="domain",
        ),
    )
    if label_map_uri:
        value_source = active_cells if active_cells is not None else (cells or [])
        cell_values: dict[str, str] = {}
        if metric_name:
            for c in value_source:
                val = getattr(c, metric_name, None)
                if val is not None and np.isfinite(val):
                    cell_values[str(c.Label)] = f"{float(val):.4g}"
                else:
                    cell_values[str(c.Label)] = "—"
        layout_kwargs["meta"] = {
            "labelMapUri": label_map_uri,
            "width": int(width),
            "height": int(height),
            "metricLabel": metric_label,
            "cellValues": cell_values,
        }
    if uirevision is not None:
        layout_kwargs["uirevision"] = uirevision
    fig.update_layout(**layout_kwargs)
    return fig


def plot_histogram(
    values: npt.NDArray[np.float64],
    metric_label: str,
    selected_values: npt.NDArray[np.float64] | None = None,
    uirevision: str | None = None,
) -> go.Figure:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return make_empty(f"No valid values for {metric_label}")

    vmin = float(np.min(finite))
    vmax = float(np.max(finite))
    if vmax <= vmin:
        xbins = dict(start=vmin - 0.5, end=vmin + 0.5, size=1.0)
    else:
        nbins = min(30, max(8, int(np.sqrt(finite.size))))
        bin_size = ((vmax - vmin) / nbins) * 1.001
        xbins = dict(
            start=vmin,
            end=vmin + nbins * bin_size + bin_size * 1e-3,
            size=bin_size,
        )

    fig = go.Figure()

    if selected_values is None:
        mean_val = float(np.mean(finite))
        fig.add_trace(
            go.Histogram(
                x=finite,
                xbins=xbins,
                marker=dict(
                    color="#0f766e",
                    line=dict(color="#ffffff", width=1),
                ),
                selected=dict(marker=dict(opacity=1.0)),
                unselected=dict(marker=dict(opacity=0.22)),
                opacity=0.9,
                hovertemplate=f"{metric_label}: %{{x:.4g}}<br>Count: %{{y}}<extra></extra>",
            )
        )
        fig.add_vline(
            x=mean_val,
            line_width=2,
            line_dash="dash",
            line_color="#0f172a",
            annotation_text=f"Mean: {mean_val:.3g}",
            annotation_position="top right",
            annotation_font=dict(size=11, color="#0f172a"),
        )
    else:
        fig.add_trace(
            go.Histogram(
                x=finite,
                xbins=xbins,
                marker=dict(
                    color="#cbd5e1",
                    line=dict(color="#ffffff", width=1),
                ),
                opacity=0.75,
                hovertemplate=f"All {metric_label}: %{{x:.4g}}<br>Count: %{{y}}<extra></extra>",
            )
        )
        sel_finite = selected_values[np.isfinite(selected_values)]
        if sel_finite.size > 0:
            fig.add_trace(
                go.Histogram(
                    x=sel_finite,
                    xbins=xbins,
                    marker=dict(
                        color="#0f766e",
                        line=dict(color="#ffffff", width=1),
                    ),
                    opacity=0.95,
                    hovertemplate=f"Selected {metric_label}: %{{x:.4g}}<br>Count: %{{y}}<extra></extra>",
                )
            )
            sel_mean = float(np.mean(sel_finite))
            ann_label = (
                f"Selected: {sel_mean:.3g}"
                if sel_finite.size == 1
                else f"Mean (sel): {sel_mean:.3g}"
            )
            fig.add_vline(
                x=sel_mean,
                line_width=2,
                line_dash="dash",
                line_color="#0f766e",
                annotation_text=ann_label,
                annotation_position="top right",
                annotation_font=dict(size=11, color="#0f766e"),
                annotation_bgcolor="rgba(255, 255, 255, 0.92)",
                annotation_bordercolor="#0f766e",
                annotation_borderwidth=1,
            )

    layout_kwargs: dict = dict(
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        margin=dict(l=44, r=14, t=28, b=40),
        barmode="overlay",
        showlegend=False,
        dragmode="select",
        selectdirection="h",
        clickmode="event+select",
        xaxis=dict(
            title=dict(text=metric_label, font=dict(size=12, color="#334155")),
            showgrid=False,
            linecolor="#cbd5e1",
        ),
        yaxis=dict(
            title=dict(text="Cells", font=dict(size=12, color="#334155")),
            gridcolor="#f1f5f9",
            linecolor="#cbd5e1",
        ),
        bargap=0.06,
    )
    if uirevision is not None:
        layout_kwargs["uirevision"] = uirevision
    fig.update_layout(**layout_kwargs)
    return fig


def _decode(data: str) -> bytes:
    if "," in data:
        _, encoded = data.split(",", 1)
    else:
        encoded = data
    return base64.b64decode(encoded)


def _normalize_to_uint8_rgb(arr: np.ndarray) -> npt.NDArray[np.uint8]:
    arr = np.squeeze(arr)
    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (3, 4):
        arr = np.moveaxis(arr, 0, -1)
    if arr.ndim > 3:
        while arr.ndim > 3:
            arr = arr[0]

    if arr.dtype != np.uint8:
        arr_f = arr.astype(np.float32)
        min_v = float(np.min(arr_f))
        max_v = float(np.max(arr_f))
        if max_v > min_v:
            arr = ((arr_f - min_v) * (255.0 / (max_v - min_v))).astype(np.uint8)
        else:
            arr = np.zeros(arr.shape, dtype=np.uint8)

    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    if arr.shape[2] == 1:
        return cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2RGB)
    if arr.shape[2] == 4:
        return arr[:, :, :3].copy()
    return arr[:, :, :3].copy()


def decode_bytes(raw_bytes: bytes, filename: str | None = None) -> npt.NDArray[np.uint8]:
    if filename and filename.lower().endswith(".czi"):
        arr = czifile.imread(io.BytesIO(raw_bytes))
        return _normalize_to_uint8_rgb(arr)

    np_arr = np.frombuffer(raw_bytes, np.uint8)
    decoded = cv2.imdecode(np_arr, cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise ValueError(f"Could not decode image data{f' for {filename}' if filename else ''}.")

    if decoded.dtype != np.uint8:
        decoded = cv2.normalize(decoded, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    if decoded.ndim == 2:
        return cv2.cvtColor(decoded, cv2.COLOR_GRAY2RGB)
    if decoded.shape[2] == 4:
        return cv2.cvtColor(decoded, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)


def decode(contents: str, filename: str | None = None) -> npt.NDArray[np.uint8]:
    return decode_bytes(_decode(contents), filename=filename)


def encode(image: npt.NDArray[np.uint8]) -> str:
    if image.ndim == 3 and image.shape[2] >= 3:
        to_encode = cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2BGR)
    else:
        to_encode = image
    ok, buffer = cv2.imencode(".png", to_encode)
    if not ok:
        raise ValueError("Failed to encode image as PNG.")
    encoded_image = base64.b64encode(buffer.tobytes()).decode("utf-8")
    return f"data:image/png;base64,{encoded_image}"


def load_file_as_data_uri(path: str | Path) -> tuple[str, int, int]:
    file_path = Path(path)
    raw_bytes = file_path.read_bytes()
    rgb = decode_bytes(raw_bytes, filename=file_path.name)
    height, width = rgb.shape[:2]
    return encode(rgb), width, height


SIGNAL_CHANNEL_HEX: dict[str, str] = {
    "orange": "#ff8000",
    "yellow": "#ffff00",
    "cyan": "#00ffff",
    "magenta": "#ff00ff",
    "violet": "#8b00ff",
}


def _parse_hex_rgb(hex_color: str | None) -> tuple[int, int, int] | None:
    if not hex_color:
        return None
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) == 3:
        cleaned = "".join(c * 2 for c in cleaned)
    if len(cleaned) != 6:
        return None
    try:
        r = int(cleaned[0:2], 16)
        g = int(cleaned[2:4], 16)
        b = int(cleaned[4:6], 16)
    except ValueError:
        return None
    if r == 0 and g == 0 and b == 0:
        return None
    return r, g, b


def extract_signal_channel(
    image_rgb: npt.NDArray[np.uint8],
    channel: str = "auto",
    custom_hex: str | None = None,
) -> npt.NDArray[np.uint8]:
    if image_rgb.ndim == 2:
        return image_rgb.copy()

    ch = (channel or "auto").strip().lower()
    if ch == "red":
        return image_rgb[:, :, 0].copy()
    if ch == "green":
        return image_rgb[:, :, 1].copy()
    if ch == "blue":
        return image_rgb[:, :, 2].copy()
    if ch == "gray":
        return cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    if ch == "auto":
        means = image_rgb[:, :, :3].mean(axis=(0, 1))
        total = float(means.sum())
        if total > 0.0 and (float(means.max()) / total) >= 0.85:
            return image_rgb[:, :, int(np.argmax(means))].copy()
        return cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    target_hex = custom_hex if ch == "custom" else SIGNAL_CHANNEL_HEX.get(ch)
    rgb_tuple = _parse_hex_rgb(target_hex)
    if rgb_tuple is None:
        return cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    t = np.array(rgb_tuple, dtype=np.float32)
    u = t / float(np.linalg.norm(t))
    max_rgb = t * (255.0 / float(np.max(t)))
    max_proj = float(np.dot(max_rgb, u))

    pixels = image_rgb[:, :, :3].astype(np.float32)
    proj = pixels @ u
    p_norm = np.linalg.norm(pixels, axis=2)
    cos_sim = np.divide(proj, p_norm, out=np.zeros_like(proj), where=p_norm > 0.0)
    signal = proj * (cos_sim**2) * (255.0 / max_proj)
    return np.clip(np.rint(signal), 0, 255).astype(np.uint8)


def resolve_device(device: str = "auto") -> tuple[str, bool]:
    """Resolve compute device (``auto``, ``cpu``, ``cuda``, or ``mps``) to ``(device_type, use_gpu)``."""
    dev = (device or "auto").strip().lower()
    if dev not in {"auto", "cpu", "cuda", "mps"}:
        raise ValueError(
            f"Unsupported device {device!r}. Choose from 'auto', 'cpu', 'cuda', or 'mps'."
        )

    try:
        has_cuda = bool(torch.cuda.is_available())
    except Exception:
        has_cuda = False

    try:
        mps_backend = getattr(torch.backends, "mps", None)
        has_mps = bool(mps_backend is not None and mps_backend.is_available())
    except Exception:
        has_mps = False

    if dev == "auto":
        if has_cuda:
            return "cuda", True
        if has_mps:
            return "mps", True
        return "cpu", False

    if dev == "cuda":
        if has_cuda:
            return "cuda", True
        logger.warning("CUDA requested but not available; falling back to CPU.")
        return "cpu", False

    if dev == "mps":
        if has_mps:
            return "mps", True
        logger.warning("MPS requested but not available; falling back to CPU.")
        return "cpu", False

    return "cpu", False


def _get_cellpose_model(model_type: str = "cyto3", device: str = "auto"):
    device_type, use_gpu = resolve_device(device)
    cache_key = (model_type, device_type)
    with _MODEL_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached is not None:
            return cached

        t0 = time.perf_counter()
        is_v3 = hasattr(models, "Cellpose")
        use_bfloat16 = device_type == "cuda"
        dtype_label = "bfloat16" if use_bfloat16 else "float32"
        logger.info(
            "Loading Cellpose model (type=%s, device=%s, dtype=%s); first run may download weights...",
            model_type,
            device_type,
            dtype_label,
        )

        if is_v3:
            model = models.Cellpose(gpu=use_gpu, model_type=model_type)
        else:
            sig_params = inspect.signature(models.CellposeModel.__init__).parameters
            kwargs: dict[str, object] = {"gpu": use_gpu}
            if "use_bfloat16" in sig_params:
                # Software-emulated bfloat16 on CPU causes severe slowdowns; keep float32 on CPU/MPS.
                kwargs["use_bfloat16"] = use_bfloat16
            if "device" in sig_params:
                kwargs["device"] = torch.device(device_type)
            model = models.CellposeModel(**kwargs)

        _MODEL_CACHE[cache_key] = model
        logger.info(
            "Cellpose model ready on %s (%s) in %s",
            device_type,
            dtype_label,
            format_duration(time.perf_counter() - t0),
        )
        return model


def _extract_boundaries_from_masks(mask_labels: np.ndarray) -> npt.NDArray[np.uint8]:
    boundary = mask_labels == 0
    boundary[1:, :] |= mask_labels[1:, :] != mask_labels[:-1, :]
    boundary[:-1, :] |= mask_labels[:-1, :] != mask_labels[1:, :]
    boundary[:, 1:] |= mask_labels[:, 1:] != mask_labels[:, :-1]
    boundary[:, :-1] |= mask_labels[:, :-1] != mask_labels[:, 1:]

    skeleton = morphology.skeletonize(boundary)
    res = (skeleton.astype(np.uint8)) * 255
    return cv2.cvtColor(res, cv2.COLOR_GRAY2RGB)


def segment_masks(
    image: npt.NDArray[np.uint8],
    diameter: float | None = None,
    channel: str = "auto",
    custom_hex: str | None = None,
    device: str = "auto",
    batch_size: int | None = None,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.uint8]]:
    """Run Cellpose segmentation and return ``(label_mask_2d, skeleton_boundaries_rgb)``."""
    device_type, _ = resolve_device(device)
    eval_batch_size = (
        int(batch_size)
        if (batch_size is not None and batch_size > 0)
        else (1 if device_type == "cpu" else 8)
    )
    eval_diameter = float(diameter) if diameter and diameter > 0 else None

    height, width = image.shape[:2]
    rescale = (30.0 / eval_diameter) if eval_diameter is not None else 1.0
    ly = max(1, int(height * rescale))
    lx = max(1, int(width * rescale))
    bsize = 256
    ny = 1 if ly <= bsize else int(math.ceil(1.2 * ly / bsize))
    nx = 1 if lx <= bsize else int(math.ceil(1.2 * lx / bsize))
    est_tiles = ny * nx

    diam_str = f"{eval_diameter:.1f} px" if eval_diameter is not None else "auto"
    if device_type == "cpu":
        logger.info(
            "Starting segmentation (%dx%d, channel=%s, diameter=%s, device=cpu, batch_size=%d, ~%d tiles) — running on CPU, this may take a moment on large images",
            width,
            height,
            channel,
            diam_str,
            eval_batch_size,
            est_tiles,
        )
    else:
        logger.info(
            "Starting segmentation (%dx%d, channel=%s, diameter=%s, device=%s, batch_size=%d, ~%d tiles)",
            width,
            height,
            channel,
            diam_str,
            device_type,
            eval_batch_size,
            est_tiles,
        )

    acquired_immediately = _SEGMENT_LOCK.acquire(blocking=False)
    if not acquired_immediately:
        logger.info("Waiting for active segmentation job to finish...")
        _SEGMENT_LOCK.acquire()

    try:
        t_total = time.perf_counter()

        t_ch = time.perf_counter()
        signal_2d = extract_signal_channel(image, channel=channel, custom_hex=custom_hex)
        logger.debug(
            "Extracted signal channel %r in %s",
            channel,
            format_duration(time.perf_counter() - t_ch),
        )

        if (device or "auto").strip().lower() == "auto":
            model = _get_cellpose_model("cyto3")
        else:
            model = _get_cellpose_model("cyto3", device=device)

        t_eval = time.perf_counter()
        if hasattr(models, "Cellpose"):
            result = model.eval(
                [signal_2d],
                diameter=eval_diameter,
                channels=[[0, 0]],
            )  # type: ignore
        else:
            eval_sig = inspect.signature(model.eval).parameters
            eval_kwargs: dict[str, object] = {"diameter": eval_diameter}
            has_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in eval_sig.values()
            )
            if "batch_size" in eval_sig or has_var_kw:
                eval_kwargs["batch_size"] = eval_batch_size
            result = model.eval(signal_2d, **eval_kwargs)  # type: ignore

        masks = result[0]
        mask_2d = np.asarray(
            masks[0] if isinstance(masks, list) else masks,
            dtype=np.int32,
        )
        n_cells = int(mask_2d.max()) if mask_2d.size > 0 else 0
        logger.info(
            "Cellpose inference finished in %s (%d cells detected)",
            format_duration(time.perf_counter() - t_eval),
            n_cells,
        )

        t_skel = time.perf_counter()
        boundaries_rgb = _extract_boundaries_from_masks(mask_2d)
        logger.info(
            "Skeleton boundary extraction finished in %s (total segmentation: %s)",
            format_duration(time.perf_counter() - t_skel),
            format_duration(time.perf_counter() - t_total),
        )
        return mask_2d, boundaries_rgb
    finally:
        _SEGMENT_LOCK.release()
        gc.collect()
        if device_type == "cuda":
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass


def segment(
    image: npt.NDArray[np.uint8],
    diameter: float | None = None,
    channel: str = "auto",
    custom_hex: str | None = None,
    device: str = "auto",
    batch_size: int | None = None,
) -> npt.NDArray[np.uint8]:
    _, boundaries_rgb = segment_masks(
        image,
        diameter=diameter,
        channel=channel,
        custom_hex=custom_hex,
        device=device,
        batch_size=batch_size,
    )
    return boundaries_rgb


def overlap(
    raw_rgb: npt.NDArray[np.uint8],
    segment_rgb: npt.NDArray[np.uint8],
    channel: str = "auto",
    custom_hex: str | None = None,
) -> npt.NDArray[np.uint8]:
    if raw_rgb.shape[:2] != segment_rgb.shape[:2]:
        return segment_rgb.copy()

    out = np.zeros_like(raw_rgb)
    base_channel = extract_signal_channel(raw_rgb, channel=channel, custom_hex=custom_hex)

    red = cv2.equalizeHist(base_channel)
    out[:, :, 0] = cv2.medianBlur(red, 5)
    out[:, :, 1] = segment_rgb[:, :, 1] if segment_rgb.ndim == 3 else segment_rgb
    return out


def parse_path(shape_path: str) -> list[list[int]]:
    normalized = shape_path.replace("M", "L").replace("Z", "L")
    coordinates: list[list[int]] = []
    for part in normalized.split("L"):
        coord_str = part.strip()
        if not coord_str:
            continue
        pieces = coord_str.split(",")
        if len(pieces) != 2:
            continue
        coordinates.append([int(round(float(pieces[0]))), int(round(float(pieces[1])))])
    return coordinates


def modify_segmentation(
    segmentation: npt.NDArray[np.uint8],
    shape_path: str,
) -> npt.NDArray[np.uint8]:
    out = segmentation.copy()
    parsed_path = parse_path(shape_path)
    if len(parsed_path) < 3:
        return out
    path = np.array(parsed_path, dtype=np.int32)
    cv2.fillPoly(out, [path], color=(0, 0, 0))  # type: ignore
    cv2.polylines(
        out,
        [path],
        isClosed=True,
        color=(255, 255, 255),
        thickness=1,
    )  # type: ignore
    return out


def label_cells(
    image_array: npt.NDArray[np.uint8],
    min_size: int = 10,
) -> npt.NDArray[np.int32]:
    gray = image_array[:, :, 0] if image_array.ndim == 3 else image_array
    foreground = gray < 128
    labeled = measure.label(foreground, background=0, connectivity=1)

    if not isinstance(labeled, np.ndarray):
        raise TypeError("Expected a numpy array")

    if min_size > 1 and labeled.max() > 0:
        counts = np.bincount(labeled.ravel())
        small = counts < min_size
        small[0] = False
        labeled[small[labeled]] = 0

    return labeled.astype(np.int32)


def get_neighbor_counts(
    labels: npt.NDArray[np.int_],
    distance: int = 2,
) -> npt.NDArray[np.int_]:
    max_label = int(labels.max())
    counts = np.zeros(max_label + 1, dtype=np.int_)
    if max_label == 0:
        return counts

    expanded = sk_segmentation.expand_labels(labels, distance=distance)
    h_pairs = np.stack([expanded[:, :-1], expanded[:, 1:]], axis=-1).reshape(-1, 2)
    v_pairs = np.stack([expanded[:-1, :], expanded[1:, :]], axis=-1).reshape(-1, 2)
    pairs = np.vstack([h_pairs, v_pairs])

    valid = (pairs[:, 0] != 0) & (pairs[:, 1] != 0) & (pairs[:, 0] != pairs[:, 1])
    pairs = pairs[valid]
    if pairs.size == 0:
        return counts

    pairs = np.unique(np.sort(pairs, axis=1), axis=0)
    np.add.at(counts, pairs[:, 0], 1)
    np.add.at(counts, pairs[:, 1], 1)
    return counts


def prop2cell(prop, neighbor_count: int, height: int) -> Cell:
    cell = Cell()
    cell.Label = int(prop.label)
    cell.X = float(prop.centroid[1])
    cell.Y = float(height - prop.centroid[0])
    cell.Area = float(prop.area)
    cell.Peri = float(prop.perimeter)

    minr, minc, maxr, maxc = prop.bbox
    cell.Width = float(maxc - minc)
    cell.Height = float(maxr - minr)
    cell.Solidity = float(prop.solidity)
    cell.EllipMaj = float(prop.axis_major_length)

    mask_img = prop.image.astype(np.uint8)
    if mask_img.shape[0] >= 2 and mask_img.shape[1] >= 2:
        max_feret, min_feret, _, _ = feret.all(mask_img)
        cell.Feret = float(max_feret)
        cell.MinFeret = float(min_feret)
    else:
        cell.Feret = float(max(cell.Width, cell.Height))
        cell.MinFeret = float(min(cell.Width, cell.Height))

    cell.Neighbors = int(neighbor_count)
    cell.get_output()
    return cell


def get_all_cells(labeled_image: npt.NDArray[np.int_]) -> list[Cell]:
    props = measure.regionprops(labeled_image)
    neighbor_counts = get_neighbor_counts(labeled_image)
    height = labeled_image.shape[0]
    return [
        prop2cell(prop, int(neighbor_counts[prop.label]), height)
        for prop in props
        if prop.label != 0
    ]


def analyze_segmentation_from_labels(
    labels: npt.NDArray[np.int_ | np.int32],
    min_size: int = 10,
) -> SegmentationAnalysis:
    t0 = time.perf_counter()
    lbl = np.asarray(labels, dtype=np.int32)
    if min_size > 1 and lbl.size > 0 and lbl.max() > 0:
        counts = np.bincount(lbl.ravel())
        small = counts < min_size
        small[0] = False
        if np.any(small):
            lbl = lbl.copy()
            lbl[small[lbl]] = 0

    height, width = lbl.shape
    props = measure.regionprops(lbl)
    neighbor_counts = get_neighbor_counts(lbl)

    cells: list[Cell] = []
    border_dists: list[int] = []
    for prop in props:
        if prop.label == 0:
            continue
        minr, minc, maxr, maxc = prop.bbox
        border_dist = int(min(minr, minc, height - maxr, width - maxc))
        cells.append(prop2cell(prop, int(neighbor_counts[prop.label]), height))
        border_dists.append(border_dist)

    logger.debug(
        "Analyzed %d cells (%dx%d) in %s",
        len(cells),
        width,
        height,
        format_duration(time.perf_counter() - t0),
    )
    return SegmentationAnalysis(
        labels=lbl,
        cells=cells,
        border_dists=border_dists,
        height=height,
        width=width,
    )


def analyze_segmentation(
    segment_2d: npt.NDArray[np.uint8],
    min_size: int = 10,
) -> SegmentationAnalysis:
    labels = label_cells(segment_2d, min_size=min_size)
    return analyze_segmentation_from_labels(labels, min_size=1)


def analyze_segmentation_cached(backup: str) -> SegmentationAnalysis:
    key = hashlib.blake2b(backup.encode("ascii"), digest_size=16).hexdigest()

    while True:
        wait_event: threading.Event | None = None
        is_owner = False
        with _ANALYSIS_CACHE_LOCK:
            cached = _ANALYSIS_CACHE.get(key)
            if cached is not None:
                _ANALYSIS_CACHE.move_to_end(key)
                logger.debug("Analysis cache hit (%s, %d cells)", key[:8], len(cached.cells))
                return cached

            wait_event = _ANALYSIS_INFLIGHT.get(key)
            if wait_event is None:
                wait_event = threading.Event()
                _ANALYSIS_INFLIGHT[key] = wait_event
                is_owner = True

        if not is_owner:
            wait_event.wait()
            continue

        try:
            t0 = time.perf_counter()
            segment_array = decode(backup)
            analysis = analyze_segmentation(segment_array[:, :, 0])
            with _ANALYSIS_CACHE_LOCK:
                _ANALYSIS_CACHE[key] = analysis
                if len(_ANALYSIS_CACHE) > _ANALYSIS_CACHE_MAX:
                    _ANALYSIS_CACHE.popitem(last=False)
            logger.info(
                "Analyzed segmentation (%dx%d, %d cells) in %s",
                analysis.width,
                analysis.height,
                len(analysis.cells),
                format_duration(time.perf_counter() - t0),
            )
            return analysis
        finally:
            with _ANALYSIS_CACHE_LOCK:
                _ANALYSIS_INFLIGHT.pop(key, None)
            wait_event.set()


def filter_border_cells(
    analysis: SegmentationAnalysis,
    pixel: int | None,
) -> list[Cell]:
    min_dist = 0 if pixel is None else max(0, int(pixel))
    if min_dist == 0:
        return list(analysis.cells)
    return [
        cell
        for cell, dist in zip(analysis.cells, analysis.border_dists)
        if dist >= min_dist
    ]


def get_image_by(
    property_name: str,
    labels: npt.NDArray[np.int_],
    cells: list[Cell],
) -> npt.NDArray[np.float64]:
    max_label = int(labels.max())
    lut = np.full(max_label + 1, np.nan, dtype=np.float64)
    for cell in cells:
        if 0 < cell.Label <= max_label:
            value = getattr(cell, property_name)
            if value is not None and not np.isnan(value):
                lut[cell.Label] = value
    return lut[labels]


def remove_border_cells(
    labels: npt.NDArray[np.int_],
    cells: list[Cell],
    pixel: int,
) -> list[Cell]:
    if pixel <= 0:
        return list(cells)
    height, width = labels.shape
    p = min(pixel, height, width)
    border_labels = set(
        np.unique(
            np.concatenate(
                (
                    labels[:p, :].ravel(),
                    labels[-p:, :].ravel(),
                    labels[:, :p].ravel(),
                    labels[:, -p:].ravel(),
                )
            )
        ).tolist()
    )
    return [cell for cell in cells if cell.Label not in border_labels]


def save_image(path: str | Path, array: np.ndarray) -> Path:
    """Save an RGB/grayscale uint8 image or a lossless 2D integer label mask to disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arr = np.asarray(array)
    if arr.ndim == 2 and arr.dtype in (np.uint16, np.int32, np.uint32, np.int64):
        min_v = int(arr.min()) if arr.size > 0 else 0
        max_v = int(arr.max()) if arr.size > 0 else 0
        if min_v >= 0 and max_v <= 65535:
            out_arr = arr.astype(np.uint16)
        elif min_v >= 0:
            out_arr = arr.astype(np.uint32)
        else:
            out_arr = arr.astype(np.int32)
        tifffile.imwrite(str(out_path), out_arr, compression="zlib")
        return out_path.resolve()

    if arr.ndim == 3 and arr.shape[2] >= 3:
        to_write = cv2.cvtColor(arr[:, :, :3].astype(np.uint8), cv2.COLOR_RGB2BGR)
    else:
        to_write = arr.astype(np.uint8)

    ok = cv2.imwrite(str(out_path), to_write)
    if not ok:
        raise ValueError(f"Failed to write image to {out_path}")
    return out_path.resolve()
