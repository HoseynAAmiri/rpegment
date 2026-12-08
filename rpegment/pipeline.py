from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
import tifffile

from .cell import Cell
from .logging_utils import format_duration, get_logger
from .src.components import image
from .src.components.layout import MASK_EXTS, SUPPORTED_IMAGE_EXTS

logger = get_logger("pipeline")

SUPPORTED_CHANNELS: tuple[str, ...] = (
    "auto",
    "red",
    "green",
    "blue",
    "orange",
    "yellow",
    "cyan",
    "magenta",
    "violet",
    "gray",
    "custom",
)


@dataclass
class SegmentationResult:
    raw: npt.NDArray[np.uint8]
    labels: npt.NDArray[np.int32]
    skeleton: npt.NDArray[np.uint8]
    channel: str = "auto"
    custom_hex: str | None = None

    def overlap(self) -> npt.NDArray[np.uint8]:
        """Return an RGB overlay of the skeleton boundaries on the raw signal channel."""
        return image.overlap(
            self.raw,
            self.skeleton,
            channel=self.channel,
            custom_hex=self.custom_hex,
        )

    def analyze(
        self,
        *,
        border: int = 1,
        min_size: int = 10,
        use_labels: bool = False,
    ) -> pd.DataFrame:
        """Compute single-cell morphology metrics for this segmentation result."""
        if use_labels:
            return analyze_mask(
                self.labels,
                border=border,
                min_size=min_size,
                mask_type="labels",
            )
        return analyze_mask(
            self.skeleton,
            border=border,
            min_size=min_size,
            mask_type="skeleton",
        )


def load_image(path: str | Path) -> npt.NDArray[np.uint8]:
    """Load an image file (`.tif`, `.png`, `.jpg`, `.czi`) as an RGB uint8 array."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Image file not found: {file_path}")
    t0 = time.perf_counter()
    raw_bytes = file_path.read_bytes()
    rgb = image.decode_bytes(raw_bytes, filename=file_path.name)
    logger.debug(
        "Loaded image %s (%dx%d) in %s",
        file_path.name,
        rgb.shape[1],
        rgb.shape[0],
        format_duration(time.perf_counter() - t0),
    )
    return rgb


def load_mask(path: str | Path) -> npt.NDArray:
    """Load a segmentation mask, preserving 16/32-bit integer labels for TIFF files."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Mask file not found: {file_path}")

    if file_path.suffix.lower() in (".tif", ".tiff"):
        arr = np.squeeze(tifffile.imread(str(file_path)))
        return arr

    return image.decode_bytes(file_path.read_bytes(), filename=file_path.name)


def _normalize_channel(channel: str) -> str:
    ch = (channel or "auto").strip().lower()
    if ch not in SUPPORTED_CHANNELS:
        raise ValueError(
            f"Unsupported channel {channel!r}. Choose from: {', '.join(SUPPORTED_CHANNELS)}."
        )
    return ch


def segment_image(
    source: str | Path | np.ndarray,
    *,
    diameter: float | None = None,
    channel: str = "auto",
    custom_hex: str | None = None,
    device: str = "auto",
    batch_size: int | None = None,
) -> SegmentationResult:
    """Segment an image file or numpy array with Cellpose and extract skeleton boundaries."""
    norm_channel = _normalize_channel(channel)
    if isinstance(source, (str, Path)):
        raw_rgb = load_image(source)
    else:
        arr = np.asarray(source)
        if arr.ndim == 3 and arr.dtype == np.uint8 and arr.shape[2] == 3:
            raw_rgb = arr
        else:
            raw_rgb = image._normalize_to_uint8_rgb(arr)

    labels, skeleton = image.segment_masks(
        raw_rgb,
        diameter=diameter,
        channel=norm_channel,
        custom_hex=custom_hex,
        device=device,
        batch_size=batch_size,
    )
    return SegmentationResult(
        raw=raw_rgb,
        labels=labels,
        skeleton=skeleton,
        channel=norm_channel,
        custom_hex=custom_hex,
    )


def analyze_mask(
    source: str | Path | np.ndarray,
    *,
    border: int = 1,
    min_size: int = 10,
    mask_type: str = "auto",
) -> pd.DataFrame:
    """Analyze a skeleton boundary mask or integer label mask into a morphology DataFrame."""
    mtype = (mask_type or "auto").strip().lower()
    if mtype not in {"auto", "skeleton", "labels"}:
        raise ValueError(
            f"Unsupported mask_type {mask_type!r}. Choose from 'auto', 'skeleton', or 'labels'."
        )

    arr = load_mask(source) if isinstance(source, (str, Path)) else np.asarray(source)

    if mtype == "auto":
        is_labels = arr.ndim == 2 and arr.dtype in (
            np.uint16,
            np.int32,
            np.uint32,
            np.int64,
        )
    else:
        is_labels = mtype == "labels"

    t0 = time.perf_counter()
    if is_labels:
        labels_2d = arr[:, :, 0] if arr.ndim == 3 else arr
        analysis = image.analyze_segmentation_from_labels(
            labels_2d.astype(np.int_),
            min_size=min_size,
        )
    else:
        seg_2d = arr[:, :, 0] if arr.ndim == 3 else arr
        if seg_2d.dtype != np.uint8:
            seg_2d = image._normalize_to_uint8_rgb(seg_2d)[:, :, 0]
        analysis = image.analyze_segmentation(seg_2d, min_size=min_size)

    cells = image.filter_border_cells(analysis, border)
    logger.info(
        "Mask analysis (%s, %dx%d): %d cells kept (%d border excluded) in %s",
        "labels" if is_labels else "skeleton",
        analysis.width,
        analysis.height,
        len(cells),
        len(analysis.cells) - len(cells),
        format_duration(time.perf_counter() - t0),
    )
    columns = list(Cell.__annotations__.keys())
    return pd.DataFrame([cell.__dict__ for cell in cells], columns=columns)


def collect_input_files(
    inputs: Sequence[Path],
    *,
    mode: Literal["raw", "mask"] = "raw",
) -> list[Path]:
    """Expand files and directories into an ordered, deduplicated list of input paths."""
    collected: list[Path] = []
    seen: set[Path] = set()

    for item in inputs:
        path = Path(item).expanduser()
        if path.is_file():
            resolved = path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                collected.append(path)
            continue

        if path.is_dir():
            entries = sorted(path.iterdir(), key=lambda p: p.name.lower())
            for entry in entries:
                if not entry.is_file():
                    continue
                suffix = entry.suffix.lower()
                stem_lower = entry.stem.lower()
                if mode == "raw":
                    if suffix not in SUPPORTED_IMAGE_EXTS:
                        continue
                    if stem_lower.endswith(("_segment", "_overlap", "_labels")):
                        continue
                else:
                    if suffix not in MASK_EXTS:
                        continue
                    if not stem_lower.endswith(("_segment", "_labels")):
                        continue

                resolved = entry.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    collected.append(entry)
            continue

        raise FileNotFoundError(f"Input path not found: {path}")

    return collected
