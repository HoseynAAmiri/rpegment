from importlib import metadata

from . import app
from .cell import Cell
from .logging_utils import configure_logging
from .pipeline import SegmentationResult, analyze_mask, load_image, segment_image
from .src.components.image import save_image

_FALLBACK_VERSION = "1.2.0"

try:
    __version__ = metadata.version("rpegment")
except metadata.PackageNotFoundError:
    __version__ = _FALLBACK_VERSION

__all__ = [
    "__version__",
    "app",
    "Cell",
    "SegmentationResult",
    "load_image",
    "segment_image",
    "analyze_mask",
    "save_image",
    "configure_logging",
]
