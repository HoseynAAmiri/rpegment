import logging
from rich.console import Console
from rich.logging import RichHandler

LOGGER_NAME = "rpegment"


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a namespaced logger under ``rpegment``."""
    if not name:
        return logging.getLogger(LOGGER_NAME)
    clean = name.removeprefix(f"{LOGGER_NAME}.")
    return logging.getLogger(f"{LOGGER_NAME}.{clean}")


def _resolve_level(level: int | str) -> int:
    if isinstance(level, int):
        return level
    resolved = logging.getLevelName(str(level).strip().upper())
    if isinstance(resolved, int):
        return resolved
    raise ValueError(f"Invalid log level: {level!r}")


def configure_logging(
    level: int | str = logging.INFO,
    *,
    include_cellpose: bool = False,
) -> logging.Logger:
    """Configure rich terminal logging on stderr for ``rpegment`` (idempotent)."""
    numeric_level = _resolve_level(level)

    handler = RichHandler(
        console=Console(stderr=True),
        rich_tracebacks=True,
        show_path=False,
        markup=False,
        log_time_format="[%H:%M:%S]",
    )
    handler.setLevel(logging.NOTSET)

    logger = logging.getLogger(LOGGER_NAME)
    logger.handlers.clear()
    logger.addHandler(handler)
    logger.setLevel(numeric_level)
    logger.propagate = False

    cp_logger = logging.getLogger("cellpose")
    cp_logger.handlers.clear()
    cp_logger.addHandler(handler)
    cp_logger.setLevel(
        logging.INFO if (include_cellpose or numeric_level <= logging.DEBUG) else logging.WARNING
    )
    cp_logger.propagate = False

    return logger


def format_duration(seconds: float) -> str:
    """Format an elapsed duration in seconds into a human-readable string."""
    if seconds < 1.0:
        return f"{round(seconds * 1000)} ms"
    return f"{seconds:.2f} s"
