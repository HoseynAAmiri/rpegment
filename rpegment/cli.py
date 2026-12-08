from importlib import metadata
import logging
import os
from pathlib import Path
import platform
import time
from typing import Annotated

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
import torch
import typer

from . import __version__, app as rpegment_app
from .logging_utils import configure_logging, format_duration, get_logger
from .pipeline import (
    SUPPORTED_CHANNELS,
    analyze_mask,
    collect_input_files,
    segment_image,
)
from .src.components import image

logger = get_logger("cli")
stdout_console = Console()

cli = typer.Typer(
    name="rpegment",
    help="RPE confocal segmentation & single-cell morphology CLI and web app.",
    epilog=(
        "[bold]Examples:[/bold]\n\n"
        "  rpegment app --port 8001 --data-dir ./data\n\n"
        "  rpegment segment data/1.TIF\n\n"
        "  rpegment segment data/ -o out/ --labels --overlap --csv --combined-csv out/all.csv\n\n"
        "  rpegment analyze out/ --combined-csv out/all.csv\n\n"
        "  rpegment info"
    ),
    no_args_is_help=True,
    rich_markup_mode="rich",
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"rpegment {__version__}")
        raise typer.Exit()


@cli.callback()
def main_callback(
    ctx: typer.Context,
    verbose: Annotated[
        bool,
        typer.Option(
            "--verbose",
            "-v",
            help="Enable verbose debug logging (including Cellpose logs).",
        ),
    ] = False,
    quiet: Annotated[
        bool,
        typer.Option(
            "--quiet",
            "-q",
            help="Suppress informational logs and only show warnings/errors.",
        ),
    ] = False,
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Show the rpegment version and exit.",
        ),
    ] = False,
) -> None:
    if verbose and quiet:
        raise typer.BadParameter("Cannot combine --verbose and --quiet.")

    ctx.ensure_object(dict)
    ctx.obj["verbose"] = verbose
    ctx.obj["quiet"] = quiet

    level = logging.DEBUG if verbose else (logging.WARNING if quiet else logging.INFO)
    configure_logging(level=level, include_cellpose=verbose)


@cli.command(
    "app",
    epilog=(
        "[bold]Examples:[/bold]\n\n"
        "  rpegment app --data-dir ./data\n\n"
        "  rpegment -v app --host 0.0.0.0 --port 8001"
    ),
)
def cmd_app(
    ctx: typer.Context,
    host: Annotated[
        str,
        typer.Option("--host", help="Host interface to bind."),
    ] = "127.0.0.1",
    port: Annotated[
        int,
        typer.Option("--port", "-p", help="Port to listen on."),
    ] = 8001,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Initial dataset folder for the header selector."),
    ] = None,
    debug: Annotated[
        bool,
        typer.Option("--debug", help="Enable Dash debug mode."),
    ] = False,
) -> None:
    """Launch the interactive RPEgment web application."""
    verbose = bool((ctx.obj or {}).get("verbose", False))
    rpegment_app.run(
        debug=debug,
        port=port,
        host=host,
        data_dir=str(data_dir) if data_dir is not None else None,
        verbose=verbose,
    )


@cli.command(
    "segment",
    epilog=(
        "[bold]Examples:[/bold]\n\n"
        "  rpegment segment data/1.TIF\n\n"
        "  rpegment segment data/ -o out/ --labels --overlap --csv --combined-csv out/all.csv\n\n"
        "  rpegment segment sample.czi --channel green --diameter 35 --device cpu"
    ),
)
def cmd_segment(
    inputs: Annotated[
        list[Path],
        typer.Argument(help="One or more image files (.tif, .png, .jpg, .czi) or folders."),
    ],
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", "-o", help="Directory for output files (defaults to each input's folder)."),
    ] = None,
    skeleton: Annotated[
        bool,
        typer.Option("--skeleton/--no-skeleton", help="Save skeletonized cell boundary mask (<stem>_segment.<fmt>)."),
    ] = True,
    labels: Annotated[
        bool,
        typer.Option("--labels/--no-labels", help="Save lossless integer instance label mask (<stem>_labels.tif)."),
    ] = False,
    overlap: Annotated[
        bool,
        typer.Option("--overlap/--no-overlap", help="Save confocal signal + boundary overlap (<stem>_overlap.<fmt>)."),
    ] = False,
    csv: Annotated[
        bool,
        typer.Option("--csv/--no-csv", help="Save per-cell morphology metrics CSV (<stem>_metrics.csv)."),
    ] = False,
    combined_csv: Annotated[
        Path | None,
        typer.Option("--combined-csv", help="Write combined morphology metrics across all inputs to a single CSV."),
    ] = None,
    format: Annotated[
        str,
        typer.Option("--format", "-f", help="Image format for skeleton/overlap outputs ('png' or 'tif')."),
    ] = "png",
    channel: Annotated[
        str,
        typer.Option("--channel", "-c", help=f"Signal channel: {', '.join(SUPPORTED_CHANNELS)}."),
    ] = "auto",
    custom_hex: Annotated[
        str | None,
        typer.Option("--custom-hex", help="Hex color (e.g. '#ff8000') when --channel custom."),
    ] = None,
    diameter: Annotated[
        float | None,
        typer.Option("--diameter", "-d", help="Expected cell diameter in pixels (default: auto)."),
    ] = None,
    device: Annotated[
        str,
        typer.Option("--device", help="Compute device: 'auto', 'cpu', 'cuda', or 'mps'."),
    ] = "auto",
    batch_size: Annotated[
        int | None,
        typer.Option("--batch-size", help="Tile batch size for Cellpose (defaults to 1 on CPU, 8 on GPU)."),
    ] = None,
    border: Annotated[
        int,
        typer.Option("--border", min=0, help="Exclude cells within this distance (px) of image borders for CSV metrics."),
    ] = 1,
    min_size: Annotated[
        int,
        typer.Option("--min-size", min=1, help="Minimum cell area (px) for CSV metrics."),
    ] = 10,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite/--no-overwrite", help="Overwrite existing output files instead of skipping."),
    ] = False,
) -> None:
    """Segment RPE confocal images and export skeletons, label masks, overlaps, and CSV metrics."""
    fmt = format.strip().lower().lstrip(".")
    if fmt == "tiff":
        fmt = "tif"
    if fmt not in {"png", "tif"}:
        raise typer.BadParameter("Format must be 'png' or 'tif'.")

    norm_channel = channel.strip().lower()
    if norm_channel not in SUPPORTED_CHANNELS:
        raise typer.BadParameter(
            f"Unsupported channel {channel!r}. Choose from: {', '.join(SUPPORTED_CHANNELS)}."
        )

    norm_device = device.strip().lower()
    if norm_device not in {"auto", "cpu", "cuda", "mps"}:
        raise typer.BadParameter("Device must be 'auto', 'cpu', 'cuda', or 'mps'.")

    if not any([skeleton, labels, overlap, csv, combined_csv is not None]):
        raise typer.BadParameter(
            "Enable at least one output (--skeleton, --labels, --overlap, --csv, or --combined-csv)."
        )

    try:
        files = collect_input_files(inputs, mode="raw")
    except FileNotFoundError as exc:
        raise typer.BadParameter(str(exc)) from exc

    if not files:
        logger.warning("No supported raw images found in the provided input(s).")
        raise typer.Exit(code=1)

    logger.info("Queued %d image(s) for segmentation", len(files))

    summary_rows: list[tuple[str, str, str, str]] = []
    combined_frames: list[pd.DataFrame] = []
    t_batch = time.perf_counter()

    for idx, img_path in enumerate(files, start=1):
        out_dir = output_dir if output_dir is not None else img_path.parent
        skel_path = out_dir / f"{img_path.stem}_segment.{fmt}" if skeleton else None
        labels_path = out_dir / f"{img_path.stem}_labels.tif" if labels else None
        overlap_path = out_dir / f"{img_path.stem}_overlap.{fmt}" if overlap else None
        csv_path = out_dir / f"{img_path.stem}_metrics.csv" if csv else None

        per_image_paths = [
            p for p in (skel_path, labels_path, overlap_path, csv_path) if p is not None
        ]
        if (
            not overwrite
            and per_image_paths
            and combined_csv is None
            and all(p.exists() for p in per_image_paths)
        ):
            logger.info(
                "[%d/%d] Skipping %s (all requested outputs already exist; pass --overwrite to regenerate)",
                idx,
                len(files),
                img_path.name,
            )
            summary_rows.append(
                (
                    img_path.name,
                    "skipped",
                    ", ".join(p.name for p in per_image_paths),
                    "—",
                )
            )
            continue

        t_item = time.perf_counter()
        logger.info("[%d/%d] Segmenting %s", idx, len(files), img_path)
        result = segment_image(
            img_path,
            diameter=diameter,
            channel=norm_channel,
            custom_hex=custom_hex,
            device=norm_device,
            batch_size=batch_size,
        )

        written: list[str] = []
        if skel_path is not None:
            image.save_image(skel_path, result.skeleton)
            written.append(skel_path.name)
        if labels_path is not None:
            image.save_image(labels_path, result.labels)
            written.append(labels_path.name)
        if overlap_path is not None:
            image.save_image(overlap_path, result.overlap())
            written.append(overlap_path.name)

        n_raw_cells = int(result.labels.max()) if result.labels.size > 0 else 0
        if csv_path is not None or combined_csv is not None:
            df = result.analyze(border=border, min_size=min_size, use_labels=True)
            if csv_path is not None:
                csv_path.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(csv_path, index=False)
                written.append(csv_path.name)
            if combined_csv is not None:
                df_named = df.copy()
                df_named.insert(0, "Image", img_path.name)
                combined_frames.append(df_named)
            cells_str = f"{len(df)} kept / {n_raw_cells}"
        else:
            cells_str = str(n_raw_cells)

        elapsed = format_duration(time.perf_counter() - t_item)
        summary_rows.append((img_path.name, cells_str, ", ".join(written) or "—", elapsed))

    if combined_csv is not None and combined_frames:
        combined_csv.parent.mkdir(parents=True, exist_ok=True)
        merged = pd.concat(combined_frames, ignore_index=True)
        merged.to_csv(combined_csv, index=False)
        logger.info("Wrote combined metrics CSV (%d rows) to %s", len(merged), combined_csv)

    logger.info(
        "Batch segmentation completed (%d image(s)) in %s",
        len(files),
        format_duration(time.perf_counter() - t_batch),
    )

    table = Table(title="RPEgment Segmentation Summary")
    table.add_column("Image", style="bold")
    table.add_column("Cells", justify="right")
    table.add_column("Outputs")
    table.add_column("Time", justify="right")
    for row in summary_rows:
        table.add_row(*row)
    stdout_console.print(table)


@cli.command(
    "analyze",
    epilog=(
        "[bold]Examples:[/bold]\n\n"
        "  rpegment analyze data/3_segment.TIF -o metrics/3_metrics.csv\n\n"
        "  rpegment analyze out/ -o metrics/ --combined-csv metrics/combined.csv\n\n"
        "  rpegment analyze out/sample_labels.tif --mask-type labels --border 2"
    ),
)
def cmd_analyze(
    inputs: Annotated[
        list[Path],
        typer.Argument(help="One or more mask files (*_segment.* / *_labels.tif) or directories."),
    ],
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Output CSV path (for single input) or output directory."),
    ] = None,
    combined_csv: Annotated[
        Path | None,
        typer.Option("--combined-csv", help="Write combined morphology metrics across all masks to one CSV."),
    ] = None,
    mask_type: Annotated[
        str,
        typer.Option("--mask-type", help="Mask format: 'auto', 'skeleton', or 'labels'."),
    ] = "auto",
    border: Annotated[
        int,
        typer.Option("--border", min=0, help="Exclude cells within this distance (px) of image borders."),
    ] = 1,
    min_size: Annotated[
        int,
        typer.Option("--min-size", min=1, help="Minimum cell area in pixels."),
    ] = 10,
) -> None:
    """Compute morphology metrics from existing skeleton or label masks."""
    mtype = mask_type.strip().lower()
    if mtype not in {"auto", "skeleton", "labels"}:
        raise typer.BadParameter("mask-type must be 'auto', 'skeleton', or 'labels'.")

    try:
        files = collect_input_files(inputs, mode="mask")
    except FileNotFoundError as exc:
        raise typer.BadParameter(str(exc)) from exc

    if not files:
        logger.warning("No matching mask files found in the provided input(s).")
        raise typer.Exit(code=1)

    logger.info("Queued %d mask(s) for morphology analysis", len(files))

    summary_rows: list[tuple[str, str, str, str, str]] = []
    combined_frames: list[pd.DataFrame] = []

    for idx, mask_path in enumerate(files, start=1):
        logger.info("[%d/%d] Analyzing %s", idx, len(files), mask_path)
        df = analyze_mask(mask_path, border=border, min_size=min_size, mask_type=mtype)

        if output is not None:
            if len(files) == 1 and output.suffix.lower() == ".csv":
                csv_path = output
            else:
                csv_path = output / f"{mask_path.stem}_metrics.csv"
        else:
            csv_path = mask_path.parent / f"{mask_path.stem}_metrics.csv"

        csv_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_path, index=False)

        if combined_csv is not None:
            df_named = df.copy()
            df_named.insert(0, "Image", mask_path.name)
            combined_frames.append(df_named)

        area_vals = df["Area"].dropna().to_numpy(dtype=np.float64) if "Area" in df else np.array([])
        hex_vals = df["Hex_Ave"].dropna().to_numpy(dtype=np.float64) if "Hex_Ave" in df else np.array([])
        mean_area = f"{float(np.mean(area_vals)):.1f}" if area_vals.size > 0 else "—"
        mean_hex = f"{float(np.mean(hex_vals)):.2f}" if hex_vals.size > 0 else "—"
        summary_rows.append((mask_path.name, str(len(df)), mean_area, mean_hex, str(csv_path.name)))

    if combined_csv is not None and combined_frames:
        combined_csv.parent.mkdir(parents=True, exist_ok=True)
        merged = pd.concat(combined_frames, ignore_index=True)
        merged.to_csv(combined_csv, index=False)
        logger.info("Wrote combined metrics CSV (%d rows) to %s", len(merged), combined_csv)

    table = Table(title="RPEgment Morphology Summary")
    table.add_column("Mask", style="bold")
    table.add_column("Kept Cells", justify="right")
    table.add_column("Mean Area", justify="right")
    table.add_column("Mean Hex_Ave", justify="right")
    table.add_column("CSV")
    for row in summary_rows:
        table.add_row(*row)
    stdout_console.print(table)


@cli.command("info")
def cmd_info() -> None:
    """Show environment, compute device, and cached Cellpose model diagnostics."""
    try:
        cp_version = metadata.version("cellpose")
    except metadata.PackageNotFoundError:
        cp_version = "unknown"

    try:
        has_cuda = bool(torch.cuda.is_available())
    except Exception:
        has_cuda = False

    try:
        mps_backend = getattr(torch.backends, "mps", None)
        has_mps = bool(mps_backend is not None and mps_backend.is_available())
    except Exception:
        has_mps = False

    auto_device, _ = image.resolve_device("auto")
    auto_dtype = "bfloat16" if auto_device == "cuda" else "float32"

    models_dir = Path.home() / ".cellpose" / "models"
    if models_dir.is_dir():
        cached_models = sorted(p.name for p in models_dir.iterdir() if p.is_file())
        models_str = ", ".join(cached_models) if cached_models else "none"
    else:
        models_str = "none"

    table = Table(title="RPEgment Environment")
    table.add_column("Property", style="bold")
    table.add_column("Value")
    table.add_row("rpegment", __version__)
    table.add_row("Python", platform.python_version())
    table.add_row("PyTorch", torch.__version__)
    table.add_row("Cellpose", cp_version)
    table.add_row("CUDA available", str(has_cuda))
    table.add_row("MPS available", str(has_mps))
    table.add_row("Auto device / dtype", f"{auto_device} / {auto_dtype}")
    table.add_row("CPU cores / Torch threads", f"{os.cpu_count()} / {torch.get_num_threads()}")
    table.add_row("Cached Cellpose models", models_str)
    stdout_console.print(table)


def main() -> None:
    cli()
