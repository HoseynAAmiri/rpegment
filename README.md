# rpegment

[![PyPI version](https://img.shields.io/pypi/v/rpegment.svg)](https://pypi.org/project/rpegment/)
[![Python versions](https://img.shields.io/pypi/pyversions/rpegment.svg)](https://pypi.org/project/rpegment/)
[![License: MIT](https://img.shields.io/badge/License-MIT-teal.svg)](https://github.com/HoseynAAmiri/rpegment/blob/main/LICENSE)
[![GitHub release](https://img.shields.io/github/v/release/HoseynAAmiri/rpegment)](https://github.com/HoseynAAmiri/rpegment/releases)

`rpegment` is an interactive web application, CLI tool, and Python library for segmenting RPE (Retinal Pigment Epithelium) confocal images using Cellpose 4 (Cellpose-SAM), refining segmentation boundaries interactively, and computing single-cell morphology metrics.

## Features

- **Cellpose 4 Segmentation**: Runs `CellposeModel` (`cpsam_v2`) with cached model loading, configurable signal channel extraction (`auto`, RGB, fluorophore presets, or custom hex color), optional cell diameter override, and vectorized skeletonized boundary extraction.
- **CPU & Apple Silicon Friendly**: Automatically selects `float32` + `batch_size=1` on CPU (avoiding slow software-emulated `bfloat16` on CPUs), supports Apple Silicon (`mps`) and NVIDIA (`cuda`), and guards segmentation and analysis caches with thread locks.
- **CLI & Batch Pipeline**: Built with `typer` and `rich` for single-image or folder batch segmentation, skeleton/label/overlap export, and morphology CSV generation.
- **Terminal Progress & Action Logging**: Structured, timed terminal logs (on `stderr`) report model loading, CPU/GPU selection, Cellpose inference time, skeletonization, mask analysis, and UI actions.
- **Interactive Web UI**: Draw closed freeform paths directly on the segmentation canvas (with optional confocal overlap view and 20-step undo stack), inspect linked spatial heatmaps and histograms, and export PNG/CSV results.

## Installation

### From PyPI

```bash
pip install rpegment
```

Or with `uv`:

```bash
uv add rpegment
```

### From Source (Development)

```bash
uv sync
```

## Web Application

Launch the interactive Dash UI via the CLI:

```bash
rpegment app --port 8001 --data-dir ./data
```

Or in a local source checkout:

```bash
uv run rpegment app --port 8001 --data-dir ./data
# or
uv run main.py
```

Pass `-v` / `--verbose` before the subcommand to include debug timings and Cellpose's internal logs:

```bash
rpegment -v app --data-dir ./data
```

## CLI Usage

Run `rpegment --help` (or `rpegment <command> --help`) for all options. Global logging flags go before the subcommand:

- `-v`, `--verbose`: Enable `DEBUG` logs (including Cellpose logs)
- `-q`, `--quiet`: Only show warnings and errors
- `-V`, `--version`: Print installed version and exit

### `rpegment segment` — Segment Raw Images

Segment a single image and write the skeleton mask (`<stem>_segment.png` by default):

```bash
rpegment segment data/1.TIF
```

Batch-segment a folder and export skeleton masks, lossless integer instance labels (`_labels.tif`), confocal overlaps (`_overlap.png`), per-image CSVs, and one combined CSV:

```bash
rpegment segment data/ -o outputs/ \
  --skeleton \
  --labels \
  --overlap \
  --csv \
  --combined-csv outputs/all_cells.csv
```

Useful options:

- `--skeleton / --no-skeleton` (default: `--skeleton`): Save 1-px skeletonized boundaries (`<stem>_segment.<fmt>`).
- `--labels / --no-labels` (default: `--no-labels`): Save lossless 16/32-bit integer Cellpose instance mask (`<stem>_labels.tif`).
- `--overlap / --no-overlap` (default: `--no-overlap`): Save signal + boundary overlay (`<stem>_overlap.<fmt>`).
- `--csv / --no-csv` (default: `--no-csv`): Save single-cell morphology metrics (`<stem>_metrics.csv`).
- `--combined-csv PATH`: Aggregate metrics across all processed images into one CSV with an `Image` column.
- `--format`, `-f` (`png` | `tif`, default: `png`): Image format for skeleton and overlap outputs.
- `--channel`, `-c`: Signal channel (`auto`, `red`, `green`, `blue`, `orange`, `yellow`, `cyan`, `magenta`, `violet`, `gray`, `custom`).
- `--custom-hex`: Hex color (e.g. `#ff8000`) when `--channel custom`.
- `--diameter`, `-d`: Expected cell diameter in pixels (default: `auto`).
- `--device`: Compute device (`auto`, `cpu`, `cuda`, or `mps`).
- `--batch-size`: Override Cellpose tile batch size (defaults to `1` on CPU, `8` on GPU).
- `--border` (default: `1`): Exclude cells within this distance (px) of image borders for CSV metrics.
- `--min-size` (default: `10`): Minimum cell area (px) for CSV metrics.
- `--overwrite / --no-overwrite` (default: `--no-overwrite`): Skip images whose requested outputs already exist unless `--overwrite` is passed.

### `rpegment analyze` — Analyze Existing Masks

Compute morphology CSVs from existing skeleton masks (`*_segment.*`) or integer label masks (`*_labels.tif`):

```bash
# Single mask
rpegment analyze data/3_segment.TIF -o metrics/3_metrics.csv

# Batch folder of masks
rpegment analyze outputs/ -o metrics/ --combined-csv metrics/combined.csv --border 1
```

Use `--mask-type` (`auto`, `skeleton`, or `labels`) to override automatic detection (by default, 2D 16/32-bit integer TIFFs are treated as `labels` and 8-bit boundary images as `skeleton`).

### `rpegment info` — Environment & Device Diagnostics

Check Python/PyTorch/Cellpose versions, CUDA/MPS availability, auto-selected dtype (`float32` on CPU/MPS, `bfloat16` on CUDA), CPU thread count, and cached Cellpose weights:

```bash
rpegment info
```

## Terminal Logging

Diagnostic logs are printed to `stderr` using `rich`, showing timestamps, stage durations, device/dtype selection, and Cellpose inference timings (which typically account for most runtime on CPU):

- **Model loading**: Logs device (`cpu`, `cuda`, `mps`), dtype (`float32` or `bfloat16`), and load time (noting that first run may download weights).
- **Segmentation**: Logs image dimensions, channel, diameter, device, `batch_size`, estimated `256×256` tiles, Cellpose inference duration, cell count, and skeletonization time.
- **UI actions**: Logs folder selection, sample/upload loads, segmentation clicks, shape edits, undo steps, and PNG/CSV downloads.

## Python Scripting API

Use `rpegment` directly in Python scripts or notebooks:

```python
import logging
from rpegment import analyze_mask, configure_logging, save_image, segment_image

configure_logging(level=logging.INFO)

result = segment_image(
    "data/1.TIF",
    channel="auto",
    diameter=None,
    device="auto",  # uses cuda -> mps -> cpu (float32, batch_size=1)
)

# Access raw RGB, integer instance labels, skeleton boundaries, and overlap RGB
save_image("out/1_segment.png", result.skeleton)
save_image("out/1_labels.tif", result.labels)
save_image("out/1_overlap.png", result.overlap())

# Compute morphology metrics DataFrame directly from labels or skeleton
df = result.analyze(border=1, use_labels=True)
df.to_csv("out/1_metrics.csv", index=False)

# Or analyze an existing mask file
df_existing = analyze_mask("data/3_segment.TIF", border=1)
```

Also available for launching the web app programmatically:

```python
from rpegment import app

app.run(debug=True, port=8001)
```

## CPU Performance Notes

Cellpose 4's default `CellposeModel` uses `bfloat16` weights and `batch_size=8`. On CPUs without native BF16 hardware, PyTorch software-emulates `bfloat16`, which is much slower than `float32`. `rpegment` automatically uses `float32` and `batch_size=1` on CPU (keeping `bfloat16` and `batch_size=8` on CUDA) and serializes segmentation requests with a lock so concurrent UI clicks do not trigger parallel runs or out-of-memory errors.

## Testing & Publishing

Run the test suite:

```bash
uv run pytest -v
```

Bump version, update `CHANGELOG.md`, and create a git tag with Commitizen:

```bash
uv run cz bump --changelog
```

Build and publish distributions:

```bash
rm -rf dist/
uv build
uv publish
```

---

## References

```bibtex
@article{stringer2024cellpose3,
  title={Cellpose3: one-click image restoration for improved cellular segmentation},
  author={Stringer, Carsen and Pachitariu, Marius},
  journal={bioRxiv},
  pages={2024--02},
  year={2024},
  publisher={Cold Spring Harbor Laboratory}
}

@article{ortolan2022single,
  title={Single-cell--resolution map of human retinal pigment epithelium helps discover subpopulations with differential disease sensitivity},
  author={Ortolan, Davide and Sharma, Ruchi and Volkov, Andrei and Maminishkis, Arvydas and Hotaling, Nathan A and Huryn, Laryssa A and Cukras, Catherine and Di Marco, Stefano and Bisti, Silvia and Bharti, Kapil},
  journal={Proceedings of the National Academy of Sciences},
  volume={119},
  number={19},
  pages={e2117553119},
  year={2022},
  publisher={National Acad Sciences}
}
```
