# rpegment

`rpegment` is an interactive web application for segmenting RPE (Retinal Pigment Epithelium) confocal images using Cellpose 4 (Cellpose-SAM), refining segmentation boundaries interactively, and exploring single-cell morphology metrics.

## Features

- **Cellpose 4 Segmentation**: Runs `CellposeModel` with cached model loading, configurable signal channel extraction (`Auto`, RGB, fluorophore presets, or custom hex color), optional cell diameter override, and vectorized skeletonized boundary extraction.
- **Interactive Refinement**: Draw closed freeform paths directly on the segmentation canvas (with optional confocal overlap view and 20-step undo stack) to repair cell borders.
- **Linked Morphology Analytics**: Bidirectional spatial metric heatmaps and distribution histograms, summary statistics popover, configurable border-cell exclusion, and instant CSV/PNG export.
- **Dataset Folder Browser**: Browse any local directory from the header (or pass `--data-dir`), or drag and drop `.tif`, `.png`, `.jpg`, or `.czi` images directly onto the canvases.

## Running with `uv`

1. Install dependencies and create the virtual environment:

```bash
uv sync
```

2. Run the app:

```bash
uv run main.py
```

Or via the installed script entry point (with an optional initial dataset folder):

```bash
uv run rpegment --port 8001 --data-dir ./data
```

3. Run the test suite:

```bash
uv run pytest
```

## Python Usage

```python
from rpegment import app

app.run(debug=True, port=8001)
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
