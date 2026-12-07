import math
from pathlib import Path
import time

import cv2
import numpy as np

from rpegment.app import create_app
from rpegment.cell import Cell
from rpegment.src.components import control, image, layout


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def test_cell_get_output_hexagon_and_low_neighbors():
    # Regular hexagon with side s=10
    s = 10.0
    area = 1.5 * math.sqrt(3.0) * s * s
    peri = 6.0 * s
    cell = Cell(
        Label=1,
        X=50.0,
        Y=50.0,
        Area=area,
        Peri=peri,
        Feret=2.0 * s,
        MinFeret=math.sqrt(3.0) * s,
        EllipMaj=2.0 * s,
        Width=2.0 * s,
        Height=math.sqrt(3.0) * s,
        Solidity=1.0,
        Neighbors=6,
    )
    cell.get_output()
    assert math.isclose(cell.Poly_SR, 1.0, rel_tol=1e-6)
    assert math.isclose(cell.Poly_AR, 1.0, rel_tol=1e-6)
    assert math.isclose(cell.Poly_Ave, 10.0, rel_tol=1e-6)
    assert math.isclose(cell.Hex_AR, 1.0, rel_tol=1e-6)
    assert math.isclose(cell.Hex_Ave, 9.775641025641026, rel_tol=1e-9)

    low_neighbor_cell = Cell(Label=2, Area=100.0, Peri=40.0, Solidity=1.0, Neighbors=2)
    low_neighbor_cell.get_output()
    assert math.isclose(low_neighbor_cell.AoP, 2.5, rel_tol=1e-9)
    assert math.isnan(low_neighbor_cell.Poly_Ave)
    assert math.isnan(low_neighbor_cell.Hex_Ave)


def test_encode_decode_preserves_rgb_channels():
    rgb = np.zeros((16, 20, 3), dtype=np.uint8)
    rgb[:, :10, 0] = 220  # Red half
    rgb[:, 10:, 2] = 180  # Blue half
    uri = image.encode(rgb)
    decoded = image.decode(uri)
    assert decoded.shape == rgb.shape
    assert np.array_equal(decoded, rgb)


def test_extract_boundaries_matches_reference_for_large_label_count():
    # Build a 20x20 grid of 400 cells (>255 to verify no uint8 truncation)
    mask_labels = np.zeros((120, 120), dtype=np.int32)
    label_id = 1
    for r in range(20):
        for c in range(20):
            mask_labels[r * 6 : (r + 1) * 6, c * 6 : (c + 1) * 6] = label_id
            label_id += 1

    boundaries = image._extract_boundaries_from_masks(mask_labels)
    assert boundaries.shape == (120, 120, 3)
    assert boundaries.dtype == np.uint8
    # Interior of each 6x6 cell should be 0, while boundaries are 255
    assert boundaries[3, 3, 0] == 0
    assert boundaries[5, 3, 0] == 255 or boundaries[6, 3, 0] == 255


def test_neighbor_counts_handles_border_cells_without_negative_slice_bug():
    # Regression test: cell 1 touches row 0 and col 0; previously minr-1=-1 produced an empty slice
    labels = np.zeros((20, 20), dtype=np.int_)
    labels[0:9, 0:9] = 1
    labels[0:9, 10:20] = 2
    labels[10:20, 0:20] = 3

    counts = image.get_neighbor_counts(labels, distance=2)
    assert counts[1] == 2
    assert counts[2] == 2
    assert counts[3] == 2


def test_overlap_does_not_mutate_inputs_and_handles_shape_mismatch():
    raw = np.full((32, 32, 3), 40, dtype=np.uint8)
    raw_copy = raw.copy()
    seg = np.zeros((32, 32, 3), dtype=np.uint8)
    seg[10, :, :] = 255

    blended = image.overlap(raw, seg)
    assert np.array_equal(raw, raw_copy)
    assert blended.shape == raw.shape
    assert np.array_equal(blended[:, :, 1], seg[:, :, 1])
    assert np.all(blended[:, :, 2] == 0)

    # Channel selection in overlap should isolate green signal when requested
    green_raw = np.zeros((32, 32, 3), dtype=np.uint8)
    green_raw[:16, :, 1] = 200
    blended_green = image.overlap(green_raw, seg, channel="green")
    assert blended_green[4, 4, 0] > blended_green[24, 4, 0]

    mismatch_seg = np.zeros((16, 16, 3), dtype=np.uint8)
    res_mismatch = image.overlap(raw, mismatch_seg)
    assert res_mismatch.shape == mismatch_seg.shape


def test_extract_signal_channel_presets_and_custom_hex():
    # Construct image with pure red, green, blue, orange (#ff8000), and violet (#8b00ff) pixels
    img = np.zeros((1, 5, 3), dtype=np.uint8)
    img[0, 0] = [200, 0, 0]      # red
    img[0, 1] = [0, 200, 0]      # green
    img[0, 2] = [0, 0, 200]      # blue
    img[0, 3] = [255, 128, 0]    # orange
    img[0, 4] = [139, 0, 255]    # violet

    assert image.extract_signal_channel(img, "red").tolist() == [[200, 0, 0, 255, 139]]
    assert image.extract_signal_channel(img, "green").tolist() == [[0, 200, 0, 128, 0]]
    assert image.extract_signal_channel(img, "blue").tolist() == [[0, 0, 200, 0, 255]]

    gray = image.extract_signal_channel(img, "gray")
    assert gray.shape == (1, 5)
    assert gray.dtype == np.uint8

    # Auto mode: single dominant channel (>=85%) picks that channel directly; mixed picks gray
    dominant_blue = np.zeros((8, 8, 3), dtype=np.uint8)
    dominant_blue[:, :, 2] = 180
    assert np.array_equal(image.extract_signal_channel(dominant_blue, "auto"), dominant_blue[:, :, 2])
    assert np.array_equal(image.extract_signal_channel(img, "auto"), gray)

    # Composite orange preset & custom hex
    orange_sig = image.extract_signal_channel(img, "orange")
    assert orange_sig[0, 3] == 255
    assert orange_sig[0, 2] == 0  # blue is orthogonal to orange

    violet_sig = image.extract_signal_channel(img, "violet")
    assert violet_sig[0, 4] == 255
    assert violet_sig[0, 1] == 0  # green is orthogonal to violet

    custom_orange = image.extract_signal_channel(img, "custom", "#ff8000")
    assert np.array_equal(custom_orange, orange_sig)

    # Black or invalid custom hex falls back safely to grayscale
    assert np.array_equal(image.extract_signal_channel(img, "custom", "#000000"), gray)
    assert np.array_equal(image.extract_signal_channel(img, "custom", "invalid"), gray)


def test_modify_segmentation_does_not_mutate_input():
    seg = np.zeros((40, 40, 3), dtype=np.uint8)
    seg_copy = seg.copy()
    modified = image.modify_segmentation(seg, "M10,10L30,10L30,30L10,30Z")
    assert np.array_equal(seg, seg_copy)
    assert modified[10, 20, 0] == 255
    assert modified[20, 20, 0] == 0


def test_get_image_by_lut_matches_cell_values():
    labels = np.array([[0, 1, 1], [2, 2, 0], [3, 0, 0]], dtype=np.int_)
    cells = [Cell(Label=1, Area=12.5), Cell(Label=3, Area=99.0)]
    mapped = image.get_image_by("Area", labels, cells)
    assert np.isnan(mapped[0, 0])
    assert mapped[0, 1] == 12.5
    assert np.isnan(mapped[1, 0])
    assert mapped[2, 0] == 99.0


def test_sample_datasets_analysis_and_cache_performance():
    for sample_idx in ("1", "2", "3"):
        seg_path = DATA_DIR / f"{sample_idx}_segment.TIF"
        uri, width, height = image.load_file_as_data_uri(seg_path)
        assert width > 0 and height > 0

        analysis = image.analyze_segmentation_cached(uri)
        assert len(analysis.cells) > 50
        assert all(c.Neighbors >= 0 for c in analysis.cells)
        assert any(c.Neighbors >= 3 and not math.isnan(c.Hex_Ave) for c in analysis.cells)

        t0 = time.perf_counter()
        cached_hit = image.analyze_segmentation_cached(uri)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert cached_hit is analysis
        assert elapsed_ms < 5.0

        kept_none = image.filter_border_cells(analysis, None)
        kept_zero = image.filter_border_cells(analysis, 0)
        kept_one = image.filter_border_cells(analysis, 1)
        assert len(kept_none) == len(analysis.cells)
        assert len(kept_zero) == len(analysis.cells)
        assert len(kept_one) < len(kept_zero)


def test_create_app_layout():
    dash_app = create_app()
    assert dash_app.title == "RPEgment"
    assert dash_app.layout is not None


def test_bidirectional_selection_helpers_and_plots():
    cells = [
        Cell(Label=1, X=2.0, Y=8.0, Area=100.0, Hex_Ave=float("nan")),
        Cell(Label=2, X=6.0, Y=8.0, Area=200.0, Hex_Ave=8.0),
        Cell(Label=3, X=2.0, Y=3.0, Area=300.0, Hex_Ave=9.5),
    ]

    # Histogram selection via pointNumbers (index 1 in finite Hex_Ave is Label 3, since Label 1 is NaN)
    sel_pts = {"points": [{"pointNumbers": [1]}]}
    assert control.resolve_histogram_selection(sel_pts, cells, "Hex_Ave") == [3]

    # Histogram selection via range.x fallback
    sel_range = {"points": [], "range": {"x": [150.0, 250.0]}}
    assert control.resolve_histogram_selection(sel_range, cells, "Area") == [2]

    # Empty / None deselects cleanly
    assert control.resolve_histogram_selection(None, cells, "Area") == []
    assert control.resolve_histogram_selection({"points": []}, cells, "Area") == []

    # Heatmap box/lasso selection filters to kept labels
    kept_set = {1, 2, 3}
    hm_sel = {"points": [{"customdata": 2}, {"customdata": 99}, {"customdata": 1}]}
    assert control.resolve_heatmap_selection(hm_sel, kept_set) == [1, 2]
    assert control.resolve_heatmap_selection({"points": []}, kept_set) == []

    # Heatmap click via customdata and coordinate lookup
    labels_arr = np.zeros((10, 10), dtype=np.int_)
    labels_arr[1:4, 1:4] = 1  # flipped y = 10 - 1 - row -> rows 1..3 => y 6..8
    analysis = image.SegmentationAnalysis(
        labels=labels_arr,
        cells=cells,
        border_dists=[1, 1, 1],
        height=10,
        width=10,
    )
    assert control.resolve_heatmap_click({"points": [{"customdata": 2}]}, analysis, kept_set) == 2
    assert control.resolve_heatmap_click({"points": [{"x": 2, "y": 7}]}, analysis, kept_set) == 1
    assert control.resolve_heatmap_click({"points": [{"x": 9, "y": 9}]}, analysis, kept_set) is None

    # Silhouette, label map, & filtered plots
    sil_uri = image.build_silhouette_uri(labels_arr, cells)
    assert sil_uri.startswith("data:image/png;base64,")
    sil_rgb = image.decode(sil_uri)
    assert tuple(sil_rgb[0, 0]) == (255, 255, 255)
    assert tuple(sil_rgb[2, 2]) == (226, 232, 240)

    # Test build_label_map_uri including label > 255 and excluded labels
    large_labels = np.zeros((6, 6), dtype=np.int_)
    large_labels[1:3, 1:3] = 300
    large_labels[3:5, 3:5] = 42
    lmap_uri = image.build_label_map_uri(large_labels, [Cell(Label=300)])
    lmap_rgb = image.decode(lmap_uri)
    decoded_300 = (int(lmap_rgb[1, 1, 0]) << 8) | int(lmap_rgb[1, 1, 1])
    decoded_42 = (int(lmap_rgb[3, 3, 0]) << 8) | int(lmap_rgb[3, 3, 1])
    assert decoded_300 == 300
    assert decoded_42 == 0

    hm_fig = image.plot_heatmap(
        image.get_image_by("Area", labels_arr, [cells[0]]),
        metric_label="Area (px²)",
        zmin=100.0,
        zmax=300.0,
        cells=cells,
        active_cells=[cells[0]],
        metric_name="Area",
        silhouette_uri=sil_uri,
        label_map_uri=lmap_uri,
        uirevision="rev1",
    )
    assert len(hm_fig.layout.images) == 1
    assert len(hm_fig.data) == 2  # heatmap + centroid scatter (no ring trace)
    assert hm_fig.data[0].hoverinfo == "none"
    assert hm_fig.data[1].hoverinfo == "none"
    assert hm_fig.layout.dragmode == "select"
    assert hm_fig.layout.clickmode == "event"
    assert hm_fig.layout.hoverdistance == 1
    assert hm_fig.layout.meta["labelMapUri"] == lmap_uri
    assert hm_fig.layout.meta["metricLabel"] == "Area (px²)"
    assert hm_fig.layout.meta["cellValues"] == {"1": "100"}

    unfiltered_fig = image.plot_heatmap(
        image.get_image_by("Area", labels_arr, cells),
        cells=cells,
        label_map_uri=lmap_uri,
    )
    assert unfiltered_fig.layout.plot_bgcolor == "#ffffff"

    hist_fig = image.plot_histogram(
        np.array([288.0, 1000.0, 2340.0]),
        "Area (px²)",
        selected_values=np.array([2340.0]),
        uirevision="rev1",
    )
    assert len(hist_fig.data) == 2
    assert hist_fig.layout.dragmode == "select"
    assert hist_fig.layout.selectdirection == "h"
    xbins = hist_fig.data[0].xbins
    nbins = min(30, max(8, int(math.sqrt(3))))
    assert xbins.start + nbins * xbins.size > 2340.0
    assert xbins.end > xbins.start + nbins * xbins.size


def test_dataset_folder_browser_helpers(tmp_path):
    (tmp_path / "a.tif").write_bytes(b"")
    (tmp_path / "a_segment.tif").write_bytes(b"")
    (tmp_path / "b.png").write_bytes(b"")
    (tmp_path / "b_overlap.png").write_bytes(b"")
    (tmp_path / "c.czi").write_bytes(b"")
    (tmp_path / "notes.txt").write_text("ignore")
    (tmp_path / "sub1").mkdir()
    (tmp_path / ".hidden").mkdir()

    entries = layout.list_dataset_entries(tmp_path)
    assert entries == [
        {"label": "a.tif (+mask)", "value": "a.tif"},
        {"label": "b.png", "value": "b.png"},
        {"label": "c.czi", "value": "c.czi"},
    ]
    assert layout.find_matching_segment(tmp_path, "a.tif") == tmp_path / "a_segment.tif"
    assert layout.find_matching_segment(tmp_path, "b.png") is None
    assert layout.list_subdirectories(tmp_path) == [tmp_path / "sub1"]

    missing = tmp_path / "does_not_exist"
    assert layout.list_dataset_entries(missing) == []
    assert layout.list_subdirectories(missing) == []
    assert layout.find_matching_segment(missing, "a.tif") is None


def test_czifile_decode_integration(monkeypatch):
    import czifile

    # Simulate a 16-bit (1, 3, 16, 20) CZI volume returned by czifile.imread
    arr = np.zeros((1, 3, 16, 20), dtype=np.uint16)
    arr[0, 0, :, :] = 65535
    arr[0, 1, :, :] = 32768
    monkeypatch.setattr(czifile, "imread", lambda *args, **kwargs: arr)

    rgb = image.decode_bytes(b"fake-czi-bytes", filename="sample.czi")
    assert rgb.shape == (16, 20, 3)
    assert rgb.dtype == np.uint8
    assert rgb[0, 0, 0] == 255
    assert 120 <= rgb[0, 0, 1] <= 135
    assert rgb[0, 0, 2] == 0


def test_segment_supports_cellpose_v3_and_v4_signatures(monkeypatch):
    mask = np.zeros((24, 24), dtype=np.int32)
    mask[2:12, 2:22] = 1
    mask[13:22, 2:22] = 2
    sample_rgb = np.zeros((24, 24, 3), dtype=np.uint8)
    sample_rgb[:, :, 0] = 128

    class MockV3Model:
        def eval(self, imgs, diameter=None, channels=None):
            assert isinstance(imgs, list)
            assert channels == [[0, 0]]
            return [mask], None, None, None

    class MockV4Model:
        def eval(self, img, diameter=None):
            assert isinstance(img, np.ndarray) and img.ndim == 2
            return mask, None, None

    # Test Cellpose v3 path
    monkeypatch.setattr(image.models, "Cellpose", object, raising=False)
    monkeypatch.setattr(image, "_get_cellpose_model", lambda *_a, **_k: MockV3Model())
    out_v3 = image.segment(sample_rgb, diameter=20)
    assert out_v3.shape == (24, 24, 3)
    assert out_v3.dtype == np.uint8
    assert np.any(out_v3 > 0)

    # Test Cellpose v4 path (no models.Cellpose class)
    monkeypatch.delattr(image.models, "Cellpose", raising=False)
    monkeypatch.setattr(image, "_get_cellpose_model", lambda *_a, **_k: MockV4Model())
    out_v4 = image.segment(sample_rgb, diameter=None)
    assert np.array_equal(out_v3, out_v4)


def test_cellpose_and_scientific_stack_imports():
    import inspect
    import cellpose.models as cp_models
    import czifile
    import scipy
    import skimage
    import cv2
    import feret
    import pandas

    assert hasattr(cp_models, "CellposeModel")
    sig = inspect.signature(cp_models.CellposeModel.eval)
    assert "diameter" in sig.parameters
    assert callable(czifile.imread)
    assert scipy.__version__
    assert np.__version__
    assert skimage.__version__
    assert cv2.__version__
    assert hasattr(feret, "all")
    assert pandas.__version__
