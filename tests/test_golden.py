"""Regression tests against golden images in ``tests/data``.

Regenerate them with ``python tools/regenerate_goldens.py`` only when an output change is intended.
Small tolerances absorb rounding differences between OpenCV's SIMD code paths on different CPUs and between
OpenCV 4 and 5, whose bilinear warps round differently along edges.
"""

from pathlib import Path

import numpy as np
import pytest

import cv2u as cv

DATA = Path(__file__).parent / "data"


def _read(name, flags=cv.IMREAD_UNCHANGED):
    img = cv.imread(str(DATA / name), flags)
    assert img is not None, f"missing golden image {name}; run tools/regenerate_goldens.py"
    return img


def _assert_close(actual, expected, *, max_abs=1, max_mismatch_ratio=0.0):
    assert actual.shape == expected.shape
    diff = np.abs(actual.astype(np.int16) - expected.astype(np.int16))
    mismatch = np.count_nonzero(diff > max_abs) / diff.size
    assert mismatch <= max_mismatch_ratio, f"{mismatch:.2%} of values differ by more than {max_abs}"


@pytest.fixture(scope="module")
def rotate_src():
    return _read("rotate_src.png")


def test_rotateEx_45(rotate_src):
    _assert_close(cv.rotateEx(rotate_src, 45), _read("rotateEx_45.png"), max_abs=2, max_mismatch_ratio=0.03)


def test_rotateEx_30_scale(rotate_src):
    _assert_close(
        cv.rotateEx(rotate_src, 30, scale=0.5), _read("rotateEx_30_scale0.5.png"), max_abs=2, max_mismatch_ratio=0.03
    )


def test_gammaCorrection(rotate_src):
    _assert_close(cv.gammaCorrection(rotate_src, 2.2), _read("gammaCorrection_2.2.png"), max_abs=0)


def test_boldEdges(rotate_src):
    gray = cv.cvtColor(rotate_src, cv.COLOR_BGR2GRAY)
    # boldEdges amplifies differences by pi, so allow a little more slack.
    _assert_close(cv.boldEdges(gray), _read("boldEdges.png"), max_abs=4, max_mismatch_ratio=0.001)


def test_drawClusters():
    pytest.importorskip("sklearn")
    src = _read("dbscan_src.png")
    maps, _ = cv.dbscanColors(src, 1.7, 2)
    # A +-1 difference in the Lab conversion can move a few border pixels to another cluster.
    _assert_close(cv.drawClusters(src, maps), _read("drawClusters.png"), max_abs=2, max_mismatch_ratio=0.01)


# --- 1.1.0 visual outputs (synthetic inputs; keep in sync with tools/regenerate_goldens.py) ---------------


def _swirl_flow(size=64):
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32) - (size - 1) / 2
    return np.dstack([-ys * 0.1 + 1.0, xs * 0.1]).astype(np.float32)


@pytest.fixture(scope="module")
def touching_discs():
    mask = np.zeros((72, 96), np.uint8)
    cv.circle(mask, (28, 36), 20, 255, cv.FILLED)
    cv.circle(mask, (58, 30), 16, 255, cv.FILLED)
    cv.circle(mask, (62, 54), 12, 255, cv.FILLED)
    mask[6:12, 84:90] = 255
    return mask


def test_flowToColor():
    # cartToPolar's fast atan differs slightly between builds; one hue step (2 degrees) moves a channel by ~9.
    _assert_close(
        cv.flowToColor(_swirl_flow(), maxMagnitude=4.0), _read("flowToColor.png"), max_abs=12, max_mismatch_ratio=0.0
    )
    _assert_close(cv.flowToColor(_swirl_flow(), maxMagnitude=4.0), _read("flowToColor.png"), max_mismatch_ratio=0.02)


def test_drawFlow():
    canvas = np.full((96, 96, 3), 40, np.uint8)
    out = cv.drawFlow(canvas, _swirl_flow(96), step=12, scale=1.5)
    # Anti-aliased arrows: allow small differences along their edges.
    _assert_close(out, _read("drawFlow.png"), max_abs=8, max_mismatch_ratio=0.01)


def test_trimap(touching_discs):
    _assert_close(cv.trimap(touching_discs, 3), _read("trimap.png", cv.IMREAD_GRAYSCALE), max_abs=0)


def test_maskOutline(touching_discs):
    out = cv.maskOutline(touching_discs, 2) | (cv.maskOutline(touching_discs, 1, inside=True) // 2)
    _assert_close(out, _read("maskOutline.png", cv.IMREAD_GRAYSCALE), max_abs=0)


def test_splitTouching_labelMapToColor(touching_discs):
    out = cv.labelMapToColor(cv.splitTouching(touching_discs, minDistance=6))
    _assert_close(out, _read("splitTouching_colors.png"), max_abs=0)


def test_MotionAccumulator_heatmap():
    acc = cv.MotionAccumulator((48, 96), decay=0.8)
    for step in range(10):
        frame = np.zeros((48, 96), np.uint8)
        frame[16:32, 6 + 7 * step : 22 + 7 * step] = 255
        acc.update(frame)
    _assert_close(cv.applyColorMapEx(acc.heatmap(), cv.COLORMAP_JET), _read("motionHeatmap.png"), max_abs=1)
