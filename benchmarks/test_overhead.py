"""Regression guards: a cv2u wrapper must stay close to the OpenCV call it wraps.

Absolute timings depend on the machine, so these compare each wrapper with its plain OpenCV (or NumPy) equivalent in
the same process and fail when the wrapper is much slower. A failure means validation, copies or conversions were
added on the hot path.
"""

import base64
import functools
import timeit
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import cv2u as cv

# Allowed wrapper cost: ``RATIO`` times the raw call plus ``SLACK`` seconds for argument checks and small allocations.
RATIO = 1.5
SLACK = 0.0005


def _best(func: Callable[[], Any], repeat: int = 7, number: int = 5) -> float:
    """The fastest of ``repeat`` runs, in seconds per call; the minimum is the most stable statistic."""
    return min(timeit.repeat(func, number=number, repeat=repeat)) / number


def _best_pair(
    first: Callable[[], Any], second: Callable[[], Any], repeat: int = 7, number: int = 5
) -> tuple[float, float]:
    """The fastest time per call of each function, measured in alternation so a burst of load hits both alike."""
    a = b = float("inf")
    for _ in range(repeat):
        a = min(a, timeit.timeit(first, number=number) / number)
        b = min(b, timeit.timeit(second, number=number) / number)
    return a, b


def retry(attempts: int = 3) -> Callable[[Callable[..., None]], Callable[..., None]]:
    """Rerun a timing check that failed: a real regression fails every attempt, a noisy neighbor only one."""

    def decorate(test: Callable[..., None]) -> Callable[..., None]:
        @functools.wraps(test)
        def run(*args: Any, **kwargs: Any) -> None:
            for attempt in range(attempts):
                try:
                    test(*args, **kwargs)
                    return
                except AssertionError:
                    if attempt == attempts - 1:
                        raise

        return run

    return decorate


@retry()
def _assert_close(
    name: str, wrapper: Callable[[], Any], raw: Callable[[], Any], *, repeat: int = 7, number: int = 5
) -> None:
    wrapper()  # warm up (lazy imports, caches)
    raw()
    w, r = _best_pair(wrapper, raw, repeat, number)
    limit = r * RATIO + SLACK
    assert w <= limit, (
        f"{name}: {w * 1e3:.3f} ms, but the plain OpenCV call takes {r * 1e3:.3f} ms (limit {limit * 1e3:.3f} ms)"
    )


def test_resizeEx_vs_resize(bgr):
    _assert_close(
        "resizeEx",
        lambda: cv.resizeEx(bgr, width=640),
        lambda: cv.resize(bgr, (640, 360), interpolation=cv.INTER_AREA),
    )


def test_rotateEx_vs_warpAffine(bgr):
    h, w = bgr.shape[:2]
    M = cv.getRotationMatrix2D((w / 2, h / 2), 30, 1)
    _assert_close("rotateEx", lambda: cv.rotateEx(bgr, 30), lambda: cv.warpAffine(bgr, M, (w, h)))


def test_toGray_vs_cvtColor(bgr):
    _assert_close("toGray", lambda: cv.toGray(bgr), lambda: cv.cvtColor(bgr, cv.COLOR_BGR2GRAY))


def test_binarize_vs_threshold(gray):
    _assert_close(
        "binarize",
        lambda: cv.binarize(gray, "otsu"),
        lambda: cv.threshold(gray, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)[1],
    )


def test_morphology_vs_morphologyEx(mask):
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    _assert_close(
        "morphology",
        lambda: cv.morphology(mask, "open", 5),
        lambda: cv.morphologyEx(mask, cv.MORPH_OPEN, kernel),
    )


def test_findContoursEx_vs_findContours(mask):
    _assert_close(
        "findContoursEx",
        lambda: cv.findContoursEx(mask, sort=False),
        lambda: cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0],
    )


def test_cropRect_vs_slicing(bgr):
    _assert_close("cropRect", lambda: cv.cropRect(bgr, (100, 100, 800, 600)), lambda: bgr[100:700, 100:900].copy())


def test_padToMultiple_vs_copyMakeBorder(bgr):
    _assert_close(
        "padToMultiple",
        lambda: cv.padToMultiple(bgr, 64),
        lambda: cv.copyMakeBorder(bgr, 0, 8, 0, 0, cv.BORDER_CONSTANT, value=(0, 0, 0)),
    )


def test_nms_vs_dnn_NMSBoxes(boxes):
    b, s = boxes
    _assert_close(
        "nms",
        lambda: cv.nms(b, s, iouThreshold=0.5),
        lambda: cv.dnn.NMSBoxes(b.tolist(), s.tolist(), 0.0, 0.5),
    )


def test_imencodeBase64_vs_imencode(small):
    _assert_close(
        "imencodeBase64",
        lambda: cv.imencodeBase64(small, ".png"),
        lambda: base64.b64encode(cv.imencode(".png", small)[1].tobytes()),
    )


def test_imreadEx_vs_imread(small, tmp_path):
    path = tmp_path / "image.png"
    cv.imwriteEx(path, small)
    _assert_close("imreadEx", lambda: cv.imreadEx(path), lambda: cv.imread(str(path)))


def test_toPillow_vs_cvtColor(bgr):
    from PIL import Image

    _assert_close(
        "toPillow",
        lambda: cv.toPillow(bgr),
        lambda: Image.fromarray(cv.cvtColor(bgr, cv.COLOR_BGR2RGB)),
    )


@retry()
def test_mergeTiles_without_overlap_is_a_copy(bgr):
    """No overlaps: the tiles are just placed, so the cost is that of copying the image."""
    tiles = cv.splitTiles(bgr, (640, 540))
    size = (bgr.shape[1], bgr.shape[0])
    copy, merged = _best_pair(lambda: bgr.copy(), lambda: cv.mergeTiles(tiles, size))
    assert merged <= copy * 4 + SLACK, f"mergeTiles: {merged * 1e3:.2f} ms vs {copy * 1e3:.2f} ms for a copy"


@retry()
def test_mergeTiles_with_overlap_is_a_few_passes(bgr):
    """Averaging the overlaps is a float accumulation over the image, not a Python loop over pixels."""
    tiles = cv.splitTiles(bgr, (512, 512), overlap=32)
    size = (bgr.shape[1], bgr.shape[0])

    def reference():  # the same arithmetic on the whole image: accumulate, divide, round, convert back
        total = bgr.astype(np.float32)
        total += bgr
        total /= 2
        return np.clip(np.rint(total), 0, 255).astype(np.uint8)

    ref, merged = _best_pair(reference, lambda: cv.mergeTiles(tiles, size))
    assert merged <= ref * 4 + 0.005, (
        f"mergeTiles: {merged * 1e3:.2f} ms vs {ref * 1e3:.2f} ms for the plain arithmetic"
    )


@retry()
def test_mapTiles_adds_nothing_to_its_parts(bgr):
    blur = lambda img: cv.GaussianBlur(img, (5, 5), 0)  # noqa: E731
    size = (bgr.shape[1], bgr.shape[0])
    tiles = cv.splitTiles(bgr, (512, 512), overlap=16)
    parts, whole = _best_pair(
        lambda: cv.mergeTiles([(blur(t), xy) for t, xy in tiles], size),
        lambda: cv.mapTiles(bgr, (512, 512), blur, overlap=16),
    )
    assert whole <= parts * RATIO + SLACK, f"mapTiles: {whole * 1e3:.2f} ms vs {parts * 1e3:.2f} ms for split + merge"


@pytest.mark.parametrize("n", [10, 1000])
def test_boxIoU_scales_linearly_in_pairs(boxes, n):
    """Doubling the boxes on one side must not more than ~triple the time (no Python-level loops)."""
    b = boxes[0][:n]
    one = _best(lambda: cv.boxIoU(b, b[: max(1, n // 2)]))
    two = _best(lambda: cv.boxIoU(b, b))
    assert two <= one * 3 + SLACK, f"boxIoU: {two * 1e3:.3f} ms vs {one * 1e3:.3f} ms for half the pairs"


def test_contourStats_is_not_quadratic(mask):
    contours = cv.findContoursEx(mask)
    assert contours, "the benchmark mask must contain shapes"
    biggest = contours[0]
    small = cv.approxContour(biggest, 0.05)
    t_big, t_small = _best(lambda: cv.contourStats(biggest)), _best(lambda: cv.contourStats(small))
    assert len(biggest) > 2 * len(small)
    assert t_big <= t_small * (len(biggest) / len(small)) * 4 + SLACK, (
        "contourStats cost grows faster than the point count"
    )


# --- 1.1.0: segmentation, motion, measurement and batch I/O ----------------------------------


@pytest.fixture(scope="module")
def frames(small):
    """Two 640x360 frames, the second shifted 3 px right and 2 px down, with their grayscale versions."""
    moved = cv.warpAffine(small, np.float32([[1, 0, 3], [0, 1, 2]]), (small.shape[1], small.shape[0]))
    return small, moved, cv.cvtColor(small, cv.COLOR_BGR2GRAY), cv.cvtColor(moved, cv.COLOR_BGR2GRAY)


def test_connectedComponentsEx_vs_connectedComponentsWithStats(small):
    """Building the per-component masks costs about one image pass each, not a pass per pixel or per label."""
    mask = cv.binarize(cv.cvtColor(small, cv.COLOR_BGR2GRAY), "adaptive")
    count = cv.connectedComponentsWithStats(mask)[0]
    assert count > 10, "the benchmark mask must contain several components"
    raw = lambda: cv.connectedComponentsWithStats(mask, connectivity=8)  # noqa: E731
    wrapper = lambda: cv.connectedComponentsEx(mask, minArea=50)  # noqa: E731
    # The documented cost: the 0/1 foreground plus one full-size mask per kept component (allocate, compare, copy).
    one_pass = lambda: np.asarray(mask != 0, dtype=np.uint8)  # noqa: E731
    kept = len(cv.connectedComponentsEx(mask, minArea=50))
    raw()
    wrapper()
    r, w, p = _best(raw), _best(wrapper), _best(one_pass)
    limit = r * RATIO + SLACK + (kept + 1) * p * 3
    assert w <= limit, f"connectedComponentsEx: {w * 1e3:.3f} ms vs {r * 1e3:.3f} ms raw (limit {limit * 1e3:.3f} ms)"


def test_floodFillEx_vs_floodFill(small):
    h, w = small.shape[:2]

    def raw():
        fill = np.zeros((h + 2, w + 2), np.uint8)
        flags = 4 | cv.FLOODFILL_MASK_ONLY | cv.FLOODFILL_FIXED_RANGE | (255 << 8)
        cv.floodFill(small, fill, (320, 180), 0, (10,) * 4, (10,) * 4, flags)
        return fill[1:-1, 1:-1].copy()

    _assert_close("floodFillEx", lambda: cv.floodFillEx(small, (320, 180), 10), raw)


def test_grabCutEx_vs_grabCut(small):
    img = cv.resize(small, (160, 90), interpolation=cv.INTER_AREA)
    rect = (20, 10, 120, 70)

    def raw():
        mask = np.zeros(img.shape[:2], np.uint8)
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv.grabCut(img, mask, rect, bgd, fgd, 2, cv.GC_INIT_WITH_RECT)
        return np.where((mask == cv.GC_FGD) | (mask == cv.GC_PR_FGD), 255, 0).astype(np.uint8)

    _assert_close("grabCutEx", lambda: cv.grabCutEx(img, rect, iterations=2), raw, repeat=3, number=2)


def test_denseFlow_vs_calcOpticalFlowFarneback(frames):
    a, b, _, _ = frames
    _assert_close(
        "denseFlow",
        lambda: cv.denseFlow(a, b),
        lambda: cv.calcOpticalFlowFarneback(
            cv.cvtColor(a, cv.COLOR_BGR2GRAY), cv.cvtColor(b, cv.COLOR_BGR2GRAY), None, 0.5, 3, 15, 3, 5, 1.2, 0
        ),
        repeat=3,
        number=2,
    )


def test_sparseFlow_vs_calcOpticalFlowPyrLK(frames):
    _, _, ga, gb = frames
    corners = cv.goodFeaturesToTrack(ga, 200, 0.01, 8)
    assert corners is not None and len(corners) >= 10
    points = corners.reshape(-1, 2)

    def raw():
        new, status, _ = cv.calcOpticalFlowPyrLK(ga, gb, corners, None, winSize=(21, 21), maxLevel=3)
        return new.reshape(-1, 2), status.reshape(-1).astype(bool)

    _assert_close("sparseFlow", lambda: cv.sparseFlow(ga, gb, points), raw)


def test_intensityProfile_cost_does_not_grow_with_the_image(gray):
    """The cost follows the line length, not the image size: only the pixels next to the line are converted.

    ``cv.remap`` is no fair baseline (it rounds to 1/32 pixel on OpenCV 4, the exact NumPy weights cost ~10x), so
    the same line is sampled on the 1080p image and on a crop just large enough to hold it.
    """
    p1, p2 = (100.5, 200.25), (400.0, 300.75)
    crop = gray[:304, :404].copy()
    np.testing.assert_array_equal(cv.intensityProfile(gray, p1, p2), cv.intensityProfile(crop, p1, p2))
    _assert_close(
        "intensityProfile", lambda: cv.intensityProfile(gray, p1, p2), lambda: cv.intensityProfile(crop, p1, p2)
    )


def test_imreadParallel_vs_sequential_imreadEx(small, tmp_path):
    """Threads must never make reading a folder slower than a plain loop."""
    paths = [tmp_path / f"frame{i}.jpg" for i in range(16)]
    for path in paths:
        cv.imwriteEx(path, small)
    _assert_close(
        "imreadParallel",
        lambda: cv.imreadParallel(paths, workers=4),
        lambda: [cv.imreadEx(p) for p in paths],
        repeat=5,
        number=2,
    )


def test_splitTouching_is_linear_in_the_mask_area():
    """The flood visits only the mask pixels: twice the blob size must not cost much more than four times as much."""

    def discs(radius: int) -> np.ndarray:
        size = 6 * radius
        mask = np.zeros((size, size), np.uint8)
        for cx, cy in ((2 * radius, 2 * radius), (int(3.8 * radius), 2 * radius), (3 * radius, int(3.7 * radius))):
            cv.circle(mask, (cx, cy), radius, 255, cv.FILLED)
        return mask

    small_mask, big_mask = discs(60), discs(120)
    assert cv.splitTouching(big_mask, minDistance=10).max() == 3
    t_small = _best(lambda: cv.splitTouching(small_mask, minDistance=10), repeat=3, number=2)
    t_big = _best(lambda: cv.splitTouching(big_mask, minDistance=10), repeat=3, number=2)
    assert t_big <= t_small * 4 * 2 + SLACK, (
        f"splitTouching: {t_big * 1e3:.1f} ms vs {t_small * 1e3:.1f} ms at half the size"
    )


def test_validation_helpers_are_cheap():
    """The checks every function runs must cost microseconds, not milliseconds."""
    from cv2u._validate import check_color, check_finite, check_image_not_empty

    img = np.zeros((1080, 1920, 3), np.uint8)
    t = _best(
        lambda: (
            check_image_not_empty("src", img),
            check_finite("angle", 30.0),
            check_color("c", (1, 2, 3), img.dtype),
        ),
        repeat=5,
        number=1000,
    )
    assert t < 50e-6, f"validation helpers take {t * 1e6:.1f} us per call"
