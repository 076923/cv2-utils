"""End-to-end checks with real ONNX models, run by hand: each test is skipped unless its model path is set.

The other tests replace the OpenCV 5.1 learned detectors, the LightGlue matcher and the DaSiamRPN tracker with
fakes, because the models are large downloads. Before a release that touches them, download the models (OpenCV
model zoo or the projects' own exports) and point these environment variables at the files:

- ``CV2U_MODEL_ALIKED``, ``CV2U_MODEL_DISK``, ``CV2U_MODEL_XFEAT``: detector models.
- ``CV2U_MODEL_LIGHTGLUE_ALIKED``, ``CV2U_MODEL_LIGHTGLUE_DISK``: LightGlue models for those detectors.
- ``CV2U_MODEL_DASIAMRPN``: folder with ``dasiamrpn_model.onnx``, ``dasiamrpn_kernel_cls1.onnx`` and
  ``dasiamrpn_kernel_r1.onnx``.

Then run ``pytest tests/test_models.py -rs``. Each model is also copied to a folder with a Korean name, so the
non-ASCII path handling on Windows is exercised with the real loaders.
"""

import os
import pathlib
import shutil

import cv2
import numpy as np
import pytest

from cv2u.imgproc.features import createFeatureDetector, createLightGlueMatcher, matchFeatures
from cv2u.videoio.motion import TrackerEx

# A known homography: a small rotation, scale and shift of a textured image.
_H = np.array([[0.97, -0.12, 18.0], [0.11, 0.98, -9.0], [0.0, 0.0, 1.0]])


def _model(variable: str) -> pathlib.Path:
    value = os.environ.get(variable)
    if not value:
        pytest.skip(f"set {variable} to run this test with the real model")
    path = pathlib.Path(value)
    if not path.exists():
        pytest.fail(f"{variable} points to a missing path: {path}")
    return path


def _korean_copy(path: pathlib.Path, tmp_path: pathlib.Path) -> pathlib.Path:
    folder = tmp_path / "모델"
    folder.mkdir(exist_ok=True)
    if path.is_dir():
        return pathlib.Path(shutil.copytree(path, folder / path.name))
    return pathlib.Path(shutil.copy(path, folder / path.name))


@pytest.fixture(scope="module")
def pair() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 256, (240, 320), dtype=np.uint8)
    texture = cv2.GaussianBlur(cv2.resize(noise, (640, 480), interpolation=cv2.INTER_NEAREST), (0, 0), 1.5)
    src = cv2.cvtColor(texture, cv2.COLOR_GRAY2BGR)
    for _ in range(12):
        center = (int(rng.integers(40, 600)), int(rng.integers(40, 440)))
        color = tuple(int(c) for c in rng.integers(0, 256, 3))
        cv2.circle(src, center, int(rng.integers(8, 30)), color, -1)
    reference = cv2.warpPerspective(src, _H, (640, 480))
    return src, reference


def _corner_error(srcPoints: np.ndarray, dstPoints: np.ndarray) -> float:
    """Largest distance between where the estimated and the true homography send the image corners."""
    assert len(srcPoints) >= 8, f"only {len(srcPoints)} matches"
    estimate, _ = cv2.findHomography(srcPoints, dstPoints, cv2.RANSAC, 3.0)
    assert estimate is not None
    corners = np.float32([[0, 0], [639, 0], [639, 479], [0, 479]]).reshape(-1, 1, 2)
    error = cv2.perspectiveTransform(corners, estimate) - cv2.perspectiveTransform(corners, _H)
    return float(np.linalg.norm(error, axis=2).max())


@pytest.mark.parametrize(
    ("name", "variable", "params"),
    [
        ("ALIKED", "CV2U_MODEL_ALIKED", {}),
        ("DISK", "CV2U_MODEL_DISK", {"maxKeypoints": 2000}),
        ("XFeat", "CV2U_MODEL_XFEAT", {"maxKeypoints": 2000}),
    ],
)
def test_learned_detector_recovers_a_homography(name, variable, params, pair, tmp_path):
    model = _korean_copy(_model(variable), tmp_path)
    detector = createFeatureDetector(name, model, **params)
    matches = matchFeatures(*pair, method=detector, ratio=0.9)
    assert _corner_error(matches.srcPoints, matches.dstPoints) < 3.0


@pytest.mark.parametrize(("name", "params"), [("ALIKED", {}), ("DISK", {"maxKeypoints": 2048})])
def test_lightglue_recovers_a_homography(name, params, pair, tmp_path):
    model = _korean_copy(_model(f"CV2U_MODEL_{name}"), tmp_path)
    glue = _korean_copy(_model(f"CV2U_MODEL_LIGHTGLUE_{name}"), tmp_path)
    detector = createFeatureDetector(name, model, **params)  # DISK keeps every keypoint by default: too many
    matcher = createLightGlueMatcher(glue, detector=name)
    matches = matchFeatures(*pair, method=detector, matcher=matcher)
    assert _corner_error(matches.srcPoints, matches.dstPoints) < 3.0


def test_dasiamrpn_follows_a_moving_square(tmp_path):
    folder = _korean_copy(_model("CV2U_MODEL_DASIAMRPN"), tmp_path)
    tracker = TrackerEx(
        "DaSiamRPN",
        model=folder / "dasiamrpn_model.onnx",
        kernel_cls1=folder / "dasiamrpn_kernel_cls1.onnx",
        kernel_r1=folder / "dasiamrpn_kernel_r1.onnx",
    )
    rng = np.random.default_rng(1)
    background = cv2.GaussianBlur(rng.integers(0, 256, (240, 320, 3), dtype=np.uint8), (0, 0), 3)

    def frame(x: int) -> np.ndarray:
        img = background.copy()
        cv2.rectangle(img, (x, 100), (x + 40, 140), (0, 0, 255), -1)
        cv2.circle(img, (x + 20, 120), 8, (255, 255, 0), -1)
        return img

    tracker.init(frame(40), (40, 100, 41, 41))
    box = None
    for x in range(44, 160, 4):
        box = tracker.update(frame(x))
        assert box is not None, f"lost the target at x={x}"
    assert box is not None
    assert abs(box[0] + box[2] / 2 - (156 + 20)) < 10
    assert abs(box[1] + box[3] / 2 - 120) < 10
