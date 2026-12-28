"""OpenCV 5.1 features: Oklab, learned features (ALIKED, DISK, LightGlue), multi-camera capture, DaSiamRPN paths.

The model-backed classes are replaced by small fakes, so these tests need no model files and run on every OpenCV.
"""

import os

import cv2
import numpy as np
import pytest

from cv2u.core.cluster import colorQuantize, dbscanColors, dominantColors, kmeansColors, meanShiftColors
from cv2u.imgproc.color import fromOklab, toOklab
from cv2u.imgproc.features import (
    alignImages,
    availableFeatureDetectors,
    createFeatureDetector,
    createLightGlueMatcher,
    matchFeatures,
)
from cv2u.imgproc.palette import colorDistance, nearestColor
from cv2u.imgproc.stitch import stitchPair
from cv2u.videoio.motion import TrackerEx
from cv2u.videoio.reader import MultiCapture, waitAnyFrames

RED, GREEN, BLUE = (0, 0, 255), (0, 255, 0), (255, 0, 0)


@pytest.fixture(params=["opencv", "numpy"])
def oklab_impl(request, monkeypatch):
    """Run a test with OpenCV's Oklab codes (when present) and with the NumPy fallback."""
    if request.param == "numpy":
        monkeypatch.delattr(cv2, "COLOR_BGR2Oklab", raising=False)
        monkeypatch.delattr(cv2, "COLOR_Oklab2BGR", raising=False)
    elif not hasattr(cv2, "COLOR_BGR2Oklab"):
        pytest.skip("cv.COLOR_BGR2Oklab needs OpenCV 5.1")
    return request.param


# --- Oklab -------------------------------------------------------------------------------------


def test_toOklab_reference_values(oklab_impl):
    # Reference values from the Oklab paper: white, black, sRGB red and blue.
    img = np.array([[[255, 255, 255], [0, 0, 0], [0, 0, 255], [255, 0, 0]]], np.uint8)
    lab = toOklab(img)
    assert lab.dtype == np.float32 and lab.shape == img.shape
    expected = [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.62796, 0.22486, 0.12585], [0.45201, -0.03246, -0.31153]]
    np.testing.assert_allclose(lab[0], expected, atol=1e-4)


def test_toOklab_depths_agree_and_round_trip(oklab_impl):
    img = np.random.default_rng(0).integers(0, 256, (12, 16, 3), np.uint8)
    lab = toOklab(img)
    np.testing.assert_allclose(toOklab(img.astype(np.uint16) * 257), lab, atol=1e-5)
    np.testing.assert_allclose(toOklab(img.astype(np.float64) / 255), lab, atol=1e-5)
    assert np.array_equal(fromOklab(lab), img)
    wide = fromOklab(lab, dtype=np.uint16)
    assert wide.dtype == np.uint16
    np.testing.assert_allclose(wide, img.astype(np.uint16) * 257, atol=16)  # float32 precision
    back = fromOklab(lab, dtype=np.float32)
    assert back.dtype == np.float32
    np.testing.assert_allclose(back * 255, img, atol=0.01)


def test_fromOklab_clips_out_of_gamut(oklab_impl):
    lab = np.array([[[0.7, 0.4, 0.4], [1.5, 0.0, 0.0]]], np.float32)
    out = fromOklab(lab)
    assert out.dtype == np.uint8
    assert tuple(out[0, 1]) == (255, 255, 255)


def test_numpy_oklab_matches_opencv(monkeypatch):
    if not hasattr(cv2, "COLOR_BGR2Oklab"):
        pytest.skip("cv.COLOR_BGR2Oklab needs OpenCV 5.1")
    img = np.random.default_rng(1).integers(0, 256, (20, 20, 3), np.uint8)
    native = toOklab(img)
    native_back = fromOklab(native)
    monkeypatch.delattr(cv2, "COLOR_BGR2Oklab")
    monkeypatch.delattr(cv2, "COLOR_Oklab2BGR")
    np.testing.assert_allclose(toOklab(img), native, atol=1e-5)
    assert np.array_equal(fromOklab(native), native_back)


def test_oklab_validation():
    with pytest.raises(ValueError, match="3-channel"):
        toOklab(np.zeros((4, 4), np.uint8))
    with pytest.raises(ValueError, match="empty"):
        toOklab(np.zeros((0, 4, 3), np.uint8))
    with pytest.raises(ValueError, match="dtype"):
        toOklab(np.zeros((4, 4, 3), np.int32))
    with pytest.raises(ValueError, match="3-channel"):
        fromOklab(np.zeros((4, 4, 4), np.float32))
    with pytest.raises(ValueError, match="dtype"):
        fromOklab(np.zeros((4, 4, 3), np.float32), dtype=np.int8)
    with pytest.raises(ValueError, match="NaN"):
        fromOklab(np.full((4, 4, 3), np.nan, np.float32))


def test_colorDistance_and_nearestColor_oklab(oklab_impl):
    assert colorDistance(RED, RED, "oklab") == 0
    assert colorDistance((0, 0, 0), (255, 255, 255), "oklab") == pytest.approx(1.0, abs=1e-4)
    assert colorDistance(RED, (0, 0, 250), "oklab") < colorDistance(RED, GREEN, "oklab")
    with pytest.raises(ValueError, match="oklab"):
        colorDistance(RED, GREEN, "hsv")
    palette = [RED, GREEN, BLUE, (255, 255, 255)]
    assert nearestColor((0, 10, 240), palette, space="oklab") == 0
    assert nearestColor((250, 250, 250), np.array(palette), space="oklab") == 3
    with pytest.raises(ValueError, match="oklab"):
        nearestColor(RED, palette, space="xyz")


@pytest.fixture
def three_colors():
    img = np.zeros((20, 50, 3), np.uint8)
    img[:, :30], img[:, 30:45], img[:, 45:] = RED, GREEN, BLUE
    noise = np.random.default_rng(0).integers(-6, 7, img.shape)
    return np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8)


def _close(a, b, tol=20):
    return all(abs(int(x) - int(y)) <= tol for x, y in zip(a, b, strict=True))


def test_kmeansColors_oklab(three_colors, oklab_impl):
    maps, centers = kmeansColors(three_colors, 3, space="oklab")
    assert maps.shape == three_colors.shape[:2] and centers.dtype == np.uint8
    for color in (RED, GREEN, BLUE):
        assert any(_close(c, color) for c in centers), (color, centers)
    palette = dominantColors(three_colors, 3, space="oklab")
    assert _close(palette[0][0], RED) and palette[0][1] == pytest.approx(0.6)
    quantized = colorQuantize(three_colors, 3, space="oklab")
    assert len(np.unique(quantized.reshape(-1, 3), axis=0)) == 3
    # Grayscale ignores the color space.
    gray = np.repeat(np.array([[10], [200]], np.uint8), 5, axis=1)
    assert sorted(kmeansColors(gray, 2, space="oklab").centers.ravel()) == [10, 200]


def test_cluster_space_validation(three_colors):
    with pytest.raises(ValueError, match="space"):
        kmeansColors(three_colors, 3, space="hsv")
    with pytest.raises(ValueError, match="space"):
        dbscanColors(three_colors, 5.0, space="hsv")
    with pytest.raises(ValueError, match="space"):
        meanShiftColors(three_colors, space="hsv")


def test_sklearn_clustering_oklab(three_colors):
    pytest.importorskip("sklearn")
    maps, centers = meanShiftColors(three_colors, bandwidth=30, space="oklab")
    assert len(centers) == 3 and maps.shape == three_colors.shape[:2]
    maps, centers = dbscanColors(three_colors, 8.0, space="oklab")
    assert len(centers) == 3
    for color in (RED, GREEN, BLUE):
        assert any(_close(c, color) for c in centers)


# --- learned features ------------------------------------------------------------------------


def _scene(seed=0, size=(240, 160)):
    rng = np.random.default_rng(seed)
    w, h = size
    scene = cv2.GaussianBlur(rng.integers(0, 256, (h, w, 3), np.uint8), (0, 0), 1.0)
    for _ in range(30):
        x, y = int(rng.integers(0, w - 30)), int(rng.integers(0, h - 30))
        color = tuple(int(c) for c in rng.integers(0, 256, 3))
        cv2.rectangle(scene, (x, y), (x + int(rng.integers(6, 30)), y + int(rng.integers(6, 30))), color, -1)
    return scene


class FakeParams:
    def __init__(self):
        self.backend = 0
        self.target = 0
        self.engine = 0
        self.inputSize = (640, 640)
        self.normalizeDescriptors = True


class ALIKED:
    """A fake learned detector: a fixed grid of keypoints shifted by the image's ``shift`` marker."""

    def __init__(self, path=None, params=None):
        self.path, self.params, self.images = path, params, []

    def detectAndCompute(self, image, mask):
        self.images.append(image)
        shift = int(image[0, 0, 0]) if image.ndim == 3 else 0
        points = [(20.0 + 15 * i + shift, 20.0 + 12 * j) for i in range(8) for j in range(8)]
        keypoints = [cv2.KeyPoint(x, y, 5) for x, y in points]
        descriptors = np.eye(64, dtype=np.float32)
        return keypoints, descriptors

    def defaultNorm(self):
        return cv2.NORM_L2


class DISK(ALIKED):
    pass


class XFeat(ALIKED):
    pass


@pytest.fixture
def model(tmp_path):
    path = tmp_path / "모델.onnx"
    path.write_bytes(b"fake onnx bytes")
    return path


@pytest.fixture
def fake_learned(monkeypatch):
    calls = {}

    def aliked_create(path, params):
        with open(path, "rb") as file:  # the file must be readable while OpenCV creates the detector
            calls["aliked"] = (path, params, file.read())
        return ALIKED(path, params)

    def disk_from_memory(buffer, **kw):
        calls["disk"] = (bytes(buffer), kw)
        return DISK()

    def xfeat_from_memory(buffer, **kw):
        calls["xfeat"] = (bytes(buffer), kw)
        return XFeat()

    monkeypatch.setattr(cv2, "ALIKED_create", aliked_create, raising=False)
    monkeypatch.setattr(cv2, "ALIKED_Params", FakeParams, raising=False)
    monkeypatch.setattr(cv2, "DISK_create", lambda *a, **kw: DISK(), raising=False)
    monkeypatch.setattr(cv2, "DISK_createFromMemory", disk_from_memory, raising=False)
    monkeypatch.setattr(cv2, "XFeat_create", lambda *a, **kw: XFeat(), raising=False)
    monkeypatch.setattr(cv2, "XFeat_createFromMemory", xfeat_from_memory, raising=False)
    return calls


def test_availableFeatureDetectors():
    names = availableFeatureDetectors()
    assert {"ORB", "SIFT"} <= set(names)
    assert ("ALIKED" in names) == hasattr(cv2, "ALIKED_create")


def test_createFeatureDetector_builtin():
    orb = createFeatureDetector("ORB", nfeatures=50)
    assert orb.getMaxFeatures() == 50
    assert createFeatureDetector("SIFT").defaultNorm() == cv2.NORM_L2
    with pytest.raises(ValueError, match="name"):
        createFeatureDetector("SURF")
    with pytest.raises(ValueError, match="modelPath"):
        createFeatureDetector("ORB", "model.onnx")


def test_createFeatureDetector_builtin_missing(monkeypatch):
    monkeypatch.delattr(cv2, "AKAZE_create", raising=False)
    monkeypatch.delattr(cv2, "AKAZE", raising=False)
    with pytest.raises(RuntimeError, match="AKAZE"):
        createFeatureDetector("AKAZE")
    assert "AKAZE" not in availableFeatureDetectors()


def test_createFeatureDetector_learned(fake_learned, model):
    detector = createFeatureDetector("ALIKED", model, inputSize=(320, 320), normalizeDescriptors=False)
    assert isinstance(detector, ALIKED)
    path, params, content = fake_learned["aliked"]
    assert content == b"fake onnx bytes" and params.inputSize == (320, 320) and params.normalizeDescriptors is False
    if os.name == "nt":  # an ASCII stand-in: the 8.3 short name, or a temporary copy that is removed afterwards
        assert path.isascii() and (not os.path.exists(path) or os.path.samefile(path, model))
    else:
        assert path == str(model)
    with pytest.raises(ValueError, match="unknown ALIKED parameter"):
        createFeatureDetector("ALIKED", model, nope=1)

    assert isinstance(createFeatureDetector("DISK", str(model), maxKeypoints=500), DISK)
    buffer, kw = fake_learned["disk"]
    assert buffer == b"fake onnx bytes" and kw == {"maxKeypoints": 500}

    assert isinstance(createFeatureDetector("XFeat", model, maxKeypoints=300, scoreThreshold=0.1), XFeat)
    buffer, kw = fake_learned["xfeat"]
    assert buffer == b"fake onnx bytes" and kw == {"maxKeypoints": 300, "scoreThreshold": 0.1}
    assert "XFeat" in availableFeatureDetectors()


def test_createFeatureDetector_learned_errors(fake_learned, tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="modelPath"):
        createFeatureDetector("ALIKED")
    with pytest.raises(FileNotFoundError, match=r"missing\.onnx"):
        createFeatureDetector("DISK", tmp_path / "missing.onnx")
    monkeypatch.delattr(cv2, "ALIKED_create")
    monkeypatch.delattr(cv2, "ALIKED", raising=False)
    with pytest.raises(RuntimeError, match=r"5\.1"):
        createFeatureDetector("ALIKED", tmp_path / "missing.onnx")


def test_matchFeatures_with_learned_detector(fake_learned, model):
    detector = createFeatureDetector("ALIKED", model)
    src, reference = _scene(), _scene()
    src[0, 0] = 5  # the fake detector shifts its keypoints by this
    reference[0, 0] = 0
    found = matchFeatures(src, reference, detector)
    assert len(found.matches) == 64
    np.testing.assert_allclose(found.srcPoints - found.dstPoints, [[5, 0]] * 64)
    assert all(image.ndim == 3 for image in detector.images)  # learned detectors get the color image
    with pytest.raises(ValueError, match="modelPath"):
        matchFeatures(src, reference, "ALIKED")
    with pytest.raises(ValueError, match=r"createFeatureDetector\('AKAZE'\)"):
        matchFeatures(src, reference, "AKAZE")
    with pytest.raises(ValueError, match="method"):
        matchFeatures(src, reference, object())
    with pytest.raises(ValueError, match="method"):
        matchFeatures(src, reference, "SURF")


class FakeLightGlue:
    def __init__(self, buffer=None, **kw):
        self.buffer, self.kw, self.pairs, self.normalization = buffer, kw, [], None

    def setImagePairInfo(self, kp1, kp2, size1, size2):
        self.pairs.append((len(kp1), len(kp2), size1, size2))

    def setKeypointNormalization(self, value):
        self.normalization = value

    def match(self, des1, des2):
        # One-to-one, scored matches: keep every other keypoint.
        return [cv2.DMatch(i, i, 1.0 - i / 100) for i in range(0, len(des1), 2)]


@pytest.fixture
def fake_lightglue(monkeypatch):
    monkeypatch.setattr(cv2, "LightGlueMatcher_createFromMemory", FakeLightGlue, raising=False)
    monkeypatch.setattr(cv2, "LG_ALIKED", 0, raising=False)
    monkeypatch.setattr(cv2, "LG_DISK", 1, raising=False)
    monkeypatch.setattr(cv2, "LG_NORM_MAX_SIDE", 1, raising=False)


def test_createLightGlueMatcher(fake_lightglue, model):
    matcher = createLightGlueMatcher(model)
    assert matcher.buffer.tobytes() == b"fake onnx bytes"
    assert matcher.kw == {"backend": 0, "target": 0, "type": cv2.LG_ALIKED}
    assert matcher.normalization is None
    matcher = createLightGlueMatcher(model, detector="DISK", scoreThreshold=0.3, normalization="maxSide", target=1)
    assert matcher.kw == {"backend": 0, "target": 1, "type": cv2.LG_DISK, "scoreThreshold": 0.3}
    assert matcher.normalization == cv2.LG_NORM_MAX_SIDE


def test_createLightGlueMatcher_errors(fake_lightglue, model, tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="detector"):
        createLightGlueMatcher(model, detector="ORB")
    with pytest.raises(ValueError, match="normalization"):
        createLightGlueMatcher(model, normalization="none")
    with pytest.raises(ValueError, match="scoreThreshold"):
        createLightGlueMatcher(model, scoreThreshold=float("nan"))
    with pytest.raises(FileNotFoundError):
        createLightGlueMatcher(tmp_path / "missing.onnx")
    monkeypatch.delattr(cv2, "LightGlueMatcher_createFromMemory")
    monkeypatch.delattr(cv2, "LightGlueMatcher", raising=False)
    with pytest.raises(RuntimeError, match=r"LightGlueMatcher.*5\.1"):
        createLightGlueMatcher(model)


def test_matchFeatures_with_lightglue(fake_learned, fake_lightglue, model):
    detector = createFeatureDetector("DISK", model)
    matcher = createLightGlueMatcher(model, detector="DISK")
    src, reference = _scene(), _scene(1, size=(200, 150))
    found = matchFeatures(src, reference, detector, ratio=0.01, matcher=matcher)
    # LightGlue bypasses the ratio test and gets the keypoints with both image sizes (width, height).
    assert len(found.matches) == 32
    assert matcher.pairs == [(64, 64, (240, 160), (200, 150))]
    assert [m.distance for m in found.matches] == sorted(m.distance for m in found.matches)


class SpyMatcher:
    """A ``cv.DescriptorMatcher`` stand-in that records its use."""

    def __init__(self, norm):
        self.inner = cv2.BFMatcher.create(norm)
        self.calls = 0

    def match(self, *args):  # pragma: no cover - only knnMatch is used
        return self.inner.match(*args)

    def knnMatch(self, des1, des2, k):
        self.calls += 1
        return self.inner.knnMatch(des1, des2, k=k)


def test_matcher_keyword_reaches_alignImages_and_stitchPair():
    scene = _scene(3, size=(320, 200))
    shifted = cv2.warpAffine(scene, np.float32([[1, 0, 6], [0, 1, 4]]), (320, 200))
    spy = SpyMatcher(cv2.NORM_HAMMING)
    found = matchFeatures(shifted, scene, matcher=spy)
    assert spy.calls == 1 and len(found.matches) > 20
    _, matrix = alignImages(shifted, scene, motion="similarity", matcher=spy)
    assert spy.calls == 2
    np.testing.assert_allclose(matrix[:, 2], [-6, -4], atol=1.0)
    stitched = stitchPair(scene, shifted, matcher=spy)
    assert spy.calls == 3 and stitched.shape[0] >= 200
    with pytest.raises(ValueError, match="matcher"):
        matchFeatures(shifted, scene, matcher=object())


# --- multi-camera -----------------------------------------------------------------------------


def _write(path, count, value):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 24))
    if not writer.isOpened():
        pytest.skip("MJPG codec is not available")
    for i in range(count):
        writer.write(np.full((24, 32, 3), value + 10 * i, np.uint8))
    writer.release()
    return path


@pytest.fixture
def videos(tmp_path):
    return [_write(tmp_path / "a.avi", 3, 20), _write(tmp_path / "b.avi", 5, 120)]


def test_waitAnyFrames_on_files(videos):
    # Files have no waitAny support (V4L only) or no waitAny at all (OpenCV 4): the polling fallback reads both.
    caps = [cv2.VideoCapture(str(path)) for path in videos]
    try:
        frames = waitAnyFrames(caps, timeout=1.0)
        assert sorted(frames) == [0, 1]
        assert abs(int(frames[0].mean()) - 20) < 6 and abs(int(frames[1].mean()) - 120) < 6
        for _ in range(4):
            frames = waitAnyFrames(caps)
        assert sorted(frames) == [1]  # the 3-frame video has ended
        waitAnyFrames(caps)
        assert waitAnyFrames(caps) == {}
    finally:
        for cap in caps:
            cap.release()


class FakeCapture:
    def __init__(self, value):
        self.value, self.retrieved = value, 0

    def retrieve(self):
        self.retrieved += 1
        return True, np.full((2, 2, 3), self.value, np.uint8)

    def grab(self):  # pragma: no cover - waitAny does the grabbing
        raise AssertionError("waitAny should have grabbed")


def test_waitAnyFrames_uses_waitAny(monkeypatch):
    seen = {}

    def wait_any(streams, timeout_ns):
        seen["timeout"] = timeout_ns
        return (True, [1]) if timeout_ns else (False, [])

    monkeypatch.setattr(cv2, "VideoCapture_waitAny", wait_any, raising=False)
    caps = [FakeCapture(1), FakeCapture(2)]
    frames = waitAnyFrames(caps, timeout=0.5)
    assert seen["timeout"] == 500_000_000
    assert list(frames) == [1] and frames[1][0, 0, 0] == 2 and caps[0].retrieved == 0
    assert waitAnyFrames(caps) == {} and seen["timeout"] == 0


def test_waitAnyFrames_reraises_other_errors(monkeypatch):
    def wait_any(streams, timeout_ns):
        error = cv2.error("stream error")
        error.code = cv2.Error.StsBadArg
        raise error

    monkeypatch.setattr(cv2, "VideoCapture_waitAny", wait_any, raising=False)
    with pytest.raises(cv2.error):
        waitAnyFrames([FakeCapture(1)])


def test_waitAnyFrames_validation():
    with pytest.raises(ValueError, match="empty"):
        waitAnyFrames([])
    with pytest.raises(ValueError, match="timeout"):
        waitAnyFrames([FakeCapture(1)], timeout=0)
    with pytest.raises(ValueError, match="timeout"):
        waitAnyFrames([FakeCapture(1)], timeout=float("nan"))


def test_MultiCapture_readAll_and_read(videos):
    with MultiCapture(videos) as rig:
        assert len(rig) == 2 and len(rig.captures) == 2 and rig.isOpened
        a, b = rig.readAll()
        assert a is not None and b is not None and a.shape == (24, 32, 3)
        frames = rig.read(timeout=1.0)
        assert sorted(frames) == [0, 1]
        assert rig.readAll()[0] is not None
        assert rig.readAll()[0] is None  # the 3-frame video has ended
        assert rig.ended == [True, False]
        assert list(rig.read()) == [1]
        assert "ended=[True, False]" in repr(rig)
        assert list(rig.read()) == []  # the 5-frame video ends too
        assert rig.ended == [True, True] and not rig.isOpened
        assert rig.read() == {}
    assert rig.readAll() == [None, None]


def test_MultiCapture_iterates_until_every_source_ended(videos):
    rig = MultiCapture([str(path) for path in videos])
    counts = [0, 0]
    for frames in rig:
        for index in frames:
            counts[index] += 1
    assert counts == [3, 5]
    rig.release()
    rig.release()


def test_MultiCapture_errors(videos, tmp_path):
    with pytest.raises(ValueError, match="empty"):
        MultiCapture([])
    with pytest.raises(OSError, match="missing"):
        MultiCapture([videos[0], tmp_path / "missing.avi"])
    with MultiCapture(videos) as rig, pytest.raises(ValueError, match="timeout"):
        rig.read(timeout=-1)


# --- DaSiamRPN model paths ------------------------------------------------------------------


class FakeSiamParams:
    def __init__(self):
        self.model = "dasiamrpn_model.onnx"
        self.kernel_cls1 = "dasiamrpn_kernel_cls1.onnx"
        self.kernel_r1 = "dasiamrpn_kernel_r1.onnx"
        self.backend = 0
        self.target = 0


class FakeSiamTracker:
    def __init__(self, params=None):
        self.params = params

    def init(self, frame, box):
        self.box = box

    def update(self, frame):
        x, y, w, h = self.box
        return True, (x + 2.4, y, w, h)


@pytest.fixture
def fake_siam(monkeypatch):
    created = []

    def factory(params=None):
        created.append(params)
        return FakeSiamTracker(params)

    monkeypatch.setattr(cv2, "TrackerDaSiamRPN_create", factory, raising=False)
    monkeypatch.setattr(cv2, "TrackerDaSiamRPN_Params", FakeSiamParams, raising=False)
    return created


def test_TrackerEx_DaSiamRPN_model_paths(fake_siam, tmp_path):
    files = {}
    for key in ("model", "kernel_cls1", "kernel_r1"):
        files[key] = tmp_path / f"{key}.onnx"
        files[key].write_bytes(b"x")
    tracker = TrackerEx(
        "DaSiamRPN", model=files["model"], kernel_cls1=str(files["kernel_cls1"]), kernel_r1=files["kernel_r1"], target=1
    )
    params = fake_siam[-1]
    assert params.model == str(files["model"]) and isinstance(params.model, str)
    assert params.kernel_cls1 == str(files["kernel_cls1"]) and params.kernel_r1 == str(files["kernel_r1"])
    assert params.target == 1
    frame = np.zeros((40, 40, 3), np.uint8)
    tracker.init(frame, (5, 5, 10, 10))
    assert fake_siam[-1].model == str(files["model"])  # init re-creates the tracker with the same params
    assert tracker.update(frame) == (7, 5, 10, 10)


def test_TrackerEx_DaSiamRPN_missing_files(fake_siam, tmp_path, monkeypatch):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"x")
    with pytest.raises(FileNotFoundError, match=r"kernel_cls1=.*kernel_r1=") as info:
        TrackerEx("DaSiamRPN", model=model)
    assert "dasiamrpn_kernel_cls1.onnx" in str(info.value)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match="model="):
        TrackerEx("DaSiamRPN")
    for name in ("dasiamrpn_model.onnx", "dasiamrpn_kernel_cls1.onnx", "dasiamrpn_kernel_r1.onnx"):
        (tmp_path / name).write_bytes(b"x")
    TrackerEx("DaSiamRPN")  # OpenCV's default file names in the current folder
    assert fake_siam[-1] is None  # no parameters given: the factory is called without Params
    assert not fake_siam[:-1]


def test_createLightGlueMatcher_rejects_XFeat(fake_lightglue, model):
    with pytest.raises(ValueError, match="detector"):
        createLightGlueMatcher(model, detector="XFeat")  # type: ignore[arg-type]


def test_TrackerEx_DaSiamRPN_non_ascii_paths(fake_siam, tmp_path, monkeypatch):
    import cv2u._modelfile as modelfile

    monkeypatch.setattr(modelfile, "_WINDOWS", True)
    monkeypatch.setattr(modelfile, "_short_path", lambda path: None)  # no 8.3 names: a copy is made
    folder = tmp_path / "추적기"
    folder.mkdir()
    files = {}
    for key in ("model", "kernel_cls1", "kernel_r1"):
        files[key] = folder / f"{key}.onnx"
        files[key].write_bytes(key.encode())
    seen = {}
    original = FakeSiamTracker.__init__

    def record(self, params):
        for key in files:
            path = getattr(params, key)
            with open(path, "rb") as file:
                seen[key] = (path, file.read())
        original(self, params)

    monkeypatch.setattr(FakeSiamTracker, "__init__", record)
    TrackerEx("DaSiamRPN", **files)
    for key, (path, content) in seen.items():
        assert path.isascii() and content == key.encode()
        assert not os.path.exists(path)  # the temporary copies are gone once the tracker exists
