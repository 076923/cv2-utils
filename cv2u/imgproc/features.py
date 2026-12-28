"""Feature matching and image alignment: the detector + matcher + ratio test + RANSAC recipe in one call.

Besides the classic detectors (ORB, SIFT, and AKAZE/BRISK/KAZE on OpenCV 4), OpenCV 5.1 added learned ones
(ALIKED, DISK) and the LightGlue matcher, all backed by ONNX models you download yourself.
:func:`createFeatureDetector` and :func:`createLightGlueMatcher` create them, and :func:`matchFeatures`,
:func:`alignImages` and :func:`stitchPair` accept the result.
"""

import os
from typing import Any, Literal, NamedTuple, cast

import cv2
import numpy as np

from .._modelfile import nativePath
from .._validate import check_finite, check_image_not_empty
from .color import toBGR, toGray

__all__ = [
    "FeatureMatches",
    "alignImages",
    "availableFeatureDetectors",
    "createFeatureDetector",
    "createLightGlueMatcher",
    "matchFeatures",
]

DetectorName = Literal["ORB", "SIFT", "AKAZE", "BRISK", "KAZE", "ALIKED", "DISK", "XFeat"]
"""Detector names for :func:`createFeatureDetector`; ALIKED, DISK and XFeat need a model file and OpenCV 5.1."""

Detector = Literal["ORB", "SIFT"] | cv2.Feature2D
"""A detector for :func:`matchFeatures`: ``"ORB"``, ``"SIFT"``, or a ``cv.Feature2D`` such as one returned by
:func:`createFeatureDetector` (for AKAZE, BRISK, KAZE and the model-backed ALIKED, DISK and XFeat)."""

_BUILTIN_DETECTORS = ("ORB", "SIFT", "AKAZE", "BRISK", "KAZE")
_LEARNED_DETECTORS = ("ALIKED", "DISK", "XFeat")
_LIGHTGLUE_DETECTORS = ("ALIKED", "DISK")


class FeatureMatches(NamedTuple):
    """The result of :func:`matchFeatures`."""

    srcPoints: np.ndarray
    """Matched keypoint locations in ``src``, shape ``(N, 2)`` float32."""
    dstPoints: np.ndarray
    """The corresponding locations in ``reference``, shape ``(N, 2)`` float32 (``dst`` as in ``cv.findHomography``)."""
    srcKeypoints: list[cv2.KeyPoint]
    """All keypoints found in ``src`` (for ``cv.drawMatches``)."""
    dstKeypoints: list[cv2.KeyPoint]
    """All keypoints found in ``reference``."""
    matches: list[cv2.DMatch]
    """The matches that passed the ratio test (for ``cv.drawMatches``), one per row of the point arrays."""


def _factory(name: str) -> Any:
    """The OpenCV factory of a detector or matcher (``cv.X_create`` or ``cv.X.create``), or ``None``."""
    return getattr(cv2, f"{name}_create", None) or getattr(getattr(cv2, name, None), "create", None)


def availableFeatureDetectors() -> list[str]:
    """Names of the feature detectors :func:`createFeatureDetector` can create with the installed OpenCV.

    The set changes between versions: AKAZE, BRISK and KAZE were removed in OpenCV 5, while the learned ALIKED,
    DISK and XFeat (which also need a model file) arrived in 5.1.
    """
    return [name for name in (*_BUILTIN_DETECTORS, *_LEARNED_DETECTORS) if _factory(name) is not None]


def _model_file(modelPath: str | os.PathLike[str]) -> str:
    path = os.fspath(modelPath)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"model file not found: {path}")
    return path


def _missing(name: str) -> RuntimeError:
    version = "5.1" if name in (*_LEARNED_DETECTORS, "LightGlueMatcher") else "4.x (removed in OpenCV 5)"
    return RuntimeError(
        f"{name} is not available in OpenCV {cv2.__version__}; it needs OpenCV {version}. "
        f"Available detectors: {availableFeatureDetectors()}"
    )


def createFeatureDetector(name: DetectorName, modelPath: str | os.PathLike[str] | None = None, **params: Any) -> Any:
    """Create a feature detector by name, built-in or model-backed, ready for :func:`matchFeatures`.

    OpenCV's detectors are created in different ways: ``cv.ORB.create(nfeatures=...)``, ``cv.AKAZE`` only up to
    OpenCV 4, and the learned detectors of OpenCV 5.1 from an ONNX file (``cv.ALIKED.create`` with a ``Params``
    object, ``cv.DISK.create`` and ``cv.XFeat.create`` with positional options). This resolves the factory, applies
    the keyword options, checks that the model file exists (a missing file is otherwise reported as a C++
    assertion) and makes non-ASCII paths work on Windows: DISK and XFeat models are read through Python, and
    ALIKED, which has no in-memory loader, opens the file's short name or a temporary ASCII copy.

    Args:
        name: ``"ORB"``, ``"SIFT"``, ``"AKAZE"``, ``"BRISK"``, ``"KAZE"`` (the last three only in OpenCV 4), or the
            learned ``"ALIKED"``, ``"DISK"`` or ``"XFeat"`` (OpenCV 5.1, need ``modelPath``).
        modelPath: ONNX model file for ALIKED, DISK or XFeat (download it from the OpenCV model zoo or export it).
        **params: Options of the OpenCV factory, e.g. ``nfeatures=1000`` for ORB; for ALIKED the fields of
            ``cv.ALIKED_Params`` (``inputSize``, ``normalizeDescriptors``, ``backend``, ``target``, ``engine``); for
            DISK ``maxKeypoints``, ``scoreThreshold``, ``imageSize``, ``backendId``, ``targetId``; for XFeat
            ``maxKeypoints``, ``scoreThreshold``, ``inputSize``, ``backendId``, ``targetId``.

    Returns:
        The ``cv.Feature2D`` detector.

    Raises:
        ValueError: If ``name`` is unknown, ``modelPath`` is missing for a learned detector or given for a
            built-in one, or an ALIKED parameter is unknown.
        FileNotFoundError: If ``modelPath`` does not exist.
        RuntimeError: If the detector is not available in the installed OpenCV.
    """
    if name not in _BUILTIN_DETECTORS and name not in _LEARNED_DETECTORS:
        raise ValueError(f"name must be one of {[*_BUILTIN_DETECTORS, *_LEARNED_DETECTORS]}, got {name!r}")
    factory = _factory(name)
    if name in _BUILTIN_DETECTORS:
        if modelPath is not None:
            raise ValueError(f"{name} is built in and takes no modelPath")
        if factory is None:
            raise _missing(name)
        return factory(**params)
    if modelPath is None:
        raise ValueError(f"{name} needs modelPath, the path to its ONNX model")
    if factory is None:
        raise _missing(name)
    path = _model_file(modelPath)
    if name != "ALIKED":
        from_memory = getattr(cv2, f"{name}_createFromMemory", None) or getattr(
            getattr(cv2, name, None), "createFromMemory", None
        )
        if from_memory is not None:
            return from_memory(np.fromfile(path, dtype=np.uint8), **params)
        with nativePath(path) as native:  # pragma: no cover - every OpenCV with DISK/XFeat has createFromMemory
            return factory(native, **params)
    params_cls: Any = getattr(cv2, "ALIKED_Params", None) or cv2.ALIKED.Params
    options = params_cls()
    for key, value in params.items():
        if not hasattr(options, key):
            raise ValueError(f"unknown ALIKED parameter {key!r}; known: {[a for a in dir(options) if a[0] != '_']}")
        setattr(options, key, value)
    with nativePath(path) as native:  # ALIKED has no createFromMemory and reads the file here
        return factory(native, options)


def createLightGlueMatcher(
    modelPath: str | os.PathLike[str],
    *,
    detector: Literal["ALIKED", "DISK"] = "ALIKED",
    scoreThreshold: float | None = None,
    normalization: Literal["model", "maxSide"] = "model",
    backend: int = 0,
    target: int = 0,
) -> Any:
    """Create OpenCV 5.1's learned LightGlue matcher from its ONNX model, for :func:`matchFeatures`.

    LightGlue matches ALIKED or DISK features using their positions as well as their descriptors, and is much more
    robust than nearest-neighbor matching across large viewpoint changes. ``cv.LightGlueMatcher.create`` cannot
    open non-ASCII paths on Windows and reports a missing file as a C++ error; this reads the model through Python.
    The matcher needs the keypoints and image sizes before every match (``setImagePairInfo``), which
    :func:`matchFeatures` does when given it as ``matcher=``. Its memory grows with the product of the two
    keypoint counts: DISK keeps every keypoint by default (several thousand on a VGA image, about 1 GB for
    LightGlue), so create it with a limit such as ``createFeatureDetector("DISK", path, maxKeypoints=2048)``.

    Args:
        modelPath: LightGlue ONNX model, exported for the same detector as ``detector``.
        detector: The features the model was trained on: ``"ALIKED"`` (default) or ``"DISK"``.
        scoreThreshold: Minimum match confidence; ``None`` keeps OpenCV's default.
        normalization: How pixel keypoints are normalized: ``"model"`` (default, ``LG_NORM_MODEL``) or
            ``"maxSide"`` (``LG_NORM_MAX_SIDE``, the reference implementation's mapping, e.g. for LighterGlue).
        backend: ``cv.dnn`` backend id (0 is the default backend).
        target: ``cv.dnn`` target id (0 is the CPU).

    Returns:
        The ``cv.LightGlueMatcher``.

    Raises:
        ValueError: If ``detector`` or ``normalization`` is unknown, or ``scoreThreshold`` is not finite.
        FileNotFoundError: If ``modelPath`` does not exist.
        RuntimeError: If the installed OpenCV has no LightGlue matcher (it needs OpenCV 5.1).
    """
    if detector not in _LIGHTGLUE_DETECTORS:
        raise ValueError(f"detector must be 'ALIKED' or 'DISK', got {detector!r}")
    if normalization not in ("model", "maxSide"):
        raise ValueError(f"normalization must be 'model' or 'maxSide', got {normalization!r}")
    if scoreThreshold is not None:
        check_finite("scoreThreshold", scoreThreshold)
    cls = getattr(cv2, "LightGlueMatcher", None)
    from_memory = getattr(cv2, "LightGlueMatcher_createFromMemory", None) or getattr(cls, "createFromMemory", None)
    if from_memory is None:
        raise _missing("LightGlueMatcher")
    path = _model_file(modelPath)
    options: dict[str, Any] = {"backend": backend, "target": target, "type": getattr(cv2, f"LG_{detector}")}
    if scoreThreshold is not None:
        options["scoreThreshold"] = float(scoreThreshold)
    matcher = from_memory(np.fromfile(path, dtype=np.uint8), **options)
    if normalization == "maxSide":
        matcher.setKeypointNormalization(cv2.LG_NORM_MAX_SIDE)
    return matcher


def _detector(method: Any, maxFeatures: int) -> Any:
    if not isinstance(method, str):
        if not hasattr(method, "detectAndCompute"):
            raise ValueError(f"method must be a detector name or a cv.Feature2D, got {type(method).__name__}")
        return method
    if method in ("ORB", "SIFT"):
        return createFeatureDetector(cast(DetectorName, method), nfeatures=maxFeatures)
    if method in (*_BUILTIN_DETECTORS, *_LEARNED_DETECTORS):
        model = ", modelPath" if method in _LEARNED_DETECTORS else ""
        raise ValueError(
            f"method={method!r} is not accepted by name: pass method=cv.createFeatureDetector({method!r}{model})"
        )
    raise ValueError(f"method must be 'ORB', 'SIFT' or a cv.Feature2D, got {method!r}")


def _norm(detector: Any, descriptors: np.ndarray) -> int:
    default_norm = getattr(detector, "defaultNorm", None)
    if default_norm is not None:
        return int(default_norm())
    return cv2.NORM_HAMMING if descriptors.dtype == np.uint8 else cv2.NORM_L2


def matchFeatures(
    src: np.ndarray,
    reference: np.ndarray,
    method: Detector = "ORB",
    maxFeatures: int = 2000,
    ratio: float = 0.75,
    mask: np.ndarray | None = None,
    referenceMask: np.ndarray | None = None,
    *,
    matcher: Any = None,
) -> FeatureMatches:
    """Find corresponding points between two images (detect, describe, match, Lowe's ratio test).

    The usual twelve lines before ``cv.findHomography``: create the detector, compute both descriptor sets,
    pick the right matcher norm (Hamming for binary descriptors, L2 for SIFT), ``knnMatch`` with k=2, keep the
    matches whose best distance is clearly below the second best, and unpack the keypoints to point arrays.

    Args:
        src: First image (any channel count; converted to grayscale, or to BGR for ALIKED and DISK).
        reference: Second image, the one ``src`` is matched to (as in :func:`alignImages`).
        method: ``"ORB"`` (default, fast, binary descriptors) or ``"SIFT"`` (slower, more robust to scale and
            lighting), which ship with every OpenCV distribution from 4.4 on; or a detector object, such as AKAZE
            or a learned ALIKED or DISK detector from :func:`createFeatureDetector`. The matcher norm follows the
            detector's ``defaultNorm()``.
        maxFeatures: Keypoint limit for ORB and SIFT given by name.
        ratio: Lowe's ratio; lower keeps fewer but more reliable matches. Not used with a LightGlue matcher,
            which filters by its own confidence.
        mask: Optional 8-bit mask of where to look for keypoints in ``src``.
        referenceMask: The same for ``reference``.
        matcher: ``None`` (default) for a brute-force matcher with the ratio test, a ``cv.DescriptorMatcher``
            (e.g. ``cv.FlannBasedMatcher``) to use instead with the ratio test, or a LightGlue matcher from
            :func:`createLightGlueMatcher`, which gets the keypoints and image sizes it needs.

    Returns:
        A :class:`FeatureMatches`. ``srcPoints`` and ``dstPoints`` are empty ``(0, 2)`` arrays if nothing
        matches; pass them to ``cv.findHomography`` or ``cv.estimateAffinePartial2D`` for the transform.

    Raises:
        ValueError: If an image is empty or has an unsupported channel count, ``method`` is not ``"ORB"``,
            ``"SIFT"`` or a detector, ``matcher`` is not a matcher, ``ratio`` is not in ``(0, 1]``, or
            ``maxFeatures`` is not positive.
    """
    check_image_not_empty("src", src)
    check_image_not_empty("reference", reference)
    check_finite("ratio", ratio, positive=True)
    if ratio > 1:
        raise ValueError(f"ratio must be in (0, 1], got {ratio}")
    if maxFeatures < 1:
        raise ValueError(f"maxFeatures must be positive, got {maxFeatures}")
    if matcher is not None and not hasattr(matcher, "match"):
        raise ValueError(f"matcher must be a cv.DescriptorMatcher, got {type(matcher).__name__}")
    detector = _detector(method, maxFeatures)
    # The learned detectors take the color image; the classic ones work on intensity.
    prepare = toBGR if type(detector).__name__ in _LEARNED_DETECTORS else toGray
    kp1, des1 = detector.detectAndCompute(prepare(src), mask)
    kp2, des2 = detector.detectAndCompute(prepare(reference), referenceMask)
    empty = np.zeros((0, 2), np.float32)
    if des1 is None or des2 is None or len(kp1) < 2 or len(kp2) < 2:
        return FeatureMatches(empty, empty, list(kp1), list(kp2), [])
    if matcher is not None and hasattr(matcher, "setImagePairInfo"):  # LightGlue: one-to-one, scored matches
        size1 = (src.shape[1], src.shape[0])
        size2 = (reference.shape[1], reference.shape[0])
        matcher.setImagePairInfo(kp1, kp2, size1, size2)
        good = list(matcher.match(des1, des2))
    else:
        knn = matcher if matcher is not None else cv2.BFMatcher.create(_norm(detector, des1))
        good = [
            pair[0]
            for pair in knn.knnMatch(des1, des2, k=2)
            if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance
        ]
    good.sort(key=lambda m: m.distance)
    if not good:
        return FeatureMatches(empty, empty, list(kp1), list(kp2), [])
    src_pts = np.array([kp1[m.queryIdx].pt for m in good], np.float32)
    dst_pts = np.array([kp2[m.trainIdx].pt for m in good], np.float32)
    return FeatureMatches(src_pts, dst_pts, list(kp1), list(kp2), good)


def alignImages(
    src: np.ndarray,
    reference: np.ndarray,
    method: Detector = "ORB",
    motion: Literal["homography", "affine", "similarity"] = "homography",
    maxFeatures: int = 2000,
    ratio: float = 0.75,
    ransacThreshold: float = 5.0,
    minMatches: int = 10,
    *,
    matcher: Any = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Warp ``src`` onto ``reference`` so that the same content lands on the same pixels.

    For registering a scanned form to its template, stacking photos, or comparing before/after shots taken
    from slightly different positions. Combines :func:`matchFeatures`, ``cv.findHomography`` (or
    ``cv.estimateAffine2D`` / ``cv.estimateAffinePartial2D``) with RANSAC and the warp.

    Args:
        src: Image to align.
        reference: Image to align to; the output has its size.
        method: Feature detector, as for :func:`matchFeatures`.
        motion: ``"homography"`` (perspective, 8 degrees of freedom), ``"affine"`` (6) or ``"similarity"``
            (rotation, scale and translation only; the most stable when the images are nearly aligned already).
        maxFeatures: Keypoint limit.
        ratio: Lowe's ratio for the matches.
        ransacThreshold: Reprojection error in pixels above which a match counts as an outlier.
        minMatches: Fail when fewer matches pass the ratio test.
        matcher: Descriptor matcher, e.g. a LightGlue matcher, as for :func:`matchFeatures`.

    Returns:
        ``(aligned, M)``: the warped image (same dtype and channels as ``src``, size of ``reference``) and the
        transform, ``3x3`` for a homography or ``2x3`` otherwise, mapping ``src`` coordinates to ``reference``.

    Raises:
        ValueError: If an image is empty, ``ransacThreshold`` is not positive, ``minMatches`` is too small for
            ``motion``, too few matches are found, or the transform cannot be estimated.
    """
    check_image_not_empty("src", src)
    check_image_not_empty("reference", reference)
    check_finite("ransacThreshold", ransacThreshold, positive=True)
    if minMatches < 4 if motion == "homography" else minMatches < 3:
        raise ValueError(f"minMatches must be at least {4 if motion == 'homography' else 3}, got {minMatches}")
    found = matchFeatures(src, reference, method, maxFeatures, ratio, matcher=matcher)
    if len(found.matches) < minMatches:
        raise ValueError(f"only {len(found.matches)} matches found, need at least {minMatches}; try method='SIFT'")
    height, width = reference.shape[:2]
    if motion == "homography":
        matrix, _ = cv2.findHomography(found.srcPoints, found.dstPoints, cv2.RANSAC, ransacThreshold)
        if matrix is None:
            raise ValueError("the homography could not be estimated (matches are degenerate)")
        aligned = cv2.warpPerspective(src, matrix, (width, height))
    else:
        estimate = cv2.estimateAffine2D if motion == "affine" else cv2.estimateAffinePartial2D
        matrix, _ = estimate(found.srcPoints, found.dstPoints, method=cv2.RANSAC, ransacReprojThreshold=ransacThreshold)
        if matrix is None:
            raise ValueError("the affine transform could not be estimated (matches are degenerate)")
        aligned = cv2.warpAffine(src, matrix, (width, height))
    return aligned, matrix
