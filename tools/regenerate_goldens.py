"""Regenerate the golden images used by ``tests/test_golden.py``.

Run this only when an output change is intended, and review the new images before committing::

    python tools/regenerate_goldens.py
"""

from pathlib import Path

import cv2
import numpy as np

import cv2u as cv

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "tests" / "data"

# Small lossless inputs derived from the README sample images (keeps the tests fast and avoids JPEG decoder drift).
# tests/data/dbscan_src.png (a sneaker photo, 80x80) is a committed input that is not regenerated.
INPUTS = {
    "rotate_src.png": ("images/examples/rotateEx-src.jpg", (160, 160)),
}


def _write(name: str, img: cv2.typing.MatLike) -> None:
    path = DATA / name
    if not cv2.imwrite(str(path), img):
        raise SystemExit(f"failed to write {path}")
    print(f"wrote {path.relative_to(ROOT)} {img.shape}")


def swirl_flow(size: int = 64) -> np.ndarray:
    """A synthetic flow field: rotation about the center plus a drift to the right (every direction appears)."""
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32) - (size - 1) / 2
    return np.dstack([-ys * 0.1 + 1.0, xs * 0.1]).astype(np.float32)


def touching_discs() -> np.ndarray:
    """Three touching discs of different sizes and a small separate square, 96x72."""
    mask = np.zeros((72, 96), np.uint8)
    cv2.circle(mask, (28, 36), 20, 255, cv2.FILLED)
    cv2.circle(mask, (58, 30), 16, 255, cv2.FILLED)
    cv2.circle(mask, (62, 54), 12, 255, cv2.FILLED)
    mask[6:12, 84:90] = 255
    return mask


def motion_heat() -> np.ndarray:
    """MotionAccumulator heat map of a square sliding right, shown with applyColorMapEx."""
    acc = cv.MotionAccumulator((48, 96), decay=0.8)
    for step in range(10):
        frame = np.zeros((48, 96), np.uint8)
        x = 6 + 7 * step
        frame[16:32, x : x + 16] = 255
        acc.update(frame)
    return cv.applyColorMapEx(acc.heatmap(), cv2.COLORMAP_JET)


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for name, (source, size) in INPUTS.items():
        src = cv2.imread(str(ROOT / source))
        if src is None:
            raise SystemExit(f"cannot read {source}")
        _write(name, cv2.resize(src, size, interpolation=cv2.INTER_AREA))

    rot = cv2.imread(str(DATA / "rotate_src.png"))
    gray = cv2.cvtColor(rot, cv2.COLOR_BGR2GRAY)
    _write("rotateEx_45.png", cv.rotateEx(rot, 45))
    _write("rotateEx_30_scale0.5.png", cv.rotateEx(rot, 30, scale=0.5))
    _write("gammaCorrection_2.2.png", cv.gammaCorrection(rot, 2.2))
    _write("boldEdges.png", cv.boldEdges(gray))

    dbs = cv2.imread(str(DATA / "dbscan_src.png"))
    maps, _ = cv.dbscanColors(dbs, 1.7, 2)
    _write("drawClusters.png", cv.drawClusters(dbs, maps))

    # 1.1.0 visual outputs, all from synthetic inputs.
    flow = swirl_flow()
    _write("flowToColor.png", cv.flowToColor(flow, maxMagnitude=4.0))
    _write("drawFlow.png", cv.drawFlow(np.full((96, 96, 3), 40, np.uint8), swirl_flow(96), step=12, scale=1.5))
    discs = touching_discs()
    _write("trimap.png", cv.trimap(discs, 3))
    _write("maskOutline.png", cv.maskOutline(discs, 2) | (cv.maskOutline(discs, 1, inside=True) // 2))
    _write("splitTouching_colors.png", cv.labelMapToColor(cv.splitTouching(discs, minDistance=6)))
    _write("motionHeatmap.png", motion_heat())


if __name__ == "__main__":
    main()
