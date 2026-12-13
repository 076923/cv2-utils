"""Generate the README example pictures in ``images/examples`` from synthetic scenes (no downloads).

Each picture is a side-by-side comparison drawn with cv2u itself::

    python tools/make_examples.py

writes ``segmentation-splitTouching.jpg``, ``measurement-shapes.jpg`` and ``motion-flow.jpg``.
"""

from pathlib import Path

import cv2
import numpy as np

import cv2u as cv

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "images" / "examples"
PANEL = (400, 300)  # (width, height) of one panel
QUALITY = 88


def _caption(img: np.ndarray, text: str) -> np.ndarray:
    return cv.drawTextBlock(img, text, (10, 10), fontScale=0.55, alpha=0.65, padding=7)


def _save(name: str, panels: list[np.ndarray]) -> None:
    gap = np.full((PANEL[1], 6, 3), 255, np.uint8)
    row = [panels[0]]
    for panel in panels[1:]:
        row += [gap, panel]
    out = np.hstack(row)
    path = OUT / name
    if not cv.imwriteEx(path, out, [cv2.IMWRITE_JPEG_QUALITY, QUALITY, cv2.IMWRITE_JPEG_OPTIMIZE, 1]):
        raise SystemExit(f"failed to write {path}")
    print(f"wrote {path.relative_to(ROOT)} {out.shape[1]}x{out.shape[0]} {path.stat().st_size // 1024} KB")


def _background(rng: np.random.Generator) -> np.ndarray:
    """A dark, slightly textured table top."""
    img = cv.makeGradient(PANEL, (46, 40, 36), (26, 22, 20), direction="vertical")
    noise = cv2.GaussianBlur(rng.normal(0, 6, (PANEL[1], PANEL[0])).astype(np.float32), (0, 0), 1.2)
    return np.clip(img.astype(np.float32) + noise[..., None], 0, 255).astype(np.uint8)


# --- (a) segmentation: touching coins -> splitTouching ---------------------------------------


def _coin(img: np.ndarray, center: tuple[int, int], radius: int, color: tuple[int, int, int]) -> None:
    """A shaded coin: a radial gradient, a darker rim and a soft highlight."""
    h, w = img.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = xs - center[0], ys - center[1]
    r = np.sqrt(dx * dx + dy * dy) / radius
    inside = r <= 1.0
    light = 1.05 - 0.25 * r - 0.12 * (dx + dy) / (2 * radius)  # lit from the top left
    light = np.where(r > 0.88, light * 0.85, light)  # the rim
    shade = np.clip(np.asarray(color, np.float32)[None, None, :] * light[..., None], 0, 255)
    img[inside] = shade[inside].astype(np.uint8)


def segmentation() -> None:
    rng = np.random.default_rng(7)
    scene = _background(rng)
    gold, silver, copper = (60, 175, 215), (190, 190, 185), (70, 115, 200)
    # Neighbouring coins overlap by a few pixels, so the mask has only a few blobs.
    coins = [
        ((92, 112), 50, gold),
        ((172, 88), 36, silver),
        ((150, 174), 44, copper),
        ((222, 140), 42, gold),
        ((286, 100), 40, silver),
        ((290, 180), 40, copper),
        ((84, 206), 36, silver),
        ((212, 214), 38, gold),
    ]
    for center, radius, color in coins:
        _coin(scene, center, radius, color)

    mask = cv.threshold(cv.toGray(scene), 64, 255, cv.THRESH_BINARY)[1]  # the table is darker than any coin
    mask = cv.morphology(mask, "open", 3)
    labels = cv.splitTouching(mask, minDistance=14)
    count = int(labels.max())
    colored = cv.labelMapToColor(labels)
    colored = cv.addWeighted(colored, 0.8, scene, 0.2, 0)
    colored[labels == 0] = (24, 24, 24)
    for label in range(1, count + 1):
        ys, xs = np.nonzero(labels == label)
        text = str(label)
        (tw, th), _ = cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        org = (int(xs.mean()) - tw // 2, int(ys.mean()) + th // 2)
        cv.putText(colored, text, org, cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv.LINE_AA)

    blobs = len(cv.connectedComponentsEx(mask))
    _save(
        "segmentation-splitTouching.jpg",
        [
            _caption(scene.copy(), "scene"),
            _caption(cv.cvtColor(mask, cv.COLOR_GRAY2BGR), f"mask: {blobs} blob{'' if blobs == 1 else 's'}"),
            _caption(colored, f"splitTouching: {count} coins"),
        ],
    )


# --- (b) measurement: shapeDescriptors and feretDiameter -------------------------------------


def _farthest_pair(contour: np.ndarray) -> tuple[tuple[int, int], tuple[int, int]]:
    """The two hull points that are farthest apart (the maximum Feret diameter), for drawing it."""
    hull = cv2.convexHull(contour).reshape(-1, 2).astype(np.float64)
    d = np.linalg.norm(hull[:, None, :] - hull[None, :, :], axis=2)
    i, j = np.unravel_index(int(np.argmax(d)), d.shape)
    return (int(hull[i, 0]), int(hull[i, 1])), (int(hull[j, 0]), int(hull[j, 1]))


def measurement() -> None:
    w, h = PANEL[0] * 3 // 2, PANEL[1]
    scene = np.full((h, w, 3), (36, 32, 30), np.uint8)
    mask = np.zeros((h, w), np.uint8)
    cv.circle(mask, (95, 150), 62, 255, cv.FILLED)
    cv.ellipse(mask, (265, 150), (82, 38), 30, 0, 360, 255, cv.FILLED)
    star = []
    for k in range(10):
        radius = 72 if k % 2 == 0 else 32
        angle = np.pi / 2 + k * np.pi / 5
        star.append((440 + radius * np.cos(angle), 150 - radius * np.sin(angle)))
    cv.fillPoly(mask, [np.round(star).astype(np.int32)], 255)
    cv.rectangle(mask, (535, 105), (585, 205), 255, cv.FILLED)
    scene[mask > 0] = (150, 205, 235)

    colors = cv.distinctColors(4)
    contours = cv.sortContours(cv.findContoursEx(mask, minArea=100), "left-to-right")
    for contour, color in zip(contours, colors, strict=True):
        shape = cv.shapeDescriptors(contour)
        feret = cv.feretDiameter(contour)
        cv.drawContours(scene, [contour], -1, color, 2, cv.LINE_AA)
        a, b = _farthest_pair(contour)
        cv.line(scene, a, b, (255, 255, 255), 1, cv.LINE_AA)
        x, _, bw, _ = cv.boundingRect(contour)
        lines = [
            f"circ  {shape.circularity:.2f}",
            f"solid {shape.solidity:.2f}",
            f"Feret {feret.max:.0f}/{feret.min:.0f}",
        ]
        cv.drawTextBlock(scene, lines, (max(4, x + bw // 2 - 58), 228), fontScale=0.45, alpha=0.7, padding=5)
    _caption(scene, "shapeDescriptors + feretDiameter")

    out = OUT / "measurement-shapes.jpg"
    if not cv.imwriteEx(out, scene, [cv2.IMWRITE_JPEG_QUALITY, QUALITY, cv2.IMWRITE_JPEG_OPTIMIZE, 1]):
        raise SystemExit(f"failed to write {out}")
    print(f"wrote {out.relative_to(ROOT)} {scene.shape[1]}x{scene.shape[0]} {out.stat().st_size // 1024} KB")


# --- (c) motion: denseFlow -> flowToColor and drawFlow ---------------------------------------


def motion() -> None:
    rng = np.random.default_rng(3)
    big = (PANEL[0] + 80, PANEL[1] + 80)
    texture = cv2.GaussianBlur(rng.uniform(0, 255, (big[1], big[0])).astype(np.float32), (0, 0), 3.0)
    texture = cv.normalize(texture, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)
    texture = cv.applyColorMap(texture, cv.COLORMAP_BONE)
    center = (big[0] / 2, big[1] / 2)
    # The second frame turns by 4 degrees about the center and zooms in 3%: every flow direction appears.
    turn = cv.getRotationMatrix2D(center, 4, 1.03)
    moved = cv.warpAffine(texture, turn, big, borderMode=cv.BORDER_REFLECT)
    crop = (slice(40, 40 + PANEL[1]), slice(40, 40 + PANEL[0]))
    prev, nxt = texture[crop].copy(), moved[crop].copy()

    flow = cv.denseFlow(prev, nxt, winsize=21, levels=4)
    colored = cv.flowToColor(flow)
    arrows = cv.drawFlow(nxt.copy(), flow, step=28, color=(80, 255, 120), scale=1.3, thickness=2)
    _save(
        "motion-flow.jpg",
        [_caption(nxt.copy(), "frame"), _caption(colored, "flowToColor(denseFlow)"), _caption(arrows, "drawFlow")],
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    segmentation()
    measurement()
    motion()


if __name__ == "__main__":
    main()
