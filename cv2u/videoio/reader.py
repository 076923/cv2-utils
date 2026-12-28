"""Video reading and writing objects: a seekable frame reader, a lazy writer, a threaded camera stream, multi-camera
capture and frame-rate helpers."""

import math
import os
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from types import TracebackType

import cv2
import numpy as np

from cv2u.videoio.video import _FOURCC_BY_EXTENSION, VideoInfo, VideoSource, _frame_channels, _open

__all__ = [
    "CameraStream",
    "FPSCounter",
    "MultiCapture",
    "VideoReader",
    "VideoWriterEx",
    "formatTimestamp",
    "frameToTime",
    "timeToFrame",
    "waitAnyFrames",
]


def _check_fps(fps: float) -> None:
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")


class VideoReader:
    """A ``cv.VideoCapture`` that is a context manager, an iterator and knows its properties.

    ``cv.VideoCapture`` needs ``isOpened()`` checks, a ``while True: ok, frame = cap.read()`` loop, ``get()`` calls
    with ``CAP_PROP_*`` constants and a ``release()``. This class opens the source (or raises), iterates over the
    frames, exposes ``width``/``height``/``fps``/``frameCount`` and seeks by frame or by time.

    Args:
        source: File path or URL, or a camera index.

    Raises:
        OSError: If the source cannot be opened.

    Example:
        ```python
        with VideoReader("video.mp4") as video:
            for frame in video:
                ...
        ```
    """

    def __init__(self, source: VideoSource) -> None:
        self._cap = _open(source)
        self.source = source
        self.info = VideoInfo(
            width=int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=float(self._cap.get(cv2.CAP_PROP_FPS)),
            frameCount=max(0, int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))),
        )
        """Size, frame rate and frame count (see :class:`VideoInfo`)."""
        self._position = 0

    @property
    def width(self) -> int:
        """Frame width in pixels."""
        return self.info.width

    @property
    def height(self) -> int:
        """Frame height in pixels."""
        return self.info.height

    @property
    def fps(self) -> float:
        """Frame rate, or ``0.0`` when unknown (cameras and some streams)."""
        return self.info.fps

    @property
    def frameCount(self) -> int:
        """Number of frames (an estimate for some formats, ``0`` for cameras)."""
        return self.info.frameCount

    @property
    def position(self) -> int:
        """Index of the frame that the next :meth:`read` returns."""
        return self._position

    @property
    def isOpened(self) -> bool:
        """``False`` after :meth:`release`."""
        return self._cap.isOpened()

    def read(self) -> np.ndarray | None:
        """Read the next frame, or return ``None`` at the end (instead of a ``(False, None)`` tuple)."""
        ok, frame = self._cap.read()
        if not ok:
            return None
        self._position += 1
        return frame

    def seek(self, index: int) -> None:
        """Move to frame ``index`` (0-based), so that the next :meth:`read` returns it.

        Seeking is exact for most files, but may land on a nearby key frame for some codecs. Not supported by
        cameras.

        Raises:
            ValueError: If ``index`` is negative.
        """
        if index < 0:
            raise ValueError(f"index must not be negative, got {index}")
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        self._position = index

    def seekTime(self, seconds: float) -> None:
        """Move to the frame at ``seconds`` from the start (see :meth:`seek`).

        Raises:
            ValueError: If ``seconds`` is negative or not finite.
        """
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError(f"seconds must not be negative, got {seconds}")
        self._cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000.0)
        self._position = int(self._cap.get(cv2.CAP_PROP_POS_FRAMES)) if self.fps > 0 else 0

    def frames(self, step: int = 1, start: int = 0, end: int | None = None) -> Iterator[np.ndarray]:
        """Iterate over the frames from ``start`` to ``end`` (exclusive), every ``step``-th one.

        Frames are skipped with ``grab()`` (no decoding), which also works for cameras; ``start`` seeks when it is
        before the current position.

        Raises:
            ValueError: If ``step < 1``, ``start < 0`` or ``end < start``.
        """
        if step < 1:
            raise ValueError(f"step must be at least 1, got {step}")
        if start < 0:
            raise ValueError(f"start must not be negative, got {start}")
        if end is not None and end < start:
            raise ValueError(f"end must not be before start, got start={start}, end={end}")
        if start < self._position:
            self.seek(start)
        while self._position < start:
            if not self._grab():
                return
        while end is None or self._position < end:
            frame = self.read()
            if frame is None:
                return
            yield frame
            for _ in range(step - 1):
                if (end is not None and self._position >= end) or not self._grab():
                    return

    def _grab(self) -> bool:
        if not self._cap.grab():
            return False
        self._position += 1
        return True

    def release(self) -> None:
        """Release the capture. Safe to call more than once."""
        self._cap.release()

    def __iter__(self) -> Iterator[np.ndarray]:
        return self.frames()

    def __len__(self) -> int:
        return self.frameCount

    def __enter__(self) -> "VideoReader":
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.release()

    def __repr__(self) -> str:
        return f"VideoReader({self.source!r}, {self.width}x{self.height}, {self.fps:g} fps, {self.frameCount} frames)"


class VideoWriterEx:
    """A ``cv.VideoWriter`` that takes its codec, size and color mode from the first frame written.

    ``cv.VideoWriter`` must be given a fourcc code, the frame size and ``isColor`` before the first frame exists,
    silently writes nothing when a frame has the wrong size, and fails on a missing folder. This writer is opened
    lazily on the first :meth:`write`, chooses the codec from the file extension (``.avi``: MJPG,
    ``.mp4``/``.m4v``/``.mov``: mp4v), converts grayscale frames to BGR when writing color, and validates every
    frame. Non-ASCII paths are supported on Windows (``cv.VideoWriter`` accepts them, unlike ``cv.imwrite``).

    Args:
        filename: Output path.
        fps: Frame rate.
        fourcc: Four-character codec code, e.g. ``"XVID"``. By default chosen from the file extension.
        isColor: ``True`` for a BGR file, ``False`` for grayscale; by default taken from the first frame.
        makeDirs: Create missing parent directories.

    Raises:
        ValueError: If ``fps`` is not positive, ``fourcc`` has not 4 characters or no codec is known for the
            extension.

    Example:
        ```python
        with VideoWriterEx("out.mp4", fps=30) as writer:
            for frame in frames:
                writer.write(frame)
        ```
    """

    def __init__(
        self,
        filename: str | os.PathLike[str],
        fps: float,
        fourcc: str | None = None,
        isColor: bool | None = None,
        makeDirs: bool = False,
    ) -> None:
        self.filename = os.fspath(filename)
        _check_fps(fps)
        extension = os.path.splitext(self.filename)[1].lower()
        code = fourcc or _FOURCC_BY_EXTENSION.get(extension)
        if code is None:
            raise ValueError(f"no default codec for {extension or 'files without an extension'!r}; pass fourcc")
        if len(code) != 4:
            raise ValueError(f"fourcc must have 4 characters, got {code!r}")
        self.fps = fps
        self.fourcc = code
        self._is_color = isColor
        self._make_dirs = makeDirs
        self._writer: cv2.VideoWriter | None = None
        self._size: tuple[int, int] | None = None
        self._count = 0

    @property
    def frameCount(self) -> int:
        """Number of frames written so far."""
        return self._count

    @property
    def size(self) -> tuple[int, int] | None:
        """Frame size ``(width, height)``, or ``None`` before the first frame."""
        return self._size

    @property
    def isColor(self) -> bool | None:
        """Whether the file is written in color, or ``None`` before the first frame when not given."""
        return self._is_color

    @property
    def isOpened(self) -> bool:
        """``True`` between the first :meth:`write` and :meth:`release`."""
        return self._writer is not None and self._writer.isOpened()

    def write(self, frame: np.ndarray) -> None:
        """Write one 8-bit grayscale or BGR frame; the first one opens the file.

        Raises:
            ValueError: If the frame is not 8-bit grayscale/BGR, or has a different size than the first frame,
                or is grayscale/color while the file is the other and cannot be converted.
            OSError: If the writer cannot be opened (for example, the codec is not available).
        """
        index = self._count
        if frame.dtype != np.uint8:
            raise ValueError(f"frame {index} must be 8-bit (uint8), got {frame.dtype}")
        channels = _frame_channels(frame, index)
        height, width = frame.shape[:2]
        if self._writer is None:
            if self._is_color is None:
                self._is_color = channels == 3
            if self._make_dirs:
                Path(self.filename).parent.mkdir(parents=True, exist_ok=True)
            self._size = (width, height)
            self._writer = cv2.VideoWriter(
                self.filename, cv2.VideoWriter.fourcc(*self.fourcc), self.fps, self._size, self._is_color
            )
            if not self._writer.isOpened():
                self._writer.release()
                self._writer = None
                raise OSError(f"cannot open a video writer for {self.filename!r} with codec {self.fourcc!r}")
        elif (width, height) != self._size:
            assert self._size is not None
            raise ValueError(f"frame {index} has size {width}x{height}, expected {self._size[0]}x{self._size[1]}")
        if self._is_color and channels == 1:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif not self._is_color and channels == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self._writer.write(frame)
        self._count += 1

    def release(self) -> None:
        """Close the file. Safe to call more than once; nothing is written if no frame was."""
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def __enter__(self) -> "VideoWriterEx":
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.release()


class CameraStream:
    """Capture frames in a background thread, always keeping only the latest one.

    ``cv.VideoCapture.read()`` on a live camera or RTSP stream returns frames from an internal buffer, so a slow
    consumer gets stale frames that lag seconds behind. This reads continuously in a daemon thread and drops the
    frames nobody asked for, so :meth:`read` always returns the newest frame. Works on files too (where it plays
    them as fast as it can).

    Args:
        source: Camera index, URL or file path.
        maxWait: Seconds to wait in :meth:`read` for the first frame before giving up.

    Raises:
        OSError: If the source cannot be opened.

    Example:
        ```python
        with CameraStream(0) as camera:
            while True:
                frame = camera.read()
                ...
        ```
    """

    def __init__(self, source: VideoSource, maxWait: float = 5.0) -> None:
        self._cap = _open(source)
        self.source = source
        self.maxWait = maxWait
        self._frame: np.ndarray | None = None
        self._has_frame = threading.Event()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._counter = FPSCounter()
        self._ended = False
        self._delivered = False

    @property
    def isRunning(self) -> bool:
        """``True`` while the capture thread runs."""
        return self._thread is not None and self._thread.is_alive()

    @property
    def ended(self) -> bool:
        """``True`` once the source stopped delivering frames (end of file, camera lost)."""
        return self._ended

    @property
    def fps(self) -> float:
        """Measured capture frame rate (``0.0`` until a few frames arrived)."""
        return self._counter.fps

    def start(self) -> "CameraStream":
        """Start the capture thread. Returns ``self`` so it can be chained."""
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="cv2u.CameraStream", daemon=True)
            self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if not ok:
                self._ended = True
                break
            with self._lock:
                self._frame = frame
                self._delivered = False
            self._counter.tick()
            self._has_frame.set()
        self._has_frame.set()

    def read(self) -> np.ndarray | None:
        """Return the latest frame, or ``None`` if none arrived within ``maxWait`` or the stream ended.

        Returns the same frame again when no new one arrived in the meantime, as long as the source is still
        running. Once the source has ended (:attr:`ended`), the last frame is returned once more if it has not been
        read yet, then ``None`` forever, so a ``while (frame := stream.read()) is not None`` loop terminates on
        a file. The thread is started if needed.
        """
        self.start()
        if not self._has_frame.wait(self.maxWait):
            return None
        with self._lock:
            if self._ended and self._delivered:
                return None
            self._delivered = True
            return self._frame

    def stop(self) -> None:
        """Stop the thread and release the capture. Safe to call more than once."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        self._cap.release()

    def __enter__(self) -> "CameraStream":
        return self.start()

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.stop()


def _check_timeout(timeout: float | None) -> int:
    """``timeout`` in seconds (``None`` for no limit) as the nanoseconds ``cv.VideoCapture.waitAny`` takes."""
    if timeout is None:
        return 0
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(f"timeout must be positive or None, got {timeout}")
    return max(1, round(timeout * 1e9))


def _wait_any(captures: Sequence[cv2.VideoCapture], timeout_ns: int) -> tuple[dict[int, np.ndarray], list[int]]:
    """Frames of the ready captures, and the indexes whose grab failed (only known on the polling path)."""
    wait_any = getattr(cv2, "VideoCapture_waitAny", None) or getattr(cv2.VideoCapture, "waitAny", None)
    if wait_any is not None:
        try:
            ok, ready = wait_any(list(captures), timeout_ns)
        except cv2.error as error:
            # OpenCV 5.1 implements waitAny for V4L cameras only; other backends (files, MSMF, ...) poll below.
            if getattr(error, "code", None) != cv2.Error.StsNotImplemented:
                raise
        else:
            frames: dict[int, np.ndarray] = {}
            for index in np.asarray(ready if ok and ready is not None else [], dtype=np.int64).ravel():
                got, frame = captures[int(index)].retrieve()
                if got:
                    frames[int(index)] = frame
            return frames, []
    grabbed = [capture.grab() for capture in captures]  # grab all first, so the frames are as close in time as can be
    frames = {}
    for index, (capture, ok) in enumerate(zip(captures, grabbed, strict=True)):
        if ok:
            got, frame = capture.retrieve()
            if got:
                frames[index] = frame
    return frames, [index for index, ok in enumerate(grabbed) if not ok]


def waitAnyFrames(captures: Sequence[cv2.VideoCapture], timeout: float | None = None) -> dict[int, np.ndarray]:
    """Wait until one or more of several captures has a new frame, and return the frames that are ready.

    ``cv.VideoCapture.waitAny`` (OpenCV 5.1) waits on several cameras at once but only grabs: you still call
    ``retrieve()`` on each ready index, and it exists for V4L cameras only (other backends, and video files, raise
    "not implemented"). This uses it when it works and otherwise grabs every capture in turn (all grabs first, then
    the retrieves, so the frames are as close in time as possible), on every OpenCV version.

    Args:
        captures: Open ``cv.VideoCapture`` objects.
        timeout: Seconds to wait for a frame, ``None`` for no limit. Only ``waitAny`` honours it; the polling
            fallback blocks on each capture until it delivers a frame or fails.

    Returns:
        ``{index: frame}`` for the captures that delivered a frame; empty on timeout or when every capture has
        ended.

    Raises:
        ValueError: If ``captures`` is empty or ``timeout`` is not positive.
        cv2.error: If ``waitAny`` fails for another reason than an unsupported backend (e.g. a closed capture).

    Example:
        ```python
        cameras = [cv.VideoCapture(0), cv.VideoCapture(1)]
        while frames := cv.waitAnyFrames(cameras, timeout=1.0):
            for index, frame in frames.items():
                ...
        ```
    """
    if len(captures) == 0:
        raise ValueError("captures must not be empty")
    return _wait_any(captures, _check_timeout(timeout))[0]


class MultiCapture:
    """Several video sources read together: synchronized frames from multi-camera rigs, or whichever is ready.

    A multi-camera setup with ``cv.VideoCapture`` means a list of captures, ``isOpened()`` checks, the "grab all,
    then retrieve all" pattern for frames taken at nearly the same moment, ``waitAny`` (OpenCV 5.1, V4L only) for
    "whichever camera is ready", per-camera end-of-stream bookkeeping and releasing them all. This class does all of
    that; it works with files too (handy for tests and offline replays of recorded rigs).

    Args:
        sources: Camera indexes, file paths or URLs.

    Raises:
        ValueError: If ``sources`` is empty.
        OSError: If a source cannot be opened (the ones already opened are released).

    Example:
        ```python
        with MultiCapture([0, 1]) as rig:
            while (frames := rig.readAll())[0] is not None:
                left, right = frames
        ```
    """

    def __init__(self, sources: Sequence[VideoSource]) -> None:
        if len(sources) == 0:
            raise ValueError("sources must not be empty")
        self._caps: list[cv2.VideoCapture] = []
        try:
            for source in sources:
                self._caps.append(_open(source))
        except OSError:
            self.release()
            raise
        self.sources = list(sources)
        self._ended = [False] * len(self._caps)

    @property
    def captures(self) -> list[cv2.VideoCapture]:
        """The underlying ``cv.VideoCapture`` objects, in the order of ``sources``."""
        return list(self._caps)

    @property
    def ended(self) -> list[bool]:
        """Per source, ``True`` once it stopped delivering frames (end of file, camera lost)."""
        return list(self._ended)

    @property
    def isOpened(self) -> bool:
        """``True`` while at least one source can still deliver frames."""
        return any(cap.isOpened() for cap in self._caps) and not all(self._ended)

    def read(self, timeout: float | None = None) -> dict[int, np.ndarray]:
        """Return the frames of the sources that are ready, as ``{index: frame}`` (see :func:`waitAnyFrames`).

        Ended sources are skipped. Returns an empty dict on timeout or once every source has ended.

        Raises:
            ValueError: If ``timeout`` is not positive.
        """
        timeout_ns = _check_timeout(timeout)
        active = [index for index, ended in enumerate(self._ended) if not ended]
        if not active:
            return {}
        frames, failed = _wait_any([self._caps[index] for index in active], timeout_ns)
        for position in failed:
            self._ended[active[position]] = True
        return {active[position]: frame for position, frame in frames.items()}

    def readAll(self) -> list[np.ndarray | None]:
        """Grab every source, then retrieve every frame: one frame per source taken at nearly the same moment.

        Returns:
            One frame per source, in the order of ``sources``; ``None`` for a source that has ended.
        """
        grabbed = [not ended and cap.grab() for cap, ended in zip(self._caps, self._ended, strict=True)]
        frames: list[np.ndarray | None] = []
        for index, (cap, ok) in enumerate(zip(self._caps, grabbed, strict=True)):
            got, frame = cap.retrieve() if ok else (False, None)
            if not got:
                self._ended[index] = True
            frames.append(frame if got else None)
        return frames

    def release(self) -> None:
        """Release every capture. Safe to call more than once."""
        for cap in self._caps:
            cap.release()
        self._ended = [True] * len(self._caps)

    def __iter__(self) -> Iterator[dict[int, np.ndarray]]:
        """Yield :meth:`read` results until every source has ended."""
        while frames := self.read():
            yield frames

    def __len__(self) -> int:
        return len(self._caps)

    def __enter__(self) -> "MultiCapture":
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.release()

    def __repr__(self) -> str:
        return f"MultiCapture({self.sources!r}, ended={self._ended})"


class FPSCounter:
    """Measure a loop's frame rate as a moving average over the last ``window`` ticks.

    Args:
        window: Number of ticks the average covers.
        clock: Time source returning seconds (``time.perf_counter`` by default); injectable for tests.

    Raises:
        ValueError: If ``window < 2``.

    Example:
        ```python
        counter = FPSCounter()
        for frame in cv.readFrames(0):
            fps = counter.tick()
        ```
    """

    def __init__(self, window: int = 30, clock: Callable[[], float] = time.perf_counter) -> None:
        if window < 2:
            raise ValueError(f"window must be at least 2, got {window}")
        self.window = window
        self._clock = clock
        self._times: deque[float] = deque(maxlen=window)

    def tick(self) -> float:
        """Record a frame and return the current frame rate (``0.0`` until two ticks happened)."""
        self._times.append(self._clock())
        return self.fps

    @property
    def fps(self) -> float:
        """Frames per second over the ticks in the window."""
        if len(self._times) < 2:
            return 0.0
        elapsed = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / elapsed if elapsed > 0 else 0.0

    def reset(self) -> None:
        """Forget all ticks."""
        self._times.clear()


def frameToTime(index: int, fps: float) -> float:
    """Convert a frame index to seconds from the start.

    Raises:
        ValueError: If ``fps`` is not positive.
    """
    _check_fps(fps)
    return index / fps


def timeToFrame(seconds: float, fps: float) -> int:
    """Convert seconds from the start to the frame index shown at that time (rounded down).

    Raises:
        ValueError: If ``fps`` is not positive or ``seconds`` is not finite.
    """
    _check_fps(fps)
    if not math.isfinite(seconds):
        raise ValueError(f"seconds must be finite, got {seconds}")
    return math.floor(seconds * fps + 1e-9)


def formatTimestamp(seconds: float, ms: bool = True) -> str:
    """Format seconds as ``"HH:MM:SS.mmm"`` (or ``"HH:MM:SS"`` with ``ms=False``), for overlays and file names.

    Raises:
        ValueError: If ``seconds`` is negative or not finite.
    """
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"seconds must not be negative, got {seconds}")
    total_ms = round(seconds * 1000) if ms else int(seconds) * 1000
    hours, rest = divmod(total_ms, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    secs, millis = divmod(rest, 1000)
    text = f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{text}.{millis:03d}" if ms else text
