"""Model file paths that OpenCV's C++ file I/O can open.

On Windows, OpenCV opens files with the narrow (ANSI code page) C runtime, so a model under a path with Korean,
Japanese or accented characters fails with a parse error that does not mention the path. Where OpenCV offers no
in-memory loader (``cv.ALIKED`` and the DNN trackers), the file is opened through its 8.3 short name, or copied to
a temporary ASCII path for the duration of the call.
"""

import contextlib
import os
import shutil
import sys
import tempfile
from collections.abc import Iterator

__all__ = ["nativePath"]

_WINDOWS = sys.platform == "win32"


if sys.platform == "win32":  # pragma: no cover - Windows only

    def _short_path(path: str) -> str | None:
        """The 8.3 short name of an existing path, or ``None`` when the volume has 8.3 names turned off."""
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        size = kernel32.GetShortPathNameW(path, None, 0)
        if size == 0:
            return None
        buffer = ctypes.create_unicode_buffer(size)
        if kernel32.GetShortPathNameW(path, buffer, size) == 0:
            return None
        return str(buffer.value)

else:  # pragma: no cover - only called on Windows

    def _short_path(path: str) -> str | None:
        return None


def _ascii(path: str) -> str | None:
    """``path`` itself if it is ASCII, else its short name if that is ASCII, else ``None``."""
    if path.isascii():
        return path
    short = _short_path(path)
    return short if short is not None and short.isascii() else None


@contextlib.contextmanager
def nativePath(path: str) -> Iterator[str]:
    """Yield a path to ``path``'s file that OpenCV can open; a temporary copy is removed on exit.

    The file must exist. Outside Windows, and for ASCII paths, ``path`` is yielded unchanged.

    Raises:
        ValueError: If the path is not ASCII, has no ASCII short name, and the temporary directory is not
            ASCII either (no copy OpenCV could open can be made).
    """
    if not _WINDOWS:
        yield path
        return
    usable = _ascii(path)
    if usable is not None:
        yield usable
        return
    base = _ascii(tempfile.gettempdir())
    if base is None:
        raise ValueError(
            f"OpenCV cannot open the non-ASCII model path {path!r} on Windows, and the temporary directory "
            f"{tempfile.gettempdir()!r} is not ASCII either; move the model to an ASCII-only path"
        )
    folder = tempfile.mkdtemp(prefix="cv2u-model-", dir=base)
    try:
        copy = os.path.join(folder, "model" + os.path.splitext(path)[1])
        shutil.copyfile(path, copy)
        yield copy
    finally:
        shutil.rmtree(folder, ignore_errors=True)
