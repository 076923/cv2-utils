import os
import tempfile

import pytest

import cv2u._modelfile as modelfile
from cv2u._modelfile import nativePath


@pytest.fixture
def windows(monkeypatch):
    monkeypatch.setattr(modelfile, "_WINDOWS", True)
    monkeypatch.setattr(modelfile, "_short_path", lambda path: None)


def test_ascii_path_is_used_as_is(windows, tmp_path):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"m")
    with nativePath(str(model)) as path:
        assert path == str(model)


def test_non_ascii_path_outside_windows_is_used_as_is(monkeypatch, tmp_path):
    monkeypatch.setattr(modelfile, "_WINDOWS", False)
    model = tmp_path / "모델.onnx"
    model.write_bytes(b"m")
    with nativePath(str(model)) as path:
        assert path == str(model)


def test_non_ascii_path_uses_an_ascii_short_name(monkeypatch, windows, tmp_path):
    monkeypatch.setattr(modelfile, "_short_path", lambda path: "C:\\MODEL~1.ONN")
    model = tmp_path / "모델.onnx"
    model.write_bytes(b"m")
    with nativePath(str(model)) as path:
        assert path == "C:\\MODEL~1.ONN"


def test_non_ascii_path_is_copied_and_cleaned_up(windows, tmp_path):
    model = tmp_path / "모델.onnx"
    model.write_bytes(b"weights")
    with nativePath(str(model)) as path:
        assert path.isascii() and path.endswith(".onnx")
        with open(path, "rb") as file:
            assert file.read() == b"weights"
    assert not os.path.exists(path) and not os.path.exists(os.path.dirname(path))


def test_copy_is_removed_when_the_body_raises(windows, tmp_path):
    model = tmp_path / "모델.onnx"
    model.write_bytes(b"m")
    with pytest.raises(RuntimeError), nativePath(str(model)) as path:
        raise RuntimeError("OpenCV failed")
    assert not os.path.exists(path)


def test_non_ascii_temp_directory_is_reported(windows, monkeypatch, tmp_path):
    monkeypatch.setattr(tempfile, "gettempdir", lambda: "C:\\임시")
    model = tmp_path / "모델.onnx"
    model.write_bytes(b"m")
    with pytest.raises(ValueError, match="ASCII"), nativePath(str(model)):
        pass


@pytest.mark.skipif(os.name != "nt", reason="8.3 short names exist only on Windows")
def test_short_path_on_windows(tmp_path):
    short = modelfile._short_path(str(tmp_path))
    assert short is not None and os.path.samefile(short, tmp_path)
    assert modelfile._short_path(str(tmp_path / "missing")) is None
