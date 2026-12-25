import sys
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from majsoul_eye.capture.normalize import FrameNormalizer, detect_border


def test_calibrate_once():
    f = FrameNormalizer()
    dark = Image.new("RGB", (1920, 1080))
    local = dark.copy()
    local.paste("blue", (0, 14, 1920, 1066))
    full = Image.new("RGB", dark.size, "blue")
    full.paste("white", (118, 141, 138, 171))
    full.paste("red", (950, 530, 970, 550))
    assert detect_border(dark) is None
    assert f.apply(dark, 0) is dark
    assert f.apply(local, 1) is local
    with patch("majsoul_eye.capture.normalize.detect_border") as detect:
        assert f.apply(full, 3600) is full
        assert f.border == 14
        detect.assert_not_called()
    f = FrameNormalizer()
    out = f.apply(full, 7)
    assert f.border == 0 and out.size == full.size
    assert out.getpixel((125, 178)) == (255, 255, 255)
    assert out.getpixel((960, 540)) == (255, 0, 0)
    assert out.getpixel((960, 13)) == (0, 0, 0)
    f.apply(dark, 13)
    assert f.border == 0
    f.apply(local, 14)
    assert f.border == 0


def test_capture_buffer():
    f = FrameNormalizer()
    full = np.full((1080, 1920, 3), 150, dtype=np.uint8)
    first = f.apply(full, 0)
    geometry = f.geometry
    full[:] = 90
    second = f.apply(full, .2)
    assert geometry is f.geometry
    assert first.getpixel((960, 540)) == (150, 150, 150)
    assert second.getpixel((960, 540)) == (90, 90, 90)
    assert second.tobytes() == FrameNormalizer().apply(Image.fromarray(full), 0).tobytes()
    full[:20] = full[-20:] = 0
    f.apply(full, 6)
    assert f.border == 0 and f.geometry is geometry
    full[:] = 90
    assert f.apply(full, 12).getpixel((1, 540)) == (0, 0, 0)
    assert f.border == 0


if __name__ == "__main__":
    test_calibrate_once()
    test_capture_buffer()
