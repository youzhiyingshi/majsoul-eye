"""Map 1920x1080 client captures to the 14px letterboxed training layout."""
import cv2
import numpy as np
from PIL import Image


def detect_border(img):
    # Sample both edges. A dark loading screen is not a measurement.
    if isinstance(img, np.ndarray):
        def lit(y):
            return np.count_nonzero(img[y, 32::64].max(axis=1) > 24) >= 3
    else:
        pixels = img.load()
        def lit(y):
            return sum(max(pixels[x, y]) > 24 for x in range(32, 1920, 64)) >= 3

    def edge(start, step):
        for i in range(33):
            if lit(start + step*i) and lit(start + step*(i+1)):
                return i
        return None

    top, bottom = edge(0, 1), edge(1079, -1)
    if top is None or bottom is None or abs(top-bottom) > 2:
        return None
    return round((top+bottom)/2)


class FrameNormalizer:
    def __init__(self):
        self.border = None
        self.geometry = None
        self._canvas = None
        self.retry_at = 0

    def apply(self, img, now):
        if self.border is None and now >= self.retry_at:
            border = detect_border(img)
            if border is None:
                self.retry_at = now + .5
            else:
                self.border = border
                width = round(1920 * 1052 / (1080 - 2*border))
                self.geometry = (width, (1920 - width) // 2)
        b = self.border
        if b is None or b == 14:
            return Image.fromarray(img) if isinstance(img, np.ndarray) else img
        width, x = self.geometry
        src = np.asarray(img)[b:1080-b]
        # Image.fromarray copies RGB data, so the capture thread can reuse this buffer.
        if self._canvas is None:
            self._canvas = np.zeros((1080, 1920, 3), dtype=np.uint8)
        result = self._canvas
        # Write straight into the output canvas when shrinking.
        dst = result[14:1066, x:x+width] if x >= 0 else None
        table = cv2.resize(src, (width, 1052), dst=dst, interpolation=cv2.INTER_LINEAR)
        if x < 0:
            result[14:1066] = table[:, -x:1920-x]
        # The dora and counters are anchored to the left, unlike the table.
        result[14:260, :360] = table[:246, :360].copy()
        return Image.fromarray(result)
