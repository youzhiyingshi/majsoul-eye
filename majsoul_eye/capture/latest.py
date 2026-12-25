"""Single producer, single latest frame. Capture handles stay on their owner thread."""
from threading import Condition, Thread
from time import perf_counter

from PIL import Image, ImageGrab
from .normalize import FrameNormalizer


class Desktop:
    def __init__(self):
        self.dx = self.mss = None
        self.failed = set()

    def grab(self, box):
        x, y, right, bottom = box
        size = right-x, bottom-y
        if min(x, y) >= 0 and "dxcam" not in self.failed:
            try:
                if self.dx is None:
                    import dxcam
                    self.dx = dxcam.create(output_color="RGB")
                if right <= self.dx.width and bottom <= self.dx.height:
                    arr = self.dx.grab(region=box)
                    if arr is not None and arr.shape == (*size[::-1], 3):
                        # Normalize directly from the capture buffer before converting to PIL.
                        return arr, "dxcam"
            except Exception:
                self.failed.add("dxcam")
        if "mss" not in self.failed:
            try:
                if self.mss is None:
                    import mss
                    self.mss = mss.MSS()
                raw = self.mss.grab(box).raw
                return Image.frombytes("RGB", size, raw, "raw", "BGRX"), "mss"
            except Exception:
                self.failed.add("mss")
        return ImageGrab.grab(bbox=box, all_screens=True).convert("RGB"), "pil"

    def close(self):
        try:
            if self.dx is not None:
                self.dx.release()
        finally:
            if self.mss is not None:
                self.mss.close()


class LatestCapture(Thread):
    def __init__(self, stop, find, size, period):
        super().__init__(daemon=True, name="screen-capture")
        self.stop, self.find, self.size = stop, find, size
        self.condition = Condition()
        self.period = period
        self.latest = None
        self.skipped = 0

    def pace(self, period):
        with self.condition:
            self.period = period
            self.condition.notify()

    def take(self):
        with self.condition:
            while self.latest is None and not self.stop.is_set() and self.is_alive():
                self.condition.wait(.1)
            item, self.latest = self.latest, None
            skipped, self.skipped = self.skipped, 0
            return item, skipped

    def run(self):
        desktop = Desktop()
        window = None
        normalizer = FrameNormalizer()
        try:
            while not self.stop.is_set():
                tick = start = perf_counter()
                img = size = error = None
                backend = ""
                try:
                    win = self.find()
                    if win is not None:
                        box = tuple(map(int, win.bbox))
                        size = box[2]-box[0], box[3]-box[1]
                        if size == self.size:
                            start = perf_counter()
                            img, backend = desktop.grab(box)
                            if size == (1920, 1080):
                                # Moving the same window does not change its calibration.
                                key = getattr(win, "hwnd", None)
                                if key != window:
                                    window = key
                                    normalizer = FrameNormalizer()
                                img = normalizer.apply(img, start)
                            elif backend == "dxcam":
                                img = Image.fromarray(img)
                except Exception as exc:
                    error = str(exc) or type(exc).__name__
                end = perf_counter()
                with self.condition:
                    self.skipped += int(self.latest is not None)
                    self.latest = tick, start, end, size, img, backend, error
                    self.condition.notify()
                    while not self.stop.is_set():
                        delay = (self.period if img is not None else .5) - (perf_counter()-tick)
                        if delay <= 0:
                            break
                        self.condition.wait(delay)
        finally:
            desktop.close()
