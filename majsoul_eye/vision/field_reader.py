"""场况读取：局风、局数、本场、供托、亲家、四家分数、宝牌指示牌。

读取策略：
  · 中央场况区 → RapidOCR：局名与四家分数；
  · 四个角的风向牌 → 红色高亮的位置就是亲家，直接映射固定 actor；
  · 左上角两个计数 → 小图数字识别（本场 / 供托）；
  · 宝牌指示牌 → 现成 37 类 CNN。

识别不到或不可靠的字段保持 None，由调用方用人工 override 补齐；不把
低置信度文本硬填进 start_kyoku。
"""

from __future__ import annotations

import copy
import inspect
from functools import partial
import re
import threading
from dataclasses import dataclass, field
from typing import Any, Mapping

import cv2
import numpy as np
from PIL import Image

from . import classifier, extract

#: 1920×1080 基准坐标。中央场况区包含四家分数、局名和余牌数。
_CENTER_CROP = (720, 300, 1220, 540)
_WIND_CORNERS = {
    # 中央风位牌与座位的对应（以真实录像核对：东家红牌所在角即其座位）：
    # 自家左下、下家右下、对家右上、上家左上。
    # 旧映射把 right/top 的右上与右下写反了，非自家庄时会读错亲家与自风。
    "self": (795, 484, 862, 540),
    "right": (1052, 484, 1132, 540),
    "top": (1048, 314, 1122, 364),
    "left": (804, 315, 864, 364),
}
_CORNER_TO_ACTOR = {"self": 0, "right": 1, "top": 2, "left": 3}

#: 左上角两个计数：第一个是立直棒（供托），第二个是本场。
_KYOTAKU_CROP = (104, 152, 148, 204)
_HONBA_CROP = (246, 152, 292, 204)

#: 中央四家分数的期望中心（1920×1080 归一化坐标）。
_SCORE_CENTERS = {
    "top": (0.500, 0.342),
    "left": (0.459, 0.395),
    "right": (0.545, 0.394),
    "self": (0.500, 0.448),
}

_WIND_CHARS = {
    "E": "E", "东": "E", "東": "E", "束": "E", "柬": "E",
    "S": "S", "南": "S",
    "W": "W", "西": "W",
    "N": "N", "北": "N",
}
_ROUND_RE = re.compile(r"([东東束柬南西西北])?\s*([1-4])\s*[局周]")
_INT_RE = re.compile(r"^\d{1,6}$")
_REMAIN_RE = re.compile(r"[余餘]\s*(\d{1,3})")

#: 中央场况各字段的固定裁切（1920×1080 标定）。(box, 文字旋转, 归一化中心)
#: 上家分数在画面里是倒置的，左右家分数旋转 ±90°。用 rec-only 直接读这些小图
#: 比在 _CENTER_CROP 上跑文本检测快一个数量级；读不全时回退到整块 OCR。
_CENTER_FAST_CROPS = {
    "round": ((916, 390, 1010, 430), 0, (0.500, 0.379)),
    "remaining": ((916, 430, 1004, 462), 0, (0.500, 0.412)),
    "top": ((914, 350, 1006, 390), 180, (0.500, 0.342)),
    "left": ((852, 392, 914, 462), 90, (0.459, 0.395)),
    # 旋转后两端要留白，避免 19900 的末位被裁掉而触发整块检测。
    "right": ((1026, 387, 1062, 461), -90, (0.545, 0.394)),
    "self": ((914, 468, 1006, 502), 0, (0.500, 0.448)),
}


def _single_zero(im: Image.Image, seat: str) -> bool:
    """分数框中只允许一个居中的金色空心数字，排除空白、标点和多位数。"""
    box, angle, _ = _CENTER_FAST_CROPS[seat]
    crop = im.crop(box).rotate(angle, expand=True)
    r, g, b = np.asarray(crop, dtype=np.int16).transpose(2, 0, 1)
    mask = ((r > 145) & (r-b > 55) & (g-b > 25)).astype(np.uint8)
    contours, tree = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    outer = [i for i, c in enumerate(contours)
             if tree[0, i, 3] < 0 and cv2.boundingRect(c)[3] >= 7]
    if len(outer) != 1:
        return False
    i = outer[0]
    x, y, w, h = cv2.boundingRect(contours[i])
    hole = int(tree[0, i, 2])
    if hole < 0 or tree[0, hole, 0] >= 0:
        return False
    return (7 <= w <= 19 and 13 <= h <= 29
            and abs(x+w/2-crop.width/2) <= 6 and abs(y+h/2-crop.height/2) <= 7
            and cv2.contourArea(contours[hole]) >= .23*w*h)


class FieldReadError(ValueError):
    """场况字段不足以构造 RoundHeader。"""


@dataclass
class FieldObservation:
    bakaze: str | None = None
    kyoku: int | None = None
    honba: int | None = None
    kyotaku: int | None = None
    oya: int | None = None
    scores: tuple[int, int, int, int] | None = None
    dora_marker: str | None = None
    remaining: int | None = None
    conf: dict[str, float] = field(default_factory=dict)
    raw_texts: list[tuple[str, float, tuple[float, float]]] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)

    def missing(self) -> list[str]:
        names = ("bakaze", "kyoku", "honba", "kyotaku", "oya",
                 "scores", "dora_marker")
        return [n for n in names if getattr(self, n) is None]

    def apply_overrides(self, overrides: Mapping[str, Any]) -> "FieldObservation":
        out = FieldObservation(**{
            k: getattr(self, k) for k in (
                "bakaze", "kyoku", "honba", "kyotaku", "oya", "scores",
                "dora_marker", "remaining", "conf", "raw_texts", "issues")
        })
        if "scores" in overrides and overrides["scores"] is not None:
            sc = tuple(int(x) for x in overrides["scores"])
            if len(sc) != 4:
                raise FieldReadError("scores 需要 4 项")
            out.scores = sc
        for key in ("bakaze", "kyoku", "honba", "kyotaku", "oya",
                    "dora_marker", "remaining"):
            if key in overrides and overrides[key] is not None:
                setattr(out, key, int(overrides[key]) if key in
                        ("kyoku", "honba", "kyotaku", "oya") else str(overrides[key]))
        return out

    def fill_from(self, other: "FieldObservation") -> "FieldObservation":
        """用后续帧的识别结果补全空字段，不覆盖已经读到的值。"""
        out = FieldObservation(**{
            k: getattr(self, k) for k in (
                "bakaze", "kyoku", "honba", "kyotaku", "oya", "scores",
                "dora_marker", "remaining", "conf", "raw_texts", "issues")
        })
        for key in ("bakaze", "kyoku", "honba", "kyotaku", "oya",
                    "scores", "dora_marker", "remaining"):
            if getattr(out, key) is None and getattr(other, key) is not None:
                setattr(out, key, getattr(other, key))
        for key, value in other.conf.items():
            out.conf[key] = max(float(out.conf.get(key, 0.0)), float(value))
        out.raw_texts = list(out.raw_texts) + list(other.raw_texts)
        out.issues = sorted(set(out.issues) | set(other.issues))
        return out

    def to_header(self, own_hand: list[str] | tuple[str, ...], *,
                  seed: int | None = None):
        from ..protocol.events import RoundHeader

        if len(own_hand) != 13:
            raise FieldReadError(f"开局自家手牌需要 13 张，实际 {len(own_hand)} 张")
        lack = self.missing()
        if lack:
            raise FieldReadError("场况字段缺失：" + ", ".join(lack))
        hands = [tuple(own_hand)] + [("?",) * 13 for _ in range(3)]
        return RoundHeader(
            bakaze=self.bakaze, kyoku=int(self.kyoku), honba=int(self.honba),
            kyotaku=int(self.kyotaku), oya=int(self.oya),
            scores=tuple(self.scores or ()), dora_marker=self.dora_marker,
            tehais=tuple(hands),
        )


def _table_ocr():
    """局头小图只用一个 CPU 线程，避免多个 OCR 线程池同时忙等。"""
    from rapidocr_onnxruntime import RapidOCR
    ocr = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)
    # 旧版 RapidOCR 接受以上参数但不会传给 ONNX Runtime。只为这种
    # 版本重建当前 reader 的推理会话，不修改第三方模块或系统配置。
    for name, attr in (("text_detector", "infer"), ("text_recognizer", "session"),
                       ("text_cls", "infer")):
        model = getattr(ocr, name, None)
        wrapper = getattr(model, attr, None)
        session = getattr(wrapper, "session", None)
        path = getattr(session, "_model_path", None)
        if (not isinstance(path, str) or not path
                or not callable(getattr(session, "get_session_options", None))
                or not callable(getattr(session, "get_providers", None))):
            continue
        options = session.get_session_options()
        if options.intra_op_num_threads == 1:
            continue
        from onnxruntime import InferenceSession
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        wrapper.session = InferenceSession(path, sess_options=options,
                                           providers=session.get_providers())
    return ocr


class FieldReader:
    """复用 OCR / 分类器实例；首帧初始化较慢，之后只在局开始等时刻调用。"""

    def __init__(self, *, classifier_obj=None):
        self._ocr = None
        self._digit_ocr = None
        self._clf = classifier_obj
        self._crop_cache = {}
        # 后台开局检测会和主采集线程串行共享这个 reader，用一个锁保证
        # RapidOCR / 分类器不会被两个线程同时调用。
        self._lock = threading.Lock()

    def _ensure_ocr(self):
        if self._ocr is None:
            self._ocr = _table_ocr()
        if self._digit_ocr is None:
            # 固定位置的数字和整块场况串行识别，复用同一个文字模型。
            if "use_det" in inspect.signature(self._ocr.__call__).parameters:
                self._digit_ocr = partial(self._ocr, use_det=False, use_cls=False)
            else:
                digit = copy.copy(self._ocr)
                digit.use_text_det = False
                digit.use_angle_cls = False
                digit.text_score = 0.05
                self._digit_ocr = digit

    def check_ocr(self):
        """用合成分数验证实际推理，不需要本地截图或牌面模型。"""
        import cv2
        self._ensure_ocr()
        sample = np.zeros((160, 320, 3), dtype=np.uint8)
        for y in (65, 135):
            cv2.putText(sample, "25000", (35, y), cv2.FONT_HERSHEY_SIMPLEX,
                        1.5, (255, 255, 255), 3, cv2.LINE_AA)
        rows, _ = self._ocr(sample)
        if not any(len(row) == 3 and str(row[1]).strip() == "25000"
                   for row in (rows or [])):
            raise RuntimeError("场况整图未识别出测试分数 25000")
        rows, _ = self._digit_ocr(sample[:80])
        if not any(str(row[-2]).strip() == "25000" for row in (rows or [])):
            raise RuntimeError("单行数字未识别出测试分数 25000")

    def _ensure(self):
        self._ensure_ocr()
        if self._clf is None:
            self._clf = classifier.load_classifier()

    def warm_up(self) -> None:
        """提前加载 OCR 与牌面分类器。

        首次 ``read()`` 会在这里做模型加载（可能数秒）。放在应用启动时做，
        避免等到第一次干净发牌帧时才卡住采集线程——那会让开局快照对应的
        画面已经过期。
        """
        self._ensure()
        try:
            # 空白图跑一遍完整读取，把 onnxruntime 的首次推理开销也预热掉。
            self.read(Image.new("RGB", (1920, 1080)))
        except Exception:
            pass
        try:
            # 宝牌分类器（CNN）的首次前向也有冷启动开销，先跑一张小图。
            self._clf(Image.new("RGB", (48, 68)), topk=1)
        except Exception:
            pass

    def _read_digit(self, img: Image.Image, box: tuple[int, int, int, int]):
        c = img.crop(box)
        if c.width < 2 or c.height < 2:
            return None, 0.0
        big = c.resize((c.width * 4, c.height * 4), Image.LANCZOS)
        res, _ = self._digit_ocr(np.asarray(big))
        for row in (res or []):
            text = str(row[-2]).strip()
            if text.isdigit():
                return int(text), float(row[-1])
        return None, 0.0

    @staticmethod
    def read_dealer(img: Image.Image) -> tuple[int | None, dict[str, float]]:
        ratios: dict[str, float] = {}
        for seat, (x0, y0, x1, y1) in _WIND_CORNERS.items():
            c = np.asarray(img.crop((x0, y0, x1, y1)).convert("RGB"), dtype=np.int16)
            ratios[seat] = float(
                ((c[:, :, 0] > 120) & ((c[:, :, 0] - c[:, :, 1]) > 60)).mean())
        top = max(ratios, key=ratios.get)
        ordered = sorted(ratios.values(), reverse=True)
        if ratios[top] >= 0.08 and (len(ordered) < 2 or ordered[0] - ordered[1] >= 0.05):
            return _CORNER_TO_ACTOR[top], ratios
        return None, ratios

    def _rec_crop(self, im: Image.Image, box, rotation: int = 0) -> tuple[str, float]:
        c = im.crop(box)
        if rotation:
            c = c.rotate(rotation, expand=True)
        big = c.resize((c.width * 2, c.height * 2), Image.LANCZOS)
        res, _ = self._digit_ocr(np.asarray(big))
        best_text, best_score = "", 0.0
        for row in (res or []):
            text = str(row[-2]).strip()
            score = float(row[-1])
            if score > best_score:
                best_text, best_score = text, score
        return best_text, best_score

    def _cached_crop(self, im, box, rotation=0, *, digit=False):
        # 每个位置只保存最后一次可信读数。像素变化（包括换局）即失效。
        key = box, rotation, digit
        pixels = im.crop(box).tobytes()
        saved = self._crop_cache.get(key)
        if saved is not None and saved[0] == pixels:
            return saved[1]
        value = self._read_digit(im, box) if digit else self._rec_crop(im, box, rotation)
        if value[0] not in (None, "") and value[1] >= .60:
            self._crop_cache[key] = pixels, value
        return value

    def _center_items_fast(self, im: Image.Image, raw_texts, items) -> None:
        for name, (box, rotation, center) in _CENTER_FAST_CROPS.items():
            text, score = self._cached_crop(im, box, rotation)
            if name == "round" and not _ROUND_RE.search(text):
                # 场风旁的 2 有时被读作“之”，用更紧的局名区域独立复核。
                alternate, confidence = self._cached_crop(im, (923, 392, 1000, 425))
                if _ROUND_RE.fullmatch(alternate) and confidence >= 0.5:
                    text, score = alternate, confidence
            if not text:
                continue
            items.append({"text": text, "score": score,
                          "cx": center[0], "cy": center[1]})
            raw_texts.append((text, score, center))

    def _center_items_ocr(self, im: Image.Image, raw_texts, items) -> None:
        x0, y0, x1, y1 = _CENTER_CROP
        crop = im.crop(_CENTER_CROP)
        # 局名里的场风字是细笔画，原始分辨率下容易只读出“3局”；放大 2 倍
        # 再交给 OCR，实测能稳定读到“东3局”。坐标再除以 scale 映射回原图。
        scale = 2
        crop_big = crop.resize((crop.width * scale, crop.height * scale),
                               Image.Resampling.LANCZOS)
        # 整块检出时还需校正对家倒置的分数。
        res, _ = self._ocr(np.asarray(crop_big))
        for box, text, score in (res or []):
            xs = [p[0] / scale + x0 for p in box]
            ys = [p[1] / scale + y0 for p in box]
            cx, cy = sum(xs) / 4.0 / 1920.0, sum(ys) / 4.0 / 1080.0
            items.append({"text": str(text).strip(), "score": float(score),
                          "cx": cx, "cy": cy})
            raw_texts.append((str(text), float(score), (cx, cy)))

    def _parse_center(self, out: FieldObservation, items: list[dict]) -> None:
        # 局名：按位置优先选靠近 (0.5, 0.379) 的候选。
        round_cands = []
        for it in items:
            m = _ROUND_RE.search(it["text"])
            if not m:
                continue
            dist = abs(it["cx"] - 0.50) + abs(it["cy"] - 0.379)
            round_cands.append((dist, m, it))
        if round_cands:
            _dist, m, it = min(round_cands, key=lambda x: x[0])
            wind = m.group(1)
            out.bakaze = _WIND_CHARS.get(wind) if wind else None
            out.kyoku = int(m.group(2))
            out.conf["round"] = it["score"]
            if out.bakaze is None:
                out.issues.append("局名中未读到场风，仅读到局数")
        else:
            out.issues.append("中央局名未识别")

        # 余牌数：“余69”是四人东/南局发完牌、尚未打第一张时的余牌数，
        # 自动开局用它可以直接确认新局已开始，不必等待连续多帧干净画面。
        remain_cands = []
        for it in items:
            m = _REMAIN_RE.search(it["text"])
            if m:
                value = int(m.group(1))
                if 0 <= value <= 200:
                    dist = abs(it["cx"] - 0.50) + abs(it["cy"] - 0.412)
                    remain_cands.append((dist, value, it))
        if remain_cands:
            _dist, value, it = min(remain_cands, key=lambda x: x[0])
            out.remaining = value
            out.conf["remaining"] = it["score"]

        # 四家分数：按与期望中心的距离分配，避免被局名/余牌数干扰。
        score_hits: dict[str, tuple[float, int, float]] = {}
        for it in items:
            if not _INT_RE.fullmatch(it["text"].replace(" ", "")):
                continue
            value = int(it["text"].replace(" ", ""))
            if not (0 <= value <= 999999):
                continue
            for seat, (ex, ey) in _SCORE_CENTERS.items():
                dx, dy = abs(it["cx"] - ex), abs(it["cy"] - ey)
                if dx <= 0.05 and dy <= 0.035:
                    if seat not in score_hits or it["score"] > score_hits[seat][0]:
                        score_hits[seat] = (it["score"], value, dy)
        if len(score_hits) == 4:
            out.scores = tuple(score_hits[s][1] for s in
                               ("self", "right", "top", "left"))
            out.conf["scores"] = min(x[0] for x in score_hits.values())
        else:
            out.issues.append(
                "四家分数未全部识别：" +
                ",".join(s for s in ("self", "right", "top", "left")
                         if s not in score_hits))

    def read(self, img: Image.Image) -> FieldObservation:
        with self._lock:
            return self._read_unlocked(img)

    def _read_unlocked(self, img: Image.Image) -> FieldObservation:
        self._ensure()
        im = img.convert("RGB")
        if im.size != (1920, 1080):
            raise FieldReadError(f"场况坐标按 1920×1080 标定，收到 {im.size}")

        out = FieldObservation()

        # 1) 亲家：红色高亮风位
        out.oya, ratios = self.read_dealer(im)
        out.conf["oya"] = max(ratios.values()) if ratios else 0.0
        if out.oya is None:
            out.issues.append(f"亲家位置未确认：{ratios}")

        # 2) 左上角本场/供托
        out.kyotaku, out.conf["kyotaku"] = self._cached_crop(im, _KYOTAKU_CROP, digit=True)
        out.honba, out.conf["honba"] = self._cached_crop(im, _HONBA_CROP, digit=True)
        if out.kyotaku is None:
            out.issues.append("供托计数未识别")
        if out.honba is None:
            out.issues.append("本场计数未识别")

        # 3) 中央区域：局名 + 四家分数。先用固定裁切 + rec-only 快读，
        #    读不全或分数校验不通过（快读可能漏一位数字）时回退到整块文本检测。
        #    牌局中四家分数总和 + 供托 × 1000 恒为 100000。
        center = FieldObservation()
        items: list[dict] = []
        self._center_items_fast(im, center.raw_texts, items)
        self._parse_center(center, items)
        if center.scores is None and out.kyotaku is not None:
            known = {seat: int(v["text"].strip()) for seat, xy in _SCORE_CENTERS.items()
                     for v in items if (v["cx"], v["cy"]) == xy
                     and _INT_RE.fullmatch(v["text"].strip()) and v["score"] >= .60}
            missing = _SCORE_CENTERS.keys() - known.keys()
            if len(missing) == 1 and all(n % 100 == 0 for n in known.values()):
                seat = next(iter(missing))
                expected = 100000 - out.kyotaku * 1000 - sum(known.values())
                box, angle, _ = _CENTER_FAST_CROPS[seat]
                if expected == 0:
                    verified = _single_zero(im, seat)
                elif 0 < expected <= 100000:
                    # 用不同裁剪重新核对缺项，不能只凭总分填入。
                    x, y, u, v = box
                    text, confidence = self._cached_crop(im, (x-3, y-3, u+3, v+3), angle)
                    verified = text.strip() == str(expected) and confidence >= .60
                else:
                    verified = False
                if verified:
                    known[seat] = expected
                    center.scores = tuple(known[k] for k in ("self", "right", "top", "left"))
                    center.conf["scores"] = .60
                    center.issues = [i for i in center.issues if not i.startswith("四家分数")]
                    center.conf["score_recovered_" + seat] = .60
        balanced = (
            center.scores is not None and out.kyotaku is not None
            and sum(center.scores) + 1000 * int(out.kyotaku) == 100000)
        if (center.bakaze is None or center.kyoku is None
                or center.scores is None or not balanced):
            fast = center
            center = FieldObservation()
            items = []
            self._center_items_ocr(im, center.raw_texts, items)
            self._parse_center(center, items)
            if balanced and center.scores is None:
                center.scores = fast.scores
                center.conf["scores"] = fast.conf["scores"]
                center.issues = [s for s in center.issues if not s.startswith("四家分数")]
        out.bakaze = center.bakaze
        out.kyoku = center.kyoku
        out.scores = center.scores
        # 标准起始分已经合计十万点。发牌动画会让供托 0 被低置信度读成 8。
        if (out.kyoku == 1 and out.bakaze in (None, "E") and out.honba == 0
                and out.scores == (25000,) * 4 and out.conf["kyotaku"] < 0.3):
            out.kyotaku = 0
            out.issues = [issue for issue in out.issues if issue != "供托计数未识别"]
        if (out.scores is not None and out.kyotaku is not None
                and sum(out.scores) + 1000*out.kyotaku != 100000):
            out.scores = None
            out.issues.append("四家分数与供托总和不符")
        out.remaining = center.remaining
        out.conf.update(center.conf)
        out.raw_texts.extend(center.raw_texts)
        out.issues.extend(center.issues)

        # 4) 宝牌指示牌：取最左边第一张面朝上的指示牌
        dora_boxes = extract.locate_dora(im)
        if dora_boxes:
            b = dora_boxes[0]
            ranked = self._clf(im.crop((b.x0, b.y0, b.x1, b.y1)), topk=2)
            if ranked:
                out.dora_marker = ranked[0][0]
                out.conf["dora_marker"] = float(ranked[0][1])
        if out.dora_marker is None:
            out.issues.append("宝牌指示牌未识别")
        return out
