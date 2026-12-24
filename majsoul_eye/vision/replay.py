"""牌谱界面特征，供运行时和诊断共用。"""


def replay_controls_visible(image):
    """识别牌谱底部的牌山、局数、巡目三个金色按钮及其间的深色间隔。"""
    if image is None:
        return False
    import numpy as np

    w, h = image.size
    strip = image.crop((0, round(h * 790 / 1080), w, round(h * 832 / 1080)))
    if strip.height < 2:
        return False
    r, g, b = np.asarray(strip.convert("RGB")).transpose(2, 0, 1)
    gold = (r > 185) & (g > 105) & (g < 205) & (b < 115)
    dark = (r < 75) & (g < 90) & (b < 140)
    def coverage(mask, start, end):
        return mask[:, round(w * start / 1920):round(w * end / 1920)].mean()
    return (all(coverage(gold, x0, x1) > 0.55 for x0, x1 in
                ((623, 714), (845, 939), (1143, 1268)))
            and all(coverage(dark, x0, x1) > 0.70 for x0, x1 in
                    ((725, 832), (952, 1127))))
