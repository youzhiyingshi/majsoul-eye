"""把 areas.json 里的四角坐标转成 layout.py 能直接用的 Quad(...) 代码。"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
d = json.loads((ROOT / "out" / "areas.json").read_text(encoding="utf-8"))

NAME = {
    "手牌区": "SELF_HAND",
    "自家副露区": "SELF_MELD",
    "自家牌河": "SELF_RIVER",
    "自家分数": "SELF_SCORE",
    "下家副露区": "RIGHT_MELD",
    "下家牌河": "RIGHT_RIVER",
    "下家分数": "RIGHT_SCORE",
    "对家副露区": "TOP_MELD",
    "对家牌河": "TOP_RIVER",
    "对家分数": "TOP_SCORE",
    "上家副露区": "LEFT_MELD",
    "上家牌河": "LEFT_RIVER",
    "上家分数": "LEFT_SCORE",
    "宝牌区": "DORA",
    "第几场": "ROUND",
    "自风": "SEAT_WIND",
    "本场棒数量": "HONBA",
    "场上立直棒数量": "RIICHI_STICK",
}

lines = []
for cn, en in NAME.items():
    if cn not in d:
        continue
    info = d[cn]
    q, (W, H) = info["quad"], info["size"]
    tl, tr, br, bl = q["tl"], q["tr"], q["br"], q["bl"]

    def n(p):
        return f"({p[0] / W:.4f}, {p[1] / H:.4f})"

    lines.append(
        f"{en}_AREA = Quad(ul={n(tl)}, ll={n(bl)}, lr={n(br)}, ur={n(tr)})"
        f"    # {tl} {tr} {br} {bl}"
    )

out = ROOT / "out" / "areas_code.txt"
out.write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
print(f"\n-> {out}")
