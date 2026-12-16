"""merge_events.py —— 把三家的 CSV 合并成一条按时间排序的事件流（mortal 输入）。

用法
----
    python tools/merge_events.py --dir probe/events5
    python tools/merge_events.py --dir probe/events5 --out probe/events5/merged.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SEATS = ("top", "left", "right")


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="合并三家事件表")
    ap.add_argument("--dir", required=True, help="含 top.csv/left.csv/right.csv 的目录")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    d = Path(args.dir)
    if not d.is_absolute():
        d = REPO / d
    rows: list[tuple[float, dict]] = []
    for seat in SEATS:
        p = d / f"{seat}.csv"
        if not p.exists():
            print(f"  [跳过] 没有 {p.name}")
            continue
        with p.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                try:
                    rows.append((float(r["t"]), r))
                except (KeyError, ValueError):
                    continue
    rows.sort(key=lambda x: x[0])

    out = Path(args.out) if args.out else (d / "merged.csv")
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["t", "seat", "kind", "tsumogiri", "conf", "evidence"])
        for t, r in rows:
            w.writerow([f"{t:.3f}", r.get("seat", ""), r.get("kind", ""),
                        r.get("tsumogiri", ""), r.get("conf", ""),
                        r.get("evidence", "")])
    print(f"[ok] 合并 {len(rows)} 条 → {out}")
    for t, r in rows[:10]:
        print(f"  {t:8.2f}  {r.get('seat',''):5s} {r.get('kind',''):8s} "
              f"tg={r.get('tsumogiri','') or '-':2s}  {r.get('evidence','')[:44]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
