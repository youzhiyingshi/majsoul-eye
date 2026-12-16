import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
key = sys.argv[1] if len(sys.argv) > 1 else "meld_right"
m = json.loads((ROOT / "out" / "extract" / "manifest.json").read_text(encoding="utf-8"))
for it in m.get(key, []):
    note = it.get("note") or ""
    print(f"  {it['file']:24s} x{it['x']:4d}-{it['x']+it['w']:4d} y{it['y']:4d}-{it['y']+it['h']:4d}"
          f"  {it['w']:3d}x{it['h']:3d}  {note}")
