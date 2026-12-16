import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
p = ROOT / "extract" / "manifest.json"
if not p.exists():
    p = ROOT / "out" / "extract" / "manifest.json"
m = json.loads(p.read_text(encoding="utf-8"))
key = sys.argv[1] if len(sys.argv) > 1 else "hand"
print(f"manifest: {p}")
for it in m.get(key, []):
    note = it.get("note") or ""
    print(f"  {it['file']:24s} x{it['x']:4d}-{it['x']+it['w']:4d} "
          f"y{it['y']:4d}-{it['y']+it['h']:4d}  {it['w']:3d}x{it['h']:3d}  {note}")
