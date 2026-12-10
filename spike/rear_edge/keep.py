"""SPIKE: copy the runs' JSONs from the scratchpad into results/, trimmed. keep.py SRC DST"""

import json
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
n = 0
for f in sorted(src.glob("*.json")):
    if f.name.startswith("check_"):
        continue
    r = json.loads(f.read_text())
    if "boundaries" in r:  # the sawtooth and notch measures read them; keep about one in thirty
        b = r["boundaries"]
        r["boundaries"] = b[:: max(1, len(b) // 30)] + b[-2:]
    r["rows"] = r["rows"][:: max(1, len(r["rows"]) // 80)] + r["rows"][-3:]
    (dst / f.name).write_text(json.dumps(r))
    n += 1
print(n)
