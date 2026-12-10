"""SPIKE: the first time each run's largest turning angle passes a threshold. onset.py DIR THRESHOLD RUN..."""

import json
import sys
from pathlib import Path

d, thr = Path(sys.argv[1]), float(sys.argv[2])
for name in sys.argv[3:]:
    r = json.loads((d / f"{name}.json").read_text())
    on = next((x["t"] for x in r["rows"] if x["max_turn"] > thr), None)
    print(f"{name}: h {r['h']} dt {r['dt']} first turn > {thr} at t = {on}")
