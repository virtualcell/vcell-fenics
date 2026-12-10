"""SPIKE: summaries for the second round. summ.py DIR"""

import json
import sys
from pathlib import Path

d = Path(sys.argv[1])
for name in ["r2_zs_h10_dt010", "r2_zs_h10_dt005"]:
    f = d / f"{name}.json"
    if not f.exists():
        continue
    r = json.loads(f.read_text())
    print(name, r["outcome"], round(r["t_last"], 4), r["detail"][:150])
    for x in r["rows"]:
        k = round(x["t"] * 100)
        if abs(x["t"] * 100 - k) < 1e-6 and k % 2 == 0 and x["t"] >= 0.38:
            print(f"  t={x['t']:.2f} turn={x['max_turn']:.3f} cfl={x['cfl']:.3f} minseg={x['min_seg']:.4f}")
for name in sys.argv[2:]:
    f = d / f"{name}.json"
    if not f.exists():
        print(name, "missing")
        continue
    r = json.loads(f.read_text())
    rows = r["rows"]
    on1 = next((x["t"] for x in rows if x["max_turn"] > 0.3), None)
    on2 = next((x["t"] for x in rows if x["sign_flips_13"] >= 4), None)
    pick = {round(x["t"], 2): x for x in rows}
    s = " ".join(
        f"t={t}: turn {pick[t]['max_turn']:.2f} flips {pick[t]['sign_flips_13']} cx {pick[t]['cx']:.3f}"
        for t in (1.6, 1.8, 2.0, 2.2, 2.4, 2.6)
        if t in pick
    )
    print(name, r["outcome"], round(r["t_last"], 3), f"onset(turn>0.3) {on1} onset(flips>=4) {on2} |", s)
