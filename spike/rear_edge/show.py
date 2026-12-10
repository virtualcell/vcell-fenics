"""SPIKE: print a run's rows. show.py RUN.json [every]"""

import json
import sys

r = json.load(open(sys.argv[1]))
every = int(sys.argv[2]) if len(sys.argv) > 2 else 1
print(r["case"], "h", r["h"], "dt", r["dt"], "c", round(r["c"], 4), r["outcome"], "t_last", round(r["t_last"], 4), "wall", round(r["wall"]))
print(r["detail"][:300])
cols = ["t", "area", "cx", "max_turn", "worst_turn", "worst_x", "worst_y", "min_seg", "zigzag", "sign_flips_13", "n_concave", "m_max", "m_min"]
print(" ".join(f"{c:>9s}" for c in cols))
rows = r["rows"]
pick = rows[::every] + rows[-4:]
seen = set()
for row in pick:
    if id(row) in seen:
        continue
    seen.add(id(row))
    print(" ".join(f"{row.get(c, float('nan')):9.4g}" for c in cols))
