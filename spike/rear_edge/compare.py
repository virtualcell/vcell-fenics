"""SPIKE: large-scale motion and rear shape of runs side by side. compare.py DIR TIMES RUN...

TIMES is comma-separated. From the saved boundaries (every N strides): the polygon's area and centroid; from the rows:
the largest turning angle, the sign flips in 13 nodes and the cell-wide maximum of m.
"""

import json
import sys
from pathlib import Path

import numpy as np


def poly(p: np.ndarray) -> tuple[float, float, float]:
    c = p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]
    a = 0.5 * c.sum()
    gx = ((p[:, 0] + np.roll(p[:, 0], -1)) * c).sum() / (6 * a)
    gy = ((p[:, 1] + np.roll(p[:, 1], -1)) * c).sum() / (6 * a)
    return abs(a), gx, gy


d = Path(sys.argv[1])
times = [float(x) for x in sys.argv[2].split(",")]
for name in sys.argv[3:]:
    r = json.loads((d / f"{name}.json").read_text())
    rows = {round(x["t"], 4): x for x in r["rows"]}
    onset = next((x["t"] for x in r["rows"] if x["max_turn"] > 0.3), None)
    flips4 = next((x["t"] for x in r["rows"] if x["sign_flips_13"] >= 4), None)
    print(f"{name}: {r['outcome']} t_last {r['t_last']:.3f}; onset(turn>0.3) {onset}; flips>=4 {flips4}")
    for t in times:
        b = next((b for b in r["boundaries"] if abs(b["t"] - t) < 1e-6), None)
        row = rows.get(round(t, 4))
        if b is None or row is None:
            continue
        a, gx, gy = poly(np.array(b["xy"]))
        print(
            f"   t={t:.2f}: area {a:.4f} centroid ({gx:.4f}, {gy:.4f}) max m {row.get('m_max', float('nan')):.3f} "
            f"turn {row['max_turn']:.3f} flips {row['sign_flips_13']}"
        )
