"""SPIKE: ZS's rear notch measured over a fixed arc length, independent of the node spacing.
notch.py DIR TIMES RUN...

At each saved time: the tip is the rear node of most negative turning angle near the axis; the points at arc length
L = 0.05, 0.1 and 0.2 either side of it (interpolated along the polygon) give the notch's opening angle at that scale
(the angle at the tip between the two chords) and its depth (the tip's distance behind the chord joining the L = 0.2
points). A continuum corner of finite angle shows an opening angle that converges in h at each L; a cusp shows it
falling toward 0 as L shrinks and as h shrinks.
"""

import json
import sys
from pathlib import Path

import numpy as np


def turns(p: np.ndarray) -> np.ndarray:
    e1 = p - np.roll(p, 1, axis=0)
    e2 = np.roll(p, -1, axis=0) - p
    t = np.arctan2(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0], (e1 * e2).sum(1))
    if np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]) < 0:
        t = -t
    return t


def at_arc(p: np.ndarray, k: int, length: float, direction: int) -> np.ndarray:
    n = len(p)
    left, i, pos = length, k, p[k]
    while True:
        j = (i + direction) % n
        seg = np.linalg.norm(p[j] - p[i])
        if seg >= left:
            return p[i] + (p[j] - p[i]) * (left / seg)
        left -= seg
        i = j


d = Path(sys.argv[1])
times = [float(x) for x in sys.argv[2].split(",")]
for name in sys.argv[3:]:
    r = json.loads((d / f"{name}.json").read_text())
    for t in times:
        b = next((b for b in r["boundaries"] if abs(b["t"] - t) < 1e-6), None)
        if b is None:
            continue
        p = np.array(b["xy"])
        tr = turns(p)
        cx = p[:, 0].mean()
        cand = np.where((p[:, 0] < cx) & (np.abs(p[:, 1]) < 0.3))[0]
        k = int(cand[np.argmin(tr[cand])])
        parts = []
        for L in (0.05, 0.1, 0.2):
            a, c = at_arc(p, k, L, +1), at_arc(p, k, L, -1)
            u, w = a - p[k], c - p[k]
            ang = np.degrees(np.arccos(np.clip((u @ w) / (np.linalg.norm(u) * np.linalg.norm(w)), -1, 1)))
            parts.append(f"L={L}: {ang:5.1f} deg")
        a, c = at_arc(p, k, 0.2, +1), at_arc(p, k, 0.2, -1)
        chord = c - a
        depth = abs(np.cross(chord, p[k] - a)) / np.linalg.norm(chord)
        print(f"{name} h={r['h']} dt={r['dt']} t={t:.3f}: tip turn {tr[k]:.2f}; opening " + ", ".join(parts) + f"; depth {depth:.4f}")
