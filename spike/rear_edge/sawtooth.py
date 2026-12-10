"""SPIKE: the odd-even (sawtooth) amplitude at the rear, from the saved boundaries. sawtooth.py DIR THRESH RUN...

At each rear node, the normal offset from the chord of its neighbours, a_i = (p_i - (p_{i-1} + p_{i+1})/2) . n_i; a
smooth curve gives a_i ~ kappa ds^2 / 2 of one sign, which cancels in the alternating sum, while a sawtooth of
amplitude A gives |a_i| ~ 2A of alternating sign. The sawtooth amplitude is |sum (-1)^i a_i| / (2 N) over the rear's
nodes (|y| < 0.6 behind the centroid). Onset: the first saved time it exceeds THRESH (length units).
"""

import json
import sys
from pathlib import Path

import numpy as np

d, thresh = Path(sys.argv[1]), float(sys.argv[2])
for name in sys.argv[3:]:
    r = json.loads((d / f"{name}.json").read_text())
    series = []
    for b in r["boundaries"]:
        p = np.array(b["xy"])
        prev, nxt = np.roll(p, 1, axis=0), np.roll(p, -1, axis=0)
        chord = nxt - prev
        n = np.column_stack([chord[:, 1], -chord[:, 0]])
        n /= np.linalg.norm(n, axis=1)[:, None]
        c = p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]
        if c.sum() < 0:
            n = -n
        a = ((p - 0.5 * (prev + nxt)) * n).sum(axis=1)
        cx = p[:, 0].mean()
        idx = np.where((p[:, 0] < cx) & (np.abs(p[:, 1]) < 0.6))[0]
        idx = idx[np.argsort(np.arctan2(p[idx, 1], p[idx, 0] - cx) % (2 * np.pi))]
        sgn = (-1.0) ** np.arange(len(idx))
        amp = abs((sgn * a[idx]).sum()) / (2 * len(idx))
        series.append((b["t"], amp))
    onset = next((t for t, A in series if A > thresh), None)
    tail = " ".join(f"{t:.1f}:{A:.4f}" for t, A in series if abs(t * 10 - round(t * 10)) < 1e-6 and t >= 1.2)
    print(f"{name} (h {r['h']}): sawtooth amplitude > {thresh} first at t = {onset} | {tail}")
