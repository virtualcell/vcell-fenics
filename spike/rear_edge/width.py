"""SPIKE: the rear zigzag's extent and node spacing. width.py DIR RUN..."""

import json
import sys
from pathlib import Path

import numpy as np


def turns(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    e1 = p - np.roll(p, 1, axis=0)
    e2 = np.roll(p, -1, axis=0) - p
    t = np.arctan2(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0], (e1 * e2).sum(1))
    if np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]) < 0:
        t = -t
    return t, np.linalg.norm(e2, axis=1)


d = Path(sys.argv[1])
for name in sys.argv[2:]:
    r = json.loads((d / f"{name}.json").read_text())
    for b in r["boundaries"]:
        if not any(abs(b["t"] - x) < 0.051 for x in (2.0, 2.2, 2.4)):
            continue
        p = np.array(b["xy"])
        t, ds = turns(p)
        cx = p[:, 0].mean()
        idx = np.where((p[:, 0] < cx) & (np.abs(p[:, 1]) < 0.6))[0]
        bad = idx[np.abs(t[idx]) > 0.15]
        s = np.sign(t[idx])
        flips = int(np.sum(s[1:] * s[:-1] < 0))
        span = ds[bad].sum() if len(bad) else 0.0
        print(
            f"{name} h {r['h']} t={b['t']:.2f}: rear nodes {len(idx)}, |turn|>0.15 at {len(bad)} nodes over arc "
            f"{span:.3f}; sign flips {flips}; mean ds {ds[idx].mean():.4f}"
        )
