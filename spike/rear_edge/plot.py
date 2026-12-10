"""SPIKE: overlay a run's boundaries. plot.py OUT.png RUN.json [RUN.json ...] (each run in its own panel)."""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out, runs = sys.argv[1], sys.argv[2:]
fig, axes = plt.subplots(1, len(runs), figsize=(5 * len(runs), 4.5), squeeze=False)
for ax, path in zip(axes[0], runs, strict=True):
    r = json.load(open(path))
    bs = r["boundaries"]
    picks = bs[:: max(1, len(bs) // 8)] + [bs[-1]]
    cmap = plt.get_cmap("viridis")
    for j, b in enumerate(picks):
        xy = np.asarray(b["xy"])
        xy = np.vstack([xy, xy[:1]])
        ax.plot(xy[:, 0], xy[:, 1], "-", lw=0.8, color=cmap(j / max(1, len(picks) - 1)), label=f"t={b['t']:.3g}")
        if j == len(picks) - 1:
            ax.plot(xy[:, 0], xy[:, 1], ".", ms=2, color="k")
    ax.set_aspect("equal")
    ax.set_title(f"{r['case']} h={r['h']} dt={r['dt']} {r['outcome']} t={r['t_last']:.3g}", fontsize=8)
    ax.legend(fontsize=6, loc="upper left")
fig.tight_layout()
fig.savefig(out, dpi=130)
print(out)
