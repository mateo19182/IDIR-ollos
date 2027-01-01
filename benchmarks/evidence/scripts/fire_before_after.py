"""Draws figures/fire_before_after.png from the saved errors. The thesis run has no result for S71."""
import csv, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
read = lambda *p: list(csv.DictReader(open(os.path.join(HERE, "..", *p))))
now = {r["pair"]: np.mean([float(e) for e in r["landmark_errors_px"].split()]) for r in read("..", "fire.csv")}
old = read("thesis_fire.csv")
T = np.arange(0, 25.1, .1)
fig, ax = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
for a, c, t in zip(ax, "SPA", ["S: high overlap (71)", "P: low overlap (49)", "A: anatomical change (14)"]):
    k = [r for r in old if r["pair"][0] == c]
    for e, color, label in [([now[r["pair"]] for r in k], "#1a7f5a", "now"), ([float(r["thesis_px"]) for r in k if r["thesis_px"]], "#c8553d", "thesis"),
                            ([float(r["unregistered_px"]) for r in k], "#999", "no registration")]:
        a.plot(T, [100 * (np.array(e) <= x).mean() for x in T], color=color, label=label, lw=2)
    a.set_title(t, fontsize=10); a.set_xlabel("mean landmark error threshold (px)"); a.spines[["top", "right"]].set_visible(False)
ax[0].set_ylabel("pairs registered (%)"); ax[0].set_ylim(0, 102); ax[1].legend(frameon=False, loc="center right")
plt.tight_layout(); plt.savefig(os.path.join(HERE, "..", "..", "..", "figures", "fire_before_after.png"), dpi=130)
