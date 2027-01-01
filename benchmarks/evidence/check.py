"""Recomputes the numbers of the READMEs that come from these files. No GPU or images needed."""
import csv
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from benchmark import LOADERS, success, success_per_landmark, used_for_design


def read(name):
    with open(os.path.join(HERE, name)) as f:
        return list(csv.DictReader(f))


errors = lambda row: [float(e) for e in row["landmark_errors_px"].split()]
linear = lambda group: np.mean([max(0, 1 - np.mean(e) / 25) for e in group])
auc = lambda bench, group: (success_per_landmark if bench == "coph100" else success)(group, 25)
ours = {(b, r["pair"]): errors(r) for b in LOADERS for r in read(f"../{b}.csv")}

print("Quadratic map only, all pairs")
groups = defaultdict(list)
for r in read("quadratic_only.csv"):
    groups[r["benchmark"]].append(errors(r))
for b, g in groups.items():
    print(f"  {b:8s} n={len(g):3d}  {auc(b, g):.3f}")

print("Round 1, pairs not used for tuning (all of FLoRI21); in brackets, the integrated AUC")
groups = defaultdict(list)
for r in read("round1.csv"):
    if r["benchmark"] == "flori21" or not used_for_design(r["benchmark"], r["pair"]):
        groups[r["benchmark"], r["residual_model"]].append(errors(r))
for (b, m), g in groups.items():
    print(f"  {b:8s} {m:10s} n={len(g):3d}  {auc(b, g):.3f} ({linear(g):.3f})")

print("Round 1 grid, integrated AUC on tuning pairs")
groups = defaultdict(lambda: defaultdict(list))
for r in read("grid.csv"):
    groups[r["residual_model"], r["size"], r["smoothness"], r["learning_rate"]][r["benchmark"]].append(errors(r))
for k, g in groups.items():
    print(f"  {k[0]:10s} size {k[1]:>3s}  smoothness {k[2]:>5s}  learning rate {k[3]:>6s}  FIRE {linear(g['fire']):.3f}  COph100 {linear(g['coph100']):.3f}")

print("Sensitivity")
groups = defaultdict(dict)
for r in read("sensitivity.csv"):
    groups[r["change"]][r["benchmark"], r["pair"]] = errors(r)
pairs = groups["seed2"]
print(f"  {'unchanged':17s} n={len(pairs)}  {success([ours[k] for k in pairs], 25):.3f}")
for change, g in groups.items():
    assert g.keys() == pairs.keys()
    print(f"  {change:17s} n={len(g)}  {success(list(g.values()), 25):.3f}")

print("Other methods on FIRE, each with its own formula")
rrn = {r["pair"]: float(r["mean_px"]) for r in read("retinaregnet_fire.csv")}
gpo = {r["pair"]: (float(r["mean_px"]), float(r["auc_25"])) for r in read("gpo_fire.csv")}
for label, keep in (("all", lambda p: True), ("not used for tuning", lambda p: not used_for_design("fire", p))):
    k = [p for p in rrn if keep(p)]
    print(f"  RetinaRegNet {label:20s} n={len(k):3d}  {success([rrn[p] for p in k], 25):.3f}  mean {np.mean([rrn[p] for p in k]):.2f} px")
    k = [p for p in gpo if keep(p)]
    print(f"  GPO          {label:20s} n={len(k):3d}  {np.mean([gpo[p][1] for p in k]):.3f}  mean {np.mean([gpo[p][0] for p in k]):.2f} px")
