"""Run register.py on the public retinal benchmarks, always with the same settings.

    python benchmark.py fimd --data data/FIMD            # writes benchmarks/fimd.csv and scores it
    python benchmark.py all --score                      # scores the committed CSVs, no data or GPU needed

Names: fire, fimd, coph100, memo, flori21. The README has the download links and folder layouts.
Landmarks are only used to score the result.
"""
import argparse
import csv
import glob
import itertools
import json
import os
import time
from collections import defaultdict

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "benchmarks")
THRESHOLDS = {"fire": [25], "fimd": [25], "coph100": [25], "memo": [25], "flori21": [25, 100]}


def read(path):
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(path)
    return image


def erode(mask, size):
    """Erosion that also eats in from the image border."""
    mask = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    return cv2.erode(mask, np.ones((size, size)))[1:-1, 1:-1]


def whole(image):
    return erode(np.ones(image.shape[:2], np.uint8), 7)


def field_of_view(image, margin):
    """Convex hull of the largest bright region: the round photo without the black surround."""
    grey = cv2.GaussianBlur(image.max(2), (0, 0), 2)
    _, labels, stats, _ = cv2.connectedComponentsWithStats((grey > 25).astype(np.uint8))
    region = (labels == 1 + stats[1:, 4].argmax()).astype(np.uint8)
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros(grey.shape, np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(max(contours, key=cv2.contourArea)), 1)
    return erode(mask, margin)


# Each loader returns {pair: function returning fixed, fixed mask, moving, moving mask, landmarks}.
# Landmarks are rows of (fixed x, fixed y, moving x, moving y) in pixels.


def fire(data):
    def load(file, name):
        mask = (cv2.imread(os.path.join(data, "Masks", "mask.png"), 0) > 0).astype(np.uint8)
        mask = cv2.erode(mask, np.ones((25, 25)))
        fixed, moving = (read(os.path.join(data, "Images", f"{name}_{k}.jpg")) for k in (1, 2))
        return fixed, mask, moving, mask, np.loadtxt(file)

    files = glob.glob(os.path.join(data, "Ground Truth", "*.txt"))
    names = {os.path.basename(f).split("_")[2]: f for f in files}
    return {n: lambda n=n, f=f: load(f, n) for n, f in names.items()}


def fimd(data):
    def load(n):
        folder = os.path.join(data, f"{n}_r_t")
        fixed, moving = (read(os.path.join(folder, f"{n}_{k}.jpg")) for k in "rt")
        landmarks = np.loadtxt(os.path.join(folder, f"control_points_{n}_r_t.txt"))
        return fixed, field_of_view(fixed, 25), moving, field_of_view(moving, 25), landmarks

    names = [os.path.basename(f)[:2] for f in glob.glob(os.path.join(data, "*_r_t"))]
    return {n: lambda n=n: load(n) for n in names}


def coph100(data):
    # COph100's own copy script writes Windows paths, which on Linux end up inside the file name.
    images = {f.replace("\\", "/").split("/")[-1][:-4]: f for f in glob.glob(os.path.join(data, "**", "*.jpg"), recursive=True)}
    eyes = defaultdict(list)
    for f in glob.glob(os.path.join(data, "**", "*.json"), recursive=True):
        eyes[os.path.dirname(f)].append(f)
    name = lambda f: os.path.basename(f)[:-5]

    def load(a, b):
        points = [{s["label"]: s["points"][0] for s in json.load(open(f))["shapes"]} for f in (a, b)]
        fixed, moving = (read(images[name(f)]) for f in (a, b))
        landmarks = np.array([[*points[0][k], *points[1][k]] for k in sorted(set(points[0]) & set(points[1]))])
        return fixed, field_of_view(fixed, 5), moving, field_of_view(moving, 5), landmarks

    pairs = {}
    for files in eyes.values():
        files = sorted(sorted(files), key=lambda f: int(f.split("_S")[-1].split("_")[0]))  # by visit
        for a, b in itertools.combinations(files, 2):
            pairs[f"{name(a)}__{name(b)}"] = lambda a=a, b=b: load(a, b)
    return pairs


def memo(data):
    def load(row):
        fixed = read(os.path.join(data, "svp", row["Pair_OCTA"] + ".png"))
        moving = read(os.path.join(data, "ema", row["Pair_EMA"] + ".png"))
        landmarks = [[float(row[f"{k}_{c}{i}"]) for k in ("OCTA", "EMA") for c in "xy"] for i in range(1, 7)]
        return fixed, whole(fixed), moving, whole(moving), np.array(landmarks)

    with open(os.path.join(data, "gt.csv"), encoding="utf-8-sig") as f:
        return {r["Pair_EMA"]: lambda r=r: load(r) for r in csv.DictReader(f)}


def flori21(data):
    def load(s, i):
        folder = os.path.join(data, f"Subject_{s}")
        fixed = read(os.path.join(folder, "Montage", f"Montage_Subject_{s}.tif"))
        moving = read(os.path.join(folder, "FA", f"Raw_FA_{i}_Subject_{s}.tif"))
        points = os.path.join(folder, "ControlPoints", f"ControlPoints_Montage_FA_{i}_Subject_{s}.txt")
        return fixed, whole(fixed), moving, whole(moving), np.loadtxt(points, delimiter=",")

    files = [os.path.basename(f).split("_") for f in glob.glob(os.path.join(data, "Subject_*", "FA", "Raw_FA_*.tif"))]
    return {f"S{f[4][:-4]}_{f[2]}": lambda s=f[4][:-4], i=f[2]: load(s, i) for f in files}


LOADERS = {f.__name__: f for f in (fire, fimd, coph100, memo, flori21)}


def run_pair(task):
    """Landmark errors of one pair, in pixels of the moving image."""
    import torch

    from register import normalise, register

    bench, data, name = task
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fixed, fixed_mask, moving, moving_mask, landmarks = LOADERS[bench](data)[name]()
    start = time.time()
    phi = register(normalise(fixed, fixed_mask, device), normalise(moving, moving_mask, device))
    p = torch.tensor(landmarks, device=device, dtype=torch.float)
    n, m = max(fixed.shape[:2]), max(moving.shape[:2])
    with torch.no_grad():
        found = (phi(p[:, :2] * 2 / (n - 1) - 1) + 1) * (m - 1) / 2
    return name, (found - p[:, 2:]).norm(dim=1).tolist(), time.time() - start


def used_for_design(bench, name):
    with open(os.path.join(RESULTS, "design_pairs.json")) as f:
        design = json.load(f)
    if bench == "coph100":
        return name[:3] in design["coph100_patients"]
    return design[bench] == "all" or name in design[bench]


def run(bench, data, jobs, out):
    from torch import multiprocessing

    names = sorted(LOADERS[bench](data))
    if not names:
        raise SystemExit(f"No {bench} pairs in {data}; the README has the expected layout.")
    rows = []
    with multiprocessing.get_context("spawn").Pool(jobs) as pool:
        for name, errors, seconds in pool.imap_unordered(run_pair, [(bench, data, n) for n in names]):
            rows.append((name, int(used_for_design(bench, name)), f"{np.mean(errors):.3f}", " ".join(f"{e:.3f}" for e in errors)))
            print(f"[{len(rows)}/{len(names)}] {name}: {np.mean(errors):.2f} px ({seconds:.0f}s)", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([("pair", "used_for_design", "mean_px", "landmark_errors_px"), *sorted(rows)])


def success(errors, limit):
    """Mean over 1, 2, ..., limit px of the share of pairs whose mean landmark error is within it."""
    return np.mean([np.mean([np.mean(e) <= t for e in errors]) for t in range(1, limit + 1)])


def success_per_landmark(errors, limit):
    """SuperRetina's formula, used by COph100: success is counted per landmark, then averaged per pair."""
    return np.mean([[np.mean(np.array(e) < t) for t in range(1, limit + 1)] for e in errors])


def score(bench, path):
    with open(path) as f:
        rows = [(r["pair"], r["used_for_design"] == "1", [float(e) for e in r["landmark_errors_px"].split()]) for r in csv.DictReader(f)]
    groups = {"all": rows, "not used for design": [r for r in rows if not r[1]]}
    print(f"\n{bench}")
    for label, group in groups.items():
        if not group:
            continue
        errors = [r[2] for r in group]
        means = np.array([np.mean(e) for e in errors])
        parts = [f"@{t} {success(errors, t):.3f} (per landmark {success_per_landmark(errors, t):.3f})" for t in THRESHOLDS[bench]]
        print(f"  {label:20s} n={len(group):3d}  {'  '.join(parts)}  mean {means.mean():.2f} px  median {np.median(means):.2f} px")
    if bench == "memo":
        # The paper tests on the odd pairs: their error before registration is the 88.48 px of its Table 4.
        for label, odd in (("official test (odd)", 1), ("other half (even)", 0)):
            half = [np.array(r[2]) for r in rows if int(r[0][3:]) % 2 == odd]
            rmse = np.array([np.sqrt((e**2).mean()) for e in half])
            print(f"  {label:20s} n={len(half):3d}  RMSE<10 {(rmse < 10).mean():.1%}  "
                  f"max<10 {np.mean([e.max() < 10 for e in half]):.1%}  mean RMSE {rmse.mean():.2f} px")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("benchmark", choices=[*LOADERS, "all"])
    p.add_argument("--data", help="folder of the dataset (default data/<BENCHMARK>)")
    p.add_argument("--jobs", type=int, default=1, help="pairs registered at the same time, about 2.5 GB of GPU memory each")
    p.add_argument("--out", help="CSV to write or score (default benchmarks/<benchmark>.csv)")
    p.add_argument("--score", action="store_true", help="only score an existing CSV")
    args = p.parse_args()
    if args.benchmark == "all" and (args.data or args.out):
        p.error("--data and --out need a single benchmark")

    for bench in LOADERS if args.benchmark == "all" else [args.benchmark]:
        out = args.out or os.path.join(RESULTS, f"{bench}.csv")
        if not args.score:
            run(bench, args.data or os.path.join(HERE, "data", bench.upper()), args.jobs, out)
        score(bench, out)


if __name__ == "__main__":
    main()
