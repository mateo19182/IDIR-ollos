"""Halve and double each main setting on 24 pairs not used in rounds 1 and 2.

sensitivity.py SHARD SHARDS
"""
import sys, json, time, inspect, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import numpy as np, torch
import register as R, benchmark as B
torch.cuda.set_per_process_memory_fraction(.22)
S = os.environ['WORK']; sh, ns = int(sys.argv[1]), int(sys.argv[2])
BASE = {k: getattr(R, k) for k in ("MIN_AGREE", "AGREE_PX", "HYPOTHESES", "GLOBAL_STAGES", "LOCAL_STAGES")}
NORM = inspect.getsource(R.normalise); assert "sigma = 40 *" in NORM
def scale_patch(f):
    g = [(a, max(4, int(h * f)), *r) for a, h, *r in BASE["GLOBAL_STAGES"]]
    l = [(a, b, max(4, int(h * f)), *r) for a, b, h, *r in BASE["LOCAL_STAGES"]]
    return dict(GLOBAL_STAGES=g, LOCAL_STAGES=l)
V = {"seed2": dict(seed=2)}
for tag, f in (("half", .5), ("double", 2)):
    V |= {f"contrast_{tag}": dict(sigma=int(40 * f)), f"agree_{tag}": dict(MIN_AGREE=BASE["MIN_AGREE"] * f),
          f"tolerance_{tag}": dict(AGREE_PX=[a * f for a in BASE["AGREE_PX"]]),
          f"patch_{tag}": scale_patch(f), f"smooth_{tag}": dict(alpha=f)}
P = []
for b in ("fire", "fimd", "coph100", "memo"):
    D = f"{S}/data/{b.upper()}"; L = B.LOADERS[b](D); n = [x for x in sorted(L) if not B.used_for_design(b, x)]
    P += [(b, x, L[x]) for x in (n[int(i)] for i in np.linspace(0, len(n) - 1, 6))]
for v, o in V.items():
    for k, x in (BASE | {k: o[k] for k in o if k.isupper()}).items(): setattr(R, k, x)
    exec(NORM.replace("sigma = 40 *", f"sigma = {o.get('sigma', 40)} *"), R.__dict__)
    kw = {k: o[k] for k in ("alpha", "seed", "iterations") if k in o}
    for b, x, load in P[sh::ns]:
        f, fm, m, mm, l = load(); t = time.time()
        try:
            phi = R.register(R.normalise(f, fm, "cuda"), R.normalise(m, mm, "cuda"), **kw)
            p = torch.tensor(l, device="cuda", dtype=torch.float)
            with torch.no_grad(): e = (((phi(p[:, :2] * 2 / (max(f.shape[:2]) - 1) - 1) + 1) * (max(m.shape[:2]) - 1) / 2) - p[:, 2:]).norm(dim=1).tolist()
        except Exception as ex: e = None; print("ERR", v, b, x, repr(ex)[:200], flush=True)
        print(json.dumps([v, b, x, e, round(time.time() - t, 1)]), flush=True)
