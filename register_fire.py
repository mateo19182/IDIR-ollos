"""Register FIRE retinal pairs: local patch votes, a robust quadratic map and an implicit network.

phi(x) = q(x) + u(x). Every patch of the fixed image votes for its own displacement.
q is a robust quadratic fit to the votes; the network u fits what q leaves over, with a
folding penalty. Landmarks are used only to score the result.

    python register_fire.py --data data/FIRE --categories SPA --out out/register_fire.csv
"""
import argparse
import csv
import glob
import itertools
import os
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from networks.networks import MLP

FULL = 2912  # FIRE image side, the unit of every reported error
RES = 1024  # working resolution
SEARCH_RES = 256
ANGLES = np.arange(-40, 40.1, 5)
SCALES = [0.8, 0.87, 0.94, 1, 1.07, 1.15, 1.25]  # eyes grow and cameras zoom between visits
HYPOTHESES = 24  # search peaks refined at half resolution
FINALISTS = 6  # and at full resolution
RIM = 25  # working pixels ignored while choosing the position: the bright rim belongs to the camera
# (scale, patch half-size, search radius, grid step, first and last inlier distance, quadratic)
GLOBAL_STAGES = [
    (0.5, 24, 44, 20, 0.04, 0.02, False),
    (0.5, 20, 28, 16, 0.03, 0.012, True),
    (0.5, 20, 16, 16, 0.02, 0.008, True),
    (1, 28, 14, 28, 0.012, 0.005, True),
    (1, 28, 8, 28, 0.008, 0.003, True),
]
LOCAL_STAGES = [(2, 8), (1, 4)]  # (blur sigma, search radius) for each network round


def blur(x, sigma):
    r = int(3 * sigma + 1)
    k = torch.exp(-(torch.arange(-r, r + 1, device=x.device).float() ** 2) / (2 * sigma**2))
    k = k / k.sum()
    x = F.conv2d(x, k[None, None, None], padding=(0, r))
    return F.conv2d(x, k[None, None, :, None], padding=(r, 0))


def masked_blur(x, mask, sigma):
    return blur(x * mask, sigma) / (blur(mask, sigma) + 1e-4) * mask


def load_mask(path, device):
    mask = (cv2.imread(path, 0) > 0).astype(np.uint8)
    mask = cv2.erode(mask, np.ones((25, 25)))
    mask = cv2.resize(mask, (RES, RES), interpolation=cv2.INTER_NEAREST)
    return torch.tensor(mask, device=device, dtype=torch.float)[None, None]


def load_image(path, mask):
    """Green channel with local mean and contrast removed.

    Illumination is fixed to the camera, not the retina: left in, it rewards not moving.
    """
    image = cv2.resize(cv2.imread(path), (RES, RES), interpolation=cv2.INTER_AREA)
    x = torch.tensor(image[..., 1].astype(np.float32), device=mask.device)[None, None]
    x = (x - masked_blur(x, mask, 40)) * mask
    return x / (masked_blur(x * x, mask, 40).sqrt() + 1)


def sample(image, points):
    """Bilinear lookup at (x, y) points in [-1, 1]; keeps the shape of points."""
    out = F.grid_sample(image, points.reshape(1, 1, -1, 2), align_corners=True)
    return out[0, :, 0].T.reshape(*points.shape[:-1], -1)


def grid_points(n, device):
    line = torch.linspace(-1, 1, n, device=device)
    return torch.stack(torch.meshgrid(line, line, indexing="xy"), -1)


def weighted_ncc(a, b, w):
    w = w / w.sum()
    a = a - (w * a).sum()
    b = b - (w * b).sum()
    return (w * a * b).sum() / ((w * a * a).sum() * (w * b * b).sum() + 1e-9).sqrt()


def basis(x):
    """Quadratic monomials 1, x, y, x^2, y^2, xy."""
    a, b = x[..., :1], x[..., 1:]
    return torch.cat([torch.ones_like(a), x, a * a, b * b, a * b], -1)


def global_search(fixed, moving, fixed_mask, moving_mask, min_overlap=0.2):
    """The best few (rotation, translation) by masked NCC over every shift (FFT)."""
    r, n, device = SEARCH_RES, 2 * SEARCH_RES, fixed.device
    small = lambda x: F.interpolate(x, (r, r), mode="area")
    fft = lambda x: torch.fft.rfft2(x, s=(n, n))
    ifft = lambda x: torch.fft.irfft2(x, s=(n, n))[0, 0]

    wf, wm0 = ((small(z) > 0.99).float() for z in (fixed_mask, moving_mask))
    f = small(masked_blur(fixed, fixed_mask, 4)) * wf
    m = small(masked_blur(moving, moving_mask, 4))
    F1, F2, W = fft(f).conj(), fft(f * f).conj(), fft(wf).conj()

    scores, rotations = [], []
    for angle, scale in itertools.product(np.deg2rad(ANGLES), SCALES):
        c, s = scale * np.cos(angle), scale * np.sin(angle)
        R = torch.tensor([[c, -s], [s, c]], dtype=torch.float, device=device)
        grid = F.affine_grid(F.pad(R, (0, 1))[None], (1, 1, r, r), align_corners=True)
        wm = (F.grid_sample(wm0, grid, align_corners=True) > 0.99).float()
        mr = F.grid_sample(m, grid, align_corners=True) * wm
        M1, M2, V = fft(mr), fft(mr * mr), fft(wm)

        count = ifft(W * V).clamp(min=1)
        sf, sm = ifft(F1 * V), ifft(W * M1)
        cov = ifft(F1 * M1) - sf * sm / count
        var_f = (ifft(F2 * V) - sf**2 / count).clamp(min=1e-3)
        var_m = (ifft(W * M2) - sm**2 / count).clamp(min=1e-3)
        ncc = cov / (var_f * var_m).sqrt()
        ncc[count < min_overlap * wf.sum()] = -2

        scores.append(ncc * (count / wf.sum()).clamp(max=1) ** 0.5)  # mild preference for overlap
        rotations.append(R)

    scores, found = torch.stack(scores), []
    offsets = torch.arange(n, device=device)
    for _ in range(HYPOTHESES):
        k, y, x = (int(v) for v in np.unravel_index(scores.argmax().item(), scores.shape))
        shift = [(d if d < r else d - n) * 2 / (r - 1) for d in (x, y)]
        found.append((rotations[k], rotations[k] @ torch.tensor(shift, device=device)))
        near = lambda c: ((offsets - c + r) % n - r).abs() <= 12
        scores[:, near(y)[:, None] & near(x)[None]] = -2
    return found


def patch_votes(fixed, moving, fixed_mask, moving_mask, warp, half, radius, step):
    """Where each fixed patch best matches the moving image already warped by warp.

    Returns patch centres, matched moving positions and weights from the match NCC.
    """
    n, device = fixed.shape[-1], fixed.device
    y = warp(grid_points(n, device))[None]
    valid = (F.grid_sample(moving_mask, y, align_corners=True) > 0.99).float()
    warped = F.grid_sample(moving, y, align_corners=True) * valid
    line = torch.arange(step // 2, n, step, device=device)
    cy, cx = (c.flatten() for c in torch.meshgrid(line, line, indexing="ij"))
    keep = (fixed_mask * valid)[0, 0][cy, cx] > 0
    cy, cx = cy[keep], cx[keep]

    pad, size, side = half + radius, 2 * half + 1, 2 * radius + 1

    def crop(image, reach):
        o = torch.arange(-reach, reach + 1, device=device) + pad
        return F.pad(image, (pad,) * 4)[0, 0][(cy[:, None] + o)[:, :, None], (cx[:, None] + o)[:, None]]

    window, patch = crop(warped, pad), crop(fixed * fixed_mask, half)
    patch = patch - patch.mean((1, 2), keepdim=True)
    patch = patch / (patch.norm(dim=(1, 2), keepdim=True) + 1e-3)
    full = (window.shape[-1],) * 2
    cov = torch.fft.irfft2(torch.fft.rfft2(window) * torch.fft.rfft2(patch, s=full).conj(), s=full)[:, :side, :side]
    box = lambda z: F.avg_pool2d(z[:, None], size, 1)[:, 0] * size**2
    ncc = cov / (box(window**2) - box(window) ** 2 / size**2).clamp(min=1e-2).sqrt()

    value, index = ncc.flatten(1).max(1)
    iy, ix = index // side, index % side
    padded, every = F.pad(ncc, (1,) * 4, value=-1), torch.arange(len(ix), device=device)
    at = lambda dy, dx: padded[every, iy + 1 + dy, ix + 1 + dx]
    peak = lambda lo, mid, hi: ((lo - hi) / (2 * (lo - 2 * mid + hi) - 1e-6)).clamp(-0.5, 0.5)  # subpixel
    dx = ix - radius + peak(at(0, -1), at(0, 0), at(0, 1))
    dy = iy - radius + peak(at(-1, 0), at(0, 0), at(1, 0))
    centres = torch.stack([cx, cy], -1) * 2 / (n - 1) - 1
    matched = warp(centres + torch.stack([dx, dy], -1) * 2 / (n - 1))
    return centres, matched, (value - 0.25).clamp(min=0) ** 2


def robust_fit(x, y, w, first, last, quadratic):
    """RANSAC affine, then reweighted least squares with a shrinking inlier distance."""
    B = basis(x)
    picks = torch.multinomial(w.expand(600, -1) + 1e-9, 3)
    X = B[:, :3][picks]
    ok = torch.linalg.det(X).abs() > 0.02
    if not ok.any():
        return None
    models = torch.linalg.solve(X[ok], y[picks][ok])
    distance = (B[:, :3] @ models - y).norm(dim=-1)
    best = ((distance < first) * w).sum(1).argmax()
    distance = distance[best]
    A = B if quadratic else B[:, :3]
    ridge = torch.diag(torch.tensor([1e-6] * 3 + [1e-5] * 3, device=x.device)[: A.shape[1]])
    for scale in np.geomspace(first, last, 8):
        q = w / (1 + (distance / scale) ** 2) ** 2
        C = torch.linalg.solve(A.T @ (q[:, None] * A) + ridge * q.sum(), A.T @ (q[:, None] * y))
        distance = (A @ C - y).norm(dim=-1)
    return F.pad(C, (0, 0, 0, 6 - len(C)))


def trim(mask, r):
    padded = F.pad(1 - mask, (1,) * 4, value=1)
    return 1 - F.max_pool2d(padded, 2 * r + 1, 1, r)[..., 1:-1, 1:-1]


def refine(C, images, small, stages):
    """Alternate patch votes and robust fits. Returns the map and its weighted share of agreeing patches."""
    agreement = 0
    for scale, half, radius, step, first, last, quadratic in stages:
        layers = small if scale < 1 else images
        x, y, w = patch_votes(*layers, lambda p: basis(p) @ C, half, radius, step)
        fit = robust_fit(x, y, w, first, last, quadratic) if (w > 0).sum() >= 12 else None
        if fit is None:
            break
        C = fit
        agree = (basis(x) @ C - y).norm(dim=-1) < 0.01
        agreement = (w.sqrt() * agree).sum() / layers[2][..., step // 2 :: step, step // 2 :: step].sum()
    return C, float(agreement)


def layers(fixed, moving, fixed_mask, moving_mask):
    images = (masked_blur(fixed, fixed_mask, 2), masked_blur(moving, moving_mask, 2), fixed_mask, moving_mask)
    small = [F.interpolate(z, scale_factor=0.5, mode="area") for z in images]
    small[2:] = [(z > 0.99).float() for z in small[2:]]
    return images, small


def global_map(fixed, moving, fixed_mask, moving_mask):
    """6x2 quadratic coefficients: refine the search peaks, keep the one most patches agree with."""
    fm, mm = trim(fixed_mask, RIM), trim(moving_mask, RIM)
    images, small = layers(fixed, moving, fm, mm)
    inside = fm[0, 0].nonzero().flip(-1).float() / (RES - 1) * 2 - 1
    x = inside[torch.randint(len(inside), (20000,), device=fixed.device)]

    def score(C, agreement):
        y = basis(x) @ C
        overlap = (sample(mm, y)[:, 0] > 0.99).float() + 1e-6
        if overlap.mean() < 0.15:
            return -2
        return agreement * weighted_ncc(sample(images[0], x)[:, 0], sample(images[1], y)[:, 0], overlap).item()

    maps = [torch.cat([t[None], R.T, torch.zeros(3, 2, device=fixed.device)])
            for R, t in global_search(fixed * fm, moving * mm, fm, mm)]
    for keep, stages in ((FINALISTS, GLOBAL_STAGES[:3]), (1, GLOBAL_STAGES[3:])):
        found = [refine(C, images, small, stages) for C in maps]
        maps = [C for C, a in sorted(found, key=lambda f: -score(*f))[:keep]]
    return refine(maps[0], *layers(fixed, moving, fixed_mask, moving_mask), GLOBAL_STAGES[3:])[0]


def jacobian(x, u):
    """du/dx, shape (N, 2, 2)."""
    return torch.stack([torch.autograd.grad(u[:, i].sum(), x, create_graph=True)[0] for i in range(2)], 1)


def register(fixed, moving, fixed_mask, moving_mask, local=True, iterations=300, alpha=5.0, seed=1):
    """phi, mapping fixed points to moving points in [-1, 1]. Sees only the images and their masks."""
    torch.manual_seed(seed)
    C = global_map(fixed, moving, fixed_mask, moving_mask)
    if not local:
        return lambda x: basis(x) @ C
    net = MLP([2, 256, 256, 256, 2]).to(fixed.device)
    torch.nn.init.zeros_(net.layers[-1].weight)
    torch.nn.init.zeros_(net.layers[-1].bias)
    phi = lambda x: basis(x) @ C + net(x)
    inside = fixed_mask[0, 0].nonzero().flip(-1).float() / (RES - 1) * 2 - 1

    for sigma, radius in LOCAL_STAGES:
        with torch.no_grad():
            coarse = net(grid_points(129, fixed.device)).permute(2, 0, 1)[None]
            warp = lambda x: basis(x) @ C + sample(coarse, x)
            f, m = masked_blur(fixed, fixed_mask, sigma), masked_blur(moving, moving_mask, sigma)
            centres, matched, w = patch_votes(f, m, fixed_mask, moving_mask, warp, 20, radius, 12)
            keep = w > 0
            centres, target, w = centres[keep], (matched - basis(centres) @ C)[keep], w[keep] / w[keep].mean()
        optimizer = torch.optim.Adam(net.parameters(), lr=2e-4)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, iterations)
        for _ in range(iterations):
            x = inside[torch.randint(len(inside), (4000,), device=fixed.device)].requires_grad_(True)
            J = jacobian(x, net(x))
            det = torch.det(J + torch.eye(2, device=x.device))
            smooth = (0.5 * (J**2).sum((1, 2)) + (det - 1) ** 2).mean()
            r2 = ((net(centres) - target) * (RES - 1) / 2).pow(2).sum(-1)
            loss = (w * r2 / (r2 + 4)).mean() + alpha * smooth  # bounded, so bad votes stop pulling
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
    return phi


def landmark_error(phi, landmarks, device):
    """Mean distance in full-resolution pixels between phi(fixed) and moving landmarks."""
    p = torch.tensor(landmarks, device=device, dtype=torch.float) / ((FULL - 1) / 2) - 1
    with torch.no_grad():
        return ((phi(p[:, :2]) - p[:, 2:]) * (FULL - 1) / 2).norm(dim=1).mean().item()


def fire_auc(errors):
    """Area under the FIRE success curve, integrated over thresholds from 0 to 25 px."""
    return np.clip(1 - np.asarray(errors) / 25, 0, None).mean()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/FIRE")
    p.add_argument("--categories", default="SPA")
    p.add_argument("--no-network", action="store_true", help="stop at the quadratic map")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--stride", type=int, default=1, help="use every n-th pair")
    p.add_argument("--out", default="out/register_fire.csv")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    mask = load_mask(os.path.join(args.data, "Masks", "mask.png"), device)
    files = sorted(glob.glob(os.path.join(args.data, "Ground Truth", "*.txt")))
    names = [os.path.basename(f).split("_")[2] for f in files]
    pairs = [(n, f) for n, f in zip(names, files) if n[0] in args.categories][:: args.stride]

    rows = []
    for name, file in pairs:
        landmarks = np.loadtxt(file)
        fixed, moving = [load_image(os.path.join(args.data, "Images", f"{name}_{k}.jpg"), mask) for k in (1, 2)]
        start = time.time()
        phi = register(fixed, moving, mask, mask, not args.no_network, seed=args.seed)
        before = np.linalg.norm(landmarks[:, :2] - landmarks[:, 2:], axis=1).mean()
        after = landmark_error(phi, landmarks, device)
        rows.append((name, before, after))
        print(f"{name}: {before:.1f} -> {after:.1f} px ({time.time() - start:.0f}s)", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        csv.writer(f).writerows([("pair", "before_px", "after_px"), *rows])
    for c in args.categories:
        before, after = np.array([r[1:] for r in rows if r[0][0] == c]).reshape(-1, 2).T
        if len(after):
            print(f"{c} (n={len(after)}): median {np.median(before):.1f} -> {np.median(after):.1f} px, "
                  f"AUC@25 {fire_auc(before):.3f} -> {fire_auc(after):.3f}")


if __name__ == "__main__":
    main()
