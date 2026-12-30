"""Register FIRE retinal pairs with an implicit network that refines a global transform.

phi(x) = A x + t + u(x):  A, t come from an exhaustive masked-NCC search, then are
refined together with the network u. Landmarks are used only to score the result.

    python register_fire.py --data data/FIRE --categories SPA --out out/register_fire.csv
"""
import argparse
import csv
import glob
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from networks.networks import MLP, Siren

FULL = 2912  # FIRE image side, the unit of every reported error
RES = 1024  # working resolution
SEARCH_RES = 256
BLUR_LEVELS = [16, 8, 4, 2, 1]  # sigma in working pixels, coarse to fine
GLOBAL_LEVELS = 3  # levels that fit only A and t; freeing u earlier makes low-overlap pairs drift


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


def sample(image, points, **kwargs):
    """Bilinear lookup at (x, y) points in [-1, 1]."""
    return F.grid_sample(image, points[None, None], align_corners=True, **kwargs)[0, 0, 0]


def weighted_ncc(a, b, w):
    w = w / w.sum()
    a = a - (w * a).sum()
    b = b - (w * b).sum()
    return (w * a * b).sum() / ((w * a * a).sum() * (w * b * b).sum() + 1e-9).sqrt()


def global_search(fixed, moving, mask, min_overlap=0.2):
    """Best rotation and translation by masked NCC over every shift (FFT)."""
    r, n, device = SEARCH_RES, 2 * SEARCH_RES, mask.device
    small = lambda x: F.interpolate(x, (r, r), mode="area")
    fft = lambda x: torch.fft.rfft2(x, s=(n, n))
    ifft = lambda x: torch.fft.irfft2(x, s=(n, n))[0, 0]

    wf = (small(mask) > 0.99).float()
    f = small(masked_blur(fixed, mask, 4)) * wf
    m = small(masked_blur(moving, mask, 4))
    F1, F2, W = fft(f).conj(), fft(f * f).conj(), fft(wf).conj()

    best = (-2, None, None)
    for angle in np.deg2rad(np.arange(-20, 20.1, 2.5)):
        c, s = np.cos(angle), np.sin(angle)
        R = torch.tensor([[c, -s], [s, c]], dtype=torch.float, device=device)
        grid = F.affine_grid(F.pad(R, (0, 1))[None], (1, 1, r, r), align_corners=True)
        wm = (F.grid_sample(wf, grid, align_corners=True) > 0.99).float()
        mr = F.grid_sample(m, grid, align_corners=True) * wm
        M1, M2, V = fft(mr), fft(mr * mr), fft(wm)

        count = ifft(W * V).clamp(min=1)
        sf, sm = ifft(F1 * V), ifft(W * M1)
        cov = ifft(F1 * M1) - sf * sm / count
        var_f = (ifft(F2 * V) - sf**2 / count).clamp(min=1e-3)
        var_m = (ifft(W * M2) - sm**2 / count).clamp(min=1e-3)
        ncc = cov / (var_f * var_m).sqrt()
        ncc[count < min_overlap * wf.sum()] = -2

        value = ncc.max().item()
        if value > best[0]:
            dy, dx = divmod(ncc.argmax().item(), n)
            shift = [(d if d < r else d - n) * 2 / (r - 1) for d in (dx, dy)]
            best = (value, R, R @ torch.tensor(shift, device=device))
    return best[1], best[2]


class Deformation(torch.nn.Module):
    """phi(x) = A x + t + u(x) on (x, y) in [-1, 1], with u = 0 at the start."""

    def __init__(self, A, t, network="MLP"):
        super().__init__()
        layers = [2, 256, 256, 256, 2]
        self.net = Siren(layers, True, 32) if network == "SIREN" else MLP(layers)
        torch.nn.init.zeros_(self.net.layers[-1].weight)
        torch.nn.init.zeros_(self.net.layers[-1].bias)
        self.A = torch.nn.Parameter(A.clone())
        self.t = torch.nn.Parameter(t.clone())

    def forward(self, x, local=True):
        u = self.net(x) if local else torch.zeros_like(x)
        return x @ self.A.T + self.t + u, u


def jacobian(x, u):
    """du/dx, shape (N, 2, 2)."""
    rows = [torch.autograd.grad(u[:, i].sum(), x, create_graph=True)[0] for i in range(2)]
    return torch.stack(rows, 1)


def register(fixed, moving, mask, network="MLP", iterations=1000, batch=5000, alpha=0.25, seed=1):
    torch.manual_seed(seed)
    model = Deformation(*global_search(fixed, moving, mask), network).to(mask.device)
    optimizer = torch.optim.Adam([
        {"params": model.net.parameters(), "lr": 5e-5},
        {"params": [model.A, model.t], "lr": 1e-3},
    ])
    pyramid = [(masked_blur(fixed, mask, s), masked_blur(moving, mask, s)) for s in BLUR_LEVELS]
    inside = mask[0, 0].nonzero().flip(-1).float() / (RES - 1) * 2 - 1

    for i in range(iterations):
        level = i * len(pyramid) // iterations
        local = level >= GLOBAL_LEVELS
        f, m = pyramid[level]
        x = inside[torch.randint(len(inside), (batch,), device=mask.device)].requires_grad_(True)
        y, u = model(x, local)
        # only score points that land inside the moving image's field of view
        overlap = (sample(mask, y.detach()) > 0.99).float() + 1e-6
        ncc = weighted_ncc(sample(f, x.detach()), sample(m, y), overlap)

        loss = -ncc
        if local:
            J = jacobian(x, u)
            det = torch.det(J + torch.eye(2, device=x.device))
            loss = loss + alpha * (0.5 * (J**2).sum((1, 2)) + (det - 1) ** 2).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model


def landmark_error(model, landmarks, device):
    """Mean distance in full-resolution pixels between phi(fixed) and moving landmarks."""
    p = torch.tensor(landmarks, device=device, dtype=torch.float) / ((FULL - 1) / 2) - 1
    with torch.no_grad():
        y, _ = model(p[:, :2])
    return ((y - p[:, 2:]) * (FULL - 1) / 2).norm(dim=1).mean().item()


def fire_auc(errors):
    """Area under the FIRE success curve, thresholds 1 to 25 px."""
    return np.mean([(np.asarray(errors) <= t).mean() for t in range(1, 26)])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/FIRE")
    p.add_argument("--categories", default="SPA")
    p.add_argument("--network", choices=["MLP", "SIREN"], default="MLP")
    p.add_argument("--iterations", type=int, default=1000)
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
        model = register(fixed, moving, mask, args.network, args.iterations)
        before = np.linalg.norm(landmarks[:, :2] - landmarks[:, 2:], axis=1).mean()
        after = landmark_error(model, landmarks, device)
        rows.append((name, before, after))
        print(f"{name}: {before:.1f} -> {after:.1f} px", flush=True)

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
