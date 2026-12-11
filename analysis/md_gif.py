"""Blog Figure 7: two AT-AT models run from the same configuration and velocities at 300 K (runs/md/screen300).
Left: the 3 Å cutoff (less accurate), right: 3 Å + all pairs three bonds apart (more accurate).

A bond counts as broken once it is 50% longer than in the median training structure (as in src/md.py); broken
bonds are drawn as red dashed lines between the two atoms' current positions. Frames are every 20 fs; each frame is
rotated onto the first using the heavy atoms, and both panels share the view with the least on-screen overlap.

usage: ./.venv/bin/python analysis/md_gif.py [--left atat_cutoff_rc3_s0] [--right atat_chem14_s0] [--fps 8]
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, "src")
from fragments import fragments  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--left", default="atat_cutoff_rc3_s0")
ap.add_argument("--right", default="atat_chem14_s0")
ap.add_argument("--left_label", default="3 Å cutoff (test error 1.99)")
ap.add_argument("--right_label", default="3 Å + three bonds apart (test error 1.21)")
ap.add_argument("--data", default="data/md22_AT-AT.npz")
ap.add_argument("--split", default="data/md22_AT-AT_split.npz")
ap.add_argument("--fps", type=float, default=8)
ap.add_argument("--hold", type=int, default=16, help="extra copies of the last frame")
ap.add_argument("--out", default="figs/blog_fig7_md.gif")
a = ap.parse_args()


def readxyz(p):
    L = open(p).read().split("\n"); X, T, i = [], [], 0
    while i < len(L) and L[i].strip():
        n = int(L[i]); T.append(float(L[i + 1].split("=")[1].split()[0]))
        X.append([[float(v) for v in l.split()[1:]] for l in L[i + 2:i + 2 + n]]); i += 2 + n
    return np.array(T), np.array(X)


D = np.load(a.data); z = D["z"]; tr = np.load(a.split)["tr"]
frag, dref = fragments(z, D["R"][tr])
rcov = {1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66}
rc_ = np.array([rcov[int(v)] for v in z])
bi, bj = np.nonzero(np.triu(dref < rc_[:, None] + rc_[None] + 0.4, 1)); b0 = dref[bi, bj]

runs = []
for name in (a.left, a.right):
    T, X = readxyz(f"runs/md/screen300/{name}.xyz")
    runs.append((T, X, json.load(open(f"runs/md/screen300/{name}.json"))))
nf = min(len(runs[0][0]), len(runs[1][0]))
heavy = z > 1


def align(X):
    ref = X[0, heavy] - X[0, heavy].mean(0); out = np.empty_like(X)
    for t in range(len(X)):
        c = X[t] - X[t, heavy].mean(0)
        U, _, Vt = np.linalg.svd(c[heavy].T @ ref)
        Q = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        out[t] = c @ Q
    return out


Xs = [align(r[1][:nf]) for r in runs]

# shared view: least overlap on the first frames of the left (intact) run
rng = np.random.default_rng(0)
q = rng.normal(size=(4000, 4)); q /= np.linalg.norm(q, axis=1, keepdims=True)
w, x, y, zz = q.T
rots = np.stack([np.stack([1 - 2 * (y * y + zz * zz), 2 * (x * y - zz * w), 2 * (x * zz + y * w)], -1),
                 np.stack([2 * (x * y + zz * w), 1 - 2 * (x * x + zz * zz), 2 * (y * zz - x * w)], -1),
                 np.stack([2 * (x * zz - y * w), 2 * (y * zz + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)
rad = np.where(heavy, 0.34, 0.2); need = rad[:, None] + rad[None] + 0.25; iu = np.triu_indices(len(z), 1)
P0 = np.einsum("rij,nj->rni", rots, Xs[0][0])[..., :2]
ov = np.array([np.clip(need - np.linalg.norm(p[:, None] - p[None], axis=-1), 0, None)[iu].sum() for p in P0])
Qv = rots[np.argmin(ov)]
Ps = [X @ Qv.T for X in Xs]

base_c = ["#D2A46B", "#6F8799", "#B49BB5", "#8FB98B"]
order = {f: i for i, f in enumerate(sorted(set(frag.tolist()), key=lambda f: Ps[0][0][frag == f, 0].mean()))}
col = np.array(["#F2F2F2" if v == 1 else "#5B7BD5" if v == 7 else "#E2655F" if v == 8 else base_c[order[f] % 4]
                for v, f in zip(z, frag)])
allp = np.concatenate([P[:, :, :2].reshape(-1, 2) for P in Ps])
lo, hi = np.percentile(allp, 0.5, 0) - 1.5, np.percentile(allp, 99.5, 0) + 1.5   # ignore a far-flung atom

tmp = Path(a.out).with_suffix(""); tmp.mkdir(parents=True, exist_ok=True); pngs = []
first_break = [None, None]
for t in range(nf):
    fig, axes = plt.subplots(1, 2, figsize=(12, 12 / 2 * (hi[1] - lo[1]) / (hi[0] - lo[0]) + 0.9), dpi=90)
    for s, (ax, P, label) in enumerate(zip(axes, Ps, (a.left_label, a.right_label))):
        p = P[t]; ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal"); ax.axis("off")
        stretch = np.linalg.norm(p[bi] - p[bj], axis=1) / b0 - 1
        broken = stretch > 0.5
        if broken.any() and first_break[s] is None:
            first_break[s] = runs[s][0][t]
        for k in range(len(bi)):
            i, j = bi[k], bj[k]
            if broken[k]:
                ax.plot(p[[i, j], 0], p[[i, j], 1], color="#C8382B", lw=2.2, ls=(0, (3, 2)), zorder=30)
            else:
                ax.plot(p[[i, j], 0], p[[i, j], 1], color="#9A9A9A", lw=3.2, solid_capstyle="round", zorder=1)
        for k in np.argsort(p[:, 2]):
            ax.add_patch(Circle(p[k, :2], 0.34 if z[k] > 1 else 0.2, facecolor=col[k], edgecolor="#555555",
                                lw=0.6, alpha=0.9, zorder=10))
        ax.set_title(label, loc="left", fontsize=13, color="#222222")
        if first_break[s] is not None:
            ax.text(0.0, 0.0, f"bond broken at {first_break[s]:.2f} ps", transform=ax.transAxes, color="#C8382B",
                    fontsize=12, fontweight="bold")
    fig.text(0.99, 0.97, f"{runs[0][0][t]:.2f} ps", ha="right", va="top", fontsize=13, color="#555555")
    fig.tight_layout()
    f = tmp / f"f{t:03d}.png"; fig.savefig(f, facecolor="white"); plt.close(fig); pngs.append(f)

frames = [Image.open(f).convert("RGB") for f in pngs]
frames += [frames[-1]] * a.hold
frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=int(1000 / a.fps), loop=0, optimize=True)
print(f"{a.out}: {nf} frames ({runs[0][0][nf - 1]:.2f} ps); first break: left {first_break[0]}, right {first_break[1]}"
      f" (md.py: {runs[0][2]['broken_at_ps']}, {runs[1][2]['broken_at_ps']})")
