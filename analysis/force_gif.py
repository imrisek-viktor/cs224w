"""Blog Figure 1: DFT forces (black) and a model's predicted forces (orange) on AT-AT over consecutive test frames.

Every frame is rotated onto the first (Kabsch), so the molecule does not tumble, and the view direction is the one
(of many random rotations) that keeps atoms furthest apart on screen. Atoms are flat discs drawn back to front;
carbons are coloured by base.

usage: ./.venv/bin/python analysis/force_gif.py [--run runs/overnight2/atat/chem14_s0] [--frames 60] [--fps 6]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, "src")
from fragments import fragments  # noqa: E402
from pyg_model import energy_and_forces, load_checkpoint, molecule_batch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="runs/overnight2/atat/chem14_s0")
ap.add_argument("--data", default="data/md22_AT-AT.npz")
ap.add_argument("--split", default="data/md22_AT-AT_split.npz")
ap.add_argument("--start", type=int, default=1200, help="index into the test frames")
ap.add_argument("--frames", type=int, default=60)
ap.add_argument("--fps", type=float, default=6)
ap.add_argument("--scale", type=float, default=0.018, help="Å of arrow per kcal/mol/Å")
ap.add_argument("--out", default="figs/blog_fig1_forces.gif")
a = ap.parse_args()

D = np.load(a.data); z = D["z"]; te = np.load(a.split)["te"]
idx = te[a.start:a.start + a.frames]
assert np.all(np.diff(idx) == 1), "frames are not consecutive; pick another --start"
R, Fd = D["R"][idx].astype(np.float64), D["F"][idx].astype(np.float64)

# model forces
model = load_checkpoint(a.run)
_, Fm = energy_and_forces(model, molecule_batch(z, R))
Fm = Fm.detach().numpy().reshape(len(idx), -1, 3)

# rotate every frame onto the first (positions and both force sets)
c0 = R[0] - R[0].mean(0)
for t in range(len(idx)):
    c = R[t] - R[t].mean(0)
    U, _, Vt = np.linalg.svd(c.T @ c0)
    S = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    Q = U @ S @ Vt
    R[t], Fd[t], Fm[t] = c @ Q, Fd[t] @ Q, Fm[t] @ Q

# view: of many random rotations, the one with the least on-screen overlap of atoms (averaged over frames)
rng = np.random.default_rng(0)
q = rng.normal(size=(4000, 4)); q /= np.linalg.norm(q, axis=1, keepdims=True)
w, x, y, zz = q.T
rots = np.stack([np.stack([1 - 2 * (y * y + zz * zz), 2 * (x * y - zz * w), 2 * (x * zz + y * w)], -1),
                 np.stack([2 * (x * y + zz * w), 1 - 2 * (x * x + zz * zz), 2 * (y * zz - x * w)], -1),
                 np.stack([2 * (x * zz - y * w), 2 * (y * zz + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)
heavy = z > 1
sub = R[::6]
rad = np.where(heavy, 0.34, 0.2)
need = rad[:, None] + rad[None] + 0.25
iu = np.triu_indices(len(z), 1)


def overlap(Q):
    p = sub @ Q.T
    d2 = np.linalg.norm(p[:, :, None, :2] - p[:, None, :, :2], axis=-1)
    return np.clip(need - d2, 0, None)[:, iu[0], iu[1]].sum(1).mean()


# bonds (needed for the view score too)
rcov = {1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66}
rc_ = np.array([rcov[int(v)] for v in z])
dref = np.linalg.norm(R[0][:, None] - R[0][None], axis=-1)
bi, bj = np.nonzero(np.triu(dref < rc_[:, None] + rc_[None] + 0.4, 1))
frag, _ = fragments(z, D["R"][:: max(1, len(D["R"]) // 200)])
hb = (z[bi] > 1) & (z[bj] > 1)                       # heavy-atom bonds: the ring skeletons
ba, bb = bi[hb], bj[hb]
other = frag[ba][:, None] != frag[ba][None]          # bond pairs from different bases
oa, ob = np.nonzero(np.triu(other, 1))


def crossings(Q):
    p = (sub[::2] @ Q.T)[..., :2]
    A, B, C, Dd = p[:, ba[oa]], p[:, bb[oa]], p[:, ba[ob]], p[:, bb[ob]]
    def orient(P, Q_, R_):
        return np.sign((Q_[..., 0] - P[..., 0]) * (R_[..., 1] - P[..., 1]) - (Q_[..., 1] - P[..., 1]) * (R_[..., 0] - P[..., 0]))
    x = (orient(A, B, C) != orient(A, B, Dd)) & (orient(C, Dd, A) != orient(C, Dd, B))
    return x.sum(1).mean()


ov = np.array([overlap(Q) for Q in rots])
cand = np.argsort(ov)[:400]                          # least overlap first, then fewest crossings between bases
cr = np.array([crossings(rots[i]) for i in cand])
scores = np.full(len(rots), np.inf); scores[cand] = ov[cand] + 2.0 * cr
print(f"best view: overlap {ov[np.argmin(scores)]:.1f}, crossings {cr.min():.1f} (median over candidates {np.median(cr):.1f})")
Qv = rots[np.argmin(scores)]
P, Pd, Pm = R @ Qv.T, Fd @ Qv.T, Fm @ Qv.T

# bases
base_c = ["#D2A46B", "#6F8799", "#B49BB5", "#8FB98B"]
order = {f: i for i, f in enumerate(sorted(set(frag.tolist()), key=lambda f: P[0][frag == f, 0].mean()))}
col = np.array(["#F2F2F2" if v == 1 else "#5B7BD5" if v == 7 else "#E2655F" if v == 8 else base_c[order[f] % 4]
                for v, f in zip(z, frag)])

lo, hi = P[..., :2].reshape(-1, 2).min(0) - 1.2, P[..., :2].reshape(-1, 2).max(0) + 1.2
tmp = Path(a.out).with_suffix(""); tmp.mkdir(parents=True, exist_ok=True)
pngs = []
for t in range(len(idx)):
    fig = plt.figure(figsize=(9, 9 * (hi[1] - lo[1]) / (hi[0] - lo[0]) + 0.5), dpi=100)
    ax = fig.add_axes([0, 0, 1, 0.93]); ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal"); ax.axis("off")
    p = P[t]
    for i, j in zip(bi, bj):
        ax.plot(p[[i, j], 0], p[[i, j], 1], color="#9A9A9A", lw=4, solid_capstyle="round", zorder=1)
    for k in np.argsort(p[:, 2]):  # back to front
        ax.add_patch(Circle(p[k, :2], 0.34 if z[k] > 1 else 0.2, facecolor=col[k], edgecolor="#555555",
                            lw=0.6, alpha=0.85, zorder=2 + p[k, 2] * 1e-3 + 10))
    for F, c, lw, ms in ((Pd[t], "#1A1A1A", 2.4, 9), (Pm[t], "#F08A24", 1.3, 6.5)):
        for k in range(len(z)):
            e = p[k, :2] + a.scale * F[k, :2]
            ax.annotate("", xy=e, xytext=p[k, :2], zorder=40 if c != "#1A1A1A" else 30,
                        arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, mutation_scale=ms, shrinkA=0, shrinkB=0))
    fig.legend(handles=[Line2D([], [], color="#1A1A1A", lw=3, label="DFT force"),
                        Line2D([], [], color="#F08A24", lw=3, label="our prediction")],
               loc="upper left", ncol=2, frameon=False, fontsize=14, bbox_to_anchor=(0.01, 0.995))
    f = tmp / f"f{t:03d}.png"; fig.savefig(f, facecolor="white"); plt.close(fig); pngs.append(f)

frames = [Image.open(f).convert("RGB") for f in pngs]
frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=int(1000 / a.fps), loop=0, optimize=True)
frames[0].save(Path(a.out).with_suffix(".png"))
print(f"{a.out}: {len(frames)} frames at {a.fps} fps; force MAE over these frames "
      f"{np.abs(Fm - Fd).mean():.2f} kcal/mol/Å")
