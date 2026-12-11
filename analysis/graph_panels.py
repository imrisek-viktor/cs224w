"""Blog Figure 2: one AT-AT-CG-CG configuration as six graphs (3, 4, 5, 6 Å cutoffs; 3 Å + all pairs three bonds
apart; 3 Å + 4 per atom by message size), side by side.

The configuration is a typical test frame: its 3 Å graph is connected (as in 63% of test frames) and every base is
near its usual distance from the others. The view is the rotation with the least on-screen overlap of atoms and no
heavy-atom bond crossing another base. Covalent bonds are thick grey; graph edges thin; extra edges coloured.

usage: ./.venv/bin/python analysis/graph_panels.py [--out figs/blog_fig2_graphs.png]
"""
import argparse
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

sys.path.insert(0, "src")
from fragments import fragments  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/md22_AT-AT-CG-CG.npz")
ap.add_argument("--split", default="data/md22_AT-AT-CG-CG_split.npz")
ap.add_argument("--edges", default="runs/edges_blocked/atcg/edges")
ap.add_argument("--out", default="figs/blog_fig2_graphs.png")
a = ap.parse_args()

D = np.load(a.data); z = D["z"]; n = len(z); te = np.load(a.split)["te"]
frag, _ = fragments(z, D["R"][::50]); nb = frag.max() + 1


def dist(x):
    d = np.linalg.norm(x[:, None] - x[None], axis=-1); np.fill_diagonal(d, np.inf); return d


def connected(A):
    seen = np.zeros(len(A), bool); seen[0] = True; st = [0]
    while st:
        u = st.pop()
        for v in np.nonzero(A[u] & ~seen)[0]:
            seen[v] = True; st.append(v)
    return seen.all()


# typical frame: connected at 3 Å, and each base's closest contact to another base near its median over test frames
cands = te[::5]
contact = np.array([[dist(D["R"][t])[np.ix_(frag == f, frag != f)].min() for f in range(nb)] for t in cands])
dev = np.abs(contact - np.median(contact, 0)).sum(1)
ok = np.array([connected(dist(D["R"][t]) < 3.0) for t in cands])
t0 = cands[np.argmin(np.where(ok, dev, np.inf))]
X = D["R"][t0] - D["R"][t0].mean(0); d = dist(X)
print(f"frame {t0}: closest contact per base {np.round(contact[list(cands).index(t0)], 2)}")

# covalent bonds
rcov = {1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66}
rc_ = np.array([rcov[int(v)] for v in z])
bond = (d < rc_[:, None] + rc_[None] + 0.4)
bi, bj = np.nonzero(np.triu(bond, 1))

# view with least overlap and no heavy-bond crossings between bases
rng = np.random.default_rng(0)
q = rng.normal(size=(4000, 4)); q /= np.linalg.norm(q, axis=1, keepdims=True)
w, x, y, zz = q.T
rots = np.stack([np.stack([1 - 2 * (y * y + zz * zz), 2 * (x * y - zz * w), 2 * (x * zz + y * w)], -1),
                 np.stack([2 * (x * y + zz * w), 1 - 2 * (x * x + zz * zz), 2 * (y * zz - x * w)], -1),
                 np.stack([2 * (x * zz - y * w), 2 * (y * zz + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)
rad = np.where(z > 1, 0.34, 0.2); need = rad[:, None] + rad[None] + 0.25; iu = np.triu_indices(n, 1)
P2 = np.einsum("rij,nj->rni", rots, X)[..., :2]
ov = np.array([np.clip(need - np.linalg.norm(p[:, None] - p[None], axis=-1), 0, None)[iu].sum() for p in P2])
hb = (z[bi] > 1) & (z[bj] > 1); ba, bb = bi[hb], bj[hb]
oa, ob = np.nonzero(np.triu(frag[ba][:, None] != frag[ba][None], 1))


def crossings(p):
    A, B, C, E = p[ba[oa]], p[bb[oa]], p[ba[ob]], p[bb[ob]]
    o = lambda P, Q, R: np.sign((Q[:, 0] - P[:, 0]) * (R[:, 1] - P[:, 1]) - (Q[:, 1] - P[:, 1]) * (R[:, 0] - P[:, 0]))
    return ((o(A, B, C) != o(A, B, E)) & (o(C, E, A) != o(C, E, B))).sum()


cand = np.argsort(ov)[:400]
score = np.array([ov[i] + 2.0 * crossings(P2[i]) for i in cand])
Q = rots[cand[np.argmin(score)]]
P = X @ Q.T

# colours as in Figure 1
base_c = ["#D2A46B", "#6F8799", "#B49BB5", "#8FB98B", "#C9B458", "#8FBFC0", "#A88F7E", "#9C9C9C"]
col = np.array(["#F2F2F2" if v == 1 else "#5B7BD5" if v == 7 else "#E2655F" if v == 8 else base_c[f % 8]
                for v, f in zip(z, frag)])
pairs14 = np.load(f"{a.edges}/pairs_chem14.npy"); pairsm = np.load(f"{a.edges}/pairs_msg_k4.npy")
panels = [("3 Å cutoff", 3.0, None, None), ("4 Å cutoff", 4.0, None, None), ("5 Å cutoff", 5.0, None, None),
          ("6 Å cutoff", 6.0, None, None), ("3 Å + three bonds apart", 3.0, pairs14, "#C8382B"),
          ("3 Å + 4 per atom by message size", 3.0, pairsm, "#0072B2")]

lo, hi = P[:, :2].min(0) - 0.8, P[:, :2].max(0) + 0.8
asp = (hi[1] - lo[1]) / (hi[0] - lo[0])
fig, axes = plt.subplots(2, 3, figsize=(15, 2 * 5 * asp + 0.9))
for ax, (title, rc, pairs, ec) in zip(axes.flat, panels):
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal"); ax.axis("off")
    ci, cj = np.nonzero(np.triu((d < rc) & ~bond, 1))
    m = 2 * (len(ci) + len(bi))
    for i, j in zip(ci, cj):
        ax.plot(P[[i, j], 0], P[[i, j], 1], color="#AEB6C4", lw=0.6, alpha=0.8, zorder=1)
    if pairs is not None:
        keep = [(i, j) for i, j in pairs if d[i, j] >= rc]
        for i, j in keep:
            ax.plot(P[[i, j], 0], P[[i, j], 1], color=ec, lw=1.1, alpha=0.85, zorder=2)
        m += 2 * len(keep)
    for i, j in zip(bi, bj):
        ax.plot(P[[i, j], 0], P[[i, j], 1], color="#8A8A8A", lw=2.6, solid_capstyle="round", zorder=3)
    for k in np.argsort(P[:, 2]):
        ax.add_patch(Circle(P[k, :2], 0.34 if z[k] > 1 else 0.2, facecolor=col[k], edgecolor="#555555", lw=0.5,
                            alpha=0.9, zorder=4))
    ax.set_title(f"{title}: {m:,} edges", loc="left", fontsize=14, color="#222222" if pairs is None else ec)
fig.tight_layout(h_pad=1.5, w_pad=0.5)
fig.savefig(a.out, dpi=130, facecolor="white")
print(a.out)
