"""What do the three selection rules pick, and how connected are the bases?

1. Selected pairs (nearest / teacher / msg, k = 2 and 4): median-distance histogram, and the split by
   relation (same base, H-bonded partner base, stacked neighbour base, far base), by element pair, and
   by number of covalent bonds between the two atoms (1-4 = three bonds apart: sets a torsion angle).
2. Connectivity between bases for every graph (cutoffs, 3 Å + lists, all pairs), on training frames:
   - edges between bases per frame, by relation
   - reach: fraction of atom pairs (i, j) in different bases such that j can influence i within the
     model's 3 layers. Layer 1 uses only the 3 Å (short) edges, layers 2-3 short + extra:
     reach = (I + S)(I + U)(I + U) > 0, S = short adjacency, U = S or extra. Cutoff models: (I + S)^3.

usage: ./.venv/bin/python src/edge_stats.py            (writes figs/sel_dist_*.png and prints tables)
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from fragments import R_COV, fragments  # noqa: E402

COL = {"nearest": "#009E73", "teacher": "#E69F00", "msg": "#0072B2"}  # Okabe-Ito, colour-blind safe
LABEL = {"nearest": "nearest", "teacher": "teacher influence", "msg": "message size"}
MOL = {"atat": ("data/md22_AT-AT.npz", "data/md22_AT-AT_split.npz", "AT-AT"),
       "atcg": ("data/md22_AT-AT-CG-CG.npz", "data/md22_AT-AT-CG-CG_split.npz", "AT-AT-CG-CG")}
RELS = ("same base", "H-bond partner", "stacked neighbour", "far base")


def setup(m):
    data, split, title = MOL[m]
    D = np.load(data); tr = np.load(split)["tr"]
    z = D["z"]; n = len(z)
    frag, dmed = fragments(z, D["R"][tr])
    nb = frag.max() + 1
    # base-base relation from the median structure
    hb, close = np.zeros((nb, nb), bool), np.zeros((nb, nb), bool)
    heavy = z > 1
    for a in range(nb):
        for b in range(nb):
            if a == b:
                continue
            A, B = frag == a, frag == b
            sub = dmed[np.ix_(A, B)]
            hb[a, b] = ((sub < 2.3) & ((z[A] == 1)[:, None] & np.isin(z[B], (7, 8))[None]
                                       | np.isin(z[A], (7, 8))[:, None] & (z[B] == 1)[None])).any()
            close[a, b] = dmed[np.ix_(A & heavy, B & heavy)].min() < 4.5  # heavy atoms within 4.5 Å
    rel = np.empty((n, n), object)
    for i in range(n):
        for j in range(n):
            fi, fj = frag[i], frag[j]
            rel[i, j] = RELS[0] if fi == fj else RELS[1] if hb[fi, fj] else RELS[2] if close[fi, fj] else RELS[3]
    return D, tr, z, n, frag, dmed, rel, title


def bond_hops(z, dmed):
    """Number of covalent bonds on the shortest path between atoms (99 = different base)."""
    n = len(z); rc = np.array([R_COV[int(a)] for a in z])
    B = (dmed < rc[:, None] + rc[None] + 0.4) & ~np.eye(n, dtype=bool)
    hop = np.full((n, n), 99)
    for s in range(n):
        hop[s, s] = 0; front, k = [s], 0
        while front:
            k += 1; nxt = []
            for i in front:
                for j in np.nonzero(B[i] & (hop[s] == 99))[0]:
                    hop[s, j] = k; nxt.append(j)
            front = nxt
    return hop


def pairs(m, name):
    return np.load(f"runs/edges_blocked/{m}/edges/pairs_{name}.npy")


def elem(z, i, j):
    h = (z[i] == 1).astype(int) + (z[j] == 1).astype(int)
    return np.array(["heavy-heavy", "H-heavy", "H-H"])[h]


# ---------------------------------------------------------------- 1. what is selected
OUT = {"selection": {}, "reach": {}}  # also saved to runs/analysis/edge_stats.json for src/figures.py
fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True)
for r, m in enumerate(("atat", "atcg")):
    D, tr, z, n, frag, dmed, rel, title = setup(m)
    hop = bond_hops(z, dmed)
    print(f"\n=== {title}: selected pairs ===")
    for c, k in enumerate((2, 4)):
        ax = axes[r, c]
        bins = np.arange(2.0, 7.01, 0.125)
        for name in ("nearest", "teacher", "msg"):
            P = pairs(m, f"{name}_k{k}")
            d = dmed[P[:, 0], P[:, 1]]
            ax.hist(d, bins=bins, histtype="step", lw=2, color=COL[name], label=LABEL[name])
            rs = [rel[i, j] for i, j in P]
            es = elem(z, P[:, 0], P[:, 1])
            print(f"k={k} {name:8s} n={len(P):3d}  d median {np.median(d):.2f} [{np.percentile(d, 10):.2f}-"
                  f"{np.percentile(d, 90):.2f}] Å | " + "  ".join(f"{q} {rs.count(q) / len(rs):.0%}" for q in RELS)
                  + " | " + "  ".join(f"{q} {(es == q).mean():.0%}" for q in ("heavy-heavy", "H-heavy", "H-H")))
            h = hop[P[:, 0], P[:, 1]]
            OUT["selection"][f"{m}/{name}_k{k}"] = dict(
                d=d.tolist(), rel={q: rs.count(q) / len(rs) for q in RELS},
                hops={"3": float((h == 3).mean()), "4": float((h == 4).mean()),
                      "5+": float(((h >= 5) & (h < 99)).mean()), "other base": float((h == 99).mean())},
                elem={q: float((es == q).mean()) for q in ("heavy-heavy", "H-heavy", "H-H")})
            print(f"{'':16s} bonds apart: " + "  ".join(f"{q} {v:.0%}" for q, v in (
                ("1-3", (h == 2).mean()), ("1-4", (h == 3).mean()), ("1-5", (h == 4).mean()),
                ("1-6+", ((h >= 5) & (h < 99)).mean()), ("other base", (h == 99).mean()))))
        ax.axvline(3.0, color="#888", lw=1, ls="--")
        ax.set_title(f"{title}, k={k} extra pairs per atom", fontsize=11, loc="left")
        ax.grid(alpha=0.25, lw=0.5); ax.spines[["top", "right"]].set_visible(False)
        if r == 1:
            ax.set_xlabel("median pair distance over training frames (Å)")
        if c == 0:
            ax.set_ylabel("selected pairs")
axes[0, 0].legend(frameon=False)
fig.tight_layout(); Path("figs").mkdir(exist_ok=True)
fig.savefig("figs/sel_dist_hist.png", dpi=160)

# ---------------------------------------------------------------- 2. connectivity between bases
GRAPHS = [("cutoff 3 Å", 3.0, None), ("cutoff 4 Å", 4.0, None), ("cutoff 5 Å", 5.0, None),
          ("cutoff 6 Å", 6.0, None)]
GRAPHS += [(f"3 Å + {nm} k={k}", 3.0, f"{nm}_k{k}") for k in (2, 4) for nm in ("nearest", "teacher", "msg")]
GRAPHS += [("3 Å + all pairs", 3.0, "all"), ("3 Å + chem14", 3.0, "chem14"), ("3 Å + chem14hb", 3.0, "chem14hb")]
for m in ("atat", "atcg"):
    D, tr, z, n, frag, dmed, rel, title = setup(m)
    R = D["R"][tr[np.linspace(0, len(tr) - 1, 40).astype(int)]]
    cross = frag[:, None] != frag[None]
    relmask = {q: (rel == q) for q in RELS[1:]}
    print(f"\n=== {title}: connectivity between bases (mean over 40 training frames) ===")
    print(f"{'graph':26s} {'edges/frame between bases':>36s} | {'reach within 3 layers (fraction of atom pairs)':>48s}")
    print(f"{'':26s} " + " ".join(f"{q:>11s}" for q in RELS[1:]) + " | " + " ".join(f"{q:>15s}" for q in RELS[1:]))
    for gname, rc, extra in GRAPHS:
        X = np.zeros((n, n), bool)
        if extra:
            P = pairs(m, extra); X[P[:, 0], P[:, 1]] = X[P[:, 1], P[:, 0]] = True
        ne = {q: [] for q in RELS[1:]}; reach = {q: [] for q in RELS[1:]}
        for x in R:
            d = np.linalg.norm(x[:, None] - x[None], axis=-1)
            S = (d < rc) & ~np.eye(n, dtype=bool)
            U = S | (X & (d < 7.0))
            for q in RELS[1:]:
                ne[q].append((U & relmask[q]).sum() / 2)
            I = np.eye(n, dtype=int)
            Rm = (I + S) @ (I + U) @ (I + U) > 0 if extra else np.linalg.matrix_power(I + S, 3) > 0
            for q in RELS[1:]:
                reach[q].append(Rm[relmask[q]].mean())
        OUT["reach"][f"{m}/{gname}"] = {q: float(np.mean(reach[q])) for q in RELS[1:]}
        print(f"{gname:26s} " + " ".join(f"{np.mean(ne[q]):11.1f}" for q in RELS[1:]) + " | "
              + " ".join(f"{np.mean(reach[q]):15.0%}" for q in RELS[1:]))
Path("runs/analysis").mkdir(parents=True, exist_ok=True)
json.dump(OUT, open("runs/analysis/edge_stats.json", "w"))
print("\nwrote figs/sel_dist_hist.png, runs/analysis/edge_stats.json")
