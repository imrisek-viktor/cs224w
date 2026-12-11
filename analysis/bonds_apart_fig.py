"""Blog figure: what each ranking picks at two extra edges per atom, split into pairs three bonds apart, four or
more bonds apart (same base), and pairs in different bases. The "random" row is the makeup of all candidate pairs,
i.e. what random picks give on average.

usage: ./.venv/bin/python analysis/bonds_apart_fig.py   (writes figs/blog_fig_bonds_apart.png)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
src = open(Path(__file__).resolve().parents[1] / "src" / "edge_stats.py").read()
exec(src[:src.index("# ---------------------------------------------------------------- 1.")])  # setup, bond_hops

ROWS = [("random", "all"), ("nearest", "nearest_k2"), ("influence", "teacher_k2"), ("message size", "msg_k2")]
CATS = [("3 bonds apart", "#3A7EA8", "white"), ("4 or more bonds apart", "#A9CCE0", "black"),
        ("different bases", "#D99A4E", "white")]
TITLE = {"atat": "AT-AT (60 atoms)", "atcg": "AT-AT-CG-CG (118 atoms)"}

with plt.rc_context({"axes.edgecolor": "black", "xtick.color": "black", "ytick.color": "black",
                     "axes.labelcolor": "black", "font.size": 12, "axes.spines.top": False,
                     "axes.spines.right": False}):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, m in zip(axes, ("atat", "atcg")):
        D, tr, z, n, frag, dmed, rel, title = setup(m)
        hop = bond_hops(z, dmed)
        for r, (label, name) in enumerate(ROWS):
            P = np.load(f"runs/edges_blocked/{m}/edges/pairs_{name}.npy")
            same = frag[P[:, 0]] == frag[P[:, 1]]
            h = hop[P[:, 0], P[:, 1]]
            share = 100 * np.array([(same & (h == 3)).mean(), (same & (h >= 4)).mean(), (~same).mean()])
            print(m, label, len(P), share.round(1))
            left = 0
            for (cat, c, tc), s in zip(CATS, share):
                ax.barh(r, s, left=left, color=c, height=0.8, alpha=0.55 if label == "random" else 1.0)
                if s >= 9:
                    ax.text(left + s / 2, r, f"{s:.0f}%", ha="center", va="center",
                            color="#333333" if label == "random" else tc, fontsize=11.5)
                left += s
        ax.set_title(TITLE[m], fontsize=13)
        ax.set_xlim(0, 105); ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_xlabel("share of the chosen pairs (%), k = 2")
    axes[0].invert_yaxis()                                  # shared y axis: flip once
    axes[0].set_yticks(range(len(ROWS)))
    axes[0].set_yticklabels(["random\n(all candidates)"] + [r[0] for r in ROWS[1:]])
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c, _ in CATS]
    fig.legend(handles, [c[0] for c in CATS], loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.55, -0.1), fontsize=12)
    fig.tight_layout()
    fig.savefig("figs/blog_fig_bonds_apart.png", dpi=200, bbox_inches="tight", facecolor="white")
print("figs/blog_fig_bonds_apart.png")
