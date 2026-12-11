"""Blog figure: schematic of the model (src/pyg_model.py), in the colours of the other blog figures.

atoms (z, r) -> embedding -> 3 x interaction [3 Å channel + extra-edge channel, each a CFConv, normalised, summed,
MLP, residual] -> per-atom energies summed to E -> forces by autograd. The 3 Å graph is rebuilt every step; the
extra-edge list is fixed (here: all pairs three bonds apart) and used in layers 2 and 3.

usage: ./.venv/bin/python analysis/model_diagram.py   (writes figs/blog_fig_model.png)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch  # noqa: E402

INK, MUTED, GREY, RED = "#222222", "#666666", "#8A8F99", "#C8382B"
plt.rcParams.update({"font.family": "sans-serif", "mathtext.fontset": "dejavusans"})

fig, ax = plt.subplots(figsize=(16, 7.6))
ax.set_xlim(0, 16); ax.set_ylim(0, 7.6); ax.axis("off")


def box(x, y, w, h, text, ec=INK, fc="white", fs=12, lw=1.4, weight="normal", color=INK, ls="-", z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", ec=ec, fc=fc, lw=lw,
                                ls=ls, zorder=z))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, fontweight=weight,
            zorder=z + 1, linespacing=1.5)


def arrow(p, q, color=INK, lw=1.6, rad=0.0, z=1):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=z))


# main row
yc = 3.75
box(0.2, yc - 0.8, 1.9, 1.6, "atoms\n$z_i$, positions $\\mathbf{r}_i$")
box(2.6, yc - 0.8, 1.9, 1.6, "embedding\n$\\mathbf{h}_i = \\mathrm{emb}(z_i)$")
arrow((2.1, yc), (2.6, yc))

# interaction block
X0, Y0, W, H = 5.0, 1.75, 6.6, 4.45
box(X0, Y0, W, H, "", ec=MUTED, fc="#FAFAFA", lw=1.2, ls=(0, (4, 3)), z=0)
ax.text(X0 + W - 0.15, Y0 + H - 0.28, "interaction layer  × 3", fontsize=12.5, color=MUTED, fontweight="bold",
        va="center", ha="right")
arrow((4.5, yc), (X0 + 0.06, yc))
box(5.35, 4.05, 3.1, 1.15, "CFConv (MessagePassing)\n$\\phi(\\mathbf{h}_j, \\mathrm{rbf}(d_{ij}))\\, f_c(d_{ij})$",
    ec=GREY, fs=11.5)
box(5.35, 2.15, 3.1, 1.15, "CFConv, own weights\n$\\tilde\\phi(\\mathbf{h}_j, \\widetilde{\\mathrm{rbf}}(d_{ij}))\\,"
    "\\tilde f(d_{ij})$", ec=RED, fs=11.5)
ax.text(7.6, 1.97, "layers 2 and 3 only", ha="center", va="top", fontsize=10, color=RED)
for yy in (4.62, 2.72):  # h feeds both channels
    arrow((X0 + 0.12, yc), (5.35, yy), color=INK, lw=1.2, rad=0.0)
# sum
sx, sy = 9.25, yc
ax.add_patch(Circle((sx, sy), 0.24, fc="white", ec=INK, lw=1.4, zorder=3))
ax.text(sx, sy, "+", ha="center", va="center", fontsize=15, zorder=4)
arrow((8.45, 4.62), (sx - 0.17, sy + 0.17), rad=-0.15)
arrow((8.45, 2.72), (sx - 0.17, sy - 0.17), rad=0.15)
ax.text(8.75, 4.55, "÷ avg. degree", fontsize=9.5, color=MUTED, ha="left", va="bottom")
ax.text(8.75, 2.82, "÷ avg. degree", fontsize=9.5, color=MUTED, ha="left", va="top")
box(9.8, yc - 0.45, 0.85, 0.9, "MLP\n$\\psi$", fs=11)
arrow((sx + 0.24, sy), (9.8, yc))
# residual
rx = 11.15
ax.add_patch(Circle((rx, yc), 0.24, fc="white", ec=INK, lw=1.4, zorder=3))
ax.text(rx, yc, "+", ha="center", va="center", fontsize=15, zorder=4)
arrow((10.65, yc), (rx - 0.24, yc))
# skip connection: h_i (taken where it enters the layer) is added back after the update
ax.add_patch(Circle((X0 + 0.12, yc), 0.06, fc=MUTED, ec=MUTED, zorder=3))
ax.plot([X0 + 0.12, X0 + 0.12, rx], [yc, 5.45, 5.45], color=MUTED, lw=1.3, zorder=1)
arrow((rx, 5.45), (rx, yc + 0.24), color=MUTED, lw=1.3)
ax.text(9.3, 5.5, "skip connection: $\\mathbf{h}_i$ is added back", fontsize=9.5, color=MUTED, ha="center",
        va="bottom")
arrow((rx + 0.24, yc), (12.1, yc))

# readout
box(12.1, yc - 0.8, 1.75, 1.6, "energy\n$E = \\sum_i \\mathrm{MLP}(\\mathbf{h}_i)$")
arrow((13.85, yc), (14.15, yc))
box(14.15, yc - 0.8, 1.7, 1.6, "forces\n$\\mathbf{F}_i = -\\partial E / \\partial \\mathbf{r}_i$\n(autograd)")

# graphs feeding the two channels
box(5.35, 6.55, 3.1, 0.85, "3 Å radius graph\nrebuilt every MD step", ec=GREY, fs=11, color=INK)
arrow((6.0, 6.55), (6.0, 5.2), color=GREY, lw=1.8)
box(5.15, 0.1, 3.5, 0.95, "fixed extra-edge list $S$\ne.g. all pairs three bonds apart", ec=RED, fs=11)
arrow((6.0, 1.05), (6.0, 2.15), color=RED, lw=1.8)
ax.text(8.6, 6.97, "distances on [0, 3] Å", fontsize=10, color=MUTED, va="center")
ax.text(8.8, 0.57, "distances on [0, 7] Å", fontsize=10, color=MUTED, va="center")

# inset: a pair three bonds apart (i-a-b-j) gets an extra edge
ix, iy = 11.3, 0.25
pts = [(ix, iy + 0.1), (ix + 0.55, iy + 0.75), (ix + 1.35, iy + 0.75), (ix + 1.9, iy + 0.1)]
for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
    ax.plot([x1, x2], [y1, y2], color="#9A9A9A", lw=3.2, solid_capstyle="round", zorder=2)
ax.add_patch(FancyArrowPatch(pts[0], pts[3], arrowstyle="-", color=RED, lw=1.8, ls=(0, (3, 2)),
                             connectionstyle="arc3,rad=0.35", zorder=2))
for (x, y), lab in zip(pts, "iabj"):
    ax.add_patch(Circle((x, y), 0.17, fc="#6F8799" if lab in "ab" else "#D2A46B", ec="#555555", lw=0.7, zorder=3))
    ax.text(x, y, lab, ha="center", va="center", fontsize=10, color="white", fontweight="bold", zorder=4)
ax.text(ix + 2.15, iy + 0.45, "$i$ and $j$ are three bonds apart:\ntheir distance sets the twist\naround the a–b bond",
        fontsize=10, color=INK, va="center")

fig.savefig("figs/blog_fig_model.png", dpi=170, bbox_inches="tight", facecolor="white")
print("figs/blog_fig_model.png")
