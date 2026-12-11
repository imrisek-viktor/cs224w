"""Report figures (figs/fig1-7). Each title states the figure's takeaway.

  fig1_main.png       a 3 Å graph + 4 chosen edges per atom beats every cutoff
  fig2_rankings.png   with 2 edges per atom the selection rule matters; influence picks worst
  fig3_selection.png  what the rules pick: pairs three bonds apart (torsions) vs other
  fig4_influence.png  influence is mostly distance plus atom type
  fig5_reach.png      more reach between bases does not buy accuracy
  fig6_curves.png     validation curves: cutoffs vs message size
  fig7_md.png         MD stability: time until a bond breaks at 300 K

Inputs: test.json/log.csv of the runs, runs/bench, runs/analysis/edge_stats.json (src/edge_stats.py),
runs/md/screen300. Runs not found by seeds() are skipped.
usage: ./.venv/bin/python src/figures.py [fig1 fig2 ...]
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FIG = Path("figs"); FIG.mkdir(exist_ok=True)
MOLS = [("atcg", "AT-AT-CG-CG (118 atoms)"), ("atat", "AT-AT (60 atoms)")]
# colour = what chose the edges (Okabe-Ito, colour-blind safe); cutoffs and controls in greys
C = {"cutoff": "#7F7F7F", "random": "#BDBDBD", "all": "#4D4D4D", "nearest": "#009E73",
     "teacher": "#E69F00", "msg": "#0072B2", "chem": "#CC79A7"}
NAME = {"nearest": "nearest", "teacher": "teacher influence", "msg": "message size",
        "chem": "bond-graph rule", "random": "random", "all": "all candidate pairs"}
INK, MUTED = "#222222", "#666666"
plt.rcParams.update({"font.size": 10.5, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
                     "grid.color": "#E6E6E6", "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})


# ---------------------------------------------------------------- data
def seeds(m, name):
    """Test and val force MAE of every seed of a run name (e.g. 'msg_k4', 'cutoff_rc4')."""
    dirs = [Path(f"runs/edges_blocked/{m}/{name}")]
    for night in ("overnight", "overnight2", "overnight3", "overnight4", "overnight5"):
        dirs += sorted(Path(f"runs/{night}/{m}").glob(f"{name}_s*"))
    out = []
    for d in dirs:
        if (d / "test.json").exists():
            if d.parent.name == m and d.name == name and Path(f"runs/overnight/{m}/{name}_s0").exists():
                continue  # same seed 0 twice
            T = json.load(open(d / "test.json")); out.append((T["f_mae"], T["best_val_f_mae"], d))
    return out


def edges(m, name):
    """Directed edges per configuration, from the timing benchmark (runs/bench/v3, as in the report)."""
    for f in (f"runs/bench/v3/{m}_cpu_bs1.json",):
        r = json.load(open(f))["results"]
        if name in r:
            return r[name]["edges"]
    return None


def bar_with_seeds(ax, pos, vals, color, horizontal=True, width=0.7, hatch=None):
    mean = np.mean(vals)
    if horizontal:
        ax.barh(pos, mean, height=width, color=color, edgecolor="white", linewidth=2, hatch=hatch)
        ax.scatter(vals, [pos] * len(vals), s=14, color=INK, zorder=3, linewidths=0)
    else:
        ax.bar(pos, mean, width=width, color=color, edgecolor="white", linewidth=2, hatch=hatch)
        ax.scatter([pos] * len(vals), vals, s=14, color=INK, zorder=3, linewidths=0)
    return mean


ES = json.load(open("runs/analysis/edge_stats.json"))


# ---------------------------------------------------------------- 1. main result
def fig1():
    rows = [("cutoff 3 Å", "cutoff_rc3", "cutoff"), ("cutoff 4 Å", "cutoff_rc4", "cutoff"),
            ("cutoff 5 Å", "cutoff_rc5", "cutoff"), ("cutoff 6 Å", "cutoff_rc6", "cutoff"),
            ("3 Å + all candidate pairs", "all", "all"), ("3 Å + 4 random", "random_k4", "random"),
            ("3 Å + 4 nearest", "nearest_k4", "nearest"), ("3 Å + 4 by teacher influence", "teacher_k4", "teacher"),
            ("3 Å + 4 by message size", "msg_k4", "msg")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, (m, title) in zip(axes, MOLS):
        y = 0; ticks = []
        best_cut = min(np.mean([s[0] for s in seeds(m, f"cutoff_rc{r}")]) for r in (3, 4, 5, 6) if seeds(m, f"cutoff_rc{r}"))
        for label, name, col in rows:
            s = seeds(m, name)
            if not s:
                continue
            mean = bar_with_seeds(ax, -y, [v[0] for v in s], C[col])
            e = edges(m, name)
            ax.text(max(v[0] for v in s) + 0.05, -y, f"{mean:.2f}" + (f"   {e:,.0f} edges" if e else ""), va="center", fontsize=9, color=MUTED)
            ticks.append((-y, label)); y += 1 + (0.5 if name in ("cutoff_rc6", "random_k4") or (m == "atat" and name == "cutoff_rc5") else 0)
        ax.axvline(best_cut, color=C["cutoff"], ls="--", lw=1)
        ax.set_yticks(*zip(*ticks)); ax.set_xlim(0, 2.9 if m == "atcg" else 2.5)
        ax.set_xlabel("test force error, MAE (kcal/mol/Å)  ·  dots = seeds"); ax.grid(axis="y", visible=False)
        ax.set_title(title, fontsize=11, fontweight="normal", color=MUTED)
    fig.suptitle("A 3 Å graph plus 4 well-chosen edges per atom beats every cutoff, with fewer edges than 4 Å",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(); fig.savefig(FIG / "fig1_main.png"); plt.close(fig)


# ---------------------------------------------------------------- 2. rankings
def fig2():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=False)
    for ax, (m, title) in zip(axes, MOLS):
        groups = [("2 extra edges per atom", [("nearest", "nearest_k2"), ("teacher", "teacher_k2"),
                                               ("msg", "msg_k2"), ("chem", "chem14")]),
                  ("4 extra edges per atom", [("nearest", "nearest_k4"), ("teacher", "teacher_k4"),
                                               ("msg", "msg_k4"), ("chem", "chem14hb")])]
        x0 = 0; xt = []
        for gl, items in groups:
            xs = []
            for k, (col, name) in enumerate(items):
                s = seeds(m, name)
                if not s:
                    continue
                mean = bar_with_seeds(ax, x0 + k, [v[0] for v in s], C[col], horizontal=False, width=0.8)
                ax.text(x0 + k, max(v[0] for v in s) + 0.04, f"{mean:.2f}", ha="center", fontsize=9, color=MUTED)
                xs.append(x0 + k)
            xt.append((np.mean(xs), gl)); x0 += len(items) + 1
        for r, ls in ((3, ":"), (4, "--")):
            v = np.mean([s[0] for s in seeds(m, f"cutoff_rc{r}")])
            ax.axhline(v, color=C["cutoff"], ls=ls, lw=1)
            ax.text(x0 - 1.2, v + 0.02, f"cutoff {r} Å", color=MUTED, fontsize=9, ha="right")
        ax.set_xticks(*zip(*xt)); ax.grid(axis="x", visible=False)
        ax.set_ylim(0, 2.45 if m == "atcg" else 2.15); ax.set_ylabel("test force MAE (kcal/mol/Å)")
        ax.set_title(title, fontsize=11, fontweight="normal", color=MUTED)
    handles = [plt.Rectangle((0, 0), 1, 1, color=C[k]) for k in ("nearest", "teacher", "msg", "chem")]
    fig.legend(handles, [NAME[k] for k in ("nearest", "teacher", "msg", "chem")], ncol=4, loc="lower center",
               bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("When edges are scarce, the selection rule matters, and raw influence picks worst",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", y=1.04)
    fig.text(0.01, 0.975, "bond-graph rule: every pair three bonds apart (2 per atom); the same plus H-bonded partner-base pairs (4 per atom)",
             color=MUTED, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(FIG / "fig2_rankings.png"); plt.close(fig)


# ---------------------------------------------------------------- 3. what is selected
def fig3():
    cats = [("3", "3 bonds apart (sets a torsion)", "#0072B2"), ("4", "4 bonds apart", "#56B4E9"),
            ("5+", "5+ bonds apart", "#A6D4F2"), ("other base", "different base", "#E69F00")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2), sharex=True)
    for ax, (m, title) in zip(axes, MOLS):
        ticks = []
        for y, (col, name) in enumerate([("nearest", "nearest_k2"), ("teacher", "teacher_k2"), ("msg", "msg_k2")]):
            h = ES["selection"][f"{m}/{name}"]["hops"]; left = 0
            for key, _, c in cats:
                ax.barh(-y, h[key] * 100, left=left, color=c, edgecolor="white", linewidth=2, height=0.65)
                if h[key] > 0.07:
                    ax.text(left + h[key] * 50, -y, f"{h[key]:.0%}", ha="center", va="center", fontsize=9,
                            color="white" if key in ("3", "other base") else INK)
                left += h[key] * 100
            hh = ES["selection"][f"{m}/{name}"]["elem"]["heavy-heavy"]
            ticks.append((-y, f"{NAME[col]}  ({hh:.0%} heavy–heavy)"))
        ax.set_yticks(*zip(*ticks)); ax.set_xlim(0, 100); ax.grid(False)
        ax.set_xlabel("% of the extra pairs (k = 2 per atom)")
        ax.set_title(title, fontsize=11, fontweight="normal", color=MUTED)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in cats], [l for _, l, _ in cats], ncol=4,
               loc="lower center", bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("The best rule spends its budget on pairs three bonds apart: torsions a distance-only model can't see",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(FIG / "fig3_selection.png"); plt.close(fig)


# ---------------------------------------------------------------- 4. influence vs distance
def fig4():
    m = "atcg"
    f = np.load(f"runs/edges_blocked/{m}/edges/influence.npz")
    z = np.load("data/md22_AT-AT-CG-CG.npz")["z"]; n = len(z)
    iu = np.triu_indices(n, 1); cand = np.nonzero(f["pool"])[0]
    i, j = iu[0][cand], iu[1][cand]
    I = 0.5 * (f["teacher"][i, j] + f["teacher"][j, i]); d = f["dmed"][i, j]
    nh = (z[i] == 1).astype(int) + (z[j] == 1).astype(int)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for k, (lab, c) in enumerate([("heavy–heavy (C, N, O)", "#D55E00"), ("H–heavy", "#0072B2"), ("H–H", "#999999")]):
        s = nh == k
        ax.scatter(d[s], I[s], s=7, alpha=0.45, color=c, linewidths=0, label=lab)
    for name, mk, lab in (("teacher_k2", "x", "picked by teacher, k=2"), ("msg_k2", "o", "picked by message size, k=2")):
        P = np.load(f"runs/edges_blocked/{m}/edges/pairs_{name}.npy")
        pi = 0.5 * (f["teacher"][P[:, 0], P[:, 1]] + f["teacher"][P[:, 1], P[:, 0]]); pd = f["dmed"][P[:, 0], P[:, 1]]
        ax.scatter(pd, pi, s=26 if mk == "o" else 18, marker=mk, facecolors="none" if mk == "o" else INK,
                   edgecolors=INK, linewidths=0.8, label=lab, zorder=3)
    ax.set_yscale("log"); ax.set_xlabel("median distance (Å)"); ax.set_ylabel("teacher influence ‖∂F_i/∂r_j‖")
    ax.legend(markerscale=1.5, loc="upper right", fontsize=9)
    rho = np.corrcoef(np.argsort(np.argsort(I)), np.argsort(np.argsort(-d)))[0, 1]
    ax.text(0.02, 0.04, f"rank correlation with −distance: {rho:.2f}", transform=ax.transAxes, color=MUTED)
    ax.set_title("Influence is mostly distance plus atom type\n\n", fontsize=13)
    ax.text(0, 1.02, "AT-AT-CG-CG candidate pairs, 3–6 Å. Teacher takes the top of the cloud (heavy-atom pairs);\n"
            "message size takes the H–heavy cluster at 3.1–3.4 Å (pairs three bonds apart)",
            transform=ax.transAxes, color=MUTED, fontsize=9.5)
    fig.tight_layout(); fig.savefig(FIG / "fig4_influence.png"); plt.close(fig)


# ---------------------------------------------------------------- 5. reach vs accuracy
def fig5():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, (m, title) in zip(axes, MOLS):
        R = ES["reach"]
        cx, cy = [], []
        for r in (3, 4, 5, 6):
            s = seeds(m, f"cutoff_rc{r}")
            if s:
                x = 100 * R[f"{m}/cutoff {r} Å"]["stacked neighbour"]; y = np.mean([v[0] for v in s])
                cx.append(x); cy.append(y)
                ax.annotate(f"{r} Å", (x, y), textcoords="offset points", xytext=(6, 4), color=MUTED, fontsize=9)
        ax.plot(cx, cy, "-o", color=C["cutoff"], ms=6, lw=1.5, label="plain cutoffs")
        pts = [(f"3 Å + {nm} k={k}", f"{nm}_k{k}", nm, "o" if k == 2 else "s") for k in (2, 4) for nm in ("nearest", "teacher", "msg")]
        pts += [("3 Å + all pairs", "all", "all", "D"), ("3 Å + chem14", "chem14", "chem", "o"),
                ("3 Å + chem14hb", "chem14hb", "chem", "s")]
        for key, name, col, mk in pts:
            s = seeds(m, name)
            if s and f"{m}/{key}" in R:
                ax.scatter(100 * R[f"{m}/{key}"]["stacked neighbour"], np.mean([v[0] for v in s]), marker=mk, s=55,
                           color=C[col], edgecolors="white", linewidths=1, zorder=3)
        for gname in ("rc3_global", "msg_k4_global"):
            s = seeds(m, gname)
            if s:
                ax.scatter(100, np.mean([v[0] for v in s]), marker="*", s=140, color=C["msg" if "msg" in gname else "cutoff"],
                           edgecolors=INK, linewidths=0.6, zorder=4)
        ax.set_xlabel("reach to stacked neighbour bases (%)")
        ax.set_ylabel("test force MAE (kcal/mol/Å)"); ax.set_xlim(20, 103)
        ax.set_title(title, fontsize=11, fontweight="normal", color=MUTED)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=C["cutoff"], marker="o", label="plain cutoffs 3–6 Å")]
    h += [Line2D([], [], color=C[k], marker="o", ls="", label=NAME[k]) for k in ("nearest", "teacher", "msg", "chem")]
    h += [Line2D([], [], color=MUTED, marker="o", ls="", mfc="white", label="k=2"),
          Line2D([], [], color=MUTED, marker="s", ls="", mfc="white", label="k=4"),
          Line2D([], [], color=C["all"], marker="D", ls="", label="all candidate pairs"),
          Line2D([], [], color=MUTED, marker="*", ls="", ms=12, label="+ global node")]
    fig.legend(handles=h, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("More reach between bases does not buy accuracy", x=0.01, ha="left", fontsize=13, fontweight="bold", y=1.04)
    fig.text(0.01, 0.975, "reach = % of atom pairs in stacked neighbouring bases that can affect each other within the model's 3 layers",
             color=MUTED, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(FIG / "fig5_reach.png"); plt.close(fig)


# ---------------------------------------------------------------- 6. learning curves
def fig6():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (m, title) in zip(axes, MOLS):
        cur = [("cutoff 4 Å", f"runs/edges_blocked/{m}/cutoff_rc4", C["cutoff"], "--"),
               ("cutoff 5 Å", f"runs/edges_blocked/{m}/cutoff_rc5", C["cutoff"], "-"),
               ("3 Å + message size k=2", f"runs/overnight/{m}/msg_k2_s0", C["msg"], "--"),
               ("3 Å + message size k=4", f"runs/overnight/{m}/msg_k4_s0", C["msg"], "-")]
        for lab, d, c, ls in cur:
            L = list(csv.DictReader(open(Path(d) / "log.csv")))
            ep = np.array([int(r["epoch"]) for r in L]); v = np.array([float(r["val_f_mae"]) for r in L])
            v = np.minimum.accumulate(v)  # best-so-far (what the kept checkpoint achieves)
            ax.plot(ep, v, ls=ls, color=c, lw=1.8, label=lab)
        A = json.load(open(Path(cur[0][1]) / "args.json"))
        ax.axvspan(A["max_epochs"] - A["decay_epochs"], A["max_epochs"], color="#F2F2F2", zorder=0)
        ax.text(A["max_epochs"] - A["decay_epochs"] / 2, 0.97, "lr decay", transform=ax.get_xaxis_transform(),
                ha="center", va="top", color=MUTED, fontsize=9)
        ax.set_ylim(0.9 if m == "atat" else 1.5, 3.0); ax.set_xlabel("epoch"); ax.set_ylabel("best validation force MAE")
        ax.set_title(title, fontsize=11, fontweight="normal", color=MUTED)
    axes[0].legend(loc="upper right")
    fig.suptitle("On AT-AT-CG-CG the gap holds through training; on AT-AT the cutoffs are still catching up",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(); fig.savefig(FIG / "fig6_curves.png"); plt.close(fig)


# ---------------------------------------------------------------- 7. MD stability
def fig7():
    rows = [("cutoff 3 Å", "cutoff_rc3", "cutoff"), ("cutoff 4 Å", "cutoff_rc4", "cutoff"),
            ("cutoff 5 Å", "cutoff_rc5", "cutoff"), ("3 Å + nearest k=4", "nearest_k4", "nearest"),
            ("3 Å + teacher k=4", "teacher_k4", "teacher"), ("3 Å + message size k=2", "msg_k2", "msg"),
            ("3 Å + message size k=4", "msg_k4", "msg"), ("3 Å + three bonds apart", "chem14", "chem"),
            ("3 Å + all pairs", "all", "all"), ("cutoff 5 Å, same parameters", "cutoff_rc5_F76", "cutoff"),
            ("cutoff 5 Å, 2× training (AT-AT-CG-CG only)", "cutoff_rc5_long", "cutoff")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for ax, (m, title) in zip(axes, MOLS):
        for y, (lab, name, col) in enumerate(rows):
            for k, s in enumerate((0, 500, 1000)):
                f = Path(f"runs/md/screen300/{m}_{name}_s{s}.json")
                if not f.exists():
                    continue
                J = json.load(open(f)); t = J["broken_at_ps"]
                yy = -y + (k - 1) * 0.18
                if t is None:
                    ax.scatter(10.2, yy, marker=">", s=40, color=C[col], edgecolors=INK, linewidths=0.5, zorder=3)
                else:
                    ax.scatter(t, yy, marker="o", s=40, color=C[col], edgecolors="white", linewidths=0.5, zorder=3)
        ax.axvline(10, color="#CCCCCC", lw=1)
        ax.set_yticks([-y for y in range(len(rows))], [r[0] for r in rows]); ax.set_xlim(0, 10.8)
        ax.set_xlabel("time until a covalent bond breaks (ps)")
        ax.grid(axis="y", visible=False); ax.set_title(title, fontsize=11, fontweight="normal", color=MUTED)
    fig.suptitle("Low force error is not stable MD: most models break a bond within a few ps, the more accurate ones sooner",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", y=1.04)
    fig.text(0.01, 0.975, "Langevin MD at 300 K from 3 test frames per model; ▸ = still intact after 10 ps", color=MUTED, fontsize=9.5)
    fig.tight_layout(); fig.savefig(FIG / "fig7_md.png"); plt.close(fig)


if __name__ == "__main__":
    todo = sys.argv[1:] or ["fig1", "fig2", "fig3", "fig4", "fig5", "fig6", "fig7"]
    for k in todo:
        globals()[k](); print("wrote", k)
