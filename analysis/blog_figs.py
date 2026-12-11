"""Two blog figures, in the style of the report draft's Figure 3.

  figs/blog_fig3_edges.png        test force error vs edges per molecule; adds the three-bonds-apart list and the
                                  cutoffs widened to the same parameter count (F=76)
  figs/blog_fig_three_bonds.png   the three-bonds-apart rule against the learned ranking, its controls,
                                  and other bond counts

Values are means over seeds (dots show each seed); edges are directed edges per configuration, from the timing
benchmark where the model was timed (runs/bench/v3), otherwise counted on 200 test frames.
usage: ./.venv/bin/python analysis/blog_figs.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

FIG = Path("figs"); FIG.mkdir(exist_ok=True)
TOPS = ("edges_blocked", "overnight", "overnight2", "overnight3", "overnight4", "overnight5")
MOL = {"atat": ("AT-AT (60 atoms)", "data/md22_AT-AT.npz", "data/md22_AT-AT_split.npz"),
       "atcg": ("AT-AT-CG-CG (118 atoms)", "data/md22_AT-AT-CG-CG.npz", "data/md22_AT-AT-CG-CG_split.npz")}
C = {"cutoff": "#8C8C8C", "random": "#B9A6D6", "all": "#333333", "nearest": "#2E9E5B", "teacher": "#E8A33D",
     "msg": "#2F6DB5", "chem": "#C62F3B", "control": "#BDBDBD"}
INK, MUTED = "#222222", "#666666"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#999999", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": "#E6E6E6",
                     "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})


def runs(m, name):
    """Run directories of every seed of `name` at the default length (no _long, no short k=2 sweeps)."""
    out, seen = [], set()
    for top in TOPS:
        for d in [Path(f"runs/{top}/{m}/{name}")] + sorted(Path(f"runs/{top}/{m}").glob(f"{name}_s[0-9]")):
            if (d / "test.json").exists():
                seed = json.load(open(d / "args.json")).get("seed", 0)
                if seed not in seen:
                    seen.add(seed); out.append(d)
    return out


def mae(m, name):
    return [json.load(open(d / "test.json"))["f_mae"] for d in runs(m, name)]


_frames, _bench = {}, {}
def n_edges(m, name):
    """Edge count from the timing benchmark (runs/bench/v3) when it has the model, as quoted in the text.
    Otherwise cutoff edges (benchmark value at 3 Å, else counted on test frames) + both directions of the
    listed pairs closer than rl (test frames)."""
    if m not in _bench:
        _bench[m] = {k: v["edges"] for k, v in json.load(open(f"runs/bench/v3/{m}_cpu_bs1.json"))["results"].items()}
    base = name.replace("_F76", "")
    if base in _bench[m]:
        return _bench[m][base]
    if m not in _frames:
        D = np.load(MOL[m][1]); te = np.load(MOL[m][2])["te"]
        x = D["R"][te[np.linspace(0, len(te) - 1, 200).astype(int)]]
        _frames[m] = np.linalg.norm(x[:, :, None] - x[:, None], axis=-1)
    d = _frames[m]
    A = json.load(open(runs(m, name)[0] / "args.json"))
    e = _bench[m]["cutoff_rc3"] if A["rc"] == 3.0 else ((d < A["rc"]).sum((1, 2)) - d.shape[1]).mean()
    if A["mode"] == "pairs":
        p = A["pairs"]; p = p if Path(p).exists() else "runs" + p.split("/runs", 1)[1]
        P = np.load(p)
        e += 2 * (d[:, P[:, 0], P[:, 1]] < A["rl"]).sum(1).mean()
    return e


# ---------------------------------------------------------------- figure 3: error vs edges
def fig_edges():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, m in zip(axes, ("atat", "atcg")):
        rs = (3, 4, 5) + ((6,) if m == "atcg" else ())
        cx = [n_edges(m, f"cutoff_rc{r}") for r in rs]; cy = [np.mean(mae(m, f"cutoff_rc{r}")) for r in rs]
        ax.plot(cx, cy, "-o", color=C["cutoff"], ms=6, lw=1.3, zorder=2)
        for r, x, y in zip(rs, cx, cy):
            ax.annotate(f"{r} Å", (x, y), textcoords="offset points", xytext=(4, 6), color=MUTED, fontsize=9)
        for r in (4, 5):
            v = mae(m, f"cutoff_rc{r}_F76")
            ax.scatter(n_edges(m, f"cutoff_rc{r}"), np.mean(v), s=40, facecolors="white", edgecolors=C["cutoff"],
                       linewidths=1.4, zorder=3)
        pts = [("random_k4", "random", "X", 45), ("all", "all", "D", 40), ("nearest_k4", "nearest", "s", 42),
               ("teacher_k4", "teacher", "^", 50), ("msg_k4", "msg", "o", 45), ("chem14", "chem", "*", 190)]
        for name, c, mk, s in pts:
            ax.scatter(n_edges(m, name), np.mean(mae(m, name)), marker=mk, s=s, color=C[c], zorder=4,
                       edgecolors="white" if mk != "*" else INK, linewidths=0.5 if mk == "*" else 0.8)
        x14, y14 = n_edges(m, "chem14"), np.mean(mae(m, "chem14"))
        ax.annotate("3 bonds apart", (x14, y14), textcoords="offset points", xytext=(0, 12 if m == "atat" else -18), ha="center",
                    color=C["chem"], fontsize=9.5, fontweight="bold")
        ax.set_title(MOL[m][0], fontsize=11)
        ax.set_xlabel("edges per configuration"); ax.set_ylabel("test force MAE (kcal/mol/Å)")
        ax.set_ylim(0.95, 2.45)
    h = [Line2D([], [], color=C["cutoff"], marker="o", lw=1.3, label="cutoff only"),
         Line2D([], [], color=C["cutoff"], marker="o", ls="", mfc="white", mew=1.4,
                label="cutoff, same parameters as ours"),
         Line2D([], [], color=C["random"], marker="X", ls="", ms=7, label="3 Å + 4 random"),
         Line2D([], [], color=C["all"], marker="D", ls="", label="3 Å + all candidate pairs"),
         Line2D([], [], color=C["nearest"], marker="s", ls="", label="3 Å + 4 nearest"),
         Line2D([], [], color=C["teacher"], marker="^", ls="", ms=7, label="3 Å + 4 by influence"),
         Line2D([], [], color=C["msg"], marker="o", ls="", label="3 Å + 4 by message size"),
         Line2D([], [], color=C["chem"], marker="*", ls="", ms=13, mec=INK, mew=0.5,
                label="3 Å + all pairs 3 bonds apart (≈2 per atom)")]
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1), fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "blog_fig3_edges.png"); plt.close(fig)


# ---------------------------------------------------------------- three bonds apart
ROWS = [  # label, run name, colour; None = gap
    ("cutoff 3 Å, no extra edges", "cutoff_rc3", "cutoff"),
    ("cutoff 5 Å, same parameters as ours", "cutoff_rc5_F76", "cutoff"),
    None,
    ("+ 2 per atom by message size", "msg_k2", "msg"),
    ("+ all pairs 3 bonds apart", "chem14", "chem"),
    None,
    ("+ random pairs in a base, same count", "baserand", "control"),
    ("+ 3 bonds apart and message size's picks", "chem14msg", "chem"),
    None,
    ("+ pairs exactly 4 bonds apart", "chem4", "chem"),
    ("+ pairs 3 or 4 bonds apart", "chem15", "chem"),
    ("+ pairs 3 to 5 bonds apart", "chem16", "chem"),
]


def fig_three_bonds():
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.0), sharey=True)
    for ax, m in zip(axes, ("atat", "atcg")):
        y, ticks, labels = 0, [], []
        for row in ROWS:
            if row is None:
                y += 0.6; continue
            lab, name, c = row
            v = mae(m, name); mean = np.mean(v)
            light = name in ("chem4", "chem14msg")
            ax.barh(-y, mean, height=0.72, color=C[c], alpha=0.45 if light else 1.0, edgecolor="white", lw=1.5)
            ax.scatter(v, [-y] * len(v), s=12, color=INK, zorder=3, linewidths=0)
            ax.text(max(v) + 0.06, -y, f"{mean:.2f}" + ("" if len(v) > 1 else "*"), va="center", fontsize=9,
                    color=INK if name == "chem14" else MUTED, fontweight="bold" if name == "chem14" else "normal",
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"), zorder=4)
            ticks.append(-y); labels.append(lab); y += 1
        ref = np.mean(mae(m, "cutoff_rc5_F76"))
        ax.axvline(ref, color=C["cutoff"], ls="--", lw=1, zorder=1)
        ax.set_yticks(ticks, labels)
        ax.set_xlim(0, 2.6); ax.grid(axis="y", visible=False)
        ax.set_title(MOL[m][0], fontsize=11); ax.set_xlabel("test force MAE (kcal/mol/Å)")
    for t in axes[0].get_yticklabels():
        if "3 bonds apart" == t.get_text()[-13:]:
            t.set_color(C["chem"]); t.set_fontweight("bold")
    fig.text(0.99, -0.02, "All extra pairs are beyond 3 Å. Bars: mean of two runs (dots); * one run. "
             "Dashed: 5 Å cutoff with as many parameters as ours.", ha="right", fontsize=8.5, color=MUTED)
    fig.tight_layout()
    fig.savefig(FIG / "blog_fig_three_bonds.png"); plt.close(fig)


if __name__ == "__main__":
    fig_edges(); fig_three_bonds()
    for m in ("atat", "atcg"):
        for n in ("cutoff_rc3", "cutoff_rc4", "cutoff_rc5", "msg_k4", "chem14", "chem15"):
            if runs(m, n):
                print(m, n, f"{n_edges(m, n):.0f} edges", [round(x, 3) for x in mae(m, n)])
