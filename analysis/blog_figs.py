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
    """Blog Figure 3: plain cutoffs (line) and the 3 Å graph plus extra edges (markers). Matches the draft's style:
    Okabe-Ito colours, black axes, legend underneath; no parameter-matched cutoffs or all-candidate control."""
    col = {"cutoff": "#8A8F99", "random": "#B9A6D6", "nearest": "#009E73", "teacher": "#E69F00",
           "msg": "#0072B2", "chem": "#C8382B"}
    with plt.rc_context({"axes.edgecolor": "black", "xtick.color": "black", "ytick.color": "black",
                         "axes.labelcolor": "black", "font.size": 11, "grid.color": "#E8E8E8"}):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
        for ax, m in zip(axes, ("atat", "atcg")):
            rs = (3, 4, 5) + ((6,) if m == "atcg" else ())
            cx = [n_edges(m, f"cutoff_rc{r}") for r in rs]; cy = [np.mean(mae(m, f"cutoff_rc{r}")) for r in rs]
            ax.plot(cx, cy, "-o", color=col["cutoff"], ms=8, lw=1.6, zorder=2)
            for r, x, y in zip(rs, cx, cy):
                ax.annotate(f"{r} Å", (x, y), textcoords="offset points", xytext=(6, 8), color=col["cutoff"],
                            fontsize=11)
            for name, c, mk, s in (("random_k4", "random", "X", 110), ("nearest_k4", "nearest", "s", 90),
                                   ("teacher_k4", "teacher", "^", 100), ("msg_k4", "msg", "o", 90),
                                   ("chem14", "chem", "*", 260)):
                ax.scatter(n_edges(m, name), np.mean(mae(m, name)), marker=mk, s=s, color=col[c], zorder=4,
                           edgecolors="white", linewidths=0.6)
            ax.set_title(MOL[m][0], fontsize=13)
            ax.set_xlabel("edges per molecule", fontsize=12); ax.set_ylabel("test force MAE (kcal/mol/Å)", fontsize=12)
            ax.set_ylim(0.9, 2.5)
            ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(100 if m == "atat" else 500))
        h = [Line2D([], [], color=col["cutoff"], marker="o", ms=8, lw=1.6, label="cutoff only"),
             Line2D([], [], color=col["random"], marker="X", ls="", ms=9, label="3 Å + 4 random"),
             Line2D([], [], color=col["nearest"], marker="s", ls="", ms=8, label="3 Å + 4 nearest"),
             Line2D([], [], color=col["teacher"], marker="^", ls="", ms=9, label="3 Å + 4 by influence"),
             Line2D([], [], color=col["msg"], marker="o", ls="", ms=8, label="3 Å + 4 by message size"),
             Line2D([], [], color=col["chem"], marker="*", ls="", ms=14, label="3 Å + three bonds apart")]
        fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.13), fontsize=11,
                   columnspacing=2.0, handletextpad=0.6)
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


# ---------------------------------------------------------------- transfer AT-AT -> AT-AT-CG-CG
def fig_transfer():
    """Test force MAE on AT-AT-CG-CG vs number of training configurations: from scratch vs fine-tuned from the AT-AT
    5 Å model, same number of steps per N (runs/transfer, mean over seeds, dots = seeds). Log-scale x axis."""
    import glob
    Ns = (25, 50, 100, 250, 500, 1000, 2000)
    col = {"scratch": "#8A8F99", "finetune": "#0072B2"}
    lab = {"scratch": "trained from scratch", "finetune": "fine-tuned from the AT-AT model"}
    with plt.rc_context({"axes.edgecolor": "black", "xtick.color": "black", "ytick.color": "black",
                         "axes.labelcolor": "black", "font.size": 11, "grid.color": "#E8E8E8"}):
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        for kind in ("scratch", "finetune"):
            means = []
            for n in Ns:
                v = [json.load(open(f))["f_mae"] for f in sorted(glob.glob(f"runs/transfer/{kind}_n{n}_s[0-9]/test.json"))]
                means.append(np.mean(v))
                ax.scatter([n] * len(v), v, s=10, color=col[kind], alpha=0.45, zorder=2, linewidths=0)
            ax.plot(Ns, means, "-o", color=col[kind], ms=7, lw=1.8, label=lab[kind], zorder=3)
            for n, m in zip(Ns, means):
                if n in (25, 2000):
                    ax.annotate(f"{m:.2f}", (n, m), textcoords="offset points", xytext=(0, 9), ha="center",
                                fontsize=10, color=col[kind])
        ax.set_xscale("log"); ax.set_xticks(Ns); ax.set_xticklabels([str(n) for n in Ns])
        ax.minorticks_off()
        ax.set_xlabel("AT-AT-CG-CG training configurations, N (log scale)", fontsize=12)
        ax.set_ylabel("test force MAE (kcal/mol/Å)", fontsize=12)
        ax.set_ylim(0, 8.6)
        ax.legend(loc="upper right", frameon=False, fontsize=11)
        fig.tight_layout()
        fig.savefig(FIG / "blog_fig_transfer.png"); plt.close(fig)


if __name__ == "__main__":
    fig_edges(); fig_three_bonds(); fig_transfer()
    for m in ("atat", "atcg"):
        for n in ("cutoff_rc3", "cutoff_rc4", "cutoff_rc5", "msg_k4", "chem14", "chem15"):
            if runs(m, n):
                print(m, n, f"{n_edges(m, n):.0f} edges", [round(x, 3) for x in mae(m, n)])
