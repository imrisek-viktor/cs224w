"""Molecular dynamics with a trained model: stability check + trajectory for figures.

Starts from a test configuration, draws Maxwell-Boltzmann velocities at --T, and integrates with
  nve       velocity Verlet (total energy should stay constant: drift measures force/energy consistency)
  langevin  BAOAB Langevin thermostat at --T (long runs: does the molecule stay intact?)
Each step builds the graph like an MD code would: distances, d < rc, plus the fixed extra-edge list.

Units: kcal/mol, Å, amu, ps. a [Å/ps²] = 418.4 · F [kcal/mol/Å] / m [amu].
Stability, every --log steps:
  bond  largest relative change of a covalent bond length (reference: median over training frames)
  dmin  smallest interatomic distance
A bond counts as broken once it is > 1.5x its reference; the run stops 0.5 ps later.
Writes <out>.xyz (every --save steps), <out>.npz (time series) and <out>.json (summary, also printed).

usage: ./.venv/bin/python src/md.py runs/edges_blocked/atcg/teacher_k4 --mode langevin --ps 20 --out runs/md/atcg_teacher_k4
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from fragments import R_COV, SYM, fragments  # noqa: E402
from train import Model  # noqa: E402

MASS = {1: 1.008, 6: 12.011, 7: 14.007, 8: 15.999, 16: 32.06}
KB = 0.0019872041  # kcal/mol/K
ACC = 418.4  # (kcal/mol/Å/amu) -> Å/ps²

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--mode", choices=["nve", "langevin"], default="langevin")
ap.add_argument("--T", type=float, default=400.0, help="K (MD22 nucleic acids were sampled at ~400-500 K)")
ap.add_argument("--dt", type=float, default=0.5, help="fs")
ap.add_argument("--ps", type=float, default=10.0, help="simulated time")
ap.add_argument("--gamma", type=float, default=1.0, help="Langevin friction, 1/ps")
ap.add_argument("--start", type=int, default=0, help="index into the test frames")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--save", type=int, default=40, help="write a frame every N steps")
ap.add_argument("--log", type=int, default=20)
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--out", required=True)
a = ap.parse_args()
torch.set_num_threads(a.threads)
torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)

run = Path(a.run)
A = json.load(open(run / "args.json")); T = json.load(open(run / "test.json"))
if A.get("pairs") and not Path(A["pairs"]).exists():  # args.json may hold another machine's absolute path
    A["pairs"] = "runs" + A["pairs"].split("/runs", 1)[1]
D = np.load(A["data"]); S = np.load(A["split"]); tr, te = S["tr"], S["te"]
z_np = D["z"]; n = len(z_np)
pm = None
if A["mode"] == "pairs":
    P = np.load(A["pairs"]); pm = np.zeros((n, n), bool)
    pm[P[:, 0], P[:, 1]] = pm[P[:, 1], P[:, 0]] = True
e_scale = float(np.sqrt((D["F"][tr] ** 2).mean()))  # as in train.py; not stored in the checkpoint
model = Model(A["mode"], A["rc"], A["rl"], A["F"], A["L"], e_shift=0.0, e_scale=e_scale, pairs=pm,
              global_node=A.get("global_node", False))
model.load_state_dict(torch.load(run / "best.pt", map_location="cpu")); model.eval()
model.norms = tuple(T["norms"])
for q in model.parameters():
    q.requires_grad_(False)
z = torch.tensor(z_np)
extra = torch.as_tensor(pm) if pm is not None else None
eye = torch.eye(n, dtype=torch.bool)
batch = torch.zeros(n, dtype=torch.long)


def energy_forces(x_np):
    x = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
    d = torch.cdist(x[None], x[None])[0]
    keep = (d < model.rc) & ~eye
    if extra is not None:
        keep = keep | extra
    i, j = keep.nonzero(as_tuple=True)
    E, _, _ = model(z, x, j, i, batch, 1)
    F = -torch.autograd.grad(E.sum(), x)[0]
    return float(E), F.numpy().astype(np.float64)


# reference covalent bonds (median over training frames)
frag, dref = fragments(z_np, D["R"][tr])
rc_ = np.array([R_COV[int(t)] for t in z_np])
bonded = np.triu((dref < rc_[:, None] + rc_[None] + 0.4), 1)
bi, bj = np.nonzero(bonded); b0 = dref[bi, bj]

m = np.array([MASS[int(t)] for t in z_np])[:, None]
x = D["R"][te[a.start]].astype(np.float64)
v = rng.normal(size=x.shape) * np.sqrt(KB * a.T / m * ACC)  # Å/ps
v -= (m * v).sum(0) / m.sum()  # no centre-of-mass drift
dt = a.dt * 1e-3
nsteps = int(round(a.ps / dt))
E, F = energy_forces(x)

out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
xyz = open(f"{out}.xyz", "w")


def write_frame(x, t):
    xyz.write(f"{n}\nt={t:.3f} ps\n")
    for k in range(n):
        xyz.write(f"{SYM[int(z_np[k])]} {x[k, 0]:.4f} {x[k, 1]:.4f} {x[k, 2]:.4f}\n")


log = {k: [] for k in ("t", "epot", "ekin", "etot", "temp", "bond", "dmin", "fmax")}
c1 = np.exp(-a.gamma * dt); c2 = np.sqrt((1 - c1 ** 2) * KB * a.T / m * ACC)
broken_at, t0 = None, time.time()
for s in range(nsteps + 1):
    if s % a.log == 0:
        ek = 0.5 * (m * v ** 2).sum() / ACC
        d = np.linalg.norm(x[:, None] - x[None], axis=-1); d[np.diag_indices(n)] = np.inf
        bond = np.abs(np.linalg.norm(x[bi] - x[bj], axis=1) / b0 - 1).max()
        for k, val in zip(log, (s * dt, E, ek, E + ek, 2 * ek / (3 * n * KB), bond, d.min(),
                                np.linalg.norm(F, axis=1).max())):
            log[k].append(val)
        if broken_at is None and bond > 0.5:
            broken_at = s * dt
            print(f"bond broken at {broken_at:.2f} ps (relative change {bond:.2f})", flush=True)
    if s % a.save == 0:
        write_frame(x, s * dt)
    if s == nsteps or (broken_at is not None and s * dt > broken_at + 0.5):
        break
    if a.mode == "nve":  # velocity Verlet
        v += 0.5 * dt * ACC * F / m
        x += dt * v
        E, F = energy_forces(x)
        v += 0.5 * dt * ACC * F / m
    else:  # BAOAB
        v += 0.5 * dt * ACC * F / m
        x += 0.5 * dt * v
        v = c1 * v + c2 * rng.normal(size=v.shape)
        x += 0.5 * dt * v
        E, F = energy_forces(x)
        v += 0.5 * dt * ACC * F / m
xyz.close()

L = {k: np.array(val) for k, val in log.items()}
np.savez(f"{out}.npz", **L, broken_at=-1 if broken_at is None else broken_at, args=json.dumps(vars(a)))
wall = time.time() - t0
summary = dict(run=str(run), mode=a.mode, T=a.T, ps_done=float(L["t"][-1]), stable=broken_at is None,
               broken_at_ps=broken_at, max_bond_change=float(L["bond"].max()), min_dist=float(L["dmin"].min()),
               mean_temp=float(L["temp"][len(L["temp"]) // 5:].mean()),
               etot_drift_kcal_per_ps=float(np.polyfit(L["t"], L["etot"], 1)[0]) if a.mode == "nve" else None,
               etot_sd=float(L["etot"].std()) if a.mode == "nve" else None,
               ms_per_step=1e3 * wall / max(1, int(L["t"][-1] / dt)))
json.dump(summary, open(f"{out}.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
