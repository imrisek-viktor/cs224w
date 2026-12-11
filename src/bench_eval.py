"""Time one energy + force evaluation (what an MD step needs) for every trained model of a sweep.

For each model and each call:
  graph  = build the edge list for this configuration: all-pairs distances (fine at 60-118 atoms),
           then keep d < rc, plus (pairs mode) the fixed extra-edge list. The training code passes all
           N^2 pairs to the model and masks inside; here the model only gets the edges it uses, as an
           MD code would.
  model  = forward pass for E, then autograd for F = -dE/dr.
Timings are medians over `--reps` calls, cycling through test configurations, after `--warmup` calls.
Models are interleaved round by round so background load hits them all alike.
A check compares forces from this edge list with the full-graph path used in training (must match).

usage: ./.venv/bin/python src/bench_eval.py --sweep runs/bench/sweep_atcg --device mps --bs 1 --out runs/bench/v3/atcg_mps_bs1.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from train import Model, run_batch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sweep", required=True, help="directory with one run per subdirectory")
ap.add_argument("--device", default="cpu")
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--bs", type=int, default=1, help="configurations per call (1 = one MD step)")
ap.add_argument("--reps", type=int, default=300)
ap.add_argument("--warmup", type=int, default=30)
ap.add_argument("--rounds", type=int, default=3, help="reps are split into this many interleaved rounds")
ap.add_argument("--out", default=None, help="json file for results")
a = ap.parse_args()

torch.set_num_threads(a.threads)
dev = torch.device(a.device)


def sync():
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


runs = sorted(p for p in Path(a.sweep).iterdir() if (p / "test.json").exists() and (p / "best.pt").exists())
A0 = json.load(open(runs[0] / "args.json"))
D = np.load(A0["data"])
S = np.load(A0["split"])
te = S["te"]
z = torch.tensor(D["z"], device=dev)
R = torch.tensor(D["R"][te[:200]], device=dev, dtype=torch.float32)
N = R.shape[1]

models = {}
for p in runs:
    A = json.load(open(p / "args.json"))
    if A.get("pairs") and not Path(A["pairs"]).exists():  # args.json may hold another machine's absolute path
        A["pairs"] = "runs" + A["pairs"].split("/runs", 1)[1]
    T = json.load(open(p / "test.json"))
    pm = None
    if A["mode"] == "pairs":
        P = np.load(A["pairs"])
        pm = np.zeros((N, N), bool)
        pm[P[:, 0], P[:, 1]] = pm[P[:, 1], P[:, 0]] = True
        np.fill_diagonal(pm, False)
    m = Model(A["mode"], A["rc"], A["rl"], A["F"], A["L"], e_shift=0.0, e_scale=1.0, pairs=pm,
              global_node=A.get("global_node", False)).to(dev)
    m.load_state_dict(torch.load(p / "best.pt", map_location=dev))
    m.norms = tuple(T["norms"])
    m.eval()
    for q in m.parameters():
        q.requires_grad_(False)
    extra = torch.as_tensor(pm, device=dev) if pm is not None else None
    models[p.name] = dict(model=m, rc=A["rc"], extra=extra, f_mae=T["f_mae"], params=T["params"])

eye = torch.eye(N, dtype=torch.bool, device=dev)


def graph(pos, rc, extra):
    """pos (B, N, 3) -> src, dst (flattened over the batch), as an MD code would build it each step."""
    d = torch.cdist(pos, pos)
    keep = (d < rc) & ~eye
    if extra is not None:
        keep = keep | extra  # fixed list: no distance search needed for these
    b, i, j = keep.nonzero(as_tuple=True)
    return j + b * N, i + b * N


def step(m, rc, extra, pos):
    src, dst = graph(pos, rc, extra)
    B = pos.shape[0]
    batch = torch.arange(B, device=dev).repeat_interleave(N)
    x = pos.reshape(-1, 3).clone().requires_grad_(True)
    E, _, _ = m(z.repeat(B), x, src, dst, batch, B)
    F = -torch.autograd.grad(E.sum(), x)[0]
    return E, F.reshape(B, N, 3), len(src)


# --- correctness: same forces as the full-graph path used in training ---
cache = {}
for name, M in models.items():
    _, F_ref, _, _ = run_batch(M["model"], z, R, np.arange(4), dev, cache, need_graph=False)
    _, F_new, _ = step(M["model"], M["rc"], M["extra"], R[:4])
    err = (F_ref - F_new).abs().max().item()
    assert err < 1e-3, f"{name}: forces differ by {err}"


def batches(k):
    i = (k * a.bs) % (len(R) - a.bs)
    return R[i:i + a.bs]


res = {n: dict(graph=[], model=[], edges=[]) for n in models}
for name, M in models.items():  # warmup
    for k in range(a.warmup):
        step(M["model"], M["rc"], M["extra"], batches(k))
per_round = a.reps // a.rounds
for r in range(a.rounds):
    for name, M in models.items():
        for k in range(per_round):
            pos = batches(k)
            sync(); t0 = time.perf_counter()
            src, dst = graph(pos, M["rc"], M["extra"])
            sync(); t1 = time.perf_counter()
            B = pos.shape[0]
            batch = torch.arange(B, device=dev).repeat_interleave(N)
            x = pos.reshape(-1, 3).clone().requires_grad_(True)
            E, _, _ = M["model"](z.repeat(B), x, src, dst, batch, B)
            F = -torch.autograd.grad(E.sum(), x)[0]
            sync(); t2 = time.perf_counter()
            res[name]["graph"].append(t1 - t0)
            res[name]["model"].append(t2 - t1)
            res[name]["edges"].append(len(src) / B)

out = {}
print(f"{a.sweep}  device={a.device} threads={a.threads} bs={a.bs} reps={a.reps}  (ms per call, median)")
print(f"{'model':16s} {'edges':>7s} {'graph':>7s} {'E+F':>7s} {'total':>7s} {'ms/config':>9s} {'f_mae':>6s}")
for name, r in res.items():
    g, mo = np.median(r["graph"]) * 1e3, np.median(r["model"]) * 1e3
    tot = np.median(np.add(r["graph"], r["model"])) * 1e3
    out[name] = dict(edges=float(np.mean(r["edges"])), graph_ms=g, model_ms=mo, total_ms=tot,
                     ms_per_config=tot / a.bs, f_mae=models[name]["f_mae"], params=models[name]["params"],
                     total_ms_p10=float(np.percentile(np.add(r["graph"], r["model"]), 10) * 1e3),
                     total_ms_p90=float(np.percentile(np.add(r["graph"], r["model"]), 90) * 1e3))
    print(f"{name:16s} {out[name]['edges']:7.0f} {g:7.2f} {mo:7.2f} {tot:7.2f} {tot / a.bs:9.3f} "
          f"{models[name]['f_mae']:6.3f}")
if a.out:
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(args=vars(a), results=out), open(a.out, "w"), indent=2)
    print("wrote", a.out)
