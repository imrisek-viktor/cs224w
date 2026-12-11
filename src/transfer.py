"""Transfer AT-AT -> AT-AT-CG-CG: does AT-AT pretraining save labels / training on AT-AT-CG-CG?

One run = one (method, N, seed) cell. Uses the blocked split (data/<name>_split_transfer.npz, from
src/blocked_split.py) so test frames are >= 50 MD steps from any training frame.

methods
  scratch   random init (target-data e_scale / neighbour norms, like train.py)
  finetune  init from a pretrained checkpoint (source-data e_scale / norms, so step 0 = zero-shot model),
            all weights trained
  frozen    as finetune, but the embedding and the first --freeze interaction layers stay fixed
  zeroshot  same as finetune; run with --steps 0 so only the energy offset is fit (on the N training frames)

Training is step-based (not epoch-based) so small N gets enough updates: Adam, linear warmup then
cosine to 1e-6 over --steps, validation every --eval_every steps, best-validation weights evaluated on
the test set. Fine-tuned models first get a scalar energy offset fit on the training frames (the
composition differs from AT-AT, so energies are shifted; forces are unaffected).

Outputs in --out: args.json, log.csv (step, time, lr, train_loss, val_f_mae, val_e_mae), best.pt,
test.json (force/energy MAE, per-nucleobase force MAE, A/T force MAE by distance to nearest C/G atom).

usage: ./.venv/bin/python src/transfer.py --method finetune --ntrain 100 --seed 0 --steps 6000 \
         --device mps --out runs/transfer/finetune_n100_s0
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import train as T  # noqa: E402
from fragments import base_labels, fragment_file  # noqa: E402

SOURCE_NTRAIN = 3000  # the pretrained model (runs/h1/cutoff_rc5) used the first 3000 frames of the random split


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="data/md22_AT-AT-CG-CG.npz", help="target molecule")
    ap.add_argument("--source", default="data/md22_AT-AT.npz", help="pretraining data (for e_scale / norms)")
    ap.add_argument("--init", default="runs/h1/cutoff_rc5/best.pt", help="pretrained checkpoint")
    ap.add_argument("--method", choices=["scratch", "finetune", "frozen", "zeroshot"], required=True)
    ap.add_argument("--freeze", type=int, default=1, help="frozen: number of interaction layers kept fixed")
    ap.add_argument("--ntrain", type=int, required=True, help="N, target training configurations")
    ap.add_argument("--nval", type=int, default=500)
    ap.add_argument("--steps", type=int, default=10000, help="gradient steps (0 = evaluate only)")
    ap.add_argument("--eval_every", type=int, default=0, help="0 -> steps // 40")
    ap.add_argument("--warmup", type=float, default=0.02, help="fraction of steps")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--wE", type=float, default=1.0)
    ap.add_argument("--wF", type=float, default=1.0)
    ap.add_argument("--clip", type=float, default=1000.0)
    ap.add_argument("--rc", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", required=True)
    return ap.parse_args(argv)


def transfer_split(data_path, ntrain, nval, seed):
    """Frames from the blocked split file: N training frames (nested in N for a given seed), nval validation
    frames (the same for every run) and all test frames."""
    S = np.load(Path(data_path).with_name(Path(data_path).stem + "_split_transfer.npz"))
    tr = np.random.default_rng(seed).permutation(S["train_pool"])[:ntrain]
    va = np.random.default_rng(999).permutation(S["val"])[:nval]
    return tr, va, S["test"]


def make_model(a, D, tr, dev):
    """Cutoff model for the method. Pretrained models keep the source data's e_scale and neighbour norms, so
    before any training they compute exactly what the AT-AT model computes."""
    if a.method == "scratch":
        return T.build_model("cutoff", a.rc, 24.0, 64, 3, D, tr, device=dev)
    Src = np.load(a.source)
    tr_src = T.random_split(len(Src["E"]), SOURCE_NTRAIN, 0, 0)[0]
    model = T.build_model("cutoff", a.rc, 24.0, 64, 3, Src, tr_src, device=dev)
    model.load_state_dict(torch.load(a.init, map_location=dev))
    if a.method == "frozen":
        for p in list(model.emb.parameters()) + [p for l in model.layers[:a.freeze] for p in l.parameters()]:
            p.requires_grad_(False)
    return model


def predict_E(model, z, R, idxs, dev, pc):
    model.eval(); Es = []
    for b in range(0, len(idxs), 16):
        E, _, _, _ = T.run_batch(model, z, R, idxs[b:b + 16], dev, pc, need_graph=False)
        Es.append(E.detach())
    model.train()
    return torch.cat(Es)


def warmup_cosine(a):
    """LR multiplier per step: linear warmup over --warmup of the steps, then cosine to 1e-6 (absolute)."""
    nwarm = max(1, int(a.warmup * a.steps))
    return lambda s: min(1.0, (s + 1) / nwarm) * max(
        1e-6 / a.lr, 0.5 * (1 + math.cos(math.pi * min(1.0, max(0, s - nwarm) / max(1, a.steps - nwarm)))))


def test_report(model, z, R, Fr, Er_c, te, D, data_path, dev, pc):
    """Force / energy MAE on the test frames, per nucleobase, and for A/T atoms by distance to the nearest
    C/G atom (median test geometry)."""
    model.eval(); errs, eae = [], 0.0
    for b in range(0, len(te), 16):
        idx = te[b:b + 16]
        E, F, _, _ = T.run_batch(model, z, R, idx, dev, pc, need_graph=False)
        errs.append((F.detach() - Fr[idx]).abs().cpu().numpy())
        eae += (E.detach() - Er_c[idx]).abs().sum().item()
    err = np.concatenate(errs).mean((0, 2))  # per-atom force MAE over test frames

    lab = base_labels(D["z"], np.load(fragment_file(data_path)))
    at = np.isin(lab, ["A", "T"])
    Rm = np.median(D["R"][te[:200]], 0)
    dmin = np.linalg.norm(Rm[:, None] - Rm[None], axis=-1)[:, ~at].min(1)
    bins = [(lo, hi) for lo, hi in [(0, 3.5), (3.5, 5), (5, 7), (7, 99)] if (at & (dmin >= lo) & (dmin < hi)).any()]
    return {"f_mae": float(err.mean()), "e_mae": eae / len(te),
            "per_base": {b: float(err[lab == b].mean()) for b in "ATCG"},
            "AT_by_dist_to_CG": {f"{lo}-{hi}": float(err[at & (dmin >= lo) & (dmin < hi)].mean()) for lo, hi in bins}}


def main():
    a = parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if (out / "test.json").exists():
        print(f"{out} already finished, skipping"); sys.exit(0)
    json.dump(vars(a), open(out / "args.json", "w"), indent=2)
    dev = torch.device(a.device)

    # ---- data ----
    D = np.load(a.data)
    tr, va, te = transfer_split(a.data, a.ntrain, a.nval, a.seed)
    z = torch.tensor(D["z"], device=dev)
    R = torch.tensor(D["R"], device=dev)
    Fr = torch.tensor(D["F"], device=dev)
    Er_c = torch.tensor(D["E"] - D["E"][tr].mean(), dtype=torch.float32, device=dev)  # centered on train mean
    n_atoms = R.shape[1]

    # ---- model; pretrained models get a scalar energy offset (fixed composition -> one constant) ----
    model, pc = make_model(a, D, tr, dev), {}
    if a.method != "scratch":
        model.e_shift = float((Er_c[tr] - predict_E(model, z, R, tr, dev, pc)).mean())

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=a.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(a))
    eval_every = a.eval_every or max(1, a.steps // 40)
    print(f"method={a.method} N={a.ntrain} seed={a.seed} steps={a.steps} eval_every={eval_every} "
          f"trainable={sum(p.numel() for p in params)} norms={model.norms} e_shift={model.e_shift:.2f}", flush=True)

    # ---- training: validate every eval_every steps, keep the best weights ----
    log = open(out / "log.csv", "w", newline="")
    w = csv.writer(log); w.writerow(["step", "time_s", "lr", "train_loss", "val_f_mae", "val_e_mae"])
    t0, best, lsum, nb = time.time(), float("inf"), 0.0, 0

    def validate(step):
        nonlocal best, lsum, nb
        v = T.evaluate(model, z, R, Fr, Er_c, va, dev, 16, pc)
        T.free_device_cache(dev)
        w.writerow([step, round(time.time() - t0, 1), opt.param_groups[0]["lr"], lsum / max(nb, 1),
                    v["f_mae"], v["e_mae"]]); log.flush()
        lsum, nb = 0.0, 0
        if v["f_mae"] < best:
            best = v["f_mae"]
            torch.save({"model": model.state_dict(), "e_shift": model.e_shift}, out / "best.pt")
        return v

    v = validate(0)
    print(f"step 0 val F {v['f_mae']:.3f}", flush=True)
    rng = np.random.default_rng(a.seed + 1)
    order, pos = rng.permutation(tr), 0
    for step in range(1, a.steps + 1):
        if pos + a.bs > len(order):  # reshuffle at the end of each pass (batch = min(bs, N))
            order, pos = rng.permutation(tr), 0
        idx = order[pos:pos + a.bs]; pos += a.bs
        E, F, _, _ = T.run_batch(model, z, R, idx, dev, pc, need_graph=True)
        loss = a.wE * (((E - Er_c[idx]) / n_atoms) ** 2).mean() + a.wF * ((F - Fr[idx]) ** 2).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, a.clip)
        opt.step(); sched.step()
        lsum += loss.item(); nb += 1
        if step % eval_every == 0 or step == a.steps:
            v = validate(step)
            if step % (eval_every * 5) == 0 or step == a.steps:
                print(f"step {step} {time.time() - t0:.0f}s lr {opt.param_groups[0]['lr']:.2e} "
                      f"val F {v['f_mae']:.3f} (best {best:.3f})", flush=True)

    # ---- test: best-validation weights ----
    ck = torch.load(out / "best.pt", map_location=dev)
    model.load_state_dict(ck["model"]); model.e_shift = ck["e_shift"]
    res = test_report(model, z, R, Fr, Er_c, te, D, a.data, dev, pc)
    res = {"f_mae": res["f_mae"], "e_mae": res["e_mae"], "best_val_f_mae": best, "per_base": res["per_base"],
           "AT_by_dist_to_CG": res["AT_by_dist_to_CG"], "steps": a.steps, "time_s": time.time() - t0,
           "ntest": len(te)}
    json.dump(res, open(out / "test.json", "w"), indent=2)
    print("TEST", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
