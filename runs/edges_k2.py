"""Short k=2 comparison of edge rankings (blocked split, seed 0), all 8 runs at once on the GPU.

Rankings (pool and files from runs/edges_blocked/<m>/edges): teacher influence, nearest, nearest-heavy
(nearest pairs of heavy atoms first), msg (message size in the trained all-pairs model, src/prune_score.py).
Shortened schedule so everything finishes in ~3 h: AT-AT 500 epochs (decay 100), AT-AT-CG-CG 400 (decay 80).
Compare these runs with each other, not with the full-length runs in runs/edges_blocked.
usage: nohup caffeinate -i ./.venv/bin/python runs/edges_k2.py > runs/edges_k2/launch.log 2>&1 &
"""
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "runs/edges_k2"
MOL = {"atat": ("data/md22_AT-AT.npz", "data/md22_AT-AT_split.npz", 500, 100),
       "atcg": ("data/md22_AT-AT-CG-CG.npz", "data/md22_AT-AT-CG-CG_split.npz", 400, 80)}
procs = []
for m, (data, split, ep, dec) in MOL.items():
    for meth in ("teacher", "nearest", "nheavy", "msg"):
        out = OUT / m / f"{meth}_k2"; out.mkdir(parents=True, exist_ok=True)
        if (out / "test.json").exists():
            continue
        pairs = ROOT / f"runs/edges_blocked/{m}/edges/pairs_{meth}_k2.npy"
        cmd = [sys.executable, "src/train.py", "--data", data, "--split", split, "--L", "3", "--lr", "5e-4",
               "--sched", "wsd", "--max_epochs", str(ep), "--decay_epochs", str(dec), "--lr_min", "1e-6",
               "--hours", "40", "--resume", "--seed", "0", "--mode", "pairs", "--rc", "3", "--rl", "7",
               "--pairs", str(pairs), "--device", "mps", "--threads", "2", "--out", str(out)]
        procs.append(subprocess.Popen(cmd, stdout=open(f"{out}.out", "a"), stderr=subprocess.STDOUT, cwd=ROOT))
        print("started", m, meth, procs[-1].pid, flush=True)
for p in procs:
    p.wait()
print("all done", flush=True)
