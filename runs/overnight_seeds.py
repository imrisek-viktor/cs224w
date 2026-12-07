"""Overnight Dec 5: seeds and the message-size ranking at full schedules (blocked split), on the GPU.

  A. msg (message size in the all-pairs model, src/prune_score.py) at k=4, seeds 0 and 1; nearest k=4 seed 1
  B. k=2 at full schedule: msg / nearest / teacher, seeds 0 and 1
  C. seed 1 of the main table: AT-AT-CG-CG cutoff 4, 5 Å and teacher k=4; AT-AT cutoff 5 Å and teacher k=4
Same settings as experiments/edges_blocked.py (AT-AT 1200 epochs, decay 200; AT-AT-CG-CG 800, decay 150).
Seed 0 of the k=4 teacher/nearest and cutoff runs is in runs/edges_blocked.
usage: nohup caffeinate -i ./.venv/bin/python runs/overnight_seeds.py >> runs/overnight/queue.log 2>&1 &
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/overnight"
CAP = 8
MOL = {"atat": ("data/md22_AT-AT.npz", "data/md22_AT-AT_split.npz", 1200, 200),
       "atcg": ("data/md22_AT-AT-CG-CG.npz", "data/md22_AT-AT-CG-CG_split.npz", 800, 150)}


def job(m, kind, seed):
    data, split, ep, dec = MOL[m]
    args = ["--data", data, "--split", split, "--L", "3", "--lr", "5e-4", "--sched", "wsd",
            "--max_epochs", str(ep), "--decay_epochs", str(dec), "--lr_min", "1e-6", "--hours", "40",
            "--resume", "--seed", str(seed)]
    if kind.startswith("cutoff"):
        args += ["--mode", "cutoff", "--rc", kind[-1]]
    else:
        args += ["--mode", "pairs", "--rc", "3", "--rl", "7",
                 "--pairs", str(ROOT / f"runs/edges_blocked/{m}/edges/pairs_{kind}.npy")]
    return dict(name=f"{m}/{kind}_s{seed}", args=args)


jobs = []
for m in ("atcg", "atat"):  # AT-AT-CG-CG first: shorter runs, and the headline molecule
    jobs += [job(m, "msg_k4", 0), job(m, "msg_k4", 1), job(m, "nearest_k4", 1)]
    jobs += [job(m, f"{meth}_k2", s) for s in (0, 1) for meth in ("msg", "nearest", "teacher")]
jobs += [job("atcg", "cutoff_rc4", 1), job("atcg", "cutoff_rc5", 1), job("atcg", "teacher_k4", 1),
         job("atat", "cutoff_rc5", 1), job("atat", "teacher_k4", 1)]
# put the long AT-AT runs early so they don't form the tail
jobs.sort(key=lambda j: 0 if j["name"].startswith("atat") else 1)

done = lambda j: (OUT / j["name"] / "test.json").exists()
pending = [j for j in jobs if not done(j)]
running = {}
print(time.strftime("%H:%M"), f"{len(pending)} of {len(jobs)} jobs to run", flush=True)
while pending or running:
    for n, p in list(running.items()):
        if p.poll() is not None:
            print(time.strftime("%H:%M"), "finished", n, "exit", p.returncode, flush=True)
            del running[n]
    while pending and len(running) < CAP:
        j = pending.pop(0)
        out = OUT / j["name"]; out.mkdir(parents=True, exist_ok=True)
        p = subprocess.Popen([sys.executable, "src/train.py", *j["args"], "--device", "mps", "--threads", "2",
                              "--out", str(out)], stdout=open(f"{out}.out", "a"), stderr=subprocess.STDOUT, cwd=ROOT)
        running[j["name"]] = p
        print(time.strftime("%H:%M"), "started", j["name"], "pid", p.pid, flush=True)
    time.sleep(30)
print(time.strftime("%H:%M"), "all done", flush=True)
