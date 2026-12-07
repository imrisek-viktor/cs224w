"""Overnight Dec 6: chemistry-only edge lists and a global node, as controls (blocked split, seed 0).

  chem14         3 Å + every pair three bonds apart beyond 3 Å (src/chem_pairs.py), about the k=2 budget
                 -> does bond topology alone match the learned message-size ranking (msg_k2)?
  chem14hb       chem14 + H-bonded partner-base pairs at 3-4.5 Å, about the k=4 budget (compare msg_k4)
  rc3_global     3 Å cutoff + global node: does reach between bases help by itself? (compare cutoff_rc3)
  msg_k4_global  3 Å + message-size k=4 + global node: anything on top of the best list? (compare msg_k4)
Same settings as experiments/edges_blocked.py and runs/overnight_seeds.py (AT-AT 1200 epochs, decay 200;
AT-AT-CG-CG 800, decay 150).
usage: nohup caffeinate -i ./.venv/bin/python runs/overnight2.py >> runs/overnight2/queue.log 2>&1 &
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/overnight2"
CAP = 8
MOL = {"atat": ("data/md22_AT-AT.npz", "data/md22_AT-AT_split.npz", 1200, 200),
       "atcg": ("data/md22_AT-AT-CG-CG.npz", "data/md22_AT-AT-CG-CG_split.npz", 800, 150)}


def job(m, name, seed=0):
    data, split, ep, dec = MOL[m]
    args = ["--data", data, "--split", split, "--L", "3", "--lr", "5e-4", "--sched", "wsd",
            "--max_epochs", str(ep), "--decay_epochs", str(dec), "--lr_min", "1e-6", "--hours", "40",
            "--resume", "--seed", str(seed)]
    edges = ROOT / f"runs/edges_blocked/{m}/edges"
    if name == "rc3_global":
        args += ["--mode", "cutoff", "--rc", "3", "--global_node"]
    else:
        lst = name.replace("_global", "")
        args += ["--mode", "pairs", "--rc", "3", "--rl", "7", "--pairs", str(edges / f"pairs_{lst}.npy")]
        if name.endswith("_global"):
            args += ["--global_node"]
    return dict(name=f"{m}/{name}_s{seed}", args=args)


jobs = [job(m, k) for m in ("atat", "atcg") for k in ("chem14", "chem14hb", "rc3_global", "msg_k4_global")]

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
