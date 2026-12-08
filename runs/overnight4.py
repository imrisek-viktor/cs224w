"""Night of Dec 8: checks the report draft asks for (blocked split).

  same parameters   cutoff 4 Å and 5 Å at width F=76 (86,109 parameters, vs 85,953 for the two-channel
                    model at F=64; F=64 cutoffs have 62,913), both molecules
  longer training   AT-AT-CG-CG at 1600 epochs instead of 800 (decay 150): cutoff 5 Å, msg_k4, chem14  (first)
  second seeds      baserand, chem14msg, chem15 (src/chem_pairs.py), both molecules
usage: nohup caffeinate -i ./.venv/bin/python runs/overnight4.py >> runs/overnight4/queue.log 2>&1 &
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/overnight4"
CAP = 8
MOL = {"atat": ("data/md22_AT-AT.npz", "data/md22_AT-AT_split.npz", 1200, 200),
       "atcg": ("data/md22_AT-AT-CG-CG.npz", "data/md22_AT-AT-CG-CG_split.npz", 800, 150)}


def job(m, name, seed=0, epochs=None, tag="", F=64):
    data, split, ep, dec = MOL[m]
    args = ["--data", data, "--split", split, "--L", "3", "--F", str(F), "--lr", "5e-4", "--sched", "wsd",
            "--max_epochs", str(epochs or ep), "--decay_epochs", str(dec), "--lr_min", "1e-6", "--hours", "40",
            "--resume", "--seed", str(seed)]
    if name.startswith("cutoff_rc"):
        args += ["--mode", "cutoff", "--rc", name[len("cutoff_rc"):]]
    else:
        args += ["--mode", "pairs", "--rc", "3", "--rl", "7",
                 "--pairs", str(ROOT / f"runs/edges_blocked/{m}/edges/pairs_{name}.npy")]
    return dict(name=f"{m}/{name}{tag}_s{seed}", args=args)


jobs = [job("atcg", n, epochs=1600, tag="_long") for n in ("cutoff_rc5", "msg_k4", "chem14")]
jobs += [job(m, f"cutoff_rc{r}", tag="_F76", F=76) for m in ("atat", "atcg") for r in (4, 5)]
jobs += [job(m, n, seed=1) for m in ("atat", "atcg") for n in ("baserand", "chem14msg", "chem15")]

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
