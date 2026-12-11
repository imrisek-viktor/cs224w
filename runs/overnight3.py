"""Night of Dec 7: confirm the chemistry result, test why it wins, and train AT-AT longer (blocked split).

  tier 1  chem14, chem14hb seed 1 (both molecules)
  tier 2  baserand   random long pairs inside a base, not three bonds apart, as many as chem14
          chem14msg  chem14 + message-size k=2 pairs
          chem15     pairs three or four bonds apart beyond 3 Å (rule-only, about 5 extra edges per atom)
          (lists from src/chem_pairs.py)
  tier 3  AT-AT at 2400 epochs instead of 1200 (decay 200): cutoff 5 Å, msg_k4, chem14   (started first)
usage: nohup caffeinate -i ./.venv/bin/python runs/overnight3.py >> runs/overnight3/queue.log 2>&1 &
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/overnight3"
CAP = 8
MOL = {"atat": ("data/md22_AT-AT.npz", "data/md22_AT-AT_split.npz", 1200, 200),
       "atcg": ("data/md22_AT-AT-CG-CG.npz", "data/md22_AT-AT-CG-CG_split.npz", 800, 150)}


def job(m, name, seed=0, epochs=None, tag=""):
    data, split, ep, dec = MOL[m]
    args = ["--data", data, "--split", split, "--L", "3", "--lr", "5e-4", "--sched", "wsd",
            "--max_epochs", str(epochs or ep), "--decay_epochs", str(dec), "--lr_min", "1e-6", "--hours", "40",
            "--resume", "--seed", str(seed)]
    if name.startswith("cutoff_rc"):
        args += ["--mode", "cutoff", "--rc", name[len("cutoff_rc"):]]
    else:
        args += ["--mode", "pairs", "--rc", "3", "--rl", "7",
                 "--pairs", str(ROOT / f"runs/edges_blocked/{m}/edges/pairs_{name}.npy")]
    return dict(name=f"{m}/{name}{tag}_s{seed}", args=args)


jobs = [job("atat", n, epochs=2400, tag="_long") for n in ("cutoff_rc5", "msg_k4", "chem14")]
jobs += [job(m, n, seed=1) for m in ("atat", "atcg") for n in ("chem14", "chem14hb")]
jobs += [job(m, n) for m in ("atat", "atcg") for n in ("baserand", "chem14msg", "chem15")]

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
