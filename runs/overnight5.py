"""Night of Dec 8, second half: fills slots as overnight4 frees them, so the machine is busy until ~9am.

  bond-rule width   chem4 (exactly four bonds apart) and chem16 (three to five bonds apart), beside
                    chem14 (three) and chem15 (three or four): src/chem_pairs.py, both molecules
  same parameters   second seed of the F=76 cutoffs on AT-AT-CG-CG
  MD                300 K time-to-failure screen for the overnight4 F=76 cutoffs and long runs (at the end)
Starts a job only once overnight4 has started all of its jobs and fewer than CAP trainings are running.
usage: nohup caffeinate -i ./.venv/bin/python runs/overnight5.py >> runs/overnight5/queue.log 2>&1 &
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/overnight5"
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


jobs = [job("atcg", "cutoff_rc5", seed=1, tag="_F76", F=76)]                     # longest first
jobs += [job("atat", n) for n in ("chem16", "chem4")]
jobs += [job("atcg", "cutoff_rc4", seed=1, tag="_F76", F=76)]
jobs += [job("atcg", n) for n in ("chem16", "chem4")]

n_training = lambda: int(subprocess.run("pgrep -f src/train.py | wc -l", shell=True, capture_output=True,
                                        text=True).stdout)
ov4_all_started = lambda: (ROOT / "runs/overnight4/queue.log").read_text().count(" started ") >= 13
done = lambda j: (OUT / j["name"] / "test.json").exists()
pending = [j for j in jobs if not done(j)]
running = {}
print(time.strftime("%H:%M"), f"{len(pending)} of {len(jobs)} jobs to run", flush=True)
while pending or running:
    for n, p in list(running.items()):
        if p.poll() is not None:
            print(time.strftime("%H:%M"), "finished", n, "exit", p.returncode, flush=True)
            del running[n]
    if pending and ov4_all_started() and n_training() < CAP:
        j = pending.pop(0)
        out = OUT / j["name"]; out.mkdir(parents=True, exist_ok=True)
        p = subprocess.Popen([sys.executable, "src/train.py", *j["args"], "--device", "mps", "--threads", "2",
                              "--out", str(out)], stdout=open(f"{out}.out", "a"), stderr=subprocess.STDOUT, cwd=ROOT)
        running[j["name"]] = p
        print(time.strftime("%H:%M"), "started", j["name"], "pid", p.pid, flush=True)
        time.sleep(20)                                                                  # let pgrep see it
    time.sleep(40)

# MD screen (300 K, 10 ps, three starts), same settings as runs/md_300k.sh, once overnight4 is done too
while n_training() > 0:
    time.sleep(60)
runs = [f"overnight4/{m}/{n}" for m in ("atat", "atcg") for n in ("cutoff_rc4_F76_s0", "cutoff_rc5_F76_s0")]
runs += [f"overnight4/atcg/{n}_long_s0" for n in ("cutoff_rc5", "msg_k4", "chem14")]
runs += [f"overnight5/{m}/{n}_s0" for m in ("atat", "atcg") for n in ("chem16", "chem4")]
cmds = []
for r in runs:
    m, n = r.split("/")[1], r.split("/")[2].removesuffix("_s0")
    if not (ROOT / "runs" / r / "best.pt").exists():
        continue
    for s in (0, 500, 1000):
        cmds.append([sys.executable, "src/md.py", f"runs/{r}", "--mode", "langevin", "--T", "300", "--ps", "10",
                     "--start", str(s), "--save", "40", "--out", f"runs/md/screen300/{m}_{n}_s{s}"])
print(time.strftime("%H:%M"), f"MD: {len(cmds)} trajectories", flush=True)
for i in range(0, len(cmds), 6):
    ps = [subprocess.Popen(c, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for c in cmds[i:i + 6]]
    [p.wait() for p in ps]
print(time.strftime("%H:%M"), "all done", flush=True)
