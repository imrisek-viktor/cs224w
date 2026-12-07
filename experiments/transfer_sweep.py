"""Experiment B sweep: scratch vs fine-tune (vs frozen) on AT-AT-CG-CG, test error against N.

Runs on experiments/jobqueue.py: 3 jobs on the GPU (MPS) and 1 on the CPU at a time (~2.4x the throughput
of a single job on an M1 Pro), each job on whichever device frees up first. Finished jobs (test.json present)
are skipped, so rerunning this script resumes the sweep; an interrupted job restarts from step 0.
Per-job stdout in runs/transfer/<name>.out.

Order: zero-shot -> long N=2000 reference runs (50k steps) -> seed 0 -> seed 1 -> seed 2 -> frozen seed 0,
so a partial night still gives a complete seed-0 curve.

usage: ./.venv/bin/python experiments/transfer_sweep.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from jobqueue import ROOT, Job, run  # noqa: E402

OUT = ROOT / "runs/transfer"
STEPS = {25: 2500, 50: 3000, 100: 4000, 250: 6000, 500: 8000, 1000: 12000, 2000: 20000}  # gradient steps per N


def job(name, *args):
    return Job(name, [*args, "--eval_every", "0"], script="src/transfer.py")


def jobs():
    J = [job("zeroshot_n2000_s0", "--method", "zeroshot", "--ntrain", "2000", "--steps", "0")]
    for m in ["scratch", "finetune"]:  # are 20k steps enough at N=2000? longer reference runs
        J.append(job(f"{m}_n2000_s0_long", "--method", m, "--ntrain", "2000", "--steps", "50000"))
    for seed in [0, 1, 2]:
        for n in sorted(STEPS, reverse=True):
            for m in ["scratch", "finetune"]:
                J.append(job(f"{m}_n{n}_s{seed}", "--method", m, "--ntrain", str(n), "--seed", str(seed),
                             "--steps", str(STEPS[n])))
    for n in sorted(STEPS, reverse=True):
        J.append(job(f"frozen_n{n}_s0", "--method", "frozen", "--ntrain", str(n), "--steps", str(STEPS[n])))
    return J


if __name__ == "__main__":
    run(jobs(), OUT, caps={"mps": 3, "cpu": 1}, threads={"mps": "2", "cpu": "4"}, log_mode="w")
