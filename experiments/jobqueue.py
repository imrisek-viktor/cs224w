"""A small job queue for running a training sweep on one machine (Apple GPU + CPU).

Each job is one training run in its own directory under the sweep's output folder. The queue starts
jobs in list order whenever their device has a free slot, writes each job's output to <out>/<name>.out,
and polls every `poll` seconds until everything has finished. It is safe to re-run a sweep script:

  * a job whose run directory already has test.json is skipped (finished),
  * a job already running in another process (e.g. an earlier queue) is not started twice and counts
    against its device's slots,
  * the training scripts resume unfinished runs themselves (--resume in the job's arguments).

A job's device is fixed ("mps" / "cpu") or None, meaning the first device (in `caps` order) with a free
slot. A job can wait for a file (`needs`), e.g. an edge list that another step produces.
"""
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Job:
    name: str                 # run directory, relative to the sweep's output folder
    args: list                # script arguments, without --device / --threads / --out
    dev: str | None = None    # "mps", "cpu", or None = any device
    needs: Path | None = None  # file that must exist before the job can start
    script: str = "src/train.py"


def log(*msg):
    print(time.strftime("%H:%M"), *msg, flush=True)


def finished(out, job):
    return (out / job.name / "test.json").exists()


def running_elsewhere(out, jobs):
    """{name: device} of this sweep's jobs that are running in other processes."""
    ps = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout.splitlines()
    found = {}
    for line in ps:
        for j in jobs:
            if j.script in line and line.rstrip().endswith(str(out / j.name)):
                found[j.name] = "mps" if "--device mps" in line else "cpu"
    return found


def run(jobs, out, caps, threads, hook=None, poll=30, log_mode="a"):
    """Run `jobs` with at most caps[dev] at a time per device (threads[dev] CPU threads per job).

    hook(pending), if given, is called on every poll before jobs are started. It may start helper
    processes or drop jobs from `pending` (a list it may modify), and returns how many helpers are
    still running; the queue keeps polling while that is > 0."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pending = [j for j in jobs if not finished(out, j)]
    running = {}  # name -> (Popen, device)
    log(f"{len(pending)} of {len(jobs)} jobs to run")
    helpers = 0
    while pending or running or helpers:
        for name, (p, dev) in list(running.items()):
            if p.poll() is not None:
                log("finished", name, "exit", p.returncode)
                del running[name]
        if hook is not None:
            helpers = hook(pending)
        elsewhere = {n: d for n, d in running_elsewhere(out, jobs).items() if n not in running}
        busy = list(elsewhere.values()) + [d for _, d in running.values()]
        pending[:] = [j for j in pending if not finished(out, j)]
        for j in list(pending):
            if j.name in elsewhere or (j.needs is not None and not Path(j.needs).exists()):
                continue
            free = [d for d in caps if busy.count(d) < caps[d] and j.dev in (None, d)]
            if not free:
                continue
            dev = free[0]
            pending.remove(j)
            busy.append(dev)
            (out / j.name).mkdir(parents=True, exist_ok=True)
            p = subprocess.Popen([sys.executable, j.script, *j.args, "--device", dev, "--threads", threads[dev],
                                  "--out", str(out / j.name)],
                                 stdout=open(out / f"{j.name}.out", log_mode), stderr=subprocess.STDOUT, cwd=ROOT)
            running[j.name] = (p, dev)
            log("started", j.name, "on", dev, "pid", p.pid)
        time.sleep(poll)
    log("all done")
