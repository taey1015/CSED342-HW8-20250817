"""Run the Problem 3 sweeps in parallel on the available GPUs.

Usage (from the repository root):
    python experiments/run_sweep.py heads depth --gpus 0 1 2 3 4 5 --per-gpu 3

Each job calls the provided train.py with --module model_refined. Model
settings are passed through HW8_* environment variables (see
model_refined_config.py) and training settings through a config file in
configs/. A finished job (summary.json present) is skipped, so the script can
be re-run to resume. Outputs go to sweeps/<group>/<job>_s<seed>/.
"""
import argparse
import itertools
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
import queue

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 0, 1234)


def job(group, name, env=None, args=()):
    return {"group": group, "name": name, "env": dict(env or {}), "args": list(args)}


def groups():
    g = {}
    # Experiment A: number of heads at a fixed width (parameter count unchanged).
    g["heads"] = [job("heads", f"h{h}", {"HW8_N_HEAD": h}) for h in (1, 2, 4, 8, 16, 32)]
    # Experiment B: depth vs. width at a roughly fixed parameter budget (<5M).
    g["depth"] = [job("depth", f"L{L}_d{d}", {"HW8_N_LAYER": L, "HW8_N_EMBD": d})
                  for L, d in ((4, 312), (8, 224), (10, 200), (12, 176), (16, 152))]
    # Experiment C (control): AdamW learning rate, baseline architecture.
    g["adamw"] = [job("adamw", f"adamw_lr{lr}", args=["--lr", lr])
                  for lr in ("6e-4", "8e-4", "1e-3", "2e-3", "4e-3")]
    # Experiment C: Muon learning rate x AdamW (embedding) learning rate.
    g["muon"] = [job("muon", f"muon_mlr{m}_alr{a}",
                     {"HW8_MUON_LR": m}, ["--config", "configs/muon.json", "--lr", a])
                 for m, a in itertools.product(("0.005", "0.01", "0.02", "0.04"), ("3e-4", "1e-3", "3e-3"))]
    # Follow-up: the best Muon setting was at the edge of the first grid.
    g["muon"] += [job("muon", f"muon_mlr{m}_alr{a}",
                      {"HW8_MUON_LR": m}, ["--config", "configs/muon.json", "--lr", a])
                  for m, a in (("0.005", "1e-2"), ("0.0025", "3e-3"), ("0.0025", "1e-2"),
                               ("0.00125", "3e-3"), ("0.00125", "1e-2"))]
    # Experiment D1: pre-norm at every depth of experiment B (post-norm = B).
    g["prenorm"] = [job("prenorm", f"pre_L{L}_d{d}", {"HW8_NORM": "pre", "HW8_N_LAYER": L, "HW8_N_EMBD": d})
                    for L, d in ((4, 312), (6, 256), (8, 224), (10, 200), (12, 176), (16, 152))]
    # Experiment D2 (AdamW part): does pre-norm survive the lrs where post-norm collapsed?
    g["prenorm_lr"] = [job("prenorm_lr", f"pre_adamw_lr{lr}", {"HW8_NORM": "pre"}, ["--lr", lr])
                       for lr in ("6e-4", "8e-4", "1e-3", "2e-3", "4e-3")]
    # Experiment F: batch size at the baseline token budget (16 x 5000 x 128),
    # F1 with the baseline lr, F3 with lr scaled by sqrt(batch / 16).
    budget = 16 * 5000
    g["batch"] = [job("batch", f"b{b}_lr3e-4", args=["--batch-size", b, "--steps", budget // b])
                  for b in (8, 32, 64, 128)]
    g["batch"] += [job("batch", f"b{b}_lr{lr}", args=["--batch-size", b, "--steps", budget // b, "--lr", lr])
                   for b, lr in ((32, "4.2e-4"), (64, "6e-4"), (128, "8.5e-4"))]
    # Experiment E: longer training of the baseline (eval every 500 steps).
    g["long_base"] = [job("long_base", f"base_steps{n}", args=["--steps", n, "--eval-interval", 500])
                      for n in (40000, 20000, 10000)]
    # Experiment D2 (Muon part): pre-norm + Muon, at the baseline size and other depths.
    muon_args = ["--config", "configs/muon.json", "--lr", "3e-3"]
    g["prenorm_muon"] = [job("prenorm_muon", f"pre_muon_mlr{m}", {"HW8_NORM": "pre", "HW8_MUON_LR": m}, muon_args)
                         for m in ("0.0025", "0.005", "0.01", "0.02")]
    g["prenorm_muon"] += [job("prenorm_muon", f"pre_muon_mlr{m}_L{L}_d{d}",
                              {"HW8_NORM": "pre", "HW8_MUON_LR": m, "HW8_N_LAYER": L, "HW8_N_EMBD": d}, muon_args)
                          for L, d in ((4, 312), (8, 224), (12, 176)) for m in ("0.005", "0.01")]
    g["prenorm_muon"] += [job("prenorm_muon", f"pre_muon_mlr0.005_L{L}_d{d}",
                              {"HW8_NORM": "pre", "HW8_MUON_LR": "0.005", "HW8_N_LAYER": L, "HW8_N_EMBD": d},
                              muon_args)
                          for L, d in ((10, 200), (16, 152))]
    # Experiment E: longer training of the best 5000-step recipe at the baseline size.
    g["long_best"] = [job("long_best", f"pre_muon_steps{n}", {"HW8_NORM": "pre", "HW8_MUON_LR": "0.005"},
                          muon_args + ["--steps", n, "--eval-interval", 500])
                      for n in (40000, 20000, 10000)]
    return g


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("groups", nargs="+")
    p.add_argument("--gpus", nargs="+", default=["0"])
    p.add_argument("--per-gpu", type=int, default=2)
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--python", default=sys.executable)
    a = p.parse_args()
    table = groups()
    jobs = [dict(j, seed=s) for name in a.groups for j in table[name] for s in a.seeds]
    todo = queue.Queue()
    for j in jobs:
        out = ROOT / "sweeps" / j["group"] / f"{j['name']}_s{j['seed']}"
        if (out / "summary.json").exists():
            continue
        if out.exists():  # unfinished earlier attempt
            for f in out.iterdir():
                f.unlink()
            out.rmdir()
        todo.put((j, out))
    total = todo.qsize()
    print(f"{total} jobs to run ({len(jobs) - total} already done)", flush=True)
    failures = []
    lock = threading.Lock()

    def worker(gpu):
        while True:
            try:
                j, out = todo.get_nowait()
            except queue.Empty:
                return
            out.parent.mkdir(parents=True, exist_ok=True)
            # Sweeps without an explicit norm used the baseline post-norm.
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", HW8_NORM="post")
            env.update({k: str(v) for k, v in j["env"].items()})
            cmd = [a.python, "train.py", "--module", "model_refined", "--device", f"cuda:{gpu}",
                   "--seed", str(j["seed"]), "--out", str(out), *map(str, j["args"])]
            t = time.time()
            log = out.parent / f"{out.name}.log"
            with open(log, "w") as fh:
                code = subprocess.call(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)
            with lock:
                status = "ok" if code == 0 else f"FAILED ({code})"
                if code:
                    failures.append(str(log))
                print(f"[gpu{gpu}] {out.relative_to(ROOT)} {status} {time.time() - t:.0f}s", flush=True)

    threads = [threading.Thread(target=worker, args=(g,)) for g in a.gpus for _ in range(a.per_gpu)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"done; {len(failures)} failed", *failures, sep="\n", flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
