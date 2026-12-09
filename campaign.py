"""Reproduce the fixed-Hamiltonian runs. Use one BLAS thread per Python worker."""
import argparse
import concurrent.futures
import os
from pathlib import Path
import subprocess
import sys


BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
CASES = [(lx, level, seed) for lx in (3, 8, 16) for level in (1, 2, 3)
         for seed in ("ABC" if lx == 16 and level >= 2 else "A")]


def label(case):
    x, level, seed = case
    return f"{x}_L{level}_{seed}"


def run(case, steps, mode, measure, warmup, log_suffix):
    lx, level, seed = case
    key = label(case)
    work = RESULTS / key
    work.mkdir(parents=True, exist_ok=True)
    args = [sys.executable, "-u", str(BASE/"engine.py"), "--lx", str(lx),
            "--particles", str({3:5, 8:14, 16:28}[lx]),
            "--bc", "OBC" if lx==16 else "PBC", "--level", str(level),
            "--seed", seed, "--rng", str(120900+lx*100+level*10+"ABC".index(seed)),
            "--steps", str(steps), "--chains", "24", "--samples", "12",
            "--stride","12","--rewarm","24","--rebuild","64","--warmup",str(warmup),
            "--eta","0.065","--decay","0.025","--shift","0.04","--trust","0.14",
            "--measure",str(measure),"--measure-stride","24","--out",str(work)]
    if mode=="evaluate":
        args.append("--evaluate")
    elif (work/"trace.npz").exists():
        args.append("--resume")
    tmp = BASE/".tmp"
    tmp.mkdir(exist_ok=True)
    env = dict(os.environ, TEMP=str(tmp), TMP=str(tmp), MPLCONFIGDIR=str(tmp/"matplotlib"),
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    with (work/f"{log_suffix}.log").open("a", encoding="utf-8") as log:
        rc = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, cwd=BASE, env=env).returncode
    if rc:
        raise RuntimeError(f"{key} failed, see {work}/{log_suffix}.log")
    print(f"Completed {key}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", nargs="*", default=[label(case) for case in CASES])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--steps",type=int,default=200)
    ap.add_argument("--measure",type=int,default=512)
    ap.add_argument("--warmup",type=int,default=2048)
    ap.add_argument("--mode",choices=["train","evaluate"],default="train")
    ap.add_argument("--log",default="run")
    opt=ap.parse_args()
    chosen={label(c):c for c in CASES}
    with concurrent.futures.ThreadPoolExecutor(opt.jobs) as pool:
        futures = [pool.submit(run,chosen[name],opt.steps,opt.mode,opt.measure,opt.warmup,opt.log)
                   for name in opt.cases]
        for future in concurrent.futures.as_completed(futures):
            future.result()
