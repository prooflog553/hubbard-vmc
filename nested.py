"""Compute a separate, exactly embedded L1 -> L2 -> L3 variance series.

Usage: python nested.py --sizes 8 16
The parent is the frozen epoch-420 L1 result of refine.py. Each level saves
its own trajectory and a fresh-chain measurement. Repeating the command
resumes incomplete stages and checks the parent identity.

The production family uses 32 chains x 32 observations per SR step. A quarter
of the chains validate the trial step. After the baseline command, reproduce
the independent epoch-150 checks with `python nested.py --check-epoch 150`,
then the 4096-draw endpoints and 16x4 order diagnostics with
`python nested.py --measure 4096 --orders`. The longer frozen chains extend
the 1024-draw endpoint streams. They are not additional independent runs.
The discarded larger-step pilot is reproducible with `--unfiltered`.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import shutil

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from wave import Wave

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"


def digest(p):
    return hashlib.sha256(np.ascontiguousarray(p).tobytes()).hexdigest()


def embed(low, high):
    """Preserve the actual signed amplitude, including its normalization."""
    if (high.level != low.level+1 or (high.lx, high.ly, high.k, high.bc)
            != (low.lx, low.ly, low.k, low.bc)):
        raise ValueError("Need consecutive rungs in the identical physical sector")
    result = np.zeros_like(high.theta)

    def setpart(name, a):
        result[high.slices[name]] = np.ravel(a)

    setpart("g", low.g)
    if low.level == 1:
        setpart("f", low.orb_up @ low.orb_dn.T)
    else:
        setpart("v", low.v)
        setpart("w", low.w)
        # A binary occupation is either 0 or 1. Each hidden field starts as
        # h_j=t_j*(n_{s,i}-1/2), giving cosh(h_j)=cosh(t_j/2) everywhere.
        # Nonconstant tanh(h_j) gives RBM derivatives access to two-body
        # fluctuations immediately, while all weights and biases are free.
        weights = np.zeros_like(high.W)
        h = np.arange(weights.shape[2])
        t = np.linspace(.45, .90, len(h))
        anchors = ((2*h+1)*high.n//(2*len(h)) + h) % high.n
        weights[h % 2, anchors, h] = t
        setpart("W", weights)
        setpart("b", t*(high.k/high.n-.5))
        scale = np.exp(-np.log(np.cosh(t/2)).sum()/high.k)
        setpart("f", low.f*scale)
    return result


def check_embedding(low, high, up, down):
    s0, l0 = low.signed_log_amplitude(up, down)
    s1, l1 = high.signed_log_amplitude(up, down)
    if np.any(s0 == 0) or not np.array_equal(s0, s1):
        raise ArithmeticError("changed canonical amplitude sign or support")
    delta = float(np.max(np.abs(l0 - l1)))
    e0 = low.state(up, down).energy()
    e1 = high.state(up, down).energy()
    err = float(np.max(np.abs(e0 - e1)))
    if delta > 5e-9 or err > 5e-8:
        raise ArithmeticError(f"embedding floating-point discrepancy: {delta=}, {err=}")
    return dict(configurations=len(up), max_abs_log_amplitude_difference=delta,
                max_abs_local_energy_difference=err, signs_identical=True)


def build_initial(lx, level, src, dst):
    rng_seed = 127000 + 100*lx + level
    with np.load(src, allow_pickle=False) as data:
        par = data["theta"]
        src_epoch = int(data["parameter_epoch"])
        if level == 2 and src_epoch != 420:
            raise ValueError("Nested L2 must originate at L1 epoch 420")
        cfg = json.loads(data["config_json"].item())
        if (cfg["lx"], cfg["ly"], cfg["level"], cfg["seed"]) != (lx, 4, level-1, "A"):
            raise ValueError("unexpected parent identity")
        low = Wave(lx, 4, cfg["particles"], level-1, "A", cfg["bc"], cfg["rng"])
        low.set_theta(par)
        high = Wave(lx, 4, cfg["particles"], level, "A", cfg["bc"], rng_seed)
        high.set_theta(embed(low, high))
        up, down = data["up"], data["down"]
        scan = np.linspace(0, up.shape[0]*up.shape[1]-1, num=128, dtype=int)
        u = up.reshape(-1, low.k)[scan]
        d = down.reshape(-1, low.k)[scan]
    agreement = check_embedding(low, high, u, d)
    lineage = dict(parent_npz=str(src.relative_to(BASE)), parent_epoch=src_epoch,
                   parent_theta_sha256=digest(par), initial_theta_sha256=digest(high.theta),
                   level=level, lx=lx, ly=4, particles=high.k, bc=high.bc, rng=rng_seed,
                   embedding_check=agreement)
    relocated = False
    if (dst/"lineage.json").exists():
        old = json.loads((dst/"lineage.json").read_text(encoding="utf-8"))
        keys = ["parent_theta_sha256", "initial_theta_sha256", "parent_epoch"]
        if any(old[k] != lineage[k] for k in keys):
            raise ValueError("parent differs from existing nested run")
        relocated = old.get("parent_npz") != lineage["parent_npz"]
    dst.mkdir(exist_ok=True, parents=True)
    if not (dst/"initial.npz").exists() or relocated:
        np.savez(dst/"initial.npz", theta=high.theta, config_json=json.dumps(lineage))
    (dst/"lineage.json").write_text(json.dumps(lineage, indent=2), encoding="utf-8")
    return lineage


def fit(lx, level, dest, lineage, opts):
    steps = opts.level2_steps if level == 2 else opts.level3_steps
    unfiltered = opts.unfiltered
    arglist = [sys.executable, "-u", str(BASE/"engine.py"), "--lx", str(lx),
               "--ly", "4", "--particles", str(lineage["particles"]),
               "--level", str(level), "--bc", lineage["bc"], "--seed", "A",
               "--rng", str(lineage["rng"]), "--steps", str(steps),
               "--collective", "--collective-gain", "4", "--chains", "32",
               "--samples", "24" if unfiltered else "32", "--stride", "20" if unfiltered else "24",
               "--rewarm", "32", "--warmup", "3072", "--rebuild", "64",
               "--eta", ".055" if unfiltered else ".018",
               "--shift", ".08" if unfiltered else ".30", "--decay", ".009",
               "--trust", ".11" if unfiltered else ".055",
               "--measure", str(opts.measure), "--measure-warmup", "4096",
               "--measure-stride", "32", "--out", str(dest)]
    if not unfiltered:
        arglist.extend(["--holdout", ".25", "--line-z", "0", "--canonicalize"])
    final = dest/"final.json"
    if opts.check_epoch is not None:
        if (dest/f"eval_{opts.check_epoch:04d}.json").is_file():
            return
        arglist.extend(["--evaluate","--eval-step",str(opts.check_epoch)])
    elif final.is_file() and json.loads(final.read_text(encoding="utf-8"))["parameter_epoch"] >= steps:
        previous = json.loads(final.read_text(encoding="utf-8"))
        prior_length = previous["config"]["measure"]
        if prior_length >= opts.measure:
            return
        for ext in ("npz","json"):
            path = dest/f"final_{prior_length}_draws.{ext}"
            if not path.exists():
                shutil.copyfile(dest/("final."+ext),path)
        arglist.append("--evaluate")
    elif (dest/"trace.npz").exists():
        arglist.append("--resume")
    else:
        arglist.extend(["--initial", str(dest/"initial.npz")])
    env = dict(os.environ, TEMP=str(BASE/".tmp"), TMP=str(BASE/".tmp"),
               PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    with (dest/"run.log").open("a", encoding="utf-8") as log:
        subprocess.run(arglist, cwd=BASE, env=env, stdout=log,
                       stderr=subprocess.STDOUT, check=True)


def parent_at_epoch(path, epoch):
    for stem in ("final", f"eval_{epoch:04d}"):
        meta = path/(stem+".json")
        if meta.is_file() and json.loads(meta.read_text(encoding="utf-8"))["parameter_epoch"] == epoch:
            return path/(stem+".npz")
    return None


def run_family(lx, opts):
    src = None
    while src is None:
        src = parent_at_epoch(RESULTS/f"{lx}_L1_A", 420)
        if src is None:
            time.sleep(10)
    for level in range(2, max(opts.levels)+1):
        family = BASE/"pilot_nested_unfiltered" if opts.unfiltered else RESULTS/"nested"
        dst = family/f"{lx}_L{level}"
        if level in opts.levels:
            lineage = build_initial(lx, level, src, dst)
            print(lx, level, lineage["embedding_check"], flush=True)
            fit(lx, level, dst, lineage, opts)
            if opts.orders and lx == 16:
                from observables import measure
                raw = json.loads((dst/"final.json").read_text(encoding="utf-8"))
                if raw["samples_total"] < 32768:
                    raise ValueError("Need at least 32768 frozen samples for order diagnostics")
                measure(dst, "A", chunk=24, thin=max(1, raw["samples_total"]//32768))
        src = dst/"final.npz"
        print("Measured", src, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, choices=[8,16], default=[8,16])
    parser.add_argument("--level2-steps", type=int, default=200)
    parser.add_argument("--level3-steps", type=int, default=200)
    parser.add_argument("--measure", type=int, default=1024)
    parser.add_argument("--levels", nargs="+", type=int, choices=[2,3], default=[2,3])
    parser.add_argument("--orders", action="store_true",
                        help="Measure the 16x4 open-cylinder orders on at least 32768 configurations")
    parser.add_argument("--check-epoch", type=int, help="Measure an intermediate epoch with fresh chains")
    parser.add_argument("--unfiltered", action="store_true",
                        help="Reproduce the pilot with a larger SR step and no validation line search")
    opts = parser.parse_args()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for future in [pool.submit(run_family, lx, opts) for lx in dict.fromkeys(opts.sizes)]:
            future.result()
