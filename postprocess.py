"""Validate frozen endpoints and rebuild the four figures from stored raw draws."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import subprocess
from concurrent.futures import ProcessPoolExecutor

for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np
from analyze import analyze,frozen
from campaign import RESULTS,BASE
from figures import small,extrapolation,race,orders
from observables import measure,configs_digest
from verify import verify
from report_tables import update_report


def metadata(path):
    with np.load(path) as data:
        par=data["theta"].astype("<f8")
        cfg=json.loads(data["config_json"].item())
        return cfg["seed"],hashlib.sha256(par.tobytes()).hexdigest(),tuple(data["energy"].shape)


def run_measure(args):
    measure(*args)


def main(thin,jobs):
    refs=[RESULTS/f"3_L{l}_A" for l in (1,2,3)]
    for run in refs:
        _,sha,_=metadata(run/"final.npz")
        exact=run/"exact_eval.json"
        if not exact.exists() or json.loads(exact.read_text("utf8"))["theta_sha256_f64le"]!=sha or not (run/"exact_curve.npz").exists():
            subprocess.run([sys.executable,str(BASE/"exact_eval.py"),str(run)],check=True,cwd=BASE)
    direct=[RESULTS/f"16_L{l}_{s}" for l in (2,3) for s in "ABC"]
    other=[RESULTS/f"16_L2_{s}" for s in "ABC"]+[RESULTS/"16_L1_A"]
    other += [RESULTS/"nested"/f"16_L{l}" for l in (2,3)]
    other=[d for d in other if (d/"final.npz").exists()]
    direct.append(min(other,key=lambda d:frozen(d/"final.npz")["e"]))
    pending=[]
    for run in dict.fromkeys(direct):
        seed,sha,shape=metadata(run/"final.npz")
        path=run/"orders.npz"
        if path.exists():
            with np.load(run/"final.npz") as a:
                raw_sha=configs_digest(a["up"],a["down"])
            with np.load(path) as z:
                if ("theta_sha256" in z and str(z["theta_sha256"])==sha
                        and "configurations_sha256" in z and str(z["configurations_sha256"])==raw_sha
                        and int(z["sample_shape"][0])==shape[0]
                        and int(z["sample_shape"][1])==(shape[1]+int(z["thin"])-1)//int(z["thin"])
                        and int(np.prod(z["sample_shape"]))>=min(32768,np.prod(shape))):
                    continue
        stride=min(thin,max(1,np.prod(shape)//32768))
        pending.append((run,seed,16,int(stride)))
    if pending:
        with ProcessPoolExecutor(max_workers=jobs) as workers:
            list(workers.map(run_measure,pending))
    data=analyze()
    small(json.loads((RESULTS/"ed.json").read_text("utf8")))
    extrapolation(data)
    race(data)
    orders(data)
    verify()
    update_report(data)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--thin",type=int,default=1)
    parser.add_argument("--jobs",type=int,default=3)
    args=parser.parse_args()
    if min(args.thin,args.jobs)<=0:
        parser.error("thinning stride and parallel jobs must be positive")
    main(args.thin,args.jobs)
