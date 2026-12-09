"""Independent frozen sampling for end-point precision and late-drift checks."""
import argparse
import concurrent.futures
import os
import subprocess
import sys
import time
from campaign import BASE, CASES, RESULTS, label


def run(case, p):
    from json import loads
    key=label(case)
    dest=RESULTS/key
    if p.wait:
        import numpy as np
        end=time.monotonic()+p.wait
        while True:
            with np.load(dest/"trace.npz") as t:
                available=len(t["epoch"])
            if available>p.epoch:
                break
            if time.monotonic()>end:
                raise TimeoutError(f"{key}: checkpoint {p.epoch} is not available")
            time.sleep(8)
    cfg=loads((dest/"final.json").read_text("utf-8"))["config"]
    args=[sys.executable,"-u","engine.py","--evaluate","--out",str(dest),
          "--eval-step",str(p.epoch),"--chains",str(p.chains),"--measure",str(p.measure),
          "--measure-stride",str(p.stride),"--warmup",str(p.warmup)]
    for k in ("lx","ly","particles","level","seed","bc","rng"):
        args.extend(["--"+k,str(cfg[k])])
    tmp=BASE/".tmp"
    tmp.mkdir(exist_ok=True)
    env=dict(os.environ,TEMP=str(tmp),TMP=str(tmp),OPENBLAS_NUM_THREADS="1",
             MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    with (dest/f"freeze_{p.epoch}.log").open("a",encoding="utf-8") as f:
        proc=subprocess.run(args,cwd=BASE,stdout=f,stderr=subprocess.STDOUT,env=env)
    if proc.returncode:
        raise RuntimeError(f"{key} frozen evaluation failed; inspect its log")
    print(key,flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--cases",nargs="+",required=True)
    for key,default in [("epoch",-1),("jobs",4),("chains",40),("measure",2048),("stride",32),("warmup",8192),("wait",0)]:
        a.add_argument("--"+key,type=int,default=default)
    p=a.parse_args()
    cases={label(c):c for c in CASES}
    with concurrent.futures.ThreadPoolExecutor(p.jobs) as pool:
        futures=[pool.submit(run,cases[key],p) for key in p.cases]
        for f in concurrent.futures.as_completed(futures):
            f.result()
