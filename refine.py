"""Continue the same full-coordinate seed race using a larger SR sample."""
import argparse
import concurrent.futures
import os
import subprocess
import sys
from campaign import BASE, RESULTS, CASES, label


def refine(case, p):
    x,level,seed=case
    key=label(case)
    work=RESULTS/key
    args=[sys.executable,"-u",str(BASE/"engine.py"),"--resume" if p.resume_stage else "--continue-stage","--collective",
          "--lx",str(x),"--bc","OBC" if x==16 else "PBC","--particles",str({3:5,8:14,16:28}[x]),
          "--level",str(level),"--seed",seed,"--rng",str(120900+x*100+level*10+"ABC".index(seed)),
          "--steps",str(p.steps),"--chains",str(p.chains),"--samples",str(p.samples),
          "--stride",str(p.stride),"--rewarm","24","--rebuild","64","--stage-warmup","1536",
          "--eta",str(p.eta),"--decay",str(p.decay),"--shift",str(p.shift),"--trust",str(p.trust),
          "--warmup",str(p.warmup),"--measure",str(p.measure),"--measure-stride","24",
          "--out",str(work),"--checkpoint-every","20"]
    if p.holdout:
        args.extend(["--holdout",str(p.holdout),"--line-trials","4","--line-ess","0.60","--line-z","0","--canonicalize"])
    if p.restore>=0:
        args.extend(["--restore-epoch",str(p.restore)])
    if p.average:
        args.extend(["--average-last",str(p.average)])
    if p.coherent:
        args.append("--coherent-sr")
    tmp=BASE/".tmp"
    tmp.mkdir(exist_ok=True)
    env=dict(os.environ,TEMP=str(tmp),TMP=str(tmp),MPLCONFIGDIR=str(tmp/"matplotlib"),
             OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
             PYTHONDONTWRITEBYTECODE="1",PYTHONUTF8="1")
    with (work/f"stage_{p.steps}.log").open("a",encoding="utf-8") as f:
        rc=subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,cwd=BASE,env=env).returncode
    if rc:
        raise RuntimeError(f"{key} exited {rc}; see stage_{p.steps}.log")
    print("Completed",key,flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--cases",nargs="*",default=[label(c) for c in CASES])
    a.add_argument("--coherent",action="store_true")
    a.add_argument("--resume-stage",action="store_true",help="Continue the current optimizer schedule without starting a new stage")
    for name,typ,default in [("steps",int,420),("jobs",int,6),("chains",int,32),("samples",int,20),
                             ("stride",int,16),("eta",float,.065),("shift",float,.06),("trust",float,.14),
                             ("decay",float,.008),("measure",int,512),("warmup",int,4096),
                             ("holdout",float,0.),("restore",int,-1),("average",int,0)]:
        a.add_argument("--"+name,type=typ,default=default)
    p=a.parse_args()
    chosen={label(c):c for c in CASES}
    with concurrent.futures.ThreadPoolExecutor(p.jobs) as pool:
        futures=[pool.submit(refine,chosen[name],p) for name in p.cases]
        for future in concurrent.futures.as_completed(futures):
            future.result()
