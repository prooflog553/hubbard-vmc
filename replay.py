"""Replay the recorded stages of one Hubbard VMC race in a fresh directory."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from engine import parse_args
import numpy as np


BASE = Path(__file__).resolve().parent


def snapshot(source):
    path = (source/"trace.npz" if source.is_dir() else source).resolve(strict=True)
    # Read one immutable snapshot, releasing the archive file handle immediately.
    payload = path.read_bytes()
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        epochs = data["epoch"]
        if not len(epochs) or not np.array_equal(epochs, np.arange(len(epochs))):
            raise ValueError("Expected one contiguous trajectory beginning at epoch zero")
        if "stages_json" in data:
            stages = json.loads(data["stages_json"].item())
        else:
            stages = [{"first_epoch":0,"settings":json.loads(data["config_json"].item())}]
        endpoint = data["restart_theta"].copy()
    starts = [s["first_epoch"] for s in stages]
    if not starts or starts[0] != 0 or not all(
            isinstance(v,int) and 0 <= v < len(epochs) for v in starts
    ) or any(a>=b for a,b in zip(starts,starts[1:])):
        raise ValueError("Invalid stage boundaries in archive")
    return path, stages, len(epochs), endpoint, hashlib.sha256(payload).hexdigest()


def destination(source_path, requested):
    out = requested.resolve()
    if (out == source_path.parent or out.is_relative_to(source_path.parent)
            or out.is_relative_to(BASE/"results")):
        raise ValueError("The replay output must be outside the archived results")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"Replay needs a new or empty directory: {out}")
    return out


def commands(stages, end, out, source_dir):
    defaults = vars(parse_args(["--out",str(out)]))
    modes = {"out","steps","initial","resume","continue_stage","evaluate","initial_theta_sha256"}
    jobs = []
    for i,stage in enumerate(stages):
        settings = stage["settings"].copy()
        unknown = settings.keys() - defaults.keys() - modes
        if unknown:
            raise ValueError(f"Unsupported archived settings: {sorted(unknown)}")
        stop = stages[i+1]["first_epoch"] if i+1<len(stages) else end
        args = ["--out",str(out),"--steps",str(stop)]
        if i:
            args.append("--continue-stage")
        elif settings.get("initial"):
            candidates = [base/str(settings["initial"]) for base in (source_dir,BASE)]
            initial = next((p.resolve() for p in candidates if p.is_file()),None)
            if initial is None:
                raise FileNotFoundError(f"Archived explicit initial state: {settings['initial']}")
            expected = settings.get("initial_theta_sha256")
            with np.load(initial,allow_pickle=False) as init:
                digest = hashlib.sha256(init["theta"].astype(np.float64).tobytes()).hexdigest()
            if expected and digest != expected:
                raise ValueError("Archived initial parameter file changed")
            args.extend(("--initial",str(initial)))
        if "restored_theta_from_epoch" in stage:
            settings["restore_epoch"]=stage["restored_theta_from_epoch"]
        if "averaged_post_update_epochs_inclusive" in stage:
            first,last=stage["averaged_post_update_epochs_inclusive"]
            if last!=stage["first_epoch"] or first>last:
                raise ValueError("Invalid recorded averaging window")
            settings["average_last"]=last-first+1
        if "thermalization_proposals_per_chain" in stage:
            settings["stage_warmup"]=stage["thermalization_proposals_per_chain"]
        for key,default in defaults.items():
            if key in modes:
                continue
            value=settings.get(key,default)
            flag="--"+key.replace("_","-")
            if isinstance(default,bool):
                if value:
                    args.append(flag)
            else:
                args.extend([flag,str(value)])
        parse_args(args)  # Check every stage before creating the output directory.
        jobs.append([sys.executable,"-B","-u",str(BASE/"engine.py"),*args])
    return jobs


def display(args):
    if os.name=="nt":
        return "& "+" ".join("'"+arg.replace("'","''")+"'" for arg in args)
    return shlex.join(args)


def replay(source,out, dry_run=False):
    path, stages, end, endpoint, source_hash = snapshot(source)
    out=destination(path,out)
    jobs=commands(stages,end,out,path.parent)
    for stage,job in zip(stages,jobs):
        print(f"Epochs [{stage['first_epoch']}, {job[job.index('--steps')+1]})",flush=True)
        print(display(job),flush=True)
    if dry_run:
        return None
    out.mkdir(parents=True,exist_ok=True)
    lock=out/".replay.lock"
    with lock.open("x") as stream:
        stream.write(str(os.getpid()))
    try:
        if any(p!=lock for p in out.iterdir()):
            raise FileExistsError(f"Output stopped being empty: {out}")
        env=dict(os.environ,HUBBARD_BLAS_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
        for job in jobs:
            subprocess.run(job,cwd=BASE,env=env,check=True)
        with np.load(out/"trace.npz",allow_pickle=False) as result:
            reproduced=result["restart_theta"]
            if len(result["epoch"])!=end or reproduced.shape!=endpoint.shape:
                raise ValueError("Replayed trajectory has the wrong length or endpoint shape")
        record=dict(epochs=end,stages=len(stages),source_trace_sha256=source_hash,
                    source_theta_sha256=hashlib.sha256(endpoint.tobytes()).hexdigest(),
                    replay_theta_sha256=hashlib.sha256(reproduced.tobytes()).hexdigest(),
                    max_absolute_theta_difference=float(np.max(abs(endpoint-reproduced))),
                    same_theta=bool(np.array_equal(endpoint,reproduced)))
        (out/"replay_check.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
        print(json.dumps(record),flush=True)
        return record
    finally:
        lock.unlink()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path,help="Archived case directory or trace.npz")
    parser.add_argument("--out",required=True,type=Path,help="New or empty replay directory")
    parser.add_argument("--dry-run",action="store_true",help="Show the complete commands without writing")
    args=parser.parse_args()
    replay(args.source,args.out,args.dry_run)
