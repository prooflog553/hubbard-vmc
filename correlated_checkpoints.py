"""Bidirectional correlated-sampling differences between successive frozen VMC states."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from engine import atomic_json, reweighted_difference  # configure one BLAS thread before NumPy
from wave import Wave
import numpy as np
from scipy.stats import t
from scipy.optimize import brentq
from scipy.special import expit


def frozen_path(directory,epoch,wait):
    while True:
        archived=directory/f"eval_{epoch:04d}.npz"
        if archived.exists():
            return archived
        summary=directory/"final.json"
        if summary.exists() and json.loads(summary.read_text(encoding="utf-8"))["parameter_epoch"]==epoch:
            return directory/"final.npz"
        if not wait:
            raise FileNotFoundError(f"{directory} has no frozen epoch {epoch}")
        time.sleep(8)


def load_reference(path,limit):
    with np.load(path) as data:
        energy=data["energy"]
        times=np.linspace(0,energy.shape[1]-1,min(limit,energy.shape[1]),dtype=int)
        config=json.loads(data["config_json"].item())
        wave=Wave(config["lx"],config["ly"],config["particles"],config["level"],config["seed"],config["bc"],config["rng"])
        wave.set_theta(data["theta"])
        return wave,(data["up"][:,times],data["down"][:,times],energy[:,times]),times


def estimate(ref,target,data):
    up,down,energy=data
    rows=up.reshape(-1,ref.k)
    cols=down.reshape(-1,ref.k)
    logweight=np.empty(len(rows))
    new_energy=np.zeros(len(rows))
    for i in range(0,len(rows),48):
        u,d=rows[i:i+48],cols[i:i+48]
        base=ref.signed_log_amplitude(u,d)[1]
        sign,trial=target.signed_log_amplitude(u,d)
        logweight[i:i+len(u)] = 2*(trial-base)
        keep=np.flatnonzero(sign != 0)
        if len(keep):
            new_energy[i+keep]=target.state(u[keep],d[keep]).energy()
    logweight=logweight.reshape(energy.shape)
    new_energy=new_energy.reshape(energy.shape)
    delta,se,ess=reweighted_difference(logweight,new_energy/ref.n,energy/ref.n)
    w=np.exp(logweight-np.max(logweight))
    cw=w.sum(1)
    cwe=(w*new_energy).sum(1)/ref.n
    refbar=energy.mean(1)/ref.n
    leave=(cwe.sum()-cwe)/(cw.sum()-cw)-(refbar.sum()-refbar)/(len(cw)-1)
    corrected=len(cw)*delta-(len(cw)-1)*leave.mean()
    result = dict(difference=float(delta),bias_corrected=float(corrected),se=float(se),
                ess_fraction=float(ess),max_weight_fraction=float(w.max()/w.sum()),
                effective_chains=float(cw.sum()**2/np.sum(cw**2)),
                chain_count=len(cw),time_count=energy.shape[1],leave_out_chain=leave.tolist())
    return result, (logweight,energy/ref.n,new_energy/ref.n)


def balanced_estimate(old, new):
    """Two-state Bennett normalization and bounded multiple-importance weights."""
    l0,e00,e01=old
    l1,e10,e11=new
    n0,n1=l0.size,l1.size
    q=np.log(n1/n0)
    finite=np.concatenate((l0[np.isfinite(l0)],l1[np.isfinite(l1)]))
    if not finite.size:
        raise ValueError("no common support found")
    def balance(logr):
        return expit(l0-logr+q).sum()-expit(-(l1-logr+q)).sum()
    logr=brentq(balance,finite.min()-64.,finite.max()+64.,xtol=3e-12)
    p10=expit(l0-logr+q)
    p01=expit(-(l1-logr+q))
    # Write the contrast as differences per sample to retain covariance.
    de=((p10*e01).sum()+((1-p01)*e11).sum())/n1
    de-=(((1-p10)*e00).sum()+(p01*e10).sum())/n0
    overlap=(p10.sum()+p01.sum())/(n0+n1)
    return float(de),float(logr),float(overlap)


def bridge_jackknife(old,new):
    raw,logr,overlap=balanced_estimate(old,new)
    bias=0.
    v=[]
    means=[]
    counts=[len(old[0]),len(new[0])]
    for i,(sample,other) in enumerate(((old,new),(new,old))):
        leave=[]
        for chain in range(counts[i]):
            kept=np.arange(counts[i])!=chain
            partial=tuple(array[kept] for array in sample)
            a,b=(partial,other) if i==0 else (other,partial)
            leave.append(balanced_estimate(a,b)[0])
        leave=np.asarray(leave)
        bias+=(len(leave)-1)*(leave.mean()-raw)
        v.append((1-1/len(leave))*np.sum((leave-leave.mean())**2))
        means.append(leave.tolist())
    value=raw-bias
    se=float(np.sqrt(sum(v)))
    df=sum(v)**2/sum(s**2/(c-1) for s,c in zip(v,counts)) if se else min(counts)-1
    margin=t.ppf(.975,df)*se
    return dict(raw=raw,bias_corrected=float(value),se=se,ci95=[value-margin,value+margin],
                overlap_fraction=overlap,log_partition_ratio=logr,df=float(df),
                leave_out_by_source=means)


def compare(directory,first,last,limit,wait,suffix="",target_directory=None):
    p0=frozen_path(directory,first,wait)
    target_dir=directory if target_directory is None else target_directory
    p1=frozen_path(target_dir,last,wait)
    old,x,t0=load_reference(p0,limit)
    new,y,t1=load_reference(p1,limit)
    forward,f=estimate(old,new,x)
    reverse,r=estimate(new,old,y)
    # Both triples are (log |new/old|², old local energy, new local energy).
    bridge=bridge_jackknife(f,(-r[0],r[2],r[1]))
    if target_directory is not None:
        margin=t.ppf(1-.025/3,bridge["df"])*bridge["se"]
        bridge["ci95_family_three"]=[bridge["bias_corrected"]-margin,bridge["bias_corrected"]+margin]
    # The two directional estimates use disjoint frozen-chain random streams.
    df0,df1=forward["chain_count"]-1,reverse["chain_count"]-1
    s0,s1=forward["se"]**2,reverse["se"]**2
    df=(s0+s1)**2/(s0**2/df0+s1**2/df1) if s0+s1 else min(df0,df1)
    delta=(forward["bias_corrected"]-reverse["bias_corrected"])/2
    se=np.sqrt(s0+s1)/2
    margin=t.ppf(.975,df)*se
    # A common shift chain in f's Thouless coordinates cancels in every ratio.
    out=dict(epochs=[first,last],source_case=directory.name,target_case=target_dir.name,
             old_theta_sha256=hashlib.sha256(old.theta.tobytes()).hexdigest(),
             new_theta_sha256=hashlib.sha256(new.theta.tobytes()).hexdigest(),
             old_time_indices=t0.tolist(),new_time_indices=t1.tolist(),
             target="E(last)/N minus E(first)/N",forward_new_minus_old=forward,
             reverse_old_minus_new=reverse,bidirectional_mean=float(delta),se=float(se),df=float(df),
             balanced_bridge=bridge,
             ci95=[float(delta-margin),float(delta+margin)],
             forward_reverse_disagreement_z=float((forward["bias_corrected"]+reverse["bias_corrected"])/np.sqrt(s0+s1)) if s0+s1 else 0.,
             method="Average of two independent bias-corrected self-normalized estimates, each using whole-chain delete-one errors. Check both weight overlap and directional consistency before interpreting the interval.")
    filename=(f"change_{first:04d}_{last:04d}{suffix}.json" if target_directory is None else
              f"race_{last:04d}_to_{target_dir.name}{suffix}.json")
    atomic_json(directory/filename,out)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("first",type=int)
    p.add_argument("last",type=int)
    p.add_argument("--times",type=int,default=384)
    p.add_argument("--all-times",action="store_true",
                   help="Use all saved draws in both ensembles and preserve the thinned estimate.")
    p.add_argument("--race",action="store_true",
                   help="Compare frozen A/B/C pairs within each level at the same epoch.")
    p.add_argument("--cases",nargs="+",default=[f"16_L{l}_{s}" for l in (2,3) for s in "ABC"])
    p.add_argument("--wait",action="store_true")
    args=p.parse_args()
    root=Path(__file__).resolve().parent/"results"
    if args.race:
        if args.first!=args.last:
            p.error("--race requires identical checkpoint epochs")
        for level in (2,3):
            for a,b in (("A","B"),("A","C"),("B","C")):
                x,y=(root/f"16_L{level}_{s}" for s in (a,b))
                out=compare(x,args.first,args.last,2**30 if args.all_times else args.times,
                            args.wait,"_alltimes" if args.all_times else "",y)
                result=out["balanced_bridge"]
                print(x.name,y.name,result["bias_corrected"],result["ci95"],
                      result["overlap_fraction"],flush=True)
        raise SystemExit
    for case in args.cases:
        out=compare(root/case,args.first,args.last,2**30 if args.all_times else args.times,args.wait,
                    "_alltimes" if args.all_times else "")
        print(case,out["bidirectional_mean"],out["ci95"],out["forward_new_minus_old"]["ess_fraction"],
              out["reverse_old_minus_new"]["ess_fraction"],flush=True)
