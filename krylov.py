"""One Lanczos step from a frozen real Hubbard wavefunction (t=1,U=8)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
from wave import Wave


def hopping(w,u,d):
    """List all distinct children with their canonical signed H_xy."""
    rows=np.arange(len(u))[:,None]
    owners,ups,downs,weights=[],[],[],[]
    for spin,occ in enumerate((u,d)):
        pos=np.full((len(u),w.n),-1,dtype=int)
        pos[rows,occ]=np.arange(w.k)
        parent,edge=np.nonzero((pos[:,w.src]>=0)&(pos[:,w.dst]<0))
        src,dst=w.src[edge],w.dst[edge]
        left,right=np.minimum(src,dst),np.maximum(src,dst)
        parity=((occ[parent]>left[:,None]) & (occ[parent]<right[:,None])).sum(axis=1)
        a,b=u[parent].copy(),d[parent].copy()
        (b if spin else a)[np.arange(len(parent)),pos[parent,src]]=dst
        owners.append(parent)
        ups.append(a)
        downs.append(b)
        weights.append(w.hops[edge]*(1-2*(parity%2)))
    return tuple(np.concatenate(xs) for xs in (owners,ups,downs,weights))


def diagonal(w,u,d):
    occ=np.zeros((len(u),w.n),dtype=bool)
    rows=np.arange(len(u))[:,None]
    occ[rows,u]=True
    return 8*occ[rows,d].sum(axis=1)


def grouped(owner,v,n):
    return np.bincount(owner,weights=v,minlength=n)


def ratio(w,u,d,root_sign,root_log):
    sign,log=w.signed_log_amplitude(u,d)
    return sign*root_sign*np.exp(log-root_log)


def direct_first(w,u,d,mu,sign,log):
    """D psi(y) / psi(root) and (K |psi|²)(y) / |psi(root)|², valid at nodes.

    K chooses to stay with probability 1/2; otherwise attempts one uniformly
    selected spin, particle, and direction. Blocked moves leave the site fixed.
    """
    owner,uu,dd,h=hopping(w,u,d)
    s=ratio(w,u,d,sign,log)
    t=ratio(w,uu,dd,sign[owner],log[owner])
    off=.5/(8*w.k)
    stay=1-off*np.bincount(owner,minlength=len(u))
    return ((diagonal(w,u,d)-mu)*s+grouped(owner,h*t,len(u)),
            stay*s*s+off*grouped(owner,t*t,len(u)))


def node_values(w,u,d,mu,sign,log):
    """D psi, D² psi, and K²|psi|² at a missing-support point, root scaled."""
    owner,uu,dd,h=hopping(w,u,d)
    chi,q1=direct_first(w,u,d,mu,sign,log)
    chi_y,q_y=direct_first(w,uu,dd,mu,sign[owner],log[owner])
    off=.5/(8*w.k)
    stay=1-off*np.bincount(owner,minlength=len(u))
    zeta=(diagonal(w,u,d)-mu)*chi+grouped(owner,h*chi_y,len(u))
    q2=stay*q1+off*grouped(owner,q_y,len(u))
    return chi,zeta,q2


def two_actions(w,u,d,mu):
    """Compute D psi / psi and D² psi / psi exactly at every parent."""
    sign,log=w.signed_log_amplitude(u,d)
    if np.any(sign==0):
        raise ValueError("Frozen parent sample lies at a node")
    a=w.state(u,d).energy()-mu
    b=(diagonal(w,u,d)-mu)*a
    owner,uu,dd,h=hopping(w,u,d)
    r=ratio(w,uu,dd,sign[owner],log[owner])
    rare=abs(r)<1e-8
    chi=np.empty(len(r))
    # Small virtual amplitudes need no division. Physical Monte Carlo
    # proposals still use the rank-one updater in wave.py.
    if np.any(rare):
        i=np.flatnonzero(rare)
        chi[i],_=direct_first(w,uu[i],dd[i],mu,sign[owner[i]],log[owner[i]])
    for i in np.array_split(np.flatnonzero(~rare),max(1,(np.count_nonzero(~rare)+127)//128)):
        if len(i):
            chi[i]=r[i]*(w.state(uu[i],dd[i]).energy()-mu)
    b+=grouped(owner,h*chi,len(u))
    return a,b,int(np.count_nonzero(rare)),int(np.count_nonzero(r==0))


def random_probe(w,u,d,rng):
    """Two symmetric lazy hops, giving all positions within distance <= 2 support."""
    u,d=u.copy(),d.copy()
    rows=np.arange(len(u))
    for _ in range(2):
        s=rng.integers(2,size=len(u))
        slot=rng.integers(w.k,size=len(u))
        old=np.where(s,d[rows,slot],u[rows,slot])
        x,y=np.divmod(old,w.ly)
        direct=rng.integers(4,size=len(u))
        xx=x+(direct==0).astype(int)-(direct==1)
        yy=y+(direct==2).astype(int)-(direct==3)
        new=(xx%w.lx)*w.ly+(yy%w.ly)
        legal=~np.where(s,(d==new[:,None]).any(1),(u==new[:,None]).any(1))
        if w.bc=="OBC":
            legal&=(xx>=0)&(xx<w.lx)
        moved=(rng.random(len(u))<.5)&legal
        for spin,occ in enumerate((u,d)):
            ix=rows[(s==spin)&moved]
            occ[ix,slot[ix]]=new[ix]
    return u,d


def node_correction(w,u,d,mu,rng):
    """Unbiased missing-support correction using q(z)=(K²|psi|²)(z)/Z."""
    up,down=random_probe(w,u,d,rng)
    hit=w.signed_log_amplitude(up,down)[0]==0
    correction=np.zeros((len(u),3))
    if np.any(hit):
        s,l=w.signed_log_amplitude(u[hit],d[hit])
        a,b,q=node_values(w,up[hit],down[hit],mu,s,l)
        if not np.all(q>0):
            raise ArithmeticError("Reachable zero has zero probing probability")
        correction[hit]=np.column_stack((a*a,a*b,b*b))/q[:,None]
    return correction,hit


def run(base,lx,draws,benchmark):
    source=base/"nested"/f"{lx}_L3"/"final.npz"
    with np.load(source,allow_pickle=False) as archive:
        cfg=json.loads(archive["config_json"].item())
        theta=archive["theta"]
        chain_e=archive["energy"]
        if not 1<=draws<=chain_e.shape[1]:
            raise ValueError("Requested sample exceeds frozen series")
        # Midpoints of disjoint equal time bins in every chain.
        take=((np.arange(draws)+.5)*chain_e.shape[1]/draws).astype(int)
        u,d=archive["up"][:,take],archive["down"][:,take]
    mu=chain_e[::2].mean()  # only training chains enter the centering constant
    expected=chain_e[:,take]
    w=Wave(lx,4,cfg["particles"],3,cfg["seed"],cfg["bc"],cfg["rng"])
    w.set_theta(theta)
    chains,t,k=u.shape
    uf,df=u.reshape(-1,k),d.reshape(-1,k)
    moments=np.empty((len(uf),4))
    raw=np.empty((len(uf),2))
    corr=np.empty((len(uf),3))
    hits=np.empty(len(uf),bool)
    near=exact=0
    rng=np.random.default_rng(128900+lx)
    start=time.perf_counter()
    for i in range(0,len(uf),8):
        ix=slice(i,min(len(uf),i+8))
        a,b,rare,zeros=two_actions(w,uf[ix],df[ix],mu)
        c,hit=node_correction(w,uf[ix],df[ix],mu,rng)
        near+=rare
        exact+=zeros
        raw[ix]=np.column_stack((a,b))
        corr[ix]=c
        hits[ix]=hit
        moments[ix]=np.column_stack((a,a*a,a*b,b*b))
        moments[ix,1:]+=c
    elapsed=time.perf_counter()-start
    err=float(np.max(abs(raw[:,0].reshape(chains,t)+mu-expected)))
    if err>1e-8 or not np.isfinite(moments).all():
        raise ArithmeticError(f"Frozen E_loc mismatch or nonfinite moments: {err}")
    out=base/"lanczos_step"
    out.mkdir(exist_ok=True)
    name=f"{lx}_benchmark" if benchmark else f"{lx}"
    info=dict(lx=lx,sites=w.n,parent=str(source),parameter_epoch=int(cfg["steps"]),
              theta_sha256=hashlib.sha256(theta.tobytes()).hexdigest(),mu=float(mu),
              chains=chains,draws_per_chain=t,points=len(uf),seconds=elapsed,
              near_node_virtual_hops=near,zero_virtual_hops=exact,node_probe_hits=int(hits.sum()),
              max_abs_archived_parent_energy_error=err)
    np.savez_compressed(out/(name+".npz"),theta=theta,up=u,down=d,time_indices=take,
                        raw_a_b=raw.reshape(chains,t,2),node_contributions=corr.reshape(chains,t,3),
                        node_probe_hits=hits.reshape(chains,t),moments=moments.reshape(chains,t,4),mu=mu)
    if not benchmark:
        from krylov_stats import analyze
        stats,boot=analyze(moments.reshape(chains,t,4),mu,w.n)
        info["estimates"]=stats
        np.savez_compressed(out/(name+"_bootstrap.npz"),**boot)
    (out/(name+".json")).write_text(json.dumps(info,indent=2),encoding="utf-8")
    print(json.dumps(info),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path(__file__).parent/"results")
    parser.add_argument("--sizes",type=int,nargs="+",default=[8,16])
    parser.add_argument("--draws",type=int,default=256,help="Retained frames per chain")
    parser.add_argument("--benchmark",action="store_true")
    opt=parser.parse_args()
    for size in opt.sizes:
        run(opt.results,size,opt.draws,opt.benchmark)
