"""Compute frozen energy comparisons, late-checkpoint tests and variance fits."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import t as student
from campaign import BASE, RESULTS, CASES, label


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def frozen(path):
    with np.load(path) as a:
        jk=a["jackknife_cov"]
        between=a["chain_jackknife_cov"]
        return dict(e=float(a["energy_per_site"]), var=float(a["variance_per_site2"]),
                    se=float(np.sqrt(max(jk[0,0],between[0,0]))),
                    se_block=float(np.sqrt(jk[0,0])), se_chain=float(np.sqrt(between[0,0])),
                    var_se=float(np.sqrt(max(jk[1,1],between[1,1]))),
                    epoch=int(a["parameter_epoch"]), chains=a["energy"].shape[0],
                    samples=a["energy"].shape[1], block=int(a["block_size"]),
                    tau=float(a["tau_energy"]), rhat=float(a["rhat_energy"]),
                    accept=float(a["acceptance"]), parameters=len(a["theta"]))


def line(x,y):
    xc=x-x.mean(axis=-1,keepdims=True)
    yc=y-y.mean(axis=-1,keepdims=True)
    slope=(xc*yc).sum(axis=-1)/np.square(xc).sum(axis=-1)
    return y.mean(axis=-1)-slope*x.mean(axis=-1),slope


def fit_levels(files, n, seed):
    """Bootstrap whole independent chains, preserving within-chain x-y covariance."""
    rng=np.random.default_rng(seed)
    xr,yr=[],[]
    points=[frozen(p) for p in files]
    for p in files:
        with np.load(p) as a:
            e=a["energy"]/n
        ii=rng.integers(len(e),size=(4096,len(e)))
        y=e.mean(1)[ii].mean(1)
        yr.append(y)
        xr.append((e**2).mean(1)[ii].mean(1)-y**2)
    x=np.array([s["var"] for s in points])
    y=np.array([s["e"] for s in points])
    intercept,slope=line(x,y)
    b,m=line(np.array(xr).T,np.array(yr).T)
    pair_b=[float(line(x[[i,j]],y[[i,j]])[0]) for i,j in ((0,1),(0,2),(1,2))]
    return dict(intercept=float(intercept),slope=float(slope),
                interval95=np.quantile(b,[.025,.975]).tolist(),
                slope_interval95=np.quantile(m,[.025,.975]).tolist(), pair_intercepts=pair_b,
                bootstrap_positive_slope_fraction=float(np.mean(m>0)),
                residuals=(y-(intercept+slope*x)).tolist(), points=points,
                paths=[str(p.relative_to(BASE)).replace("\\","/") for p in files])


def kinetic_and_double(path,n):
    with np.load(path) as a:
        u,d,e=a["up"],a["down"],a["energy"]
    chain_double=[]
    rows=np.arange(u.shape[1])[:,None]
    for up,down in zip(u,d):
        occupied=np.zeros((len(up),n),dtype=bool)
        occupied[rows,up]=True
        chain_double.append(occupied[rows,down].sum(1).mean()/n)
    dou=np.asarray(chain_double)
    kinetic=e.mean(1)/n-8*dou
    mean_se=lambda v:[float(v.mean()),float(v.std(ddof=1)/np.sqrt(len(v)))]
    return dict(double=mean_se(dou),kinetic=mean_se(kinetic),potential=mean_se(8*dou))


def analyze():
    data={"cases":{}, "order":{}, "fits":{}, "comparisons":{}}
    for case in CASES:
        key=label(case)
        d=RESULTS/key
        stats=frozen(d/"final.npz")
        with np.load(d/"trace.npz") as a:
            stats["cg_max"]=float(np.max(a["cg_residual"]))
            e=a["energy_per_site"]
            stats["last_window_change"]=float(e[-30:].mean()-e[-60:-30].mean())
            stats["theta_change_norm"]=float(np.linalg.norm(a["restart_theta"]-a["theta"][0]))
        saved={}
        for src in sorted(d.glob("eval_*.npz")):
            prev=frozen(src)
            de=stats["e"]-prev["e"]
            combined=np.hypot(stats["se"],prev["se"])
            saved[str(prev["epoch"])]=dict(e=prev["e"],se=prev["se"],difference=de,z=float(de/combined))
        stats["checkpoints"]=saved
        if case[0]==16:
            stats.update(kinetic_and_double(d/"final.npz",64))
            end=stats["epoch"]
            changes={}
            for p in sorted(d.glob(f"change_*_{end:04d}.json")):
                rec=read_json(p)
                b=rec["balanced_bridge"]
                changes[str(rec["epochs"][0])]={key:b[key] for key in ("bias_corrected","ci95","overlap_fraction","se")}
            stats["bridge"]=changes
            probe=d/f"gradient_{end:04d}.json"
            if probe.exists():
                z=read_json(probe)
                stats["probe"]={k:{key:v[key] for key in ("projected_change_per_site","ci95")}
                                for k,v in z["probes"].items()}
        data["cases"][key]=stats
    for level in (2,3):
        rank=sorted("ABC",key=lambda seed:data["cases"][f"16_L{level}_{seed}"]["e"])
        comparisons=[]
        for i,a in enumerate(rank):
            for b in rank[i+1:]:
                sa,sb=[data["cases"][f"16_L{level}_{s}"] for s in (a,b)]
                de=sb["e"]-sa["e"]
                sig=float(np.hypot(sa["se"],sb["se"]))
                df=sig**4/(sa["se"]**4/(sa["chains"]-1)+sb["se"]**4/(sb["chains"]-1))
                half=float(student.ppf(1-.05/6,df)*sig)
                comparisons.append(dict(lower=a,higher=b,gap=de,se=sig,z=de/sig,
                                        family95=[de-half,de+half],df=df))
        data["comparisons"][f"L{level}"]=comparisons
    for seed in "ABC":
        with np.load(RESULTS/f"16_L3_{seed}"/"orders.npz") as z:
            get=lambda k:z[k].tolist()
            hole=z["hole_block"]
            # Linear Fourier coefficients retain phase referenced to the left edge.
            modes={}
            def se(b):
                return max(b.std(ddof=1)/np.sqrt(b.size),b.mean(1).std(ddof=1)/np.sqrt(len(b)))
            for period in (4,8):
                phi=np.exp(-2j*np.pi*np.arange(16)/period)*2/16
                val=np.einsum("...x,x->...",hole,phi)
                modes[str(period)]=dict(real=val.mean().real,imag=val.mean().imag,
                                      se_real=se(val.real),se_imag=se(val.imag),amplitude=abs(val.mean()))
            far=z["pair_block"][:,:,8:16].mean(axis=-1)
            data["order"][seed]=dict(hole=get("hole_mean"),hole_se=get("hole_se"),
                    charge_modes=modes,spin_qy_pi=z["structure_mean"][:,2].tolist(),
                    split=get("split_mean"),split_se=get("split_se"),
                    split4=get("split4_mean"),split4_se=get("split4_se"),pair=get("pair_mean"),
                    far_pair=float(z["pair_mean"][8:16].mean()),far_pair_se=float(se(far)),
                    pair_se=get("pair_se"),order_block={k:int(z[k+"_width"]) for k in ("hole","structure","pair")})
    for x in (8,16):
        default=[RESULTS/f"{x}_L{l}_A"/"final.npz" for l in (1,2,3)]
        data["fits"][f"{x}_seedA"]=fit_levels(default,4*x,83+x)
        nested=[default[0]]+[RESULTS/"nested"/f"{x}_L{l}"/"final.npz" for l in (2,3)]
        if all(p.exists() for p in nested):
            # Use the very L1 state that seeded the lineage.
            parent=RESULTS/f"{x}_L1_A"/"eval_0420.npz"
            if parent.exists():
                nested[0]=parent
            data["fits"][f"{x}_nested"]=fit_levels(nested,4*x,183+x)
    candidates={f"L3 {s}":RESULTS/f"16_L3_{s}" for s in "ABC"}
    others={"L1 A":RESULTS/"16_L1_A",**{f"L2 {s}":RESULTS/f"16_L2_{s}" for s in "ABC"},
            **{f"nested L{i}":RESULTS/"nested"/f"16_L{i}" for i in (2,3)}}
    extra=min((key for key,d in others.items() if (d/"final.npz").exists()),
              key=lambda key:frozen(others[key]/"final.npz")["e"])
    candidates[extra]=others[extra]
    data["order_panels"]={key:str(d.relative_to(BASE)).replace("\\","/") for key,d in candidates.items()}
    (RESULTS/"analysis.json").write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding="utf-8")
    return data


if __name__=="__main__":
    analyze()
