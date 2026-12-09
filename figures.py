"""Four reproducible figures; calculations and labels use the same frozen files."""
import json
import os
from pathlib import Path
BASE=Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR",str(BASE/".tmp"/"matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from matplotlib.lines import Line2D

R=BASE/"results"
OUT=BASE/"figures"
col=["#125778","#b45413","#417653"]
markers=["o","s","^"]
names=["A · uniform d","B · period 4","C · period 8"]
E=r"$E/(Nt)$"
V=r"$\sigma_E^2/(N^2t^2)$"
plt.rcParams.update({"font.size":10,"axes.spines.right":False,"axes.spines.top":False,
                     "axes.labelsize":11,"axes.titlesize":12,
                     "axes.titlelocation":"left","legend.frameon":False,
                     "pdf.fonttype":42,"font.family":"DejaVu Sans","axes.unicode_minus":True})


def load(p):
    with np.load(p) as z:
        return {k:z[k] for k in z.files if k in ("epoch","energy_per_site","variance_per_site2","hole_mean",
                "hole_se","pair_mean","pair_se","structure_mean","se_per_site","parameter_epoch")}


def save(fig,name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT/(name+".png"),dpi=240,bbox_inches="tight",facecolor="white")
    fig.savefig(OUT/(name+".pdf"),bbox_inches="tight",facecolor="white")
    plt.close(fig)


def rolling(a,v,w=15):
    # Nonoverlapping averages only for visual clarity. Raw traces remain on disk.
    return np.add.reduceat(a,np.arange(0,len(a),w))/np.minimum(w,len(a)-np.arange(0,len(a),w)),np.add.reduceat(v,np.arange(0,len(v),w))/np.minimum(w,len(v)-np.arange(0,len(v),w))


def small(ed):
    fig,axes=plt.subplots(2,1,figsize=(8.5,6),sharex=True,layout="constrained")
    for level,c,m in zip((1,2,3),col,markers):
        d=R/f"3_L{level}_A"
        trace,exact=load(d/"trace.npz"),load(d/"exact_curve.npz")
        for ax,k in zip(axes,("energy_per_site","variance_per_site2")):
            x,y=rolling(trace["epoch"],trace[k],9)
            ax.plot(x,y,color=c,lw=.9,alpha=.50)
            ax.plot(exact["epoch"],exact[k],marker=m,ms=3.5,color=c,lw=1.4,label=f"L{level}, full sector")
    axes[0].axhline(ed["energy_per_site"],ls="--",color="0.24",lw=1.2,label="Lanczos")
    axes[0].legend(ncol=2)
    axes[0].set(title="(a)  Variational energy on the 3 × 4 torus",ylabel=E)
    axes[1].set(title="(b)  Energy variance",ylabel=V,xlabel="SR updates")
    for ax in axes: ax.grid(axis="y",alpha=.2)
    save(fig,"01_small_lattice")


def extrapolation(data):
    include=all((R/"lanczos_step"/f"{x}.json").exists() for x in (8,16))
    fig,axes=plt.subplots(2 if include else 1,2,figsize=(10,7.6 if include else 4.2),squeeze=False,layout="constrained")
    axs=axes[0]
    for ax,lx in zip(axs,(8,16)):
        for family,c,dx in (("seedA","#9f6745",1),("nested","#165877",-1)):
            fit=data["fits"].get(f"{lx}_{family}")
            if fit is None: continue
            p=fit["points"]
            x,y=[np.array([row[k] for row in p]) for k in ("var","e")]
            ax.plot([0,x.max()],[fit["intercept"],fit["intercept"]+fit["slope"]*x.max()],
                    ls="--" if family=="seedA" else "-",color=c,lw=1.2,
                    label="Separate A starts" if family=="seedA" else "L1 → L2 → L3")
            for i in range(len(x)):
                ax.errorbar(x[i],y[i],xerr=p[i]["var_se"],yerr=p[i]["se"],ls="none",
                            fmt=markers[i],ms=5,color=c,mfc="white" if family=="seedA" else c,capsize=2)
            ax.scatter(0,fit["intercept"],color=c,marker="x",s=30)
        ax.set_title(f"{lx} × 4  ·  "+("PBC / PBC" if lx==8 else "OBC / PBC"))
        ax.set(xlabel=V,ylabel=E)
        ax.grid(alpha=.18)
        handles,labels=ax.get_legend_handles_labels()
        ax.legend(handles+[Line2D([],[],marker=m,color="0.3",ls="none",ms=5) for m in markers],
                  labels+["L1","L2","L3"],fontsize=8,ncol=2)
    if include:
        for ax,lx in zip(axes[1],(8,16)):
            k=json.loads((R/"lanczos_step"/f"{lx}.json").read_text("utf8"))["estimates"]
            pts=k["points"]
            x=np.array([p["variance"] for p in pts])
            y=np.array([p["energy"] for p in pts])
            slope=np.polyfit(x,y,1)[0]
            ax.plot([0,x.max()],[k["intercept"],k["intercept"]+slope*x.max()],lw=1.2,color="#704c87")
            for p,m,lab in zip(pts,markers,("Parent L3","Half step","One step")):
                ax.errorbar(p["variance"],p["energy"],xerr=p["variance_se"],yerr=p["energy_se"],
                            fmt=m,color="#704c87",ms=5,capsize=2,label=lab)
            ax.scatter([0],[k["intercept"]],color="#704c87",marker="x",s=30)
            ax.set(title=f"{lx} × 4  ·  one-step Lanczos check",xlabel=V,ylabel=E)
            ax.grid(alpha=.18)
            ax.legend(fontsize=8)
    save(fig,"02_zero_variance")


def race(data):
    fig,panels=plt.subplots(2,2,figsize=(10,6.1),sharey="row",height_ratios=[2,1],layout="constrained")
    for column,lev in enumerate((2,3)):
        ax,final=panels[:,column]
        for seed,c,m,lab in zip("ABC",col,markers,names):
            key=f"16_L{lev}_{seed}"
            d=R/key
            t=load(d/"trace.npz")
            x,y=rolling(t["epoch"],t["energy_per_site"],12)
            frozen=data["cases"][key]
            ax.plot(x,y,color=c,lw=1.15,label=lab)
            for time,prev in frozen["checkpoints"].items():
                ax.errorbar(int(time),prev["e"],yerr=prev["se"],fmt=m,color=c,ms=3,mfc="white",capsize=2)
            ax.errorbar(frozen["epoch"],frozen["e"],yerr=frozen["se"],fmt=m,color=c,ms=5,capsize=3)
            final.errorbar(frozen["e"],2-"ABC".index(seed),xerr=1.96*frozen["se"],
                           fmt=m,color=c,ms=5,capsize=3)
        ax.set(title=f"Level {lev}  ·  "+("AGP + Jastrow" if lev==2 else "AGP + Jastrow + RBM"),
               xlabel="SR updates")
        ax.grid(alpha=.18)
        ax.legend(fontsize=9)
        final.set(yticks=[2,1,0],yticklabels=names,xlabel=E,title="Frozen endpoints · 95% normal intervals")
        final.set_ylim(-.5,2.5)
        final.grid(axis="x",alpha=.18)
    panels[0,0].set_ylabel(E)
    save(fig,"03_seed_race")


def orders(data):
    paths=data["order_panels"]
    fig=plt.figure(figsize=(12,6.6),layout="constrained")
    gs=fig.add_gridspec(2,4,height_ratios=[1.2,.9])
    h,pair=fig.add_subplot(gs[0,:2]),fig.add_subplot(gs[0,2:])
    heat=[fig.add_subplot(gs[1,s]) for s in range(len(paths))]
    arrays=[load(BASE/p/"orders.npz") for p in paths.values()]
    vmax=max(z["structure_mean"].max() for z in arrays)
    labels=[f"L3 {s}" for s in names]+[list(paths)[-1]]
    for z,c,m,lab,ax in zip(arrays,col+["#704c87"],markers+["D"],labels,heat):
        x=np.arange(16)
        h.errorbar(x,z["hole_mean"],yerr=z["hole_se"],color=c,fmt=m+"-",ms=3,lw=1,capsize=2,label=lab)
        pair.errorbar(x[4:],z["pair_mean"][4:],yerr=z["pair_se"][4:],fmt=m+"-",ms=3,
                      lw=1,capsize=2,color=c,label=lab)
        im=ax.imshow(z["structure_mean"].T,origin="lower",extent=(-1/16,2-1/16,-.25,1.75),
                     interpolation="none",aspect="auto",cmap="viridis",norm=colors.Normalize(0,vmax))
        ax.set(xticks=[0,.5,1,1.5],yticks=[0,.5,1,1.5],xlabel=r"$q_x/\pi$",ylabel=r"$q_y/\pi$",title=lab)
    fig.colorbar(im,ax=heat,label=r"$S^{zz}(\mathbf{q})$",shrink=.8)
    h.axhline(.125,ls=":",color="0.35",lw=1)
    h.legend(fontsize=8)
    pair.axhline(0,color=".45",lw=.8)
    pair.set_title("Singlet pair propagation from the open edge")
    pair.set(xlabel="Separation r (sites)",ylabel=r"$P_d(r)$",xticks=[4,6,8,10,12,14])
    h.set(title="Column-averaged hole density",xlabel="Column x",ylabel=r"$n_h(x)$",xticks=[0,3,6,9,12,15])
    for ax in (h,pair): ax.grid(axis="y",alpha=.18)
    save(fig,"04_competing_orders")


if __name__=="__main__":
    data=json.loads((R/"analysis.json").read_text(encoding="utf-8"))
    ed=json.loads((R/"ed.json").read_text(encoding="utf-8"))
    small(ed)
    extrapolation(data)
    race(data)
    orders(data)
