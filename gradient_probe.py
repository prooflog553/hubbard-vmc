"""Cross-fit residual variational gradients at frozen 16 x 4 endpoints."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
from engine import atomic_json, sr_step
from directions import collective_directions
from wave import Wave
import numpy as np
from scipy.stats import t


def simple_observations(state):
    x, y = np.divmod(np.arange(state.wave.n), state.wave.ly)
    fields = {"g": -np.sum((state.pos[0]>=0) & (state.pos[1]>=0),axis=1)}
    for name, func in [("cos",np.cos),("sin",np.sin)]:
        for p in [4,8]:
            fields[f"charge_{name}_lambda{p}"] = state.rho @ func(2*np.pi*x/p)
            af = (-1.)**(x+y)*func(np.pi*x/p)
            fields[f"spin_{name}_lambda{p}"] = state.sz @ af
    fields["spin_staggered"] = state.sz @ ((-1.)**(x+y))
    return fields


def directional_log_derivative(state,direction):
    """Contract the analytic derivatives without forming B x P on held-out chains."""
    w=state.wave
    view=lambda key: direction[w.slices[key]].reshape(w.shapes[key])
    out=-view("g")[0]*np.sum((state.pos[0]>=0)&(state.pos[1]>=0),axis=1)
    if w.level==1:
        for key,inv,sites in zip(("u","d"),state.invs,(state.up,state.dn)):
            out+=np.einsum("bij,bji->b",inv,view(key)[sites])
    else:
        sub=view("f")[state.up[:,:,None],state.dn[:,None,:]]
        out+=np.einsum("bij,bji->b",state.inv,sub)
        for key,field in (("v",state.rho),("w",state.sz)):
            kernel=np.r_[0.,view(key)][w.shell]
            out-=.5*np.sum((field@kernel)*field,axis=1)
    if w.level==3:
        W=view("W")
        change=(state.pos[0]>=0)@W[0]+(state.pos[1]>=0)@W[1]
        change+=view("b")-(w.k/w.n)*W.sum(axis=(0,1))
        out+=np.sum(change*np.tanh(state.hidden),axis=1)
    return out


def collect(wave, up, down, direction=None):
    shape=up.shape[:2]
    up=up.reshape(-1,wave.k)
    down=down.reshape(-1,wave.k)
    full=[]
    simple={}
    for i in range(0,len(up),48):
        st=wave.state(up[i:i+48],down[i:i+48])
        full.append(st.derivatives() if direction is None else directional_log_derivative(st,direction))
        for key,val in simple_observations(st).items():
            simple.setdefault(key,[]).append(val)
    full=np.concatenate(full)
    return full.reshape((*shape,*full.shape[1:])), {k:np.concatenate(v).reshape(shape) for k,v in simple.items()}


def chain_moments(e, o):
    return np.column_stack([a.mean(axis=1) for a in (e,o,e*o,o**2)])


def gradient(moment, fs_step, sites):
    e, o, eo, oo = np.moveaxis(moment,-1,0)
    length = np.sqrt(np.maximum(oo-o**2,0))
    raw_grad = 2*(eo-e*o)/sites
    return raw_grad, length, fs_step*raw_grad/length


def inference(e, obs, fs_step):
    # Nonlinear projection/metric normalization is jackknifed jointly.
    m = chain_moments(e,obs)
    raw, fs, de = gradient(m.mean(0),fs_step,64)
    leave=gradient((m.sum(0)-m)/(len(m)-1),fs_step,64)[2]
    se=float(np.sqrt((1-1/len(m))*np.sum((leave-leave.mean())**2)))
    t95=float(t.ppf(.975, len(m)-1))
    simultaneous=float(t.ppf(1-.025/6,len(m)-1))
    return dict(raw_derivative_per_site=float(raw),holdout_fs_length=float(fs),
                projected_change_per_site=float(de),se=se,
                ci95=[float(de-t95*se),float(de+t95*se)],
                ci95_family_six_states=[float(de-simultaneous*se),float(de+simultaneous*se)],
                chain_moments=m.tolist())


def probe(path, max_train, max_hold, fs_step):
    with np.load(path) as data:
        cfg=json.loads(data["config_json"].item())
        epoch=int(data["parameter_epoch"])
        theta=data["theta"]
        e=data["energy"]
        up,down=data["up"],data["down"]
    wave=Wave(16,4,28,cfg["level"],cfg["seed"],"OBC",cfg["rng"])
    wave.set_theta(theta)
    # Predetermined split; no values are consulted in choosing indices.
    train=np.arange(0,len(e),2)
    hold=np.arange(1,len(e),2)
    train_time=np.linspace(0,e.shape[1]-1,min(e.shape[1],max_train//len(train)),dtype=int)
    hold_time=np.linspace(0,e.shape[1]-1,min(e.shape[1],max_hold),dtype=int)
    def sample(array, rows, times):
        return array[np.ix_(rows,times)]
    e_train=sample(e,train,train_time)
    e_hold=sample(e,hold,hold_time)
    g,o_train=collect(wave,sample(up,train,train_time),sample(down,train,train_time))
    q=cfg.get("collective_gain",6.)*collective_directions(wave) if cfg.get("collective") else None
    direction,info=sr_step(g,e_train,1.,cfg["shift"],fs_step,q)
    train_sr=(g@direction).reshape(e_train.shape)
    del g
    o_sr,o_hold=collect(wave,sample(up,hold,hold_time),sample(down,hold,hold_time),direction)
    probes={"SR":inference(e_hold,o_sr,fs_step)}
    probes["SR"]["train_first_order"]=float(gradient(chain_moments(e_train,train_sr).mean(0),fs_step,64)[2])
    groups=[["g"],[k for k in o_train if k.startswith("charge_")],[k for k in o_train if k.startswith("spin_")]]
    for group_name,keys in zip(["g","charge","spin"],groups):
        signed=[float(gradient(chain_moments(e_train,o_train[k]).mean(0),fs_step,64)[2]) for k in keys]
        i=int(np.argmax(np.abs(signed)))
        sign=-np.sign(signed[i]) if signed[i] else 1.
        rec=inference(e_hold,sign*o_hold[keys[i]],fs_step)
        rec.update(selected_training_mode=keys[i],sign=float(sign),train_first_order=-abs(signed[i]))
        probes[group_name]=rec
    return dict(parameter_epoch=epoch,theta_sha256=hashlib.sha256(theta.tobytes()).hexdigest(),
                direction_sha256=hashlib.sha256(direction.tobytes()).hexdigest(),
                train_chains=train.tolist(),holdout_chains=hold.tolist(),
                train_time_indices=train_time.tolist(),holdout_time_indices=hold_time.tolist(),
                target_fs_step=fs_step,shift=float(cfg["shift"]),
                collective_gain=cfg.get("collective_gain",6.) if cfg.get("collective") else 0.,cg_residual=float(info["cg_residual"]),
                probes=probes)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epoch",required=True,type=int)
    p.add_argument("--cases",nargs="+",default=[f"16_L{l}_{s}" for l in (2,3) for s in "ABC"])
    p.add_argument("--train-draws",type=int,default=960)
    p.add_argument("--holdout-times",type=int,default=512)
    p.add_argument("--full-holdout",action="store_true",
                   help="Use every available draw of the independent evaluation chains; retain the fixed-size probe separately.")
    p.add_argument("--fs",type=float,default=.04)
    p.add_argument("--wait",action="store_true",help="Wait for the specified frozen endpoints and refresh the independent statistical audit.")
    args=p.parse_args()
    root=Path(__file__).resolve().parent/"results"
    for key in args.cases:
        base=root/key
        path=base/f"eval_{args.epoch:04d}.npz"
        while not path.exists():
            path=base/"final.npz"
            record=base/"final.json"
            if record.exists() and json.loads(record.read_text(encoding="utf-8"))["parameter_epoch"]==args.epoch:
                break
            if not args.wait:
                raise FileNotFoundError(f"No frozen epoch {args.epoch} for {key}")
            time.sleep(8)
            path=base/f"eval_{args.epoch:04d}.npz"
        out=probe(path,args.train_draws,2**30 if args.full_holdout else args.holdout_times,args.fs)
        if out["parameter_epoch"]!=args.epoch:
            raise ValueError(f"{key} does not have frozen epoch {args.epoch}")
        out["method"]="Predetermined even-index chains for fitting; odd-index chains for evaluation. First-order change is 0.04 times 2 Cov(E,O)/(N sd(O)) at default FS step. Delete-one-whole-chain t interval conditional on the selected direction. A finite step has curvature error; finite probes cannot prove a stationary point."
        suffix="_alltimes" if args.full_holdout else ""
        atomic_json(base/f"gradient_{args.epoch:04d}{suffix}.json",out)
        summary=out["probes"]["SR"]
        print(key,args.epoch,summary["projected_change_per_site"],summary["ci95"],flush=True)
    if args.wait:
        from check_statistics import scan
        audit=scan(root)
        atomic_json(root/"statistical_audit.json",audit)
