"""Check the published endpoints against saved raw data and regenerate spot energies."""
import hashlib
import json
from pathlib import Path
import numpy as np
from wave import Wave
from campaign import BASE,RESULTS,CASES,label
from observables import configs_digest


def verify():
    checks={}
    for case in CASES:
        name=label(case)
        d=RESULTS/name
        with np.load(d/"final.npz") as a:
            theta=a["theta"]
            sha=hashlib.sha256(theta.astype("<f8").tobytes()).hexdigest()
            cfg=json.loads(a["config_json"].item())
            params=[cfg[k] for k in ("lx","ly","particles","level","seed","bc","rng")]
            w=Wave(*params)
            w.set_theta(theta)
            up,down,e=a["up"],a["down"],a["energy"]
            assert up.shape==down.shape==(*e.shape,w.k)
            assert all(np.min(occ)>=0 and np.max(occ)<w.n and np.all(np.diff(np.sort(occ,axis=-1),axis=-1)>0)
                       for occ in (up,down))
            ii=np.linspace(0,e.size-1,num=53,dtype=int)
            recalculated=w.state(up.reshape(-1,w.k)[ii],down.reshape(-1,w.k)[ii]).energy()
            error=np.max(abs(recalculated-e.ravel()[ii]))
            assert error<1e-8,(name,error)
            np.testing.assert_allclose(e.mean()/w.n,a["energy_per_site"],rtol=0,atol=2e-15)
            np.testing.assert_allclose(e.var()/w.n**2,a["variance_per_site2"],rtol=0,atol=2e-15)
            np.testing.assert_allclose(e.reshape(len(e),-1,int(a["block_size"])).mean(2),a["block_energy"])
            epoch=int(a["parameter_epoch"])
        with np.load(d/"trace.npz") as t:
            np.testing.assert_array_equal(t["restart_theta"],theta)
            assert len(t["epoch"])==epoch
            stages=json.loads(t["stages_json"].item())
            displacement=theta-t["theta"][0]
            changed={key:{"changed":int(np.count_nonzero(displacement[part])),
                          "total":part.stop-part.start} for key,part in w.slices.items()}
        checks[name]=dict(theta_sha256=sha,epoch=epoch,frozen_shape=list(e.shape),
                          max_abs_energy_recompute=float(error),stages=[s["first_epoch"] for s in stages],
                          changed_parameters_by_group=changed)
        if w.lx==3:
            meta=json.loads((d/"exact_eval.json").read_text("utf-8"))
            assert meta["theta_sha256_f64le"]==sha
            with np.load(d/"exact_curve.npz") as t:
                assert str(t["theta_sha256_f64le"])==sha and t["epoch"][-1]==epoch
        if w.lx==16 and w.level>=2:
            with np.load(d/"orders.npz") as o:
                assert str(o["theta_sha256"])==sha and int(o["parameter_epoch"])==epoch
                assert str(o["configurations_sha256"])==configs_digest(up,down)
                np.testing.assert_allclose(o["hole_mean"].mean(),.125,atol=1e-12)
                assert abs(o["structure_mean"][0,0])<1e-13
                for obs in ("hole","structure","pair"):
                    assert np.isfinite(o[obs+"_mean"]).all() and np.isfinite(o[obs+"_se"]).all()
    for f in ("01_small_lattice","02_zero_variance","03_seed_race","04_competing_orders"):
        for suffix in ("pdf","png"):
            src=BASE/"figures"/(f+"."+suffix)
            assert src.stat().st_size>5000
    (RESULTS/"verification.json").write_text(json.dumps(checks,indent=2),encoding="utf-8")
    print(f"{len(checks)} final parameter sets and 4 figures verified")


if __name__=="__main__":
    verify()
