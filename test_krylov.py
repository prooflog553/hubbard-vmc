"""Full 627264-state checks of D² psi and the node-importance correction."""
import json
from pathlib import Path
import unittest

from krylov import Wave, node_correction, random_probe, two_actions
import numpy as np
from exact import ExactSector
from exact_eval import amplitudes


def full_check():
    sec=ExactSector()
    reference={}
    rng=np.random.default_rng(240653)
    for name in ("dense","with_nodes"):
        w=Wave(3,4,5,3,"C","PBC",826)
        th=w.theta.copy()
        f=rng.normal(0.,.8,(12,12)) if name=="dense" else np.eye(12)
        th[w.slices["f"]]=f.ravel()
        w.set_theta(th)
        psi=amplitudes(sec,w)
        mu=7.13
        chi=sec.matvec(psi)-mu*psi
        zeta=sec.matvec(chi)-mu*chi
        support=psi!=0
        probability=psi**2
        root=rng.choice(len(psi),96,p=probability)
        u=sec.occupations[root//sec.size]
        d=sec.occupations[root%sec.size]
        # Deliberately permute particle slots, preserving the canonical basis.
        u=u[:,::-1]
        d=np.roll(d,1,axis=1)
        a,b,rare,zero=two_actions(w,u,d,mu)
        reference[name]=dict(nonzero_parent_configurations=int(support.sum()),
                             D_ratio_error=float(np.max(abs(a-chi[root]/psi[root]))),
                             D2_ratio_error=float(np.max(abs(b-zeta[root]/psi[root]))),
                             exact_zero_virtual_hops=zero)
        assert reference[name]["D_ratio_error"]<1e-11
        assert reference[name]["D2_ratio_error"]<5e-10
        if name=="dense":
            continue
        assert zero>0
        graph=abs(sec.kinetic)
        degree=np.asarray(graph.sum(axis=1)).ravel()
        diag=1-.5/(8*w.k)*(degree[:,None]+degree)
        def step(p):
            return diag*p+.5/(8*w.k)*(graph@p+(graph@p.T).T)
        q=step(step(probability.reshape(sec.size,sec.size))).ravel()
        rz=9184
        up,dn=random_probe(w,u,d,np.random.default_rng(rz))
        maskbits=lambda occ:np.sum(1<<occ,axis=1)
        lookup={int(n):i for i,n in enumerate(sec.masks)}
        z=np.array([lookup[int(v)]*sec.size+lookup[int(m)]
                    for v,m in zip(maskbits(up),maskbits(dn))])
        hit=~support[z]
        assert hit.sum()>10
        corrected,triggered=node_correction(w,u,d,mu,np.random.default_rng(rz))
        np.testing.assert_array_equal(triggered,hit)
        true=np.column_stack((chi**2,chi*zeta,zeta**2))
        expected=true[z[hit]]/q[z[hit],None]
        np.testing.assert_allclose(corrected[hit],expected,rtol=3e-13,atol=3e-10)
        missing=true[~support].sum(axis=0)
        assert np.all(missing>0)
        reference[name].update(probed_exact_zeros=int(hit.sum()),
                               largest_relative_correction_error=float(np.max(
                                   abs(corrected[hit]-expected)/np.maximum(abs(expected),1))),
                               missing_fraction_D2_D3_D4=(missing/true.sum(axis=0)).tolist(),
                               probability_normalization=float(q.sum()))
    return reference


def calibrated_endpoint(base):
    """Deterministic extrapolation bias on the actual 680-update small-lattice state."""
    from scipy.linalg import eigh
    from krylov_stats import _points, _fit

    sec=ExactSector()
    w=Wave(3,4,5,3,"A","PBC")
    with np.load(base/"3_L3_A"/"final.npz") as data:
        w.set_theta(data["theta"])
        epoch=int(data["parameter_epoch"])
    psi=amplitudes(sec,w)
    hp=sec.matvec(psi)
    mu=np.dot(psi,hp)
    chi=hp-mu*psi
    zeta=sec.matvec(chi)-mu*chi
    moments=np.array([np.dot(psi,chi),np.dot(chi,chi),np.dot(chi,zeta),np.dot(zeta,zeta)])
    m1,m2,m3,_=moments
    _,v=eigh([[m1,m2],[m2,m3]],[[1,m1],[m1,m2]])
    alpha=v[1,0]/v[0,0]
    energy,variance=_points(moments,np.array(alpha),mu,12)
    intercept,_=_fit(variance,energy)
    pair_intercept,_=_fit(variance[1:],energy[1:])
    roots=np.random.default_rng(1001).choice(len(psi),96,p=psi**2)
    _,b,_,zeros=two_actions(w,sec.occupations[roots//sec.size],sec.occupations[roots%sec.size],mu)
    error=float(np.max(abs(b-zeta[roots]/psi[roots])))
    assert error<1e-10
    with np.load(base/"ed.npz") as ed:
        exact=float(ed["energy"][0]/12)
    return dict(epoch=epoch,alpha=float(alpha),energy_per_site=energy.tolist(),
                variance_per_site2=variance.tolist(),ed_energy_per_site=exact,
                intercept=float(intercept),intercept_minus_ed=float(intercept-exact),
                pair_intercept=float(pair_intercept),max_abs_D2_error=error,zero_virtual_hops=zeros)


def check_saved_series(base):
    import hashlib
    from krylov_stats import analyze

    result={}
    folder=base/"lanczos_step"
    for lx in (8,16):
        if not (folder/f"{lx}.json").is_file():
            continue
        report=json.loads((folder/f"{lx}.json").read_text(encoding="utf-8"))
        with np.load(base/"nested"/f"{lx}_L3"/"final.npz") as parent, np.load(folder/f"{lx}.npz") as raw:
            assert np.array_equal(raw["theta"],parent["theta"])
            assert hashlib.sha256(raw["theta"].tobytes()).hexdigest()==report["theta_sha256"]
            times=raw["time_indices"]
            for key in ("up","down"):
                assert np.array_equal(raw[key],parent[key][:,times])
            a,b=raw["raw_a_b"].transpose(2,0,1)
            restored=np.stack((a,a*a,a*b,b*b),axis=2)
            restored[:,:,1:]+=raw["node_contributions"]
            assert np.array_equal(restored,raw["moments"])
            again,boot=analyze(restored,float(raw["mu"]),4*lx)
            assert again["intercept"]==report["estimates"]["intercept"]
            with np.load(folder/f"{lx}_bootstrap.npz") as archived:
                for k,v in boot.items():
                    assert np.array_equal(archived[k],v,equal_nan=True)
            result[str(lx)]=dict(chain_frames=list(a.shape),frozen_parent_and_frames_match=True,
                                 reconstructed_moments_and_bootstrap_match=True)
    return result


class KrylovTest(unittest.TestCase):
    def test_against_full_hamiltonian_with_nodes(self):
        full_check()


if __name__=="__main__":
    result=full_check()
    out=Path(__file__).parent/"results"/"lanczos_step"
    out.mkdir(exist_ok=True)
    result["actual_3x4_L3"]=calibrated_endpoint(out.parent)
    result["frozen_series"]=check_saved_series(out.parent)
    (out/"ed_check.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))
