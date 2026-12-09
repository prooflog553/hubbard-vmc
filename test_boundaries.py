"""Independent signed local-energy check on an interacting 3x4 cylinder."""
import json
from pathlib import Path
import unittest

import numpy as np
from wave import Wave


def direct_amplitude(wave, up, dn):
    up, dn = np.sort(up), np.sort(dn)
    ou, od = (np.bincount(v,minlength=12) for v in (up,dn))
    rho, sz = ou+od,(ou-od)/2
    off = wave.V - np.eye(12)*wave.g
    logj = -wave.g*(ou @ od) - .5*(rho @ off @ rho+sz @ wave.Wspin @ sz)
    hidden = wave.b+(ou-5/12) @ wave.W[0]+(od-5/12) @ wave.W[1]
    rbm = np.prod(np.cosh(hidden))
    return np.linalg.det(wave.f[np.ix_(up,dn)])*np.exp(logj)*rbm


def manual_energy(wave, up, dn, boundary):
    norm = direct_amplitude(wave,up,dn)
    mask = int(np.sum(1<<up)+np.sum(1<<(12+dn)))
    e = 8.*sum(np.isin(up,dn))
    seam_hops = 0
    for s,occupied in enumerate((up,dn)):
        for slot,old in enumerate(occupied):
            x,y = divmod(int(old),4)
            for dx,dy in ((-1,0),(1,0),(0,-1),(0,1)):
                edge = x+dx < 0 or x+dx >= 3
                if edge and boundary == "OBC":
                    continue
                target = ((x+dx)%3)*4+(y+dy)%4
                annihilator, creator = int(old)+12*s,target+12*s
                if mask & (1<<creator):
                    continue
                sign1 = (-1)**(mask & ((1<<annihilator)-1)).bit_count()
                removed = mask^(1<<annihilator)
                sign2 = (-1)**(removed & ((1<<creator)-1)).bit_count()
                trial = [up.copy(),dn.copy()]
                trial[s][slot] = target
                hopping = 1. if edge and boundary=="APBC" else -1.
                e += sign1*sign2*hopping*direct_amplitude(wave,*trial)/norm
                seam_hops += edge
    return e,seam_hops


def check_boundaries():
    out = {}
    for bc in ("APBC","OBC"):
        w = Wave(3,4,5,3,"C",bc,651)
        rng = np.random.default_rng(72041)
        theta = w.theta.copy()
        theta[w.slices["f"]] = rng.normal(0.,.7,w.shapes["f"]).ravel()
        theta[w.slices["W"]] = rng.normal(0.,.18,w.shapes["W"]).ravel()
        w.set_theta(theta)
        up, dn = [], []
        for _ in range(64):
            # Reproducibly choose test configurations with numerically stable
            # reference quotients. Rare near-node sensitivity is a separate test.
            while True:
                a,b = (rng.choice(12,5,replace=False) for _ in range(2))
                if np.linalg.cond(w.f[np.ix_(a,b)]) < 15:
                    break
            up.append(a)
            dn.append(b)
        tested = w.state(up,dn).energy()
        reference,seam = np.array([manual_energy(w,a,b,bc) for a,b in zip(up,dn)]).T
        out[bc]=dict(samples=len(up),U=8,spin_up=5,spin_down=5,level=3,
                     maximal_absolute_error=float(np.max(abs(tested-reference))),
                     seam_hops_evaluated=int(np.sum(seam)),
                     maximum_test_matrix_condition=15,
                     validation="canonical 24-orbital ladder operators, direct AGP/Jastrow/RBM amplitudes")
    return out


class BoundaryTest(unittest.TestCase):
    def test_signed_bonds_for_both_x_boundaries(self):
        result=check_boundaries()
        self.assertGreater(result["APBC"]["seam_hops_evaluated"],0)
        self.assertEqual(result["OBC"]["seam_hops_evaluated"],0)
        for case in result.values():
            self.assertLess(case["maximal_absolute_error"],1e-12)


if __name__=="__main__":
    result=check_boundaries()
    print(json.dumps(result,indent=2))
    assert all(item["maximal_absolute_error"]<1e-12 for item in result.values())
    (Path(__file__).parent/"results"/"ed_boundaries.json").write_text(
        json.dumps(result,indent=2),encoding="utf-8")
