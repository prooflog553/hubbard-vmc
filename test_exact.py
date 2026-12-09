"""Exhaustive 3x4 local-energy test against explicit ladder operators.

The orbitals and the repulsion are nonzero and the Slater determinants have
full support in this test. Neither a ground state nor ED's vector is needed as
an input wavefunction. Run from this directory with python -m unittest test_exact.
"""
import json
import unittest
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix

from exact import ExactSector


def ladder_hopping(sector):
    # Four directed nearest neighbours on the torus, generated independently
    # of ExactSector.bonds. Apply c_old and c†_new in right-to-left order.
    row, col, val = [], [], []
    lookup = {int(mask): k for k, mask in enumerate(sector.masks)}
    for k, mask_in in enumerate(sector.masks):
        mask = int(mask_in)
        for old in sector.occupations[k]:
            old = int(old)
            x, y = divmod(old, 4)
            removed = mask ^ (1 << old)
            annihilate = (mask & ((1 << old)-1)).bit_count()
            for dx, dy in ((-1,0),(1,0),(0,-1),(0,1)):
                new = ((x+dx)%3)*4+(y+dy)%4
                if (removed >> new) & 1:
                    continue
                create = (removed & ((1 << new)-1)).bit_count()
                row.append(lookup[removed | (1 << new)])
                col.append(k)
                val.append(-((-1)**(annihilate+create)))
    return coo_matrix((np.asarray(val,dtype=float), (row,col)),
                      shape=(sector.size,sector.size)).tocsr()


def full_support_orbitals(n, order):
    # Every minor of the first five consecutive complex Fourier modes is a
    # Vandermonde product. The equivalent real basis keeps identical support.
    angle = 2*np.pi*np.asarray(order)/n
    raw = np.column_stack((np.ones(n), np.cos(angle), np.sin(angle),
                           np.cos(2*angle), np.sin(2*angle)))
    raw[:,0] *= 1/np.sqrt(n)
    raw[:,1:] *= np.sqrt(2/n)
    return raw


def exhaustive_check(destination=None):
    from wave import Wave

    sector = ExactSector()
    kinetic = ladder_hopping(sector)
    assert (kinetic-sector.kinetic).nnz == 0
    fitter = Wave(3,4,5,1,"A","PBC",rng=42)
    row_u = [4,0,11,6,9,1,5,8,3,2,7,10]
    row_d = [1,8,11,2,10,4,3,7,0,5,6,9]
    u = full_support_orbitals(12,row_u)
    d = full_support_orbitals(12,row_d)
    g = 0.29
    th = fitter.theta.copy()
    th[fitter.slices['u']] = u.ravel()
    th[fitter.slices['d']] = d.ravel()
    th[fitter.slices['g']] = g
    fitter.set_theta(th)
    det_u = np.linalg.det(u[sector.occupations])
    det_d = np.linalg.det(d[sector.occupations])
    psi = (det_u[:,None]*det_d[None,:])*np.exp(-g*sector.doubles)
    assert np.all(psi != 0) and np.min(psi)<0<np.max(psi)
    # Spin-down hops cross an equal number of up-spin creation and
    # annihilation operators. The two factors (-1)^Nup cancel exactly.
    hpsi = kinetic @ psi + (kinetic @ psi.T).T + 8*sector.doubles*psi
    local_reference = hpsi.ravel()/psi.ravel()
    measured = np.empty(psi.size)
    for start in range(0,psi.size,256):
        take = slice(start,min(psi.size,start+256))
        idx_up, idx_dn = np.divmod(np.arange(take.start,take.stop),sector.size)
        state = fitter.state(sector.occupations[idx_up], sector.occupations[idx_dn])
        measured[take] = state.energy()
    norm = np.vdot(psi,psi)
    expected = np.vdot(psi,hpsi)/norm
    expectation = np.dot((psi*psi).ravel(),measured)/norm
    second_ref = np.vdot(hpsi,hpsi)/norm
    second_local = np.dot((psi*psi).ravel(),measured**2)/norm
    abs_diff = np.abs(measured-local_reference)
    result = dict(basis_states=psi.size, nonzero_amplitudes=int(np.count_nonzero(psi)),
                  signs_tested=True,g=g,hopping=1.,U=8., min_abs_amplitude=float(np.min(abs(psi))),
                  max_abs_local_energy_error=float(abs_diff.max()),
                  rms_local_energy_error=float(np.sqrt(np.mean(abs_diff**2))),
                  rayleigh_energy=float(expected), weighted_local_energy=float(expectation),
                  absolute_expectation_error=float(abs(expected-expectation)),
                  absolute_second_moment_error=float(abs(second_ref-second_local)),
                  local_energy_reference="sequential operators, separate sparse spin sectors",
                  tested_estimator="Wave.state(...).energy()")
    if destination:
        Path(destination).write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result


class ExactTest(unittest.TestCase):
    def test_all_627264_local_energies(self):
        result=exhaustive_check()
        self.assertLess(result["max_abs_local_energy_error"],1e-12)
        self.assertLess(result["absolute_expectation_error"],1e-12)
        self.assertLess(result["absolute_second_moment_error"],1e-12)


if __name__ == "__main__":
    record=exhaustive_check(Path(__file__).parent/"results"/"ed_exhaustive.json")
    print(json.dumps(record,indent=2))
    assert record["max_abs_local_energy_error"]<1e-12
    assert record["absolute_expectation_error"]<1e-12
    assert record["absolute_second_moment_error"]<1e-12
