"""Lanczos reference for the 3 by 4 torus, up orbitals before down orbitals."""
import argparse
import json
import math
import time
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import LinearOperator, eigsh


def torus_bonds(lx, ly):
    bonds = []
    for x in range(lx):
        for y in range(ly):
            i = x * ly + y
            bonds.extend([(i, ((x + 1) % lx) * ly + y),
                          (i, x * ly + (y + 1) % ly)])
    return bonds


def spin_basis(n, count):
    occupations = np.array(list(combinations(range(n), count)), dtype=np.intp)
    masks = np.sum(1 << occupations, axis=1)
    return occupations, masks


def spin_kinetic(masks, bonds):
    lookup = {int(s): i for i, s in enumerate(masks)}
    row, col, value = [], [], []
    for j, m in enumerate(masks):
        mask = int(m)
        for i1, i2 in bonds:
            if ((mask >> i1) ^ (mask >> i2)) & 1:
                p, q = sorted((i1, i2))
                between = (1 << q) - (1 << (p+1))
                sign = (-1)**((mask & between).bit_count())
                moved = mask ^ (1 << p) ^ (1 << q)
                row.append(lookup[moved])
                col.append(j)
                value.append(-sign)
    return coo_matrix((np.asarray(value, dtype=float), (row, col)),
                      shape=(len(masks), len(masks))).tocsr()


class ExactSector:
    def __init__(self, lx=3, ly=4, count=5):
        self.lx, self.ly, self.n = lx, ly, lx*ly
        self.occupations, self.masks = spin_basis(self.n, count)
        self.size = len(self.masks)
        self.bonds = torus_bonds(lx, ly)
        self.kinetic = spin_kinetic(self.masks, self.bonds)
        pop = np.array([i.bit_count() for i in range(1 << self.n)], dtype=np.int8)
        self.doubles = pop[self.masks[:, None] & self.masks]
        self.u = 8.0
        self.diagonal = self.u * self.doubles
        self.op = LinearOperator((self.size**2, self.size**2),
                                 matvec=self.matvec, dtype=np.float64)

    def matvec(self, vector):
        a = vector.reshape(self.size, self.size)
        return (self.kinetic @ a + (self.kinetic @ a.T).T
                + self.diagonal * a).ravel()

    def static_observables(self, vectors):
        # Normalized trace within the numerically resolved lowest multiplet.
        p = np.mean(vectors**2, axis=1).reshape(self.size, self.size)
        occupied = ((self.masks[:, None] >> np.arange(self.n)) & 1).astype(float)
        nup = (p.sum(1)[:, None] * occupied).T @ occupied
        ndn = (p.sum(0)[:, None] * occupied).T @ occupied
        cross = occupied.T @ p @ occupied
        szz = 0.25 * (nup + ndn - cross - cross.T)
        return float(np.sum(p*self.doubles)/self.n), szz

    def ground_spin_squared(self, vectors):
        """In S_z=0, <S^2> = ||S^+ psi||^2. Raise in the full spin sector."""
        k = self.occupations.shape[1]
        _, raised = spin_basis(self.n,k+1)
        _, lowered = spin_basis(self.n,k-1)
        up_index = {mask: i for i,mask in enumerate(raised)}
        dn_index = {mask: i for i,mask in enumerate(lowered)}
        norms = []
        for vector in vectors.T:
            old = vector.reshape(self.size,self.size)
            dest = np.zeros((len(raised),len(lowered)))
            for site in range(self.n):
                bit = 1 << site
                up = np.flatnonzero((self.masks & bit) == 0)
                dn = np.flatnonzero(self.masks & bit)
                row = [up_index[mask | bit] for mask in self.masks[up]]
                col = [dn_index[mask ^ bit] for mask in self.masks[dn]]
                signs = np.array([(-1)**int(mask & (bit-1)).bit_count() for mask in self.masks])
                # Down annihilation crosses all k occupied up modes.
                dest[np.ix_(row,col)] += (old[np.ix_(up,dn)]*signs[up,None]
                                          *signs[dn]*( (-1)**k ))
            norms.append(np.vdot(dest,dest))
        return float(np.mean(norms))


def solve(destination):
    start = time.perf_counter()
    output = Path(destination)
    output.mkdir(parents=True, exist_ok=True)
    sector = ExactSector()
    rng = np.random.default_rng(120905)
    v0 = rng.normal(size=sector.op.shape[0])
    k = 6
    while True:
        energy, states = eigsh(sector.op, k=k, which="SA", v0=v0, ncv=max(32,4*k),
                               tol=3e-13)
        lowest = np.abs(energy - energy[0]) < 1e-9
        if not np.all(lowest):
            break
        k *= 2
    residual = np.array([np.linalg.norm(sector.matvec(v) - ev*v)
                         for v, ev in zip(states.T, energy)])
    double, szz = sector.static_observables(states[:, lowest])
    # Average all origins for C(dx,dy); the full matrix is retained too.
    index = np.arange(sector.n).reshape(sector.lx, sector.ly)
    corr = np.array([[np.mean(szz[index,np.roll(index,(-dx,-dy),(0,1))])
                      for dy in range(sector.ly)] for dx in range(sector.lx)])
    record = dict(lx=3, ly=4, nup=5, ndown=5, sites=12, hopping=1.0, U=8.,
                  boundary="PBC/PBC", dimension=int(math.comb(12,5)**2),
                  bond_count=len(sector.bonds), energy=float(energy[0]),
                  energy_per_site=float(energy[0]/12), double_per_site=double,
                  low_energies=energy.tolist(), absolute_residuals=residual.tolist(),
                  resolved_ground_multiplicity=int(sum(lowest)),
                  ground_to_next_gap=float(energy[~lowest][0]-energy[0]),
                  ground_spin_squared=sector.ground_spin_squared(states[:,lowest]),
                  spin="Sz=(n_up-n_down)/2; C averaged over all origins.",
                  elapsed_seconds=time.perf_counter()-start, spin_corr_displacement=corr.tolist())
    np.savez_compressed(output/'ed.npz', energy=energy, residual=residual,
                        ground_vectors=states[:,lowest], masks=sector.masks,
                        spin_zz=szz, spin_zz_delta=corr, double_per_site=double)
    (output/'ed.json').write_text(json.dumps(record,indent=2),encoding="utf-8")
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path(__file__).parent/"results")
    solve(parser.parse_args().output)
