"""Independent Fock-space check of the singlet diagnostic on an open strip."""
from itertools import combinations
import unittest
import numpy as np
from scipy.sparse import coo_matrix
from observables import diagonal_observables, occupation, pair_estimate, pair_terms


def sector(n, k):
    return np.array(list(combinations(range(n), k)), dtype=int).reshape(-1,k)


def delta_matrix(lx, ly, x, y, masks, smaller):
    n = lx*ly
    rows, cols, vals = [], [], []
    site = x*ly+y
    for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)]:
        if not 0 <= x+dx < lx:
            continue
        j = (x+dx)*ly + (y+dy)%ly
        for up,dn in [(site,n+j),(j,n+site)]:
            for col, mask in enumerate(masks):
                m = int(mask)
                if m & (1<<up) and m & (1<<dn):
                    phase = (-1)**((m & ((1<<up)-1)).bit_count())
                    m ^= 1<<up
                    phase *= (-1)**((m & ((1<<dn)-1)).bit_count())
                    rows.append(smaller[m ^ (1<<dn)])
                    cols.append(col)
                    vals.append((1 if dx else -1)*phase/np.sqrt(8))
    return coo_matrix((vals,(rows,cols)), shape=(len(smaller),len(masks))).tocsr()


class TestPair(unittest.TestCase):
    def test_against_four_operator_matrix(self):
        lx,ly,k=3,3,2
        n=lx*ly
        single=sector(n,k)
        u=np.repeat(single,len(single),axis=0)
        d=np.tile(single,(len(single),1))
        masks=(1<<u).sum(1)+((1<<(d+n)).sum(1))
        lookup={mask:i for i,mask in enumerate(masks)}
        small=sector(n,k-1)
        small_masks=((1<<small).sum(1)[:,None]+(1<<(small+n)).sum(1)).ravel()
        smaller={mask:i for i,mask in enumerate(small_masks)}
        psi=np.random.default_rng(5243).choice([-1.,1.],size=len(masks))*np.linspace(.7,1.2,len(masks))
        class DenseState:
            def canonical_pair_ratio(self,w,a,b,c,dst):
                final=masks[w]^(1<<a)^(1<<c)^(1<<(n+b))^(1<<(n+dst))
                return psi[[lookup[m] for m in final]]/psi[w]
        seen=pair_estimate(DenseState(),occupation(u,n),occupation(d,n),pair_terms(lx,ly),lx)
        for r in range(lx):
            reference=np.zeros(len(masks))
            for y in range(ly):
                dr=delta_matrix(lx,ly,r,y,masks,smaller)
                d0=delta_matrix(lx,ly,0,y,masks,smaller)
                reference += dr.T@(d0@psi)/ly
            np.testing.assert_allclose(seen[:,r],reference/psi,rtol=0,atol=3e-15)

    def test_sum_rules(self):
        u=occupation(np.array([[0,3,5],[2,4,6]]),8)
        d=occupation(np.array([[2,3,6],[0,4,7]]),8)
        h,s=diagonal_observables(u,d,2,4)
        np.testing.assert_allclose(h.mean(1),.25)
        np.testing.assert_allclose(s[:,0,0],0.)
        np.testing.assert_allclose(s.sum((1,2)),((u-d)**2).sum(1)*.25)


if __name__ == "__main__":
    unittest.main()
