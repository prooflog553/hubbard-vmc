import json
import unittest
import numpy as np
from scipy.linalg import eigh
from krylov_stats import analyze


class TestKrylovStats(unittest.TestCase):
    def test_two_eigenvalues_recover_exact_ground_state(self):
        rg=np.random.default_rng(815)
        sample=rg.choice([-1.,2.],size=(10,300),p=[.25,.75])
        moments=sample[...,None]**np.arange(1,5)
        summary,b=analyze(moments,mu=-4.,sites=2,rng=17,nboot=200)
        self.assertAlmostEqual(summary["alpha"],-.5,places=12)
        np.testing.assert_allclose(b["energy"][:,-1],-2.5,atol=1e-12)
        np.testing.assert_allclose(b["variance"][:,-1],0.,atol=1e-13)
        json.dumps(summary,allow_nan=False)

    def test_split_and_retraining(self):
        rg=np.random.default_rng(5)
        states=np.array([-3.,1.,5.])
        x=np.stack([rg.choice(states,40,p=(.2,.4,.4) if i%2==0 else (.5,.4,.1))
                    for i in range(8)])
        m=x[...,None]**np.arange(1,5)
        summary,b=analyze(m,.3,8,rng=21,nboot=100)
        m1,m2,m3,_=m[::2].mean(axis=(0,1))
        _,vec=eigh([[m1,m2],[m2,m3]],[[1,m1],[m1,m2]])
        a=vec[1,0]/vec[0,0]
        self.assertAlmostEqual(summary["alpha"],a)
        y=x[1::2]
        weight=(1+a*y)**2
        expected=(.3+(weight*y).sum()/weight.sum())/8
        self.assertAlmostEqual(summary["points"][2]["energy"],expected)
        self.assertGreater(b["alpha"].std(),1e-3)
        self.assertTrue(np.isfinite(b["intercept"]).all())

    def test_rank_one_returns_no_extrapolation(self):
        m=np.ones((4,8,4))
        s,_=analyze(m,0.,1,nboot=16)
        self.assertEqual(s["alpha"],0.)
        self.assertIsNone(s["intercept"])
        self.assertEqual(s["valid_boot"],0)
        json.dumps(s,allow_nan=False)


if __name__=="__main__":
    unittest.main()
