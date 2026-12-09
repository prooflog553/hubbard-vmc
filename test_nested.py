"""Verify the embedded wave, including signs, normalization and local H."""
import unittest
import numpy as np
from wave import Wave
from nested import embed, check_embedding


class TestEmbedding(unittest.TestCase):
    def test_both_rungs_for_both_benchmarks(self):
        for lx, k, bc in [(8, 14, "PBC"), (16, 28, "OBC")]:
            rng = np.random.default_rng(1309)
            low = Wave(lx, 4, k, 1, "A", bc, rng)
            # Independent but well-conditioned test Slaters, then use a
            # finite-temperature walker sample to exercise typical amplitudes.
            t = low.theta.copy()
            for key in ("u", "d"):
                t[low.slices[key]] = np.linalg.qr(rng.normal(size=(low.n, k)))[0].ravel()
            low.set_theta(t)
            state = low.start(16, rng)
            for step in range(320):
                state.step(step%2, rng.integers(k,size=16), rng.integers(low.n,size=16),rng.random(16))
                if step%64 == 63:
                    state.rebuild()
            for level in (2, 3):
                high = Wave(lx,4,k,level,"A",bc,rng)
                high.set_theta(embed(low, high))
                diag = check_embedding(low, high, state.up, state.dn)
                self.assertLess(diag["max_abs_local_energy_difference"],1e-10)
                self.assertLess(diag["max_abs_log_amplitude_difference"],1e-11)
                if level == 3:
                    jac = high.state(state.up, state.dn).derivatives()[:,high.slices["W"]]
                    self.assertGreater(np.std(jac,axis=0).max(),.05)
                low = high


if __name__ == "__main__":
    unittest.main()
