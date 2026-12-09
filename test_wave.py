"""Independent direct determinant, log-derivative, and inverse drift checks."""
import unittest
import numpy as np
from wave import Wave


class WaveTests(unittest.TestCase):
    @staticmethod
    def make(level, seed="A"):
        w = Wave(3, 4, 5, level, seed, "APBC", 29)
        r = np.random.default_rng(7041)
        p = w.theta.copy()
        # Exercise generic full-support amplitudes, without relying on point
        # symmetries of the seed or zeros in the shell or RBM parameters.
        for key in (("u", "d") if level == 1 else ("f",)):
            p[w.slices[key]] = r.normal(size=w.shapes[key]).ravel()
        w.set_theta(p)
        return w

    def test_rank_one_absolute_drift(self):
        rng = np.random.default_rng(2091)
        errs = {}
        for level in (1, 2, 3):
            w = self.make(level)
            s = w.start(5, rng)
            maximum, moves = 0., 0
            for t in range(240):
                accepted = s.step(t % 2, rng.integers(w.k, size=s.B),
                                  rng.integers(w.n, size=s.B), rng.random(s.B))
                moves += accepted.sum()
                fresh = w.state(s.up, s.dn)
                actual = s.invs if level == 1 else [s.inv]
                expected = fresh.invs if level == 1 else [fresh.inv]
                maximum = max(maximum, *(np.max(abs(a-b)) for a, b in zip(actual, expected)))
                if (t + 1) % 40 == 0:
                    s.rebuild()
            self.assertGreater(moves, 30)
            self.assertLess(maximum, 1e-11)
            errs[level] = (int(moves), float(maximum))
        print("Accepted moves and maximum absolute inverse error:", errs)

    def test_two_replacements_and_identity(self):
        rng = np.random.default_rng(574)
        for level in (1, 2, 3):
            w = self.make(level, "C")
            s = w.start(6, rng)
            z = np.repeat(np.arange(s.B), 80)
            a = s.up[z, rng.integers(w.k, size=len(z))]
            b = s.dn[z, rng.integers(w.k, size=len(z))]
            c = rng.integers(w.n, size=len(z))
            d = rng.integers(w.n, size=len(z))
            c[::3] = a[::3]
            d[::4] = b[::4]
            actual = s.canonical_pair_ratio(z, a, b, c, d)
            up, dn = s.up[z].copy(), s.dn[z].copy()
            i, j = s.pos[0, z, a], s.pos[1, z, b]
            valid = ((s.pos[0, z, c] < 0) | (a == c)) & ((s.pos[1, z, d] < 0) | (b == d))
            up[np.arange(len(z)), i] = c
            dn[np.arange(len(z)), j] = d
            initial, li = w.signed_log_amplitude(s.up, s.dn)
            final, lf = w.signed_log_amplitude(up[valid], dn[valid])
            expected = np.zeros(len(z))
            expected[valid] = final * initial[z[valid]] * np.exp(lf - li[z[valid]])
            np.testing.assert_allclose(actual, expected, rtol=3e-12, atol=3e-12)

    def test_cylinder_rank_one_drift_in_equilibrium_sample(self):
        rng = np.random.default_rng(8030)
        results = {}
        for lx, k, bc in [(8,14,"PBC"), (16,28,"OBC")]:
            wave = Wave(lx,4,k,3,"B",bc,rng)
            state = wave.start(6,rng)
            for t in range(1800):
                state.step(t%2,rng.integers(k,size=6),rng.integers(wave.n,size=6),rng.random(6))
                if t%32 == 31:
                    state.rebuild()
            state.rebuild()
            worst = 0.
            for t in range(200):
                state.step(t%2,rng.integers(k,size=6),rng.integers(wave.n,size=6),rng.random(6))
                fresh = wave.state(state.up,state.dn)
                worst = max(worst,float(np.max(abs(fresh.inv-state.inv))))
                if t%32 == 31:
                    state.rebuild()
            self.assertLess(worst,1e-11)
            results[lx] = worst
        print("Cylinder equilibrium-sample maximum absolute inverse errors:",results)

    def test_all_free_parameter_groups(self):
        rng = np.random.default_rng(482)
        for level in (1, 2, 3):
            w = self.make(level)
            s = w.start(6, rng)
            theta = w.theta.copy()
            der = s.derivatives()
            for key, sec in w.slices.items():
                delta = np.zeros_like(theta)
                delta[sec] = rng.normal(size=sec.stop-sec.start)
                delta /= np.linalg.norm(delta)
                eps = 1e-6
                w.set_theta(theta + eps * delta)
                _, hi = w.signed_log_amplitude(s.up, s.dn)
                w.set_theta(theta - eps * delta)
                _, lo = w.signed_log_amplitude(s.up, s.dn)
                np.testing.assert_allclose((hi-lo)/(2*eps), der @ delta, rtol=3e-6, atol=8e-8,
                                           err_msg="directional SR derivative: "+key)
            w.set_theta(theta)

    def test_uniform_initial_rbm_translation(self):
        for lx in (3, 8, 16):
            k = {3: 5, 8: 14, 16: 28}[lx]
            w = Wave(lx, 4, k, 3, "A", "PBC", 27)
            s = w.start(10, 484)
            _, base = w.signed_log_amplitude(s.up, s.dn)
            for transform in (lambda z: (z + 4) % w.n,
                              lambda z: (z//4)*4 + (z+1) % 4):
                _, moved = w.signed_log_amplitude(transform(s.up), transform(s.dn))
                np.testing.assert_allclose(base, moved, atol=2e-10, rtol=0.)

    def test_collective_directions_contain_charge_and_antiphase_spin(self):
        from directions import collective_directions
        for level in (1, 2, 3):
            w = self.make(level)
            s = w.start(40, 6087)
            q = collective_directions(w)
            np.testing.assert_allclose(q.T@q, np.eye(q.shape[1]), atol=1e-12)
            jac = s.derivatives() @ q
            jac -= jac.mean(axis=0)
            x, y = np.divmod(np.arange(w.n), w.ly)
            for obs in (s.rho @ np.cos(2*np.pi*x/4),
                        s.sz @ ((-1.)**(x+y) * np.sin(np.pi*x/8))):
                obs -= obs.mean()
                coeff = np.linalg.lstsq(jac, obs, rcond=1e-12)[0]
                np.testing.assert_allclose(jac @ coeff, obs, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
