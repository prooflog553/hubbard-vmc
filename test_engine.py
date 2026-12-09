"""Executable numerical regression tests for SR, proposal symmetry and uncertainty."""
import tempfile
import unittest
from pathlib import Path
import json
from contextlib import redirect_stdout
import io
from unittest.mock import patch

from engine import Sampling, aligned_theta, autocorrelation_time, block_statistics, coherent_candidates, gauge_fixed, parse_args, polyak_theta, reweighted_difference, run, search_energy, sr_step
import numpy as np


class EngineTests(unittest.TestCase):
    def test_natural_gradient_in_both_spaces(self):
        rng = np.random.default_rng(43)
        for m, p in ((80, 11), (16, 40)):
            o = rng.normal(size=(m, p)) + 15
            o[:, 1] = o[:, 0]
            o[:, 2] = 3
            e = rng.normal(size=m) - 20
            step, info = sr_step(o, e, 0.031, 0.086, 100)
            h = o-o.mean(axis=0)
            expected = np.linalg.solve(h.T@h/m+0.086*np.eye(p),
                                       -0.062*h.T@(e-e.mean())/m)
            np.testing.assert_allclose(step, expected, atol=3e-9)
            self.assertLess(info["cg_residual"], 1e-7)
            self.assertEqual(step[2], 0.0)

    def test_sr_trust_and_constant_energy(self):
        rng = np.random.default_rng(11)
        o = rng.normal(size=(32, 16))
        e = 30*o[:, 3]
        delta, info = sr_step(o, e, 0.2, 0.01, 0.09)
        length = np.std(o@delta)
        self.assertAlmostEqual(length, 0.09, places=10)
        flat, _ = sr_step(o, np.ones(32)*3.5, 0.1, 0.1, 0.1)
        np.testing.assert_array_equal(flat, 0)

    def test_collective_augmented_metric(self):
        rng = np.random.default_rng(23)
        for m,p in ((25, 9), (9, 20)):
            o, e = rng.normal(size=(m,p)), rng.normal(size=m)
            q, _ = np.linalg.qr(rng.normal(size=(p, 3)))
            q *= 6
            d, info = sr_step(o, e, .08, .11, .03, q)
            lift = np.column_stack((np.eye(p), q))
            gradient = (o-o.mean(0)) @ lift
            direction = np.linalg.solve(gradient.T@gradient/m + .11*np.eye(p+3),
                                        -.16*gradient.T@(e-e.mean())/m)
            direction *= min(1, .03/np.std(gradient@direction))
            np.testing.assert_allclose(d, lift@direction, atol=3e-9)
            self.assertAlmostEqual(info["sr_length"], np.std(o@d), places=12)

    def test_measured_cg_residual_controls_iteration_limit(self):
        rng = np.random.default_rng(541)
        o, e = rng.normal(size=(9, 7)), rng.normal(size=9)
        # Simulate SciPy reaching maxiter after attaining the verified accuracy.
        with patch("engine.cg", side_effect=lambda a,b,**kw: (np.linalg.solve(a,b), 300)):
            d, info = sr_step(o, e, .03, .05, 1)
            self.assertLess(info["cg_residual"], 1e-12)
            self.assertTrue(np.isfinite(d).all())

    def test_gauge_preserves_amplitude_ratios_and_kinetic_energy(self):
        from wave import Wave
        for level in (1,2,3):
            wave = Wave(3,4,5,level,rng=773)
            state = wave.start(18,713)
            theta = wave.theta.copy()
            key = "f" if level>1 else "u"
            theta[wave.slices[key]] *= 8.
            wave.set_theta(theta)
            state.rebuild()
            before = state.energy()
            sign, loga = wave.signed_log_amplitude(state.up,state.dn)
            wave.set_theta(gauge_fixed(wave,theta))
            state.rebuild()
            after_sign, after_log = wave.signed_log_amplitude(state.up,state.dn)
            np.testing.assert_array_equal(sign, after_sign)
            np.testing.assert_allclose(after_log-loga, (after_log-loga)[0], atol=1e-10)
            np.testing.assert_allclose(state.energy(),before,rtol=1e-10,atol=1e-9)

    def test_holdout_correlated_sampling(self):
        from wave import Wave
        w = Wave(3,4,5,2,rng=45)
        st = w.start(48,134)
        u = st.up.reshape(6,8,5)
        d = st.dn.reshape(6,8,5)
        e = st.energy().reshape(6,8)
        delta = np.zeros_like(w.theta)
        delta[0] = .005
        theta = w.theta.copy()
        _, base = w.signed_log_amplitude(st.up,st.dn)
        w.set_theta(theta+delta)
        _, new = w.signed_log_amplitude(st.up,st.dn)
        expected = reweighted_difference(2*(new-base).reshape(6,8),w.state(st.up,st.dn).energy().reshape(6,8),e)
        w.set_theta(theta)
        result, info = search_energy(w,delta,u,d,e,False,.5,0,1)
        np.testing.assert_allclose([info["line_difference"],info["line_se"],info["line_ess"]],expected)
        np.testing.assert_array_equal(w.theta,theta)
        self.assertEqual(info["line_accepted"], int(expected[0]<0))
        np.testing.assert_array_equal(result,theta+info["line_alpha"]*delta)

    def test_correlated_energy_difference_matches_exact_rayleigh_quotients(self):
        old = np.sqrt([.25,.75])
        new = np.sqrt([.36,.64])
        h = np.array([[1.7,-.4],[-.4,-.2]])
        idx = np.tile([[0,1,1,1]],(6,1))
        logits = 2*np.log(new[idx]/old[idx])
        ref_e, e = ((h@v/v)[idx] for v in (old,new))
        diff, se, ess = reweighted_difference(logits, e, ref_e)
        self.assertAlmostEqual(diff,new@h@new-old@h@old,places=14)
        self.assertLess(se,1e-14)
        self.assertLessEqual(ess,1)

    def test_balanced_bridge_handles_unequal_sample_sizes_and_gauges(self):
        from correlated_checkpoints import balanced_estimate
        a,b=np.sqrt([.25,.75]),np.sqrt([.5,.5])
        h=np.array([[1.7,-.4],[-.4,-.2]])
        e0,e1=h@a/a,h@b/b
        old,new=np.tile([0,1,1,1],(8,1)),np.tile([0,1,0,1],(6,1))
        logs=np.log(6*b*b/(a*a))
        source=tuple(v[old] for v in (logs,e0,e1))
        target=tuple(v[new] for v in (logs,e0,e1))
        energy,logr,overlap=balanced_estimate(source,target)
        np.testing.assert_allclose([energy,logr],[b@h@b-a@h@a,np.log(6)],atol=1e-12)
        self.assertGreater(overlap,0)

    def test_streamed_gradient_matches_full_log_derivatives(self):
        from gradient_probe import directional_log_derivative
        from wave import Wave
        rng=np.random.default_rng(51)
        for level in (1,2,3):
            w=Wave(3,4,5,level,"C","PBC",rng)
            state=w.start(17,rng)
            d=rng.normal(size=w.theta.size)
            np.testing.assert_allclose(directional_log_derivative(state,d),state.derivatives()@d,
                                       rtol=1e-12,atol=3e-11)

    def test_polyak_alignment_preserves_equivalent_states(self):
        from wave import Wave
        rng = np.random.default_rng(7506)
        for level in (1,2,3):
            w = Wave(3,4,5,level,rng=444)
            terminal = gauge_fixed(w,w.theta)
            other = terminal.copy()
            if level==1:
                for key in ("u","d"):
                    orb = other[w.slices[key]].reshape(w.shapes[key])
                    q, _ = np.linalg.qr(rng.normal(size=(5,5)))
                    orb[:] = orb @ q
            else:
                other[w.slices["f"]] *= -1
            if level==3:
                perm = np.array([1,0,3,2])
                for key in ("b","W"):
                    ary = other[w.slices[key]].reshape(w.shapes[key])
                    ary[:] = ary[...,perm]*[-1,1,1,-1]
            np.testing.assert_allclose(aligned_theta(w,other,terminal),terminal,atol=3e-14)
            np.testing.assert_allclose(polyak_theta(w,[other,other],terminal,3),terminal,atol=3e-14)

    def test_coherent_mixtures_have_equal_fs_length_and_free_coordinates(self):
        from types import SimpleNamespace
        rng = np.random.default_rng(339)
        w = SimpleNamespace(slices={"g":slice(3,4),"v":slice(5,8)})
        o = rng.normal(size=(120,12))
        e = rng.normal(size=120) + o[:,3]
        d,_ = sr_step(o,e,.07,.12,.07)
        q=np.zeros((12,2))
        q[1,0]=q[4,1]=1
        modes,info=coherent_candidates(w,o,e,d,q,.07,.12,.07)
        self.assertEqual([m[0] for m in modes],["full","coherent","g"])
        for _,candidate,_ in modes:
            self.assertAlmostEqual(np.std(o@d),np.std(o@candidate),places=12)
            self.assertGreater(abs(candidate[11]),0)
        self.assertLess(info["coherent_cg_residual"],1e-7)

    def test_average_stage_preserves_terminal_and_measures_new_state(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            path = Path(tmp)
            base = ["--out",tmp,"--lx","3","--ly","4","--bc","PBC","--particles","5",
                    "--level","3","--samples","4","--chains","4","--stride","3",
                    "--warmup","17","--rewarm","3","--measure","6","--rng","622","--canonicalize"]
            run(parse_args(base+["--steps","4"]))
            with np.load(path/"final.npz") as old:
                oldtheta=old["theta"]
            run(parse_args(base+["--steps","5","--continue-stage","--average-last","3"]))
            with np.load(path/"eval_0004.npz") as old, np.load(path/"average_0004_last3.npz") as avg, np.load(path/"trace.npz") as trace:
                np.testing.assert_array_equal(old["theta"],oldtheta)
                np.testing.assert_array_equal(avg["theta"],trace["theta"][4])
                self.assertTrue(np.isfinite(avg["energy"]).all())
                self.assertEqual(json.loads(trace["stages_json"].item())[-1]["averaged_post_update_epochs_inclusive"],[2,4])
            run(parse_args(base+["--steps","5","--evaluate","--eval-step","4"]))
            self.assertTrue((path/"stage_start_0004_eval.npz").exists())
            with np.load(path/"eval_0004.npz") as kept:
                np.testing.assert_array_equal(kept["theta"],oldtheta)

    def test_restart_equivalence_and_stage_shapes(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            full = Path(tmp)/"full"
            split = Path(tmp)/"split"
            base = ["--lx","3","--ly","4","--bc","PBC","--particles","5",
                    "--level","2","--samples","4","--chains","4","--stride","3",
                    "--warmup","17","--rewarm","3","--measure","6","--rng","621"]
            run(parse_args(base+["--out",str(full),"--steps","4"]))
            run(parse_args(base+["--out",str(split),"--steps","2"]))
            run(parse_args(base+["--out",str(split),"--steps","4","--resume"]))
            with np.load(full/"trace.npz") as a, np.load(split/"trace.npz") as b:
                for key in ("theta", "energy", "restart_up", "restart_down",
                            "restart_rng", "restart_attempts", "restart_theta"):
                    np.testing.assert_array_equal(a[key], b[key])
                historical = a["energy"].copy()
            run(parse_args(base+["--out",str(split),"--steps","6","--continue-stage",
                                "--samples","6","--chains","5","--eta",".03"]))
            with np.load(split/"trace.npz") as t:
                np.testing.assert_array_equal(t["energy"][:4,:4,:4], historical)
                self.assertTrue(np.isnan(t["energy"][:4,4:]).all())
                self.assertTrue(np.isfinite(t["energy"][4:]).all())
                self.assertEqual([x["first_epoch"] for x in json.loads(t["stages_json"].item())],
                                 [0,4])
            self.assertTrue((split/"eval_0004.npz").is_file())

    def test_white_noise_and_correlated_chain(self):
        rng = np.random.default_rng(1)
        iid = rng.normal(size=(12, 2048))
        data = iid.copy()
        for t in range(1, data.shape[1]):
            data[:, t] += 0.88*data[:, t-1]
        self.assertLess(autocorrelation_time(iid), 0.7)
        self.assertGreater(autocorrelation_time(data), 4.0)
        result = block_statistics(data, 8)
        self.assertAlmostEqual(result["energy_per_site"], data.mean()/8)
        self.assertAlmostEqual(result["variance_per_site2"], data.var()/64)
        self.assertGreater(result["se_per_site"], 2*data.std()/8/np.sqrt(data.size))
        self.assertAlmostEqual(result["block_energy"].mean(), data.mean())

    def test_proposals_include_open_edge_rejections(self):
        class State:
            up = np.zeros((3, 1), dtype=int)
        for boundary in ("OBC", "PBC", "APBC"):
            s = Sampling(None, np.random.default_rng(91), 3, 8, 4, boundary, 64, state=State())
            p = np.zeros((32, 32))
            for i, neighbors in enumerate(s.neighbors):
                np.add.at(p[i], neighbors, 0.75/4)
            p += 0.25/32
            np.testing.assert_allclose(p, p.T)
            np.testing.assert_allclose(p.sum(axis=1), 1)


if __name__ == "__main__":
    unittest.main()
