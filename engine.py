"""Fixed-sector Metropolis sampling and covariance-metric stochastic reconfiguration.

The Hamiltonian, amplitudes, local energies, and incremental inverse updates live
in wave.py. Training estimates refer to the pre-update parameter in each row.
Frozen measurements start a new ensemble and use an independent random stream.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

# Single-thread BLAS is normally fastest for the small matrices used by walkers.
# Set HUBBARD_BLAS_THREADS before launch when running on dedicated hardware.
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = os.environ.get("HUBBARD_BLAS_THREADS", "1")

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import LinearOperator, cg


def replace_output(temp, path):
    # On Windows a reader may briefly hold the previous checkpoint open.
    for attempt in range(12):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(min(0.8, 0.025 * 2**attempt))


def atomic_npz(path, **arrays):
    path = Path(path)
    temp = path.with_suffix(".writing.npz")
    np.savez(temp, **arrays)
    replace_output(temp, path)


def atomic_json(path, data):
    path = Path(path)
    temp = path.with_suffix(".writing.json")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    replace_output(temp, path)


def save_trace(path, history, stages, wave, sampler, rng, config):
    # Later stages may have a different number of chains and draws. Pad only
    # this storage array; SR and every statistic use the original finite draws.
    draws = history["energy"]
    chains = max(e.shape[0] for e in draws)
    samples = max(e.shape[1] for e in draws)
    padded = np.full((len(draws), chains, samples), np.nan)
    for i, energy in enumerate(draws):
        padded[i, :energy.shape[0], :energy.shape[1]] = energy
    arrays = {key: value for key, value in history.items() if key != "energy"}
    atomic_npz(path, **arrays, energy=padded,
               restart_theta=wave.theta, restart_up=sampler.state.up,
               restart_down=sampler.state.dn, restart_attempts=sampler.attempts,
               restart_rng=json.dumps(rng.bit_generator.state),
               config_json=json.dumps(config), stages_json=json.dumps(stages))


def preserve_measurement(out):
    previous = out/"final.npz"
    if previous.exists():
        with np.load(previous) as data:
            epoch = int(data["parameter_epoch"])
        for ext in ("npz", "json"):
            src = out/("final."+ext)
            dst = out/(f"eval_{epoch:04d}."+ext)
            if src.exists() and not dst.exists():
                temp = dst.with_suffix(".preserving."+ext)
                shutil.copyfile(src, temp)
                replace_output(temp, dst)


def gauge_fixed(wave, theta):
    """Select equivalent determinant coordinates without changing probabilities."""
    theta = np.array(theta, copy=True)
    if wave.level >= 2:
        f = theta[wave.slices["f"]]
        norm = np.linalg.norm(f)
        if norm == 0 or not np.isfinite(norm):
            raise ValueError("zero or nonfinite AGP norm")
        f *= np.sqrt(wave.n)/norm
    else:
        for key in ("u", "d"):
            orb = theta[wave.slices[key]].reshape(wave.shapes[key])
            q, r = np.linalg.qr(orb)
            diag = np.diag(r)
            if np.any(abs(diag) <= np.finfo(float).eps*np.linalg.norm(r)):
                raise np.linalg.LinAlgError("linearly dependent Slater orbitals")
            orb[:] = q * np.sign(diag)
    return theta


def aligned_theta(wave, theta, terminal):
    """Express physically equivalent determinant/RBM gauges near the terminal one."""
    theta = np.array(theta,copy=True)
    def view(arr,key):
        return arr[wave.slices[key]].reshape(wave.shapes[key])
    if wave.level == 1:
        for key in ("u","d"):
            orb = view(theta,key)
            left, _, right = np.linalg.svd(orb.T @ view(terminal,key),full_matrices=False)
            orb[:] = orb @ (left @ right)
    elif np.dot(theta[wave.slices["f"]],terminal[wave.slices["f"]]) < 0:
        theta[wave.slices["f"]] *= -1
    if wave.level == 3:
        def hidden(arr):
            b = view(arr,"b")
            return np.vstack([b[None,:],view(arr,"W").reshape(-1,len(b))])
        overlap = hidden(theta).T @ hidden(terminal)
        row, col = linear_sum_assignment(-abs(overlap))
        source = row[np.argsort(col)]
        signs = np.where(overlap[source,np.arange(len(source))] < 0,-1.,1.)
        for key in ("b","W"):
            arr = view(theta,key)
            arr[:] = arr[...,source]*signs
    return theta


def polyak_theta(wave, history, terminal, count):
    """Average the last count post-update states, including the previous terminal."""
    average = np.array(terminal,copy=True)
    if count > 1:
        for point in history[-(count-1):]:
            average += aligned_theta(wave,point,terminal)
    return gauge_fixed(wave,average/count)


def reweighted_difference(logweights, trial_e, ref_e):
    """Self-normalized correlated sampling, delete-one-whole-chain uncertainty."""
    w = np.exp(logweights - np.max(logweights))
    total = w.sum()
    weighted = (w*trial_e).sum(axis=1)
    norm = w.sum(axis=1)
    ref = ref_e.mean(axis=1)
    ess = float(total**2/(w.size*np.sum(w**2)))
    difference = float(weighted.sum()/total - ref.mean())
    if np.any(total - norm <= 0):
        return difference, np.inf, ess
    leave = (weighted.sum()-weighted)/(total-norm) - (ref.sum()-ref)/(len(ref)-1)
    se = float(np.sqrt((1-1/len(ref))*np.sum((leave-leave.mean())**2)))
    return difference, se, ess


def search_energy(wave, direction, up, down, ref_e, canonical, ess_min, z, trials, old_log=None):
    """Line search on independent held-out walkers, using paired trial energies."""
    old_theta = wave.theta.copy()
    shape = ref_e.shape
    u, d = up.reshape(-1, wave.k), down.reshape(-1, wave.k)
    if old_log is None:
        _, old_log = wave.signed_log_amplitude(u,d)
    info = dict(line_alpha=0.0, line_trials=0, line_ess=0., line_difference=np.nan,
                line_se=np.nan, line_accepted=0)
    try:
        for index in range(trials):
            alpha = .5**index
            candidate = old_theta + alpha*direction
            if canonical:
                candidate = gauge_fixed(wave,candidate)
            wave.set_theta(candidate)
            sign, new_log = wave.signed_log_amplitude(u,d)
            logs = 2*(new_log-old_log)
            usable = (sign != 0) & np.isfinite(logs)
            info.update(line_trials=index+1,line_ess=0.,line_difference=np.nan,line_se=np.nan)
            if not np.any(usable) or np.any(np.isnan(logs) | np.isposinf(logs)):
                continue
            logs[~usable] = -np.inf
            weights = np.exp(logs-np.max(logs))
            ess = float(weights.sum()**2/(weights.size*np.sum(weights**2)))
            info["line_ess"] = ess
            if ess < ess_min:
                continue
            trial_e = np.zeros(len(logs))
            try:
                trial_e[usable] = wave.state(u[usable], d[usable]).energy()
                delta, se, ess = reweighted_difference(logs.reshape(shape), trial_e.reshape(shape), ref_e)
            except (np.linalg.LinAlgError, FloatingPointError):
                continue
            info.update(line_difference=delta,line_se=se)
            if np.isfinite(delta+se) and delta + z*se < 0:
                info.update(line_alpha=alpha, line_accepted=1)
                return candidate, info
        return old_theta, info
    finally:
        wave.set_theta(old_theta)


def coherent_candidates(wave, derivatives, energies, full, basis, eta, shift, trust):
    """Form full-coordinate mixtures with collective SR and scalar Gutzwiller SR.

    Normalize auxiliary coordinates by their empirical Fubini-Study norms. All
    three candidates retain the original full-coordinate SR direction and have
    the same Fubini-Study length on the training chains before backtracking.
    """
    obs = derivatives.reshape(-1,len(full))
    centered = lambda x: x-x.mean(axis=0)
    full_log = centered(obs @ full)
    target = np.sqrt(np.mean(full_log**2))
    indices = np.concatenate([np.arange(wave.slices[k].start,wave.slices[k].stop)
                              for k in ("g","v","w") if k in wave.slices])
    projected = np.column_stack([obs[:,indices], obs @ basis])
    modes = [("full",full,1.0)]
    diagnostics = {}
    for name,count in (("coherent",projected.shape[1]),("g",1)):
        small_obs = projected[:,:count]
        scale = small_obs.std(axis=0)
        keep = scale > 1e-9
        if not keep.any() or target < 1e-15:
            continue
        coords,info = sr_step(small_obs[:,keep]/scale[keep],energies,eta,shift,trust)
        coeff = np.zeros(projected.shape[1])
        coeff[np.flatnonzero(keep)] = coords/scale[keep]
        auxiliary = basis @ coeff[len(indices):]
        auxiliary[indices] += coeff[:len(indices)]
        sub_log = centered(projected @ coeff)
        aux_len = np.sqrt(np.mean(sub_log**2))
        if aux_len < 1e-14:
            continue
        ratio = target/aux_len
        combination = .2*full + .8*ratio*auxiliary
        combination_log = .2*full_log + .8*ratio*sub_log
        length = np.sqrt(np.mean(combination_log**2))
        if length < 1e-14:
            continue
        cosine = np.mean(combination_log*full_log)/(length*target)
        modes.append((name,combination*(target/length),float(cosine)))
        diagnostics[name+"_cg_residual"] = info["cg_residual"]
    return modes,diagnostics


def validated_update(wave, modes, up, down, ref_e, args):
    u,d = up.reshape(-1,wave.k),down.reshape(-1,wave.k)
    _,old_log = wave.signed_log_amplitude(u,d)
    best = None
    diagnostics = {}
    for name,delta,cosine in modes:
        candidate, info = search_energy(wave,delta,up,down,ref_e,args.canonicalize,
                                        args.line_ess,args.line_z,args.line_trials,old_log)
        if args.coherent_sr:
            for key in ("line_alpha","line_difference","line_se","line_ess"):
                diagnostics[name+"_"+key] = info[key]
            diagnostics[name+"_cosine_full"] = cosine
        if best is None or (info["line_accepted"] and
                            (not best[1]["line_accepted"] or info["line_difference"]<best[1]["line_difference"])):
            best = (candidate, info, name)
    theta, info, name = best
    if args.coherent_sr:
        diagnostics["line_direction"] = {"full":0,"coherent":1,"g":2}[name] if info["line_accepted"] else -1
        diagnostics["accepted_g_change"] = float(theta[wave.slices["g"]][0]-wave.g)
    return theta, {**info,**diagnostics}


def autocorrelation_time(values):
    """Integrated time (in saved samples) using Geyer's initial positive pairs."""
    x = np.asarray(values, dtype=float)
    chains, length = x.shape
    if length < 4:
        return 0.5
    x = x - x.mean(axis=1, keepdims=True)
    spectrum = np.fft.rfft(x, n=2 * length, axis=1)
    cov = np.fft.irfft(np.abs(spectrum) ** 2, n=2 * length, axis=1)[:, :length]
    cov = cov.mean(axis=0) / np.arange(length, 0, -1)
    if cov[0] <= 0:
        return 0.5
    rho = cov / cov[0]
    # Pairs are (rho_0 + rho_1), (rho_2 + rho_3), ...
    cutoff = max(2, length // 2)
    pairs = rho[:cutoff - cutoff % 2].reshape(-1, 2).sum(axis=1)
    stop = np.flatnonzero(pairs <= 0)
    pairs = np.minimum.accumulate(pairs[:stop[0] if stop.size else None])
    return max(0.5, float(pairs.sum() - 0.5))


def split_rhat(values):
    """Split-chain potential scale reduction diagnostic."""
    chains, length = values.shape
    half = length // 2
    if half < 2:
        return float("nan")
    halves = np.concatenate([values[:, :half], values[:, -half:]], axis=0)
    within = halves.var(axis=1, ddof=1).mean()
    between = halves.mean(axis=1).var(ddof=1)
    if within == 0:
        return 1.0 if between == 0 else float("inf")
    return float(np.sqrt((half-1)/half + between/within))


def block_statistics(energy, sites):
    """Block jackknife for energy, variance and their sampling covariance.

    Block length follows energy and squared-fluctuation correlations. Whole-chain
    jackknife covariance is also recorded as a conservative cross-check.
    """
    e = np.asarray(energy, dtype=float)
    chains, length = e.shape
    if chains < 2 or length < 2 or not np.isfinite(e).all():
        raise ValueError("Require >=2 chains, >=2 samples and finite local energies")
    tau_e = autocorrelation_time(e)
    tau_v = autocorrelation_time((e-e.mean())**2)
    target = 2 ** int(np.ceil(np.log2(max(1, 4*max(tau_e, tau_v)))))
    # Pick a divisor so all draws have equal weight in every reported point.
    divisors = [b for b in range(1, length//2+1) if length % b == 0]
    good = [b for b in divisors if b >= target]
    block_size = min(good) if good else max(divisors)
    e_site = e / sites
    second = e_site**2

    def jackknife(first_blocks, second_blocks):
        x = first_blocks.ravel()
        y = second_blocks.ravel()
        leave_x = (x.sum()-x)/(len(x)-1)
        leave_y = (y.sum()-y)/(len(x)-1)
        leave = np.column_stack((leave_x, leave_y-leave_x**2))
        diff = leave-leave.mean(axis=0)
        return (1-1/len(x)) * (diff.T @ diff)

    energy_blocks = e.reshape(chains, -1, block_size).mean(axis=2)
    moment_blocks = second.reshape(chains, -1, block_size).mean(axis=2)
    cov = jackknife(energy_blocks / sites, moment_blocks)
    cov_chain = jackknife(e_site.mean(axis=1), second.mean(axis=1))
    return dict(
        energy_per_site=float(e_site.mean()),
        variance_per_site2=float(e_site.var()),
        se_per_site=float(np.sqrt(max(0, cov[0, 0]))),
        se_variance=float(np.sqrt(max(0, cov[1, 1]))),
        tau_energy=tau_e, tau_variance=tau_v, rhat_energy=split_rhat(e),
        ess_energy=float(e.size/(2*tau_e)), block_size=block_size,
        requested_block_size=target,
        block_energy=energy_blocks, block_energy2=moment_blocks*sites**2,
        jackknife_cov=cov, chain_jackknife_cov=cov_chain,
    )


def sr_step(derivatives, energies, eta, shift, trust, directions=None):
    """Solve (cov(O)+shift I) d = -eta * 2 cov(O,E) with preconditioned CG.

    When there are fewer samples than parameters, solve the equivalent system
    in sample space. The trust radius bounds the empirical Fubini-Study length.
    """
    obs = np.array(derivatives, dtype=float, copy=True, order="C")
    ens = np.asarray(energies, dtype=float).reshape(-1)
    obs = obs.reshape((len(ens), -1))
    if not np.isfinite(obs).all() or not np.isfinite(ens).all():
        raise FloatingPointError("nonfinite logarithmic derivatives or local energies")
    if min(eta, shift, trust) <= 0:
        raise ValueError("eta, diagonal shift and trust radius must be positive")
    obs -= obs.mean(axis=0)
    root_samples = np.sqrt(len(ens))
    obs /= root_samples
    npar = obs.shape[1]
    if directions is not None:
        # Additional tangent coordinates change the Tikhonov penalty along
        # physical collective modes; the original identity coordinates remain.
        if directions.ndim != 2 or len(directions) != npar:
            raise ValueError("collective matrix must have one row per parameter")
        obs = np.concatenate([obs, obs @ directions], axis=1)
    centered_energy = (ens - ens.mean()) / root_samples
    dual = obs.shape[0] < obs.shape[1]
    gram = obs @ obs.T if dual else obs.T @ obs
    gram.flat[::len(gram)+1] += shift
    rhs = centered_energy if dual else (obs.T @ centered_energy)
    precondition = 1.0/np.diag(gram)
    pre = LinearOperator(gram.shape, matvec=lambda x: precondition*x, dtype=float)
    iterations = 0

    def count(_):
        nonlocal iterations
        iterations += 1

    solution, code = cg(gram, rhs, rtol=1e-8, atol=0.0, M=pre,
                        maxiter=max(300, 3*len(gram)), callback=count)
    norm_rhs = max(np.linalg.norm(rhs), 1e-30)
    residual = rhs - gram @ solution
    relative = np.linalg.norm(residual)/norm_rhs
    if code >= 0 and np.isfinite(relative) and relative > 1e-6:
        # Near a wave-function node, the sample Gram matrix can be poorly
        # conditioned. Restart CG on the measured residual for a correction.
        correction, code = cg(gram, residual, rtol=1e-6, atol=0.0, M=pre,
                              maxiter=max(300, 3*len(gram)), callback=count)
        solution += correction
        relative = np.linalg.norm(rhs - gram @ solution)/norm_rhs
    # A positive SciPy status denotes reaching maxiter. The explicitly
    # recomputed residual still determines whether the solution is accurate.
    if code < 0 or not np.isfinite(relative) or relative > 1e-6:
        raise ArithmeticError(f"SR conjugate gradients failed ({code=}, {relative=})")
    delta = -2*eta*(obs.T @ solution if dual else solution)
    length = np.linalg.norm(obs @ delta)
    scale = min(1, trust/max(length, 1e-30))
    delta *= scale
    if directions is not None:
        delta = delta[:npar] + directions @ delta[npar:]
    return delta, dict(cg_iterations=iterations, cg_residual=relative,
                       sr_length=scale*length, sr_scale=scale, sr_l2=np.linalg.norm(delta),
                       eta=eta, shift=shift)


class Sampling:
    """Symmetric mixture of local lattice and uniformly random site proposals."""
    def __init__(self, wave, rng, chains, lx, ly, bc, rebuild, state=None):
        self.wave = wave
        self.rng = rng
        self.chains = chains
        self.lx, self.ly = lx, ly
        self.sites = lx*ly
        self.walkers = np.arange(chains)
        self.state = wave.start(chains, rng) if state is None else state
        self.k = self.state.up.shape[1]
        self.neighbors = np.empty((self.sites, 4), dtype=int)
        for i in range(self.sites):
            x, y = divmod(i, ly)
            for j, (dx, dy) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
                xx, yy = x+dx, y+dy
                # A proposed crossing of an open edge is a self-transition.
                self.neighbors[i, j] = i if bc.upper() == "OBC" and not 0 <= xx < lx else (xx % lx)*ly + yy % ly
        self.rebuild_interval = rebuild
        self.attempts = self.accepts = 0
        self.until_rebuild = rebuild

    def advance(self, count):
        # Deterministic alternating spin scans preserve the target in each half-step.
        # Walkers share no random proposal choices or acceptance uniforms.
        spins = (self.attempts//self.chains + np.arange(count)) % 2
        slots = self.rng.integers(self.k, size=(count, self.chains))
        dirs = self.rng.integers(4, size=(count, self.chains))
        globals_ = self.rng.random((count, self.chains)) < 0.25
        random_sites = self.rng.integers(self.sites, size=(count, self.chains))
        uniform = self.rng.random((count, self.chains))
        for n, spin in enumerate(spins):
            occupied = self.state.dn if spin else self.state.up
            source = occupied[self.walkers, slots[n]]
            near = self.neighbors[source, dirs[n]]
            target = np.where(globals_[n], random_sites[n], near)
            moved = self.state.step(int(spin), slots[n], target, uniform[n])
            self.accepts += int(np.count_nonzero(moved & (source != target)))
            self.attempts += self.chains
            self.until_rebuild -= 1
            if self.until_rebuild <= 0:
                self.state.rebuild()
                self.until_rebuild = self.rebuild_interval

    def collect(self, length, stride, gradients, holdout=0):
        accepted, attempted = self.accepts, self.attempts
        energies, observations, up, down = [], [], [], []
        for _ in range(length):
            self.advance(stride)
            energies.append(self.state.energy())
            if gradients:
                all_obs = self.state.derivatives()
                observations.append(all_obs[:-holdout].copy() if holdout else all_obs)
                if holdout:
                    up.append(self.state.up[-holdout:].copy())
                    down.append(self.state.dn[-holdout:].copy())
            else:
                up.append(self.state.up.copy())
                down.append(self.state.dn.copy())
        energy = np.stack(energies, axis=1)
        rate = (self.accepts-accepted)/(self.attempts-attempted)
        if gradients:
            sample = (energy, np.stack(observations, axis=1), rate)
            if holdout:
                return (*sample, np.stack(up, axis=1), np.stack(down, axis=1))
            return sample
        return energy, np.stack(up, axis=1), np.stack(down, axis=1), rate


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag, default, typ in (
            ("lx", 16, int), ("ly", 4, int), ("particles", 28, int), ("level", 2, int),
            ("rng", 20261209, int), ("steps", 80, int), ("chains", 16, int),
            ("samples", 16, int), ("stride", 12, int), ("warmup", 256, int),
            ("rewarm", 12, int), ("measure", 256, int), ("measure-stride", 0, int),
            ("measure-warmup", 0, int), ("rebuild", 64, int), ("eta", 0.07, float), ("decay", 0.02, float),
            ("shift", 0.04, float), ("trust", 0.16, float),
            ("eval-step", -1, int), ("stage-warmup", -1, int), ("checkpoint-every", 10, int),
            ("collective-gain", 6.0, float), ("holdout", 0., float),
            ("line-ess", .6, float), ("line-z", 0., float), ("line-trials", 4, int),
            ("restore-epoch", -1, int), ("average-last", 0, int)):
        parser.add_argument("--"+flag, type=typ, default=default)
    parser.add_argument("--seed", choices=list("ABC"), default="A")
    parser.add_argument("--bc", type=str.upper, choices=["OBC", "APBC", "PBC"], default="OBC")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--collective", action="store_true",
                        help="Augment full SR coordinates with collective tangents.")
    parser.add_argument("--canonicalize", action="store_true",
                        help="Fix determinant scale/basis gauge after each accepted update.")
    parser.add_argument("--coherent-sr", action="store_true",
                        help="Compare full SR against full-coordinate mixtures with collective and g-only SR by held-out energy.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--initial", type=str,
                      help="Start a new trajectory at the theta array of this NPZ.")
    mode.add_argument("--resume", action="store_true", help="Resume with identical sampling and SR settings.")
    mode.add_argument("--continue-stage", action="store_true",
                      help="Extend to an absolute step count with new sampling and SR settings.")
    mode.add_argument("--evaluate", action="store_true",
                        help="Load existing trace and independently measure a checkpoint.")
    args = parser.parse_args(argv)
    if min(args.rebuild, args.stride, args.steps, args.checkpoint_every) <= 0 or min(args.samples, args.chains, args.measure)<2:
        parser.error("Require steps, rebuild, stride >0 and samples, chains, measure >= 2")
    if min(args.warmup, args.rewarm, args.measure_stride, args.measure_warmup, args.decay) < 0:
        parser.error("Negative thermalization, stride or decay")
    if args.collective_gain <= 0:
        parser.error("Collective gain must be positive")
    if not 0 <= args.holdout < 1 or not 0 < args.line_ess <= 1 or args.line_z < 0 or args.line_trials < 1:
        parser.error("Invalid held-out line-search settings")
    if args.holdout and min(round(args.chains*args.holdout),args.chains-round(args.chains*args.holdout)) < 2:
        parser.error("Require >=2 independent chains in each of SR training and validation")
    if args.coherent_sr and args.holdout <= 0:
        parser.error("--coherent-sr requires held-out chains")
    if args.restore_epoch >= 0 and not args.continue_stage:
        parser.error("--restore-epoch requires --continue-stage")
    if args.average_last < 0 or (args.average_last and (not args.continue_stage or args.restore_epoch>=0)):
        parser.error("--average-last requires --continue-stage and excludes --restore-epoch")
    return args


def frozen_measurement(out, filename, wave, args, config, measure_seed, epoch):
    frozen = Sampling(wave, np.random.default_rng(measure_seed), args.chains,
                      args.lx, args.ly, args.bc, args.rebuild)
    frozen.advance(args.measure_warmup or args.warmup)
    stride = args.measure_stride or args.stride
    energy, up, down, rate = frozen.collect(args.measure, stride, False)
    stats = block_statistics(energy, args.lx*args.ly)
    atomic_npz(out/(filename+".npz"), theta=wave.theta, energy=energy,
               up=up.astype(np.int16), down=down.astype(np.int16), acceptance=rate,
               parameter_epoch=epoch, config_json=json.dumps(config), **stats)
    summary = {k: float(v) for k, v in stats.items() if np.ndim(v)==0}
    summary.update(acceptance=rate, parameter_epoch=epoch, config=config,
                   samples_total=energy.size, units="t=1, U=8", proposal_stride=stride)
    atomic_json(out/(filename+".json"), summary)
    print(f"{out.name} {filename} energy/site={summary['energy_per_site']:.8f} "
          f"SE={summary['se_per_site']:.5g} Rhat={summary['rhat_energy']:.4f} "
          f"tau={summary['tau_energy']:.3f}", flush=True)


def run(args):
    from wave import Wave

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    tracepath = out/"trace.npz"
    config = {key: value for key, value in vars(args).items() if key != "out"}
    wave = Wave(args.lx, args.ly, args.particles, args.level, args.seed, args.bc, args.rng)
    if args.initial:
        with np.load(args.initial, allow_pickle=False) as data:
            wave.set_theta(data["theta"])
        config["initial_theta_sha256"] = hashlib.sha256(wave.theta.tobytes()).hexdigest()
    sites = args.lx * args.ly
    root_seed = np.random.SeedSequence(args.rng)
    train_seed, frozen_seed = root_seed.spawn(2)
    rng = np.random.default_rng(train_seed)
    history = {}
    first = 0
    saved_state = None
    previous_attempts = 0
    stage_thermalization = 0
    averaged = False
    evaluation_at_branch = False
    stages = [dict(first_epoch=0, settings=config)]
    if args.resume or args.continue_stage or args.evaluate:
        with np.load(tracepath, allow_pickle=False) as prior:
            original = json.loads(prior["config_json"].item())
            original.setdefault("collective", False)
            original.setdefault("collective_gain", 6.0)
            for key, default in (("holdout",0.),("line_ess",.6),("line_z",0.),
                                 ("line_trials",4),("canonicalize",False),("coherent_sr",False)):
                original.setdefault(key,default)
            keys = ["lx", "ly", "particles", "level", "seed", "bc", "rng"]
            optimizer_keys = ["chains", "samples", "stride", "rewarm", "rebuild", "eta", "decay", "shift", "trust", "collective", "collective_gain", "canonicalize", "holdout", "line_ess", "line_z", "line_trials","coherent_sr"]
            if args.resume:
                keys += optimizer_keys
            if any(original[key] != config[key] for key in keys):
                raise ValueError("checkpoint and command line differ in simulation identity/optimizer")
            wave.set_theta(prior["restart_theta"].copy())
            first = len(prior["theta"])
            if args.evaluate and args.eval_step >= 0:
                if args.eval_step>first:
                    raise ValueError("requested evaluation epoch exceeds the checkpoint")
                if args.eval_step<first:
                    wave.set_theta(prior["theta"][args.eval_step].copy())
                    prior_stages = json.loads(prior["stages_json"].item()) if "stages_json" in prior else []
                    evaluation_at_branch = any(s["first_epoch"]==args.eval_step and
                               ("restored_theta_from_epoch" in s or "averaged_post_update_epochs_inclusive" in s)
                               for s in prior_stages)
            if not args.evaluate:
                history = {k: list(prior[k]) for k in prior.files
                           if not k.startswith("restart_") and k not in ("config_json", "stages_json")}
                if "draw_shape" not in history:
                    history["draw_shape"] = [e.shape for e in history["energy"]]
                history["energy"] = [e[:c,:s].copy() for e, (c,s) in
                                     zip(history["energy"], history["draw_shape"])]
                stages = (json.loads(prior["stages_json"].item()) if "stages_json" in prior
                          else [dict(first_epoch=0, settings=original)])
                rng.bit_generator.state = json.loads(prior["restart_rng"].item())
                u, d = prior["restart_up"], prior["restart_down"]
                previous_chains = len(u)
                previous_attempts = (int(prior["restart_attempts"])//previous_chains)*args.chains
                if args.chains > previous_chains:
                    new = wave.start(args.chains-previous_chains, rng)
                    u, d = np.concatenate([u, new.up]), np.concatenate([d, new.dn])
                saved_state = wave.state(u[:args.chains], d[:args.chains])
                same_stage = (original.get("continue_stage", False) and original["steps"] == args.steps
                              and original.get("restore_epoch",-1) == args.restore_epoch
                              and original.get("average_last",0) == args.average_last
                              and all(original[k] == config[k] for k in optimizer_keys))
                if args.continue_stage and not same_stage and args.steps > first:
                    prior_stage = stages[-1]
                    stages.append(dict(first_epoch=first, settings=config))
                    if args.restore_epoch >= 0:
                        if args.restore_epoch > first:
                            raise ValueError("restore epoch exceeds completed updates")
                        restored = (prior["restart_theta"] if args.restore_epoch==first else
                                    prior["theta"][args.restore_epoch])
                        wave.set_theta(restored)
                        saved_state = None
                        stages[-1]["restored_theta_from_epoch"] = args.restore_epoch
                    if args.average_last:
                        available = first - prior_stage["first_epoch"]
                        if not prior_stage["settings"].get("canonicalize",False) or args.average_last>available:
                            raise ValueError("Polyak window must fit within the preceding gauge-fixed stage")
                        wave.set_theta(polyak_theta(wave,history["theta"],wave.theta,args.average_last))
                        saved_state = None
                        averaged = True
                        stages[-1]["averaged_post_update_epochs_inclusive"] = [first-args.average_last+1,first]
                    stage_thermalization = args.stage_warmup
                    if stage_thermalization < 0:
                        stage_thermalization = args.warmup if args.chains > previous_chains or saved_state is None else 0
                    stages[-1]["thermalization_proposals_per_chain"] = stage_thermalization
    elif tracepath.exists():
        raise FileExistsError(f"{tracepath} exists, use --resume or a new output directory")

    if not args.evaluate:
        if args.steps < first:
            raise ValueError(f"Target {args.steps} precedes checkpoint at {first} updates")
        if first and args.steps > first:
            preserve_measurement(out)
        if args.canonicalize and (not first or stages[-1]["first_epoch"]==first):
            wave.set_theta(gauge_fixed(wave,wave.theta))
            if saved_state is not None:
                saved_state = wave.state(saved_state.up, saved_state.dn)
        if averaged:
            average_seed = np.random.SeedSequence(frozen_seed.entropy,
                           spawn_key=(*frozen_seed.spawn_key,first,27,args.average_last))
            filename = f"average_{first:04d}_last{args.average_last}"
            frozen_measurement(out,filename,wave,args,config,average_seed,first)
        sampler = Sampling(wave, rng, args.chains, args.lx, args.ly, args.bc, args.rebuild, saved_state)
        sampler.attempts = previous_attempts
        if first == 0:
            sampler.advance(args.warmup)
        if stage_thermalization:
            sampler.advance(stage_thermalization)
        stage_start = stages[-1]["first_epoch"]
        holdout = round(args.chains*args.holdout)
        for epoch in range(first, args.steps):
            started = time.perf_counter()
            if epoch:
                sampler.advance(args.rewarm)
            batch = sampler.collect(args.samples, args.stride, True, holdout)
            e, grads, rate = batch[:3]
            stats = block_statistics(e, sites)
            eta = args.eta/np.sqrt(1 + args.decay*(epoch-stage_start))
            extra = None
            if args.collective or args.coherent_sr:
                from directions import collective_directions
                base = collective_directions(wave)
                if args.collective:
                    extra = args.collective_gain * base
            training_e = e[:-holdout] if holdout else e
            delta, cginfo = sr_step(grads, training_e, eta, args.shift, args.trust, extra)
            lineinfo = dict(line_alpha=1., line_accepted=np.nan, line_trials=0, line_ess=np.nan,
                            line_difference=np.nan, line_se=np.nan)
            if holdout:
                modes = [("full",delta,1.)]
                if args.coherent_sr:
                    modes, auxiliary_info = coherent_candidates(wave,grads,training_e,delta,base,
                                                               eta,args.shift,args.trust)
                    cginfo.update(auxiliary_info)
                new_theta, lineinfo = validated_update(wave,modes,batch[3],batch[4],e[-holdout:],args)
            else:
                new_theta = wave.theta + delta
                if args.canonicalize:
                    new_theta = gauge_fixed(wave,new_theta)
            # sr_length is the proposed length; keep the realized physical step
            # as a separate diagnostic. Paired validation energies are total E.
            lineinfo["accepted_sr_length"] = cginfo["sr_length"]*lineinfo["line_alpha"]
            lineinfo["applied_validation_difference"] = (lineinfo["line_difference"]
                if lineinfo["line_accepted"] != 0 else 0.)
            row = {k: v for k, v in stats.items() if np.ndim(v)==0}
            row.update(cginfo, **lineinfo, theta=wave.theta.copy(), energy=e, draw_shape=e.shape, acceptance=rate,
                       epoch=epoch, wall_seconds=time.perf_counter()-started)
            for key in history.keys()-row.keys():
                history[key].append(np.nan)
            for key, value in row.items():
                if key not in history:
                    history[key] = [np.nan]*epoch
                history[key].append(value)
            wave.set_theta(new_theta)
            sampler.state = wave.state(sampler.state.up.copy(), sampler.state.dn.copy())
            sampler.until_rebuild = args.rebuild
            if (epoch+1) % args.checkpoint_every == 0 or epoch+1 == args.steps or epoch == first:
                save_trace(tracepath, history, stages, wave, sampler, rng, config)
            print(f"{out.name} {epoch+1}/{args.steps} energy/site={stats['energy_per_site']:.7f} "
                  f"variance={stats['variance_per_site2']:.5g} accept={rate:.3f} "
                  f"seconds={time.perf_counter()-started:.2f}", flush=True)

    # Measurement uses a separate, reproducible random substream per frozen state.
    eval_index = args.eval_step if args.evaluate and args.eval_step >= 0 else (first if args.evaluate else max(first,args.steps))
    measure_seed = np.random.SeedSequence(frozen_seed.entropy,
                                          spawn_key=(*frozen_seed.spawn_key, eval_index))
    filename = f"eval_{args.eval_step:04d}" if args.evaluate and args.eval_step>=0 else "final"
    if evaluation_at_branch:
        # The preceding terminal and the replacement start share an epoch label.
        # Keep the previous terminal's archived frozen measurements intact.
        filename = f"stage_start_{args.eval_step:04d}_eval"
    frozen_measurement(out,filename,wave,args,config,measure_seed,eval_index)


if __name__ == "__main__":
    run(parse_args())
