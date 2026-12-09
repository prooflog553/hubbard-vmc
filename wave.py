"""Real canonical Slater/AGP wave functions with batched rank-one updates.

Coordinates are x*ly+y, and canonical Fock states are ordered by spin, then
ascending site. Internally the determinants retain particle-slot order.
"""
import numpy as np


def _axis(n, bc):
    a = np.zeros((n, n))
    for i in range(n - 1):
        a[i, i + 1] = a[i + 1, i] = 1
    if bc != "OBC":
        a[-1, 0] = a[0, -1] = -1 if bc == "APBC" else 1
    return a


def _logcosh(x):
    return np.logaddexp(x, -x) - np.log(2.)


class Wave:
    """Fixed S_z=0 sector, U/t=8. Every entry in theta is SR-trainable."""

    def __init__(self, lx, ly, k, level, seed="A", bc="PBC", rng=0):
        self.lx, self.ly, self.k, self.level = lx, ly, k, level
        self.n, self.bc, self.seed = lx * ly, bc.upper(), seed.upper()
        if self.bc not in ("PBC", "APBC", "OBC") or self.seed not in ("A", "B", "C"):
            raise ValueError("bc=PBC/APBC/OBC and seed=A/B/C required")
        if level not in (1, 2, 3) or min(lx, ly) < 3 or not 0 < k < self.n:
            raise ValueError("unsupported determinant sector or geometry")
        rng = np.random.default_rng(rng)
        ax, ay = _axis(lx, self.bc), _axis(ly, "PBC")
        self.h = -(np.kron(ax, np.eye(ly)) + np.kron(np.eye(lx), ay))
        self.src, self.dst = np.nonzero(self.h)
        self.hops = self.h[self.src, self.dst]
        x, y = np.divmod(np.arange(self.n), ly)
        dx, dy = abs(x[:, None] - x), abs(y[:, None] - y)
        if self.bc != "OBC":
            dx = np.minimum(dx, lx - dx)
        dist2 = dx**2 + np.minimum(dy, ly - dy)**2
        self.distances, labels = np.unique(dist2, return_inverse=True)
        self.shell = labels.reshape(self.n, self.n)
        self.shell_masks = (self.shell == np.arange(1, len(self.distances))[:, None, None])
        charge = np.zeros(self.n)
        stagger = np.zeros(self.n)
        self.target_holes = np.full(lx, (self.n - 2 * k) / lx)
        if self.seed in ("B", "C"):
            period = 4 if self.seed == "B" else 8
            center = (period - 1) * 0.5
            phase = (np.arange(lx) - center) * (2 * np.pi / period)
            # Finite wall width. Each complete period integrates to L_y*p/8
            # holes in the one-eighth-doped benchmarks.
            shape = np.exp(1.3 * np.cos(phase))
            self.target_holes = (self.n - 2 * k) * shape / shape.sum()
            charge = self.target_holes[x] / ly - (1 - 2 * k / self.n)
            stagger = (-1.) ** (x + y) * np.sin((x - center) * np.pi / period)
        init = {"g": np.array([1.1])}
        if level == 1:
            # Broken-symmetry, self-consistent unrestricted Hartree-Fock.
            af = stagger if self.seed != "A" else (-1.) ** (x + y)
            rho = np.stack([k / self.n - charge / 2 + s * .16 * af
                            for s in (1, -1)])
            # A deterministic perturbation distinguishes degenerate orbitals.
            rho += rng.normal(0, .0001, size=rho.shape)
            for _ in range(300):
                orbitals = np.stack([np.linalg.eigh(self.h + np.diag(8 * r))[1][:, :k]
                                     for r in rho[::-1]])
                fresh = (orbitals**2).sum(axis=2)
                diff = np.max(abs(fresh - rho))
                rho += .35 * (fresh - rho)
                if diff < 1e-10:
                    break
            init.update(u=orbitals[0], d=orbitals[1])
        else:
            # Number-projected d-wave BCS. Node modes below the chemical
            # potential approach filled pairs; a finite Thouless-coordinate
            # cap avoids singular occupied submatrices during initialization.
            ex, ux = np.linalg.eigh(ax)
            ey, uy = np.linalg.eigh(ay)
            modes = np.kron(ux, uy)
            kinetic = (-ex[:, None] - ey).ravel()
            ordered = np.sort(kinetic)
            mu = np.mean(ordered[k - 1:k + 1])
            xi = kinetic - mu
            delta = (.45 * (ex[:, None] - ey)).ravel()
            pair = np.where(xi < -1e-10, 8., 0.)
            mask = abs(delta) > 1e-9
            pair[mask] = np.clip((np.hypot(xi[mask], delta[mask]) - xi[mask])
                                 / delta[mask], -8., 8.)
            f = (modes * pair) @ modes.T
            if self.seed != "A":
                # Auxiliary charge and antiphase AF fields are absorbed into
                # freely trainable f, never reapplied during optimization.
                f *= np.exp((-2.7 * charge + .50 * stagger)[:, None]
                            + (-2.7 * charge - .50 * stagger)[None, :])
            f /= np.sqrt(np.sum(f*f) / self.n)
            init.update(f=f, v=.12 / self.distances[1:],
                        w=.10 / self.distances[1:])
        if level == 3:
            # Spin-resolved visible units; centering is constant per sector.
            nh = 4
            init.update(b=rng.normal(0, .02, nh),
                        W=rng.normal(0, .025, size=(2, self.n, nh)))
            if self.seed == "A":
                # Equal biases and cyclic hidden-unit permutations make the
                # seed exactly translation invariant on each periodic axis.
                # The constraints disappear as soon as all entries enter SR.
                if ly == nh:
                    shifts = (y[:, None] - np.arange(nh)) % ly
                    init["W"] = rng.normal(0., .025, size=(2, ly))[:, shifts]
                    init["b"][:] = .025
                else:
                    init["W"][:] = init["W"][:, :1, :]
        self.slices, self.shapes = {}, {}
        idx = 0
        for name, value in init.items():
            self.shapes[name] = value.shape
            self.slices[name] = slice(idx, idx + value.size)
            idx += value.size
        self.set_theta(np.concatenate([a.ravel() for a in init.values()]))

    def set_theta(self, theta):
        arr = np.array(theta, dtype=float, copy=True)
        if arr.shape != (sum(s.stop - s.start for s in self.slices.values()),) or not np.isfinite(arr).all():
            raise ValueError("invalid wave parameter vector")
        self.theta = arr
        for key, sec in self.slices.items():
            setattr(self, {"u": "orb_up", "d": "orb_dn"}.get(key, key),
                    arr[sec].reshape(self.shapes[key]))
        self.g = float(self.theta[self.slices["g"]][0])
        if self.level == 1:
            self.f = self.orb_up @ self.orb_dn.T
        self.V = np.eye(self.n) * self.g
        self.Wspin = np.zeros_like(self.V)
        if self.level >= 2:
            self.V += np.r_[0., self.v][self.shell]
            self.Wspin = np.r_[0., self.w][self.shell]

    def start(self, B, rng=0):
        rng = np.random.default_rng(rng)
        up, dn = [], []
        for _ in range(B):
            for _attempt in range(10000):
                a, b = (rng.choice(self.n, self.k, replace=False) for _ in range(2))
                mat = ([self.orb_up[a], self.orb_dn[b]] if self.level == 1
                       else [self.f[np.ix_(a, b)]])
                if all(np.linalg.cond(m) < 1e8 for m in mat):
                    up.append(a)
                    dn.append(b)
                    break
            else:
                raise FloatingPointError("failed to initialize a nonsingular walker")
        return self.state(up, dn)

    def state(self, up, dn):
        return State(self, up, dn)

    def signed_log_amplitude(self, up, dn):
        """Batched canonical signs and log magnitudes, including nodes."""
        up, dn = np.sort(up, axis=1), np.sort(dn, axis=1)
        if self.level == 1:
            su, lu = np.linalg.slogdet(self.orb_up[up])
            sd, ld = np.linalg.slogdet(self.orb_dn[dn])
            sign, loga = su * sd, lu + ld
        else:
            sign, loga = np.linalg.slogdet(self.f[up[:, :, None], dn[:, None, :]])
        row = np.arange(len(up))[:, None]
        ou, od = np.zeros((len(up), self.n)), np.zeros((len(dn), self.n))
        ou[row, up] = 1
        od[row, dn] = 1
        loga -= self.g * np.sum(ou*od, axis=1)
        if self.level >= 2:
            density, sz = ou+od, (ou-od)/2
            offdiag = self.V - self.g * np.eye(self.n)
            loga -= .5 * ((density @ offdiag * density).sum(axis=1)
                          + (sz @ self.Wspin * sz).sum(axis=1))
        if self.level == 3:
            hidden = self.b + (ou-self.k/self.n) @ self.W[0] + (od-self.k/self.n) @ self.W[1]
            loga += _logcosh(hidden).sum(axis=1)
        return sign, loga


class State:
    def __init__(self, wave, up, dn):
        self.wave = wave
        self.up, self.dn = np.array(up, dtype=int, copy=True), np.array(dn, dtype=int, copy=True)
        if self.up.ndim != 2 or self.up.shape != self.dn.shape or self.up.shape[1] != wave.k:
            raise ValueError("up,dn must both have shape (walkers, particles_per_spin)")
        for occ in (self.up, self.dn):
            if np.any(occ < 0) or np.any(occ >= wave.n) or np.any(np.diff(np.sort(occ), axis=1) == 0):
                raise ValueError("duplicate or out-of-range site")
        self.B = len(self.up)
        self.rows = np.arange(self.B)
        self.rebuild()

    def rebuild(self):
        w = self.wave
        self.pos = np.full((2, self.B, w.n), -1, dtype=int)
        for s, occ in enumerate((self.up, self.dn)):
            self.pos[s, self.rows[:, None], occ] = np.arange(w.k)
        self._refresh_fields()
        if w.level == 1:
            self.invs = [np.linalg.inv(w.orb_up[self.up]), np.linalg.inv(w.orb_dn[self.dn])]
        else:
            self.inv = np.linalg.inv(w.f[self.up[:, :, None], self.dn[:, None, :]])
        self._proj = None
        self._schur = None

    def _refresh_fields(self):
        w = self.wave
        occ = (self.pos >= 0).astype(float)
        self.rho = occ[0] + occ[1]
        self.sz = .5 * (occ[0] - occ[1])
        self.pot = self.rho @ w.V
        self.spot = self.sz @ w.Wspin
        if w.level == 3:
            self.hidden = w.b + (occ[0] - w.k/w.n) @ w.W[0] + (occ[1] - w.k/w.n) @ w.W[1]
            self.lch = _logcosh(self.hidden).sum(axis=-1)

    def _log_single(self, spin, b, a, c):
        w = self.wave
        # q=n has constant diagonal V_ii=g; Wspin has zero diagonal.
        out = self.pot[b, a] - self.pot[b, c] - w.g + w.V[a, c]
        if w.level > 1:
            s = .5 if spin == 0 else -.5
            out += s * (self.spot[b, a] - self.spot[b, c]) + .25 * w.Wspin[a, c]
        if w.level == 3:
            newh = self.hidden[b] + w.W[spin, c] - w.W[spin, a]
            out += _logcosh(newh).sum(axis=-1) - self.lch[b]
        return out

    def step(self, spin, slots, targets, uniform):
        w, b = self.wave, self.rows
        occ = self.dn if spin else self.up
        a, c = occ[b, slots], targets
        if w.level == 1:
            orb = w.orb_dn if spin else w.orb_up
            vec = orb[c]
            inv = self.invs[spin]
        elif spin == 0:
            vec, inv = w.f[c[:, None], self.dn], self.inv
        else:
            vec, inv = w.f[self.up, c[:, None]], self.inv.swapaxes(1, 2)
        col = inv[b, :, slots]
        ratio = (vec * col).sum(axis=-1)
        with np.errstate(divide="ignore"):
            accept = ((self.pos[spin, b, c] < 0)
                      & (np.log(uniform) < 2 * (np.log(abs(ratio)) + self._log_single(spin, b, a, c))))
        ix = b[accept]
        if not len(ix):
            return accept
        rows = (vec[ix, None, :] @ inv[ix])[:, 0]
        rows[np.arange(len(ix)), slots[ix]] -= 1.
        inv[ix] -= col[ix, :, None] * (rows / ratio[ix, None])[:, None, :]
        self.pos[spin, ix, a[ix]] = -1
        self.pos[spin, ix, c[ix]] = slots[ix]
        occ[ix, slots[ix]] = c[ix]
        s = .5 if spin == 0 else -.5
        self.rho[ix, a[ix]] -= 1
        self.rho[ix, c[ix]] += 1
        self.sz[ix, a[ix]] -= s
        self.sz[ix, c[ix]] += s
        self.pot[ix] += w.V[c[ix]] - w.V[a[ix]]
        if w.level > 1:
            self.spot[ix] += s * (w.Wspin[c[ix]] - w.Wspin[a[ix]])
        if w.level == 3:
            self.hidden[ix] += w.W[spin, c[ix]] - w.W[spin, a[ix]]
            self.lch[ix] = _logcosh(self.hidden[ix]).sum(axis=-1)
        self._proj, self._schur = None, None
        return accept

    def _projections(self):
        if self._proj is None:
            w = self.wave
            if w.level == 1:
                self._proj = (w.orb_up @ self.invs[0], w.orb_dn @ self.invs[1])
            else:
                # Both have shape B,N,k, indexed by replacement site and slot.
                self._proj = (w.f.T[self.dn].swapaxes(1, 2) @ self.inv,
                              (self.inv @ w.f[self.up]).swapaxes(1, 2))
        return self._proj

    def energy(self):
        w, b = self.wave, self.rows[:, None]
        energy = 8. * np.sum((self.pos[0] >= 0) & (self.pos[1] >= 0), axis=1)
        for spin, proj in enumerate(self._projections()):
            # Sorting a replaced slot contributes exactly the fermionic
            # hopping parity, so their product is +1 on each allowed bond.
            slot = self.pos[spin, :, w.src].T
            valid = (slot >= 0) & (self.pos[spin, :, w.dst].T < 0)
            # Only valid edges need Jastrow and RBM evaluations.
            j, e = np.nonzero(valid)
            val = w.hops[e] * proj[j, w.dst[e], slot[j, e]]
            val *= np.exp(self._log_single(spin, j, w.src[e], w.dst[e]))
            energy += np.bincount(j, weights=val, minlength=self.B)
        return energy

    def derivatives(self):
        w, b = self.wave, self.rows[:, None]
        out = np.zeros((self.B, w.theta.size))
        out[:, w.slices["g"]] = -np.sum((self.pos[0] >= 0) & (self.pos[1] >= 0), axis=1)[:, None]
        def view(key):
            return out[:, w.slices[key]].reshape((self.B,) + w.shapes[key])
        if w.level == 1:
            for key, occ, inv in zip(("u", "d"), (self.up, self.dn), self.invs):
                view(key)[b, occ] = inv.swapaxes(1, 2)
        else:
            view("f")[self.rows[:, None, None], self.up[:, :, None], self.dn[:, None, :]] = self.inv.swapaxes(1, 2)
            for key, field in (("v", self.rho), ("w", self.sz)):
                raw = field[:, :, None] * field[:, None, :]
                view(key)[:] = -.5 * (raw.reshape(self.B, -1) @ w.shell_masks.reshape(len(w.v), -1).T)
        if w.level == 3:
            mean = np.tanh(self.hidden)
            view("b")[:] = mean
            visible = (self.pos >= 0).transpose(1, 0, 2).astype(float) - w.k / w.n
            view("W")[:] = visible[:, :, :, None] * mean[:, None, None, :]
        return out

    def canonical_pair_ratio(self, walkers, a, b, c, d):
        """Canonical amplitude for simultaneous up a->c, down b->d.

        The inverse-based two-replacement identity remains valid even if
        either intermediate determinant vanishes. Identity hops are legal.
        Multiply by the operator matrix element separately.
        """
        w = self.wave
        z, a, b, c, d = np.broadcast_arrays(*map(np.asarray, (walkers, a, b, c, d)))
        i, j = self.pos[0, z, a], self.pos[1, z, b]
        valid = (i >= 0) & (j >= 0) & ((a == c) | (self.pos[0, z, c] < 0)) & ((b == d) | (self.pos[1, z, d] < 0))
        pu, pd = self._projections()
        ratio = pu[z, c, i] * pd[z, d, j]
        if w.level != 1:
            if self._schur is None:
                self._schur = w.f[None] - pu @ w.f[self.up]
            ratio += self.inv[z, j, i] * self._schur[z, c, d]
        cross = lambda K: K[c, d] - K[c, b] - K[a, d] + K[a, b]
        # Sum in one exponent, including density and spin cross terms.
        logj = (self.pot[z, a] - self.pot[z, c] + self.pot[z, b] - self.pot[z, d]
                - 2*w.g + w.V[a, c] + w.V[b, d] - cross(w.V))
        if w.level > 1:
            logj += (.5*(self.spot[z, a] - self.spot[z, c] - self.spot[z, b] + self.spot[z, d])
                     + .25 * (w.Wspin[a, c] + w.Wspin[b, d] + cross(w.Wspin)))
        if w.level == 3:
            newh = self.hidden[z] + w.W[0, c] - w.W[0, a] + w.W[1, d] - w.W[1, b]
            logj += _logcosh(newh).sum(axis=-1) - self.lch[z]
        parity = np.zeros(z.shape, dtype=int)
        for occ, src, dst in ((self.up[z], a, c), (self.dn[z], b, d)):
            parity += ((occ > np.minimum(src, dst)[..., None]) & (occ < np.maximum(src, dst)[..., None])).sum(axis=-1)
        return np.where(valid, np.where(parity % 2, -1., 1.) * ratio * np.exp(logj), 0.)
