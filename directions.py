"""Unconstrained SR with extra coordinates for physical collective motions.

In each iteration let Q be the returned Euclidean-orthonormal columns. The
extended parameterization has Jacobian J=[I, alpha*Q]. Its log derivatives
are OJ, and the applied physical displacement is J times the SR solution.
The identity block spans every original degree of freedom. At finite ridge
this changes the regularization of collective motions; it does not alter the
wave family or its variational energy bound. Columns must be recalculated
after changing theta. No observables or frozen fields enter the update.
"""
import numpy as np


def collective_directions(wave, theta=None):
    """Return a P x m matrix of physical tangent directions, without gains."""
    w = wave
    p = w.theta if theta is None else np.asarray(theta, dtype=float)
    if p.shape != w.theta.shape:
        raise ValueError("theta dimension does not match wave")
    blocks = ("u", "d") if w.level == 1 else ("f",)
    matrices = [p[w.slices[key]].reshape(w.shapes[key]) for key in blocks]
    columns = []
    if w.level == 1:
        frames = [np.linalg.qr(a, mode="reduced")[0] for a in matrices]
    else:
        f = matrices[0]
        f2 = np.sum(f*f)
        if f2 == 0:
            raise ValueError("identically vanishing wave")

    def add_orbital(variations):
        direction = np.zeros_like(p)
        for index, (key, delta) in enumerate(zip(blocks, variations)):
            # Remove exact normalization/occupied-basis gauge tangents before
            # giving physical directions extra weight under a diagonal ridge.
            if w.level == 1:
                frame = frames[index]
                projected = delta - frame @ (frame.T @ delta)
            else:
                projected = delta - f * (np.sum(f * delta) / f2)
            if np.linalg.norm(projected) > 1e-10 * max(1., np.linalg.norm(delta)):
                direction[w.slices[key]] = projected.ravel()
        norm = np.linalg.norm(direction)
        if norm:
            columns.append(direction / norm)

    def field(profile, spin):
        # d log psi = sum_i phi_i n_i or sum_i phi_i S^z_i up to gauge.
        up = (.5 if spin else 1.) * profile
        down = -up if spin else up
        if w.level == 1:
            add_orbital([up[:, None] * matrices[0], down[:, None] * matrices[1]])
        else:
            add_orbital([(up[:, None] + down[None, :]) * f])

    x, y = np.divmod(np.arange(w.n), w.ly)
    stagger = (-1.)**(x+y)
    field(stagger, True)
    for period in (4, 8):
        for trig in (np.sin, np.cos):
            field(trig(2*np.pi*x/period), False)
            field(stagger * trig(np.pi*x/period), True)
    if w.bc == "OBC":
        # A freely variable reflection-even envelope at the two open ends.
        field(np.cos(2*np.pi*(x+.5)/w.lx), False)

    # Signed nearest-neighbor form factors include any APBC boundary twist.
    s_bond = -w.h
    d_bond = s_bond * np.where(x[:, None] == x, -1., 1.)
    if w.level == 1:
        for hopping in (s_bond, d_bond):
            add_orbital([hopping @ a for a in matrices])
    else:
        # Short imaginary-time normal hopping, plus the two independent
        # terms (pair addition and removal) of a real BdG Riccati tangent.
        add_orbital([s_bond @ f + f @ s_bond.T])
        for bond in (s_bond, d_bond):
            add_orbital([bond])
            add_orbital([f @ bond.T @ f])
    if not columns:
        return np.empty((len(p), 0))
    # Some columns coincide on short periodic clusters. A thin SVD
    # makes the net regularization independent of duplicated trial modes.
    basis, scale, _ = np.linalg.svd(np.column_stack(columns), full_matrices=False)
    rank = np.count_nonzero(scale > 1e-8 * scale[0])
    return np.ascontiguousarray(basis[:, :rank])
