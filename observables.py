"""Frozen-state measurements on the open-x four-leg cylinder (t = 1)."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def pair_terms(lx, ly):
    """Expand Delta_r^dag Delta_0 with an average over the origin's y.

    Delta_i = (1/2) sum_delta eta_delta B_{i,i+delta}, where
    B_ij = (c_{j down} c_{i up} + c_{i down} c_{j up}) / sqrt(2).
    Apply the adjoint to the sampled bra to obtain the local estimator.
    The 1/2 normalization also applies to edge sites (absent bonds omitted).
    """
    def bonds(x, y):
        i = x * ly + y
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if 0 <= x + dx < lx:
                j = (x + dx) * ly + (y + dy) % ly
                eta = 1 if dx else -1
                yield i, j, eta
                yield j, i, eta

    terms = {}
    for r in range(lx):
        for y in range(ly):
            for a, b, sign1 in bonds(r, y):
                for c, d, sign2 in bonds(0, y):
                    key = r, a, b, c, d
                    terms[key] = terms.get(key, 0) + sign1 * sign2
    keys = np.array([key for key in terms if terms[key]], dtype=int)
    weights = np.array([terms[tuple(key)] / (8 * ly) for key in keys])
    return (*keys.T, weights)


def occupation(sites, n):
    occ = np.zeros((len(sites), n), dtype=np.int8)
    occ[np.arange(len(sites))[:, None], sites] = 1
    return occ


def configs_digest(up,down):
    checksum=hashlib.sha256()
    for a in (up,down):
        checksum.update(np.ascontiguousarray(a,dtype="<i2").tobytes())
    return checksum.hexdigest()


def diagonal_observables(up, down, lx, ly):
    shape = (-1, lx, ly)
    holes = 1 - (up + down).reshape(shape).mean(axis=2)
    sz = ((up - down) * 0.5).reshape(shape)
    structure = abs(np.fft.fft2(sz, axes=(1, 2))) ** 2 / (lx * ly)
    return holes, structure


def pair_estimate(state, up, down, terms, lx):
    r, a, b, c, d, weight = terms
    allowed = ((up[:, a] == 1) & (down[:, b] == 1)
               & ((a == c) | (up[:, c] == 0)) & ((b == d) | (down[:, d] == 0)))
    w, t = np.nonzero(allowed)

    def swaps(occ, src, dst):
        prefix = np.pad(occ.cumsum(axis=1), ((0, 0), (1, 0)))
        lo, hi = np.minimum(src[t], dst[t]), np.maximum(src[t], dst[t])
        return np.where(lo == hi, 0, prefix[w, hi] - prefix[w, lo + 1])

    # c^dag_{c up} c^dag_{d down} c_{b down} c_{a up} has the
    # sign of the product of its two spin-preserving one-body hops.
    sign = 1 - 2 * ((swaps(up, a, c) + swaps(down, b, d)) % 2)
    ratio = state.canonical_pair_ratio(w, a[t], b[t], c[t], d[t])
    return np.bincount(w * lx + r[t], weights=weight[t] * sign * ratio,
                       minlength=lx * len(up)).reshape(len(up), lx)


def blocked(data):
    """Common chain-preserving blocks; include the between-chain uncertainty."""
    chains, time = data.shape[:2]
    if time < 16 or chains < 2:
        raise ValueError("At least two chains and 16 samples per chain are required")
    flat = data.reshape(chains, time, -1)
    residual = flat - flat.mean(axis=1, keepdims=True)
    fft = np.fft.rfft(residual, n=2*time, axis=1)
    cov = np.fft.irfft((abs(fft)**2).mean(axis=0), n=2*time, axis=0)[:time]
    cov /= np.arange(time, 0, -1)[:, None]
    valid = cov[0] > 1e-20
    rho = cov / np.where(valid, cov[0], 1)
    pairs = rho[:2*(time//2):2] + rho[1:2*(time//2):2]
    pos = np.maximum(0, np.minimum.accumulate(pairs, axis=0))
    ineff = np.where(valid, np.maximum(1, 2 * pos.sum(axis=0) - 1), 1)
    width = min(time // 4, 2**int(np.ceil(np.log2(4 * ineff.max()))))
    blocks_per_chain = time // width
    used = width * blocks_per_chain
    block = data[:, :used].reshape(chains, blocks_per_chain, width, *data.shape[2:]).mean(2)
    delete_se = block.reshape(-1, *data.shape[2:]).std(axis=0, ddof=1) / np.sqrt(chains*blocks_per_chain)
    chain_se = data.mean(1).std(axis=0, ddof=1) / np.sqrt(chains)
    return dict(mean=data.mean((0, 1)), se=np.maximum(delete_se, chain_se), block=block,
                width=width, ineff=ineff.reshape(data.shape[2:]), blocked_samples=used)


def measure(run_dir, seed, chunk, thin=1, checkpoint="final"):
    from wave import Wave
    with np.load(run_dir / (checkpoint+".npz")) as raw:
        up, down, theta = raw["up"], raw["down"], raw["theta"]
        epoch = int(raw["parameter_epoch"])
        config = json.loads(raw["config_json"].item())
    raw_sha=configs_digest(up,down)
    if thin < 1:
        raise ValueError("thin must be positive")
    up,down=up[:,::thin],down[:,::thin]
    chains, time, k = up.shape
    lx, ly = 16, 4
    if (config["lx"],config["ly"],config["bc"],config["seed"]) != (lx,ly,"OBC",seed):
        raise ValueError("The edge-origin observable requires a matching 16x4 open-x endpoint")
    wfn = Wave(lx, ly, k, config["level"], seed=seed, bc="OBC", rng=0)
    wfn.set_theta(theta)
    terms = pair_terms(lx, ly)
    collected = {"hole": [], "structure": [], "pair": []}
    up,down=up.reshape(-1,k),down.reshape(-1,k)
    for i in range(0, chains*time, chunk):
        u, d = up[i:i+chunk], down[i:i+chunk]
        ou, od = occupation(u,lx*ly), occupation(d,lx*ly)
        h, sq = diagonal_observables(ou,od,lx,ly)
        pd = pair_estimate(wfn.state(u,d), ou,od,terms,lx)
        for key, value in zip(collected, (h,sq,pd)):
            collected[key].append(value)
    out = {"parameter_epoch":epoch,"theta_sha256":hashlib.sha256(theta.astype("<f8").tobytes()).hexdigest(),
           "configurations_sha256":raw_sha,"sample_shape":[chains,time],"thin":thin,"seed":seed,"level":config["level"]}
    for key, parts in collected.items():
        arr = np.concatenate(parts).reshape(chains,time,*parts[0].shape[1:])
        for statistic, value in blocked(arr).items():
            out[f"{key}_{statistic}"] = value
    # Paired contrasts preserve covariance between q bins within a chain.
    sq_samples = np.concatenate(collected["structure"]).reshape(chains,time,lx,ly)
    for name,offset in [("split",1),("split4",2)]:
        peak_contrast = .5*(sq_samples[:,:,8-offset,2]+sq_samples[:,:,8+offset,2])-sq_samples[:,:,8,2]
        for statistic, value in blocked(peak_contrast).items():
            out[f"{name}_{statistic}"] = value
    filename="orders.npz" if checkpoint=="final" else "orders_"+checkpoint+".npz"
    np.savez_compressed(run_dir / filename, **out)
    print(seed, "holes", out["hole_mean"].mean(), "P(4)", out["pair_mean"][4], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--seed", choices=list("ABC"), required=True)
    parser.add_argument("--chunk", type=int, default=16)
    parser.add_argument("--thin", type=int, default=1)
    parser.add_argument("--checkpoint", default="final")
    args = parser.parse_args()
    measure(args.run_dir, args.seed, args.chunk, args.thin, args.checkpoint)
