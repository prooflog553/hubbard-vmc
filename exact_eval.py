"""Deterministically evaluate saved 3x4 VMC wavefunctions in the full sector.

Example: python exact_eval.py results/3_L1_A results/3_L2_A results/3_L3_A
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from exact import ExactSector


def amplitudes(sector, wave, block_size=1024):
    """Return the normalized vector, using a common log shift across all batches."""
    nstates = sector.size**2
    signs = np.empty(nstates)
    logs = np.empty(nstates)
    for start in range(0,nstates,block_size):
        stop = min(nstates, start+block_size)
        up, dn = np.divmod(np.arange(start,stop), sector.size)
        signs[start:stop], logs[start:stop] = wave.signed_log_amplitude(
            sector.occupations[up], sector.occupations[dn])
    supported = signs != 0
    if not np.any(supported):
        raise ValueError("Saved wavefunction vanishes throughout the sector")
    a = np.zeros(nstates)
    a[supported] = signs[supported]*np.exp(logs[supported]-np.max(logs[supported]))
    a /= np.linalg.norm(a)
    return a


def evaluate(sector, wave, ed):
    a = amplitudes(sector,wave)
    ha = sector.matvec(a)
    energy = np.dot(a,ha)
    residual = ha-energy*a
    variance = np.dot(residual,residual)
    ground_amplitudes = ed["ground_vectors"].T @ a
    smallest = float(ed["energy"][0])
    probabilities = a.reshape(sector.size,sector.size)**2
    zero = a==0
    result = dict(dimension=len(a),energy=float(energy),energy_per_site=float(energy/sector.n),
                  variance_total=float(variance), variance_per_site2=float(variance/sector.n**2),
                  overlap_squared=float(np.vdot(ground_amplitudes,ground_amplitudes)),
                  ed_energy_per_site=smallest/sector.n,
                  variational_excess_per_site=float((energy-smallest)/sector.n),
                  double_per_site=float(np.sum(probabilities*sector.doubles)/sector.n),
                  squared_norm=float(np.vdot(a,a)),
                  zero_float64_amplitudes=int(np.count_nonzero(zero)),
                  variance_from_nodes_per_site2=float(np.vdot(ha[zero],ha[zero])/sector.n**2),
                  variance_definition="||(H-E)psi||^2 for normalized psi, including all nodes")
    if energy<smallest-1e-10:
        raise ArithmeticError(f"Rayleigh energy fell below ED: {energy} < {smallest}")
    return result


def evaluate_run(sector, directory, ed, curve_stride=0):
    from wave import Wave

    match = re.fullmatch(r"3_L([123])_([ABC])",directory.name)
    if not match:
        raise ValueError(f"Expected a 3_L<level>_<seed> directory, got {directory}")
    level, seed = int(match[1]), match[2]
    wave = Wave(3,4,5,level,seed,"PBC",rng=42)
    with np.load(directory/"final.npz") as checkpoint:
        final_theta = checkpoint["theta"]
        wave.set_theta(final_theta)
        final_epoch = int(checkpoint["parameter_epoch"])
    result = evaluate(sector,wave,ed)
    theta_digest = hashlib.sha256(final_theta.astype("<f8",copy=False).tobytes()).hexdigest()
    result.update(level=level,seed=seed,source="final.npz",parameter_epoch=final_epoch,
                  theta_sha256_f64le=theta_digest)
    if curve_stride > 0:
        with np.load(directory/"trace.npz") as training:
            epochs = training["epoch"]
            if len(epochs) == final_epoch and not np.array_equal(training["restart_theta"],final_theta):
                raise ValueError("Final parameters and trajectory endpoint disagree")
            keep = np.flatnonzero((epochs % curve_stride == 0) & (epochs < final_epoch))
            curves = []
            history = training["theta"]
            for idx in keep:
                wave.set_theta(history[idx])
                curves.append(evaluate(sector,wave,ed))
            curves.append(result)
            numerical = {key: np.array([row[key] for row in curves])
                         for key in curves[0] if key in (
                             "energy_per_site","variance_per_site2","overlap_squared",
                             "double_per_site","variational_excess_per_site")}
            np.savez_compressed(directory/"exact_curve.npz",
                                epoch=np.r_[epochs[keep],final_epoch],theta_sha256_f64le=theta_digest,
                                **numerical)
    (directory/"exact_eval.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs",nargs="+",type=Path)
    parser.add_argument("--ed",type=Path,default=Path(__file__).parent/"results"/"ed.npz")
    parser.add_argument("--curve-stride",type=int,default=50,
                        help="Also enumerate epoch 0, multiples of this stride and final (0 disables).")
    args = parser.parse_args()
    sector = ExactSector()
    with np.load(args.ed) as ed:
        if not np.array_equal(ed["masks"],sector.masks):
            raise ValueError("ED and VMC spin basis orders differ")
        for directory in args.runs:
            print(directory,json.dumps(evaluate_run(sector,directory,ed,args.curve_stride)),flush=True)
