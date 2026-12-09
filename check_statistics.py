"""Independently recompute endpoint diagnostics from frozen chains and trajectories.

This read-only audit can be rerun while another stage is training. It never
consumes live training observations as though they were independent measurements.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
from scipy.stats import t


def read_npz(path):
    # Close the Windows file handle before decompression or numerical work.
    return np.load(io.BytesIO(path.read_bytes()), allow_pickle=False)


def chain_ci(samples):
    data = np.asarray(samples, dtype=float)
    mean = data.mean(axis=0)
    se = data.std(axis=0, ddof=1)/np.sqrt(len(data))
    margin = t.ppf(.975, len(data)-1)*se
    return dict(mean=np.asarray(mean).tolist(), se=np.asarray(se).tolist(),
                low95=np.asarray(mean-margin).tolist(), high95=np.asarray(mean+margin).tolist())


def rhat_by_column(data):
    h = data.shape[1]//2
    halves = np.concatenate([data[:,:h],data[:,-h:]], axis=0)
    v = halves.var(axis=1,ddof=1).mean(axis=0)
    return np.sqrt((h-1)/h + halves.mean(axis=1).var(axis=0,ddof=1)/v)


def endpoint(path):
    with read_npz(path) as f:
        energy = f["energy"]/64.
        up, down = f["up"], f["down"]
        chains, length = energy.shape
        chain = energy.mean(axis=1)
        halves = energy[:,length//2:].mean(1)-energy[:,:length//2].mean(1)
        widths = sorted(set([1, 2, 4, 8, 16, 32, 64, int(f["block_size"])]))
        err = {}
        for w in widths:
            if length % w or w > length//2:
                continue
            block = energy.reshape(chains,-1,w).mean(2).ravel()
            err[w] = float(block.std(ddof=1)/np.sqrt(len(block)))
        # Occupancy conservation and a column-profile split-chain drift check.
        offset = 16*np.arange(chains*length).reshape(chains,length,1)
        columns = np.bincount((offset+up//4).ravel(),minlength=16*chains*length)
        columns += np.bincount((offset+down//4).ravel(),minlength=16*chains*length)
        columns = columns.reshape(chains,length,16)
        hole = 1-columns/4.
        half2 = hole[:,length//2:].mean(1)-hole[:,:length//2].mean(1)
        dh = chain_ci(half2)
        # Familywise Bonferroni adjustment over 16 columns (same prespecified state).
        threshold = t.ppf(1-.05/32, chains-1)
        significant = np.flatnonzero(abs(np.array(dh["mean"])) > threshold*np.array(dh["se"]))
        return dict(epoch=int(f["parameter_epoch"]), chains=chains, time=length, energy=chain_ci(chain),
                    block_se=err, selected_width=int(f["block_size"]),
                    reproduced_block_se_difference=abs(err[int(f["block_size"])]-float(f["se_per_site"])),
                    half_chain_energy_drift=chain_ci(halves),
                    max_hole_count_error=float(abs(hole.mean(axis=2)-.125).max()),
                    largest_column_drift=float(np.max(abs(half2.mean(0)))),
                    significant_column_drifts=significant.tolist(), rhat_hole_column=rhat_by_column(hole).tolist(),
                    variance=float(energy.var()), rhat=float(f["rhat_energy"]),
                    train_shape=up.shape, chain_means=chain.tolist())


def difference(a, b, family_size=1):
    # Unpaired Welch interval with each chain as one independent replicate.
    x, y = map(np.asarray, (a["chain_means"], b["chain_means"]))
    vx, vy = x.var(ddof=1)/len(x), y.var(ddof=1)/len(y)
    deg=(vx+vy)**2/(vx**2/(len(x)-1) + vy**2/(len(y)-1))
    mean, se = float(x.mean()-y.mean()), float(np.sqrt(vx+vy))
    margin = t.ppf(.975, deg)*se
    simultaneous = t.ppf(1-.025/family_size,deg)*se
    return dict(first_minus_second=mean, se=se, df=deg, low95=mean-margin, high95=mean+margin,
                bonferroni_family_size=family_size, familywise_low95=mean-simultaneous,
                familywise_high95=mean+simultaneous)


def compatible_decrease(change,se,df,family):
    # One-sided upper confidence bound on reduction -change, in t/site.
    return max(0.,float(t.ppf(1-.05/family,df)*se-change))


def scan(root):
    case_data = {}
    comparisons = {}
    averaged = {}
    resolution = {}
    bridge_races = {}
    for case in sorted(root.glob("16_L*_*")):
        files = sorted(case.glob("eval_*.npz")) + sorted(case.glob("final.npz"))
        if not files:
            continue
        per_epoch = {}
        for p in files:
            info = endpoint(p)
            per_epoch[str(info["epoch"])] = info
        with read_npz(case/"trace.npz") as tr:
            # Adjacent training windows are paired with different parameters.
            # Descriptive differences are recorded without stationary-chain CIs.
            for ep, out in per_epoch.items():
                idx = int(ep)
                if idx>=40 and idx<=len(tr["epoch"]):
                    train = tr["energy_per_site"][idx-40:idx]
                    out["training_last20_minus_prev20"] = float(train[-20:].mean()-train[:20].mean())
                    out["mean_last20_step_fs_length"] = float(tr["sr_length"][idx-20:idx].mean())
                    if "line_accepted" in tr and np.isfinite(tr["line_accepted"][idx-20:idx]).all():
                        out["mean_last20_accepted_fs_length"] = float(tr["accepted_sr_length"][idx-20:idx].mean())
                        out["last20_validation_acceptance"] = float(tr["line_accepted"][idx-20:idx].mean())
                        out["last20_validation_ess_fraction"] = float(np.median(tr["line_ess"][idx-20:idx]))
                    if idx>=60 and "line_direction" in tr:
                        choices=tr["line_direction"][idx-60:idx]
                        if np.isfinite(choices).all():
                            out["last60_direction_counts"]={name:int(np.sum(choices==code)) for code,name in
                                                  ((-1,"rejected"),(0,"full"),(1,"coherent_mixture"),(2,"g_mixture"))}
        case_data[case.name] = per_epoch
        limits={"interval_changes":{},"tested_directions":{}}
        for path in sorted(case.glob("change_*_*.json")):
            entry=json.loads(path.read_text(encoding="utf-8"))
            b=entry.get("balanced_bridge")
            if b:
                de,se,df=b["bias_corrected"],b["se"],b["df"]
                limits["interval_changes"][path.stem]=dict(change=de,ci95=b["ci95"],overlap=b["overlap_fraction"],
                      max_decrease_compatible_95=compatible_decrease(de,se,df,1),
                      max_decrease_compatible_95_six_states=compatible_decrease(de,se,df,6))
        for path in sorted(case.glob("gradient_*.json")):
            entry=json.loads(path.read_text(encoding="utf-8"))
            df=len(entry["holdout_chains"])-1
            probes=entry["probes"]
            single={k:compatible_decrease(v["projected_change_per_site"],v["se"],df,1)
                    for k,v in probes.items()}
            joint={k:compatible_decrease(v["projected_change_per_site"],v["se"],df,6*len(probes))
                   for k,v in probes.items()}
            limits["tested_directions"][path.stem]=dict(single_direction_max_decrease_compatible_95=single,
                simultaneous_max_decrease_across_six_states_four_directions=joint)
        resolution[case.name]=limits
        for path in sorted(case.glob("race_*.json")):
            entry=json.loads(path.read_text(encoding="utf-8"))
            b=entry["balanced_bridge"]
            label=f"{entry['target_case']}-{entry['source_case']}@{entry['epochs'][1]}"
            bridge_races[label] = dict(target_minus_source=b["bias_corrected"],se=b["se"],
                    within_level_simultaneous_ci95=b["ci95_family_three"],overlap=b["overlap_fraction"])
        for p in sorted(case.glob("average_*.npz")):
            start = endpoint(p)
            averaged[f"{case.name}/{p.stem}"] = start
            terminal = per_epoch.get(str(start["epoch"]))
            if terminal:
                comparisons[f"{case.name}:{p.stem}-preceding_terminal"] = difference(start,terminal)
        previous = None
        for ep in sorted(per_epoch,key=int):
            if previous is not None:
                comparisons[f"{case.name}:{ep}-{previous}"] = difference(per_epoch[ep],per_epoch[previous])
            previous = ep
    for level in (2,3):
        names=[f"16_L{level}_{s}" for s in "ABC"]
        common=set.intersection(*(set(case_data.get(n,{})) for n in names))
        for ep in sorted(common,key=int):
            for i,j in ((0,1),(0,2),(1,2)):
                comparisons[f"{names[i]}-{names[j]}@{ep}"] = difference(
                    case_data[names[i]][ep],case_data[names[j]][ep],family_size=3)
    return dict(method="Unpaired Welch t intervals over independent frozen-chain means. "
                       "Race pairwise intervals include marginal and three-comparison bounds. Column half-chain drifts tested "
                       "at Bonferroni familywise 0.05 within each state.",
                endpoints=case_data, averaged_starts=averaged, comparisons=comparisons,
                one_sided_resolution=resolution,bridge_races_sensitivity=bridge_races)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path(__file__).resolve().parent/"results")
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    result=scan(a.results)
    output=a.out or (a.results/"statistical_audit.json")
    output.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(output)
