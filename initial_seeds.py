"""Measure archived 16x4 epoch-zero seed states with independent walkers."""
import argparse
import hashlib
import io
import json
from pathlib import Path

from engine import Sampling, split_rhat
import numpy as np
from observables import blocked
from wave import Wave


def load_initial(path):
    # Close the live checkpoint before decompression or any Monte Carlo work.
    with np.load(io.BytesIO(path.read_bytes())) as trace:
        assert int(trace["epoch"][0]) == 0
        return trace["theta"][0].copy()


def freeze_seed(base, level, seed, chains, draws, warmup, stride):
    case = f"16_L{level}_{seed}"
    theta = load_initial(base/case/"trace.npz")
    output = base/"initial_seeds"
    output.mkdir(exist_ok=True)
    rngseed = 45091323 + 10*level + ord(seed)-ord("A")
    wave = Wave(16,4,28,level,seed,"OBC",0)
    wave.set_theta(theta)
    sampler = Sampling(wave,np.random.default_rng(rngseed),chains,16,4,"OBC",64)
    sampler.advance(warmup)
    before = sampler.accepts
    x,y = np.divmod(np.arange(wave.n),4)
    stag = ((-1)**(x+y)).reshape(16,4)
    umasks, dmasks = (np.empty((chains,draws),np.uint64) for _ in range(2))
    holes, m = (np.empty((chains,draws,16)) for _ in range(2))
    for i in range(draws):
        sampler.advance(stride)
        state = sampler.state
        for masks, sites in ((umasks,state.up),(dmasks,state.dn)):
            masks[:,i] = np.bitwise_or.reduce(np.uint64(1)<<sites.astype(np.uint64),axis=1)
        holes[:,i] = 1-state.rho.reshape(chains,16,4).mean(axis=-1)
        m[:,i] = (state.sz.reshape(chains,16,4)*stag).mean(axis=-1)
    if not np.allclose(holes.mean(axis=-1),.125):
        raise ArithmeticError("Hole-number sum rule failed")

    signals = {"hole_profile":holes,"staggered_sz_profile":m,
               "edge_minus_center": (holes[:,:,0]+holes[:,:,15]-holes[:,:,7]-holes[:,:,8])*.5,
               "left_minus_right_edge":holes[:,:,0]-holes[:,:,15]}
    xcol = np.arange(16)
    for p in (4,8):
        phase = (xcol-(p-1)/2)*2*np.pi/p
        # Cosine and sine amplitudes are formed on each configuration (before
        # estimation of standard errors), keeping inter-column covariance.
        for tag,basis in (("cos",np.cos),("sin",np.sin)):
            signals[f"charge_{tag}_p{p}"] = (holes-.125) @ basis(phase)*2/16
            signals[f"staggered_{tag}_p{2*p}"] = m @ basis(phase/2)*2/16
        signals[f"holes_in_each_{p}_column_window"] = 4*holes.reshape(chains,draws,-1,p).sum(-1)
        # Finite-width walls are centered halfway between two lattice columns.
        core = np.flatnonzero(((xcol%p)==p//2)|((xcol%p)==p//2-1))
        signals[f"holes_central_two_columns_each_p{p}"] = (
            4*holes[:,:,core].reshape(chains,draws,-1,2).sum(-1))

    report = dict(case=case,source=f"{case}/trace.npz theta[0]",U=8.,nup=28,ndown=28,
                  bc_x="OBC",bc_y="PBC",rng_seed=rngseed,chains=chains,draws=draws,
                  warmup=warmup,stride=stride,accepted_fraction=(sampler.accepts-before)/(draws*stride*chains),
                  parameter_sha256=hashlib.sha256(theta.astype("<f8",copy=False).tobytes()).hexdigest(),
                  target_holes_per_column=wave.target_holes.tolist(),
                  field_period=({"A":None,"B":4,"C":8}[seed]),quantities={})
    arrays = dict(theta=theta,up_masks_u64=umasks,down_masks_u64=dmasks,
                  x=xcol,target_holes_per_column=wave.target_holes)
    for key,data in signals.items():
        stats=blocked(data)
        flat=data.reshape(chains,draws,-1)
        report["quantities"][key]=dict(mean=np.asarray(stats["mean"]).tolist(),
                                        se=np.asarray(stats["se"]).tolist(),
                                        block_width=int(stats["width"]),
                                        maximum_split_rhat=max(split_rhat(flat[:,:,j]) for j in range(flat.shape[-1])))
        arrays[f"{key}_block_means"]=stats["block"]
    np.savez_compressed(output/f"{case}.npz",**arrays)
    (output/f"{case}.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(case,report["accepted_fraction"],"charge 4/8",
          *(report["quantities"][f"charge_cos_p{p}"]["mean"] for p in (4,8)),
          "staggered 8/16",*(report["quantities"][f"staggered_sin_p{p}"]["mean"] for p in (8,16)),flush=True)


def uniform_seed_symmetry(output):
    checks={}
    for level in (2,3):
        case=f"16_L{level}_A"
        with np.load(output/f"{case}.npz") as raw:
            theta=raw["theta"]
            supersite=np.arange(64,dtype=np.uint64)
            spins=[np.nonzero((raw[key][:,-1,None] >> supersite) & 1)[1].reshape(-1,28)
                   for key in ("up_masks_u64","down_masks_u64")]
        for bc in ("OBC","PBC"):
            w=Wave(16,4,28,level,"A",bc,rng=120900+16*100+level*10)
            if bc=="OBC":
                w.set_theta(theta)
            up,dn=spins
            stable=np.linalg.cond(w.f[up[:,:,None],dn[:,None,:]])<1e6
            arrays=[s[stable] for s in spins]
            if not np.any(stable):
                raise ArithmeticError("Support needed to test uniform-seed transformations")
            _,logs=w.signed_log_amplitude(*arrays)
            entry=dict(configurations=int(stable.sum()))
            for name,transform in (("x_cyclic_shift",lambda sites:(sites+4)%64),
                                   ("y_cyclic_shift",lambda sites:(sites//4)*4+(sites+1)%4),
                                   ("x_reflection",lambda sites:4*(15-sites//4)+sites%4)):
                s,l=w.signed_log_amplitude(*(transform(sites) for sites in arrays))
                if np.any(s==0):
                    entry[name]=None
                else:
                    entry[name]=float(2*np.max(np.abs(l-logs)))
            checks[f"{case}_{bc}"]=entry
    (output/"symmetry.json").write_text(json.dumps(checks,indent=2),encoding="utf-8")
    return checks


def summarize(output):
    cases=[json.loads(path.read_text(encoding="utf-8")) for path in sorted(output.glob("16_L*.json"))]
    def error(q):
        return f"{q['mean']:.4f} ± {q['se']:.4f}"
    lines=[
        "# 16×4 开边界柱面的初态测量",
        "",
        "各轨迹取参数历史的第 0 行，另起随机链进行固定波函数采样。柱面沿 x 开放，沿 y 周期，每条链固定 28↑、28↓，总孔数为 8。",
        f"每组使用 {cases[0]['chains']} 条链，每链预热 {cases[0]['warmup']} 次提议，随后每 {cases[0]['stride']} 次提议记录一帧，共保留 {cases[0]['draws']} 帧。",
        "表中孔密度 h(x) 为每格点孔数，交错磁化 m(x) 为横截面上 (−1)^(x+y) Sᶻ 的均值。误差为分块删除一组和整链均值两种标准误差的较大值。",
        "",
        "对于电荷周期 p，令 φ=2π[x−(p−1)/2]/p。电荷投影为 (2/16)∑[h(x)−1/8]cos φ，自旋投影为 (2/16)∑m(x)sin(φ/2)。自旋包络在每个电荷周期翻转一次。边端和中心分别对 x=0、15 及 x=7、8 求均值。",
        "",
        "| 初态 | 电荷 p=4 | 电荷 p=8 | 交错自旋包络周期 8 | 交错自旋包络周期 16 | 边端孔密度减中心 |",
        "|---|---:|---:|---:|---:|---:|"]
    for case in cases:
        q=case["quantities"]
        lines.append("| "+" | ".join([case["case"]]+[error(q[k]) for k in
            ("charge_cos_p4","charge_cos_p8","staggered_sin_p8","staggered_sin_p16","edge_minus_center")])+" |")
    lines.extend(["","周期 8 种子的每个八列窗口覆盖一条有限宽度的畴壁。下表给出全窗口和居中两列的孔数，孔数由密度观测给出。两窗口孔数之和逐组态固定为 8。",
                  "","| 初态 | 左八列 | 右八列 | 左壁中心两列 | 右壁中心两列 |",
                  "|---|---:|---:|---:|---:|"])
    for case in cases:
        if case["case"].endswith("_C"):
            q=case["quantities"]
            vals = [f"{v:.3f} ± {se:.3f}" for key in
                    ("holes_in_each_8_column_window","holes_central_two_columns_each_p8")
                    for v,se in zip(q[key]["mean"],q[key]["se"])]
            lines.append("| "+" | ".join([case["case"]]+vals)+" |")
    checks=uniform_seed_symmetry(output)
    periodic=max(checks[f"16_L{l}_A_PBC"]["x_cyclic_shift"] for l in (2,3))
    lines.extend(["","在种子 A 中，辅助电荷场为零。开放端打破 x 平移对称性，实测孔密度随位置变化。作为几何对照，同一初始化公式在 x 周期时具有平移对称性，固定总粒子数给出各列孔密度 1/8。"
                  f"取各冻结链末帧中配对矩阵条件数小于 10⁶ 的组态，在 x 方向平移一列，对周期初态计算的最大绝对对数权重差为 {periodic:.2e}。各方向的数值检查见 symmetry.json。",
                  "","每个 JSON 给出各列 h(x)、m(x)、正弦和余弦投影、分块标准误差及最大分链 R̂。对应 NPZ 内存有参数、观测量分块和按链与采样时间排列的原始 ↑、↓ 位掩码，位 x×4+y 对应格点 (x,y)。"])
    (output/"README.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path(__file__).parent/"results")
    parser.add_argument("--chains",type=int,default=24)
    parser.add_argument("--draws",type=int,default=4096)
    parser.add_argument("--stride",type=int,default=32)
    parser.add_argument("--warmup",type=int,default=4096)
    args=parser.parse_args()
    for level in (2,3):
        for seed in "ABC":
            freeze_seed(args.results,level,seed,args.chains,args.draws,args.warmup,args.stride)
    summarize(args.results/"initial_seeds")
