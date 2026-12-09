"""Render the quantitative tables in REPORT.md from the archived results."""
import argparse
from pathlib import Path
import numpy as np
from analyze import read_json,frozen

BASE=Path(__file__).resolve().parent
R=BASE/"results"


def pm(x,se,digits=5):
    return f"{x:.{digits}f} ± {se:.{digits}f}"


def render(data):
    ed=read_json(R/"ed.json")
    rows=[]
    add=rows.append
    add("### 小晶格的绝对误差")
    add(f"Lanczos 给出 $E_0={ed['energy']:.12f}\\,t$，每格点能量 {ed['energy_per_site']:.12f} t，双占率 {ed['double_per_site']:.10f}。最近邻纵向自旋关联沿 x、y 分别为 {ed['spin_corr_displacement'][1][0]:.8f}、{ed['spin_corr_displacement'][0][1]:.8f}。总自旋平方约 {ed['ground_spin_squared']:.2e}，基态残差 {ed['absolute_residuals'][0]:.2e} t，至下一能级相隔 {ed['ground_to_next_gap']:.8f} t。")
    a=["| 3×4 冻结态 | 全空间 E/(Nt) | 方差/(N²t²) | 与精确基态的重叠平方 | 每格点能量误差 / t |","|---|---:|---:|---:|---:|"]
    for l in (1,2,3):
        z=read_json(R/f"3_L{l}_A/exact_eval.json")
        a.append(f"| L{l} | {z['energy_per_site']:.9f} | {z['variance_per_site2']:.8f} | {z['overlap_squared']:.6f} | {z['variational_excess_per_site']:.8f} |")
    add("\n".join(a))
    add("此 ED 基态为自旋单态，旋转不变的点积关联等于纵向关联的三倍。全部 12×12 个纵向关联元素和 12 个平移平均位移值均随 ED 基态向量一同保存。")
    add("![3×4 三级波函数的能量、方差与 Lanczos 基准](figures/01_small_lattice.png)")
    add("图 1 的细线是每九代的蒙特卡洛均值，带标记的实线连接全空间求和结果。虚线为同一扇区的精确基态能量。")
    add("### 16×4 的公平赛马")
    a=["| 起点 | L2 的 E/(Nt) ± SE | L3 的 E/(Nt) ± SE | L2、L3 的方差/(N²t²) | L3 块长 / 保存帧 | L3 能量分链 R̂ |","|---|---:|---:|---|---:|---:|"]
    for seed,label in zip("ABC",("A 均匀 d 波","B 周期 4","C 周期 8")):
        u,v=[data["cases"][f"16_L{l}_{seed}"] for l in (2,3)]
        a.append(f"| {label} | {pm(u['e'],u['se'])} | {pm(v['e'],v['se'])} | {u['var']:.6f}、{v['var']:.6f} | {v['block']} | {v['rhat']:.4f} |")
    add("\n".join(a))
    for l in (2,3):
        c=data["comparisons"][f"L{l}"]
        first,second=c[0]["lower"],c[0]["higher"]
        lo,hi=c[0]["family95"]
        add(f"L{l} 的最低点估计来自 {first}，第二名 {second} 高出 {pm(c[0]['gap'],c[0]['se'])} t/格点。该级三对比较同时控制的 95% 区间为 [{lo:.5f}, {hi:.5f}] t/格点。")
    add("![16×4 三种子在两级波函数下的收敛与独立测量](figures/03_seed_race.png)")
    add("图 3 上排每 12 代取平均，空心标记为中途独立冻结测量。下排把最终能量的误差棒放大，显示逐态的近似 95% 区间。上文的能差区间另计入三对比较的校正。")
    cases=[(f"16_L{l}_{s}",data["cases"][f"16_L{l}_{s}"]) for l in (2,3) for s in "ABC"]
    if all(c.get("bridge") and c.get("probe") for _,c in cases):
        a=["| 末段诊断 | 最近两个已检端点 | ΔE/(Nt) 的均衡桥接估计 | 逐态 95% 区间 | 全维 SR 试探的一阶 ΔE/(Nt) |",
           "|---|---|---:|---|---:|"]
        for name,c in cases:
            prev=max(c["bridge"],key=int);ch=c["bridge"][prev];pr=c["probe"]["SR"]
            a.append(f"| {name[3:]} | {prev} → {c['epoch']} | {ch['bias_corrected']:.6f} | [{ch['ci95'][0]:.6f}, {ch['ci95'][1]:.6f}] | {pr['projected_change_per_site']:.6f} |")
        add("\n".join(a))
        add("桥接估计同时使用两个端点的独立链，用有界的权重估计同一组参数变化对应的能差。方向检验由一半链选择下降方向、另一半链估计方向导数，表中一阶变化对应 Fubini–Study 长度 0.04。它检查可检测的剩余下降方向，有限步能量还受曲率影响。")
    add("### 空穴、磁峰与长程配对")
    a=["| L3 种子 | 孔密度周期 4、8 的傅里叶幅值 | π 通道最大峰的 qₓ/π（一侧） | P_d(4) | P_d(8) | P_d(12) | P_d(15) |","|---|---|---:|---:|---:|---:|---:|"]
    for s in "ABC":
        o=data["order"][s]
        m=o["charge_modes"]
        peak=np.argmax(o["spin_qy_pi"])
        a.append(f"| {s} | {m['4']['amplitude']:.4f}、{m['8']['amplitude']:.4f} | {min(peak,16-peak)/8:g} | "+" | ".join(pm(o["pair"][r],o["pair_se"][r],5) for r in (4,8,12,15))+" |")
    add("\n".join(a))
    a=["| L3 种子 | S(π±π/4,π) 减中心峰 | S(π±π/8,π) 减中心峰 | r=8…15 的平均 P_d | 双占率 | 每格点动能 / t |","|---|---:|---:|---:|---:|---:|"]
    for s in "ABC":
        o=data["order"][s];c=data["cases"][f"16_L3_{s}"]
        a.append(f"| {s} | {pm(o['split4'],o['split4_se'],3)} | {pm(o['split'],o['split_se'],3)} | {pm(o['far_pair'],o['far_pair_se'])} | {pm(*c['double'])} | {pm(*c['kinetic'])} |")
    add("\n".join(a))
    add("每对对称侧峰先取平均，再与 (π,π) 中心峰作差。正值意味着侧峰更强。复数电荷傅里叶系数的实部、虚部及其标准误保存在 analysis.json 中；表中幅值使用归一化 2/Lₓ。")
    extra=list(data["order_panels"])[-1]
    extra_path=BASE/data["order_panels"][extra]
    extra_e=frozen(extra_path/"final.npz")
    add(f"除上述三条 L3 轨迹外，图 4 同时展示对照态 {extra}，其 E/(Nt) 为 {pm(extra_e['e'],extra_e['se'])}。该对照取自 L1、三条独立 L2 轨迹与两条嵌套轨迹中的最低点估计。")
    add("![16×4 的实空间孔密度、动量空间自旋峰与长程配对关联](figures/04_competing_orders.png)")
    add("图 4 的孔密度虚线为 1/8。各自旋热图共享同一色标。配对图显示边缘到第 r 列的关联及 1 SE，未对符号或绝对值作对数变换。")
    add("### 零方差外推的可辨识度")
    a=["| 尺寸与系列 | L1、L2、L3 的 E/(Nt) | 对应方差/(N²t²) | 三点截距 | 整链 bootstrap 95% 区间 | 任取两点的截距范围 |","|---|---|---|---:|---|---|"]
    for key,label in (("8_seedA","8×4 独立 A"),("8_nested","8×4 逐级嵌入"),("16_seedA","16×4 独立 A"),("16_nested","16×4 逐级嵌入")):
        z=data["fits"][key]
        points=z["points"];a.append("| "+label+" | "+"、".join(f"{p['e']:.5f}" for p in points)+" | "+"、".join(f"{p['var']:.6f}" for p in points)+f" | {z['intercept']:.5f} | [{z['interval95'][0]:.5f}, {z['interval95'][1]:.5f}] | [{min(z['pair_intercepts']):.5f}, {max(z['pair_intercepts']):.5f}] |")
    add("\n".join(a))
    add("![8×4 与 16×4 三层变分波函数的零方差外推](figures/02_zero_variance.png)")
    add("图 2 中十字为零方差截距，横、纵误差均由冻结抽样估计。独立 A 系列让各级从自身初值出发；逐级嵌入系列保留同一第 420 代 L1 波函数，在完全相同的起点上开放新参数。L1 的快照因此可能不同。每条拟合线只使用本系列的三个点。")
    if all((R/"lanczos_step"/f"{x}.json").exists() for x in (8,16)):
        add("图 2 下排沿同一个嵌套 L3 父态构造一步 Lanczos 试态。令 $T=H-\\mu$，在偶数编号链选择实系数 α，再在奇数编号链测量父态、半步与整步的 $(1+\\alpha T)\\Psi$。各点的能量同时依赖低阶矩，整步的方差还依赖四阶矩。重抽样时保持三点配对，并重新选择 α。")
        a=["| 尺寸 | 验证集父态 E/(Nt) | 一步后 E/(Nt) | 父态 → 一步的方差/(N²t²) | 三点截距与 95% 区间 | 仅后两点的截距 95% 区间 |","|---|---:|---:|---|---|---|"]
        for x in (8,16):
            k=read_json(R/"lanczos_step"/f"{x}.json")["estimates"]
            p,q=k["points"][0],k["points"][-1]
            lo,hi=k["intercept_ci95"];lo2,hi2=k["pair_intercept_ci95"]
            a.append(f"| {x}×4 | {pm(p['energy'],p['energy_se'])} | {pm(q['energy'],q['energy_se'])} | {p['variance']:.6f} → {q['variance']:.6f} | {k['intercept']:.5f} [{lo:.5f}, {hi:.5f}] | [{lo2:.5f}, {hi2:.5f}] |")
        add("\n".join(a))
        add("一步投影扩展了原来的三级变分空间。这里单列投影结果，用于检查方差外推对所选路径的敏感性。相同的投影尚未施加到所有独立种子，因此它不能改变三级赛马的同阶排名。[矩估计与节点处理](results/lanczos_step/README.md)")
    return "\n\n".join(rows)


def update_report(data):
    path=BASE/"REPORT.md"
    text=path.read_text(encoding="utf8")
    first,last="<!-- TABLES BEGIN -->","<!-- TABLES END -->"
    start=text.index(first)+len(first)
    stop=text.index(last,start)
    path.write_text(text[:start]+"\n\n"+render(data)+"\n\n"+text[stop:],encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update",action="store_true",help="Replace generated tables in REPORT.md")
    opts=parser.parse_args()
    data=read_json(R/"analysis.json")
    if opts.update:
        update_report(data)
    else:
        print(render(data))
