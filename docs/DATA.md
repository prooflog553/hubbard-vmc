# Data and reproduction / 数据与复现

## What is in this snapshot / 公开数据

- [Exact-diagonalization summary](../results/ed.json), including energies, residuals and displacement-averaged spin correlations, with separate checks for [boundary conditions](../results/ed_boundaries.json) and [exhaustive evaluation](../results/ed_exhaustive.json).
- [Finite-system statistics](../results/analysis.json), [statistical audit](../results/statistical_audit.json) and [endpoint verification summary](../results/verification.json).
- [Lanczos projection notes and summary](../results/lanczos_step/README.md), [initial-state diagnostics](../results/initial_seeds/README.md), and the four [research figures](../figures/).

The PDFs embed DejaVu Sans font subsets. The [third-party font notice](DejaVu-LICENSE.txt) applies to those subsets.

公开内容包括精确对角化、有限晶格统计、Lanczos 对照和初态诊断的整理结果。生产计算的原始抽样、优化轨迹、波函数参数数组、生产日志和试运行目录保存在私人档案中。

## Public tests and small-system benchmark / 公开版测试与小系统复算

From the repository root, create and activate a Python virtual environment and run:

```sh
python -m pip install -r requirements.txt
python -m unittest discover -v
python exact.py --output ed-reproduction
python engine.py --help
```

Compare the generated `ed-reproduction/ed.json` with [the archived summary](../results/ed.json). Elapsed time and floating-point residuals depend on the numerical environment.

## Training and replay / 训练与重放

`engine.py` and `campaign.py` start new runs. Work in a separate checkout for training so the tracked summaries stay intact. The [research report](../REPORT.md) describes the configurations, staged optimization and observed endpoint rankings. A fresh run needs its own samples and checkpoints. To reprocess or replay the previously reported production run, `postprocess.py`, `report_tables.py`, `verify.py` and `replay.py` require the original production arrays. The public test and ED commands above are self-contained.

生产阶段的参数设置见[报告](../REPORT.md)。公开版可以运行测试和精确对角化，也可以启动新训练。按原始轨迹重放或重新出图需要完整生产数组。
