# 原论文忠实度核验入口

本目录只验证外部方法在其原论文任务、结构和指标上能否发挥应有能力。它与
`../parametric_fairness/` 的本文四 PDE 共同协议分开，不能混用结果名称。

## P2INN

`evaluate_p2inn_official_checkpoint.py` 只读加载
`../../official_sources/P2INN_ICML2024/` 的作者 checkpoint，调用官方 `systems.py`
重建 CDR 测试真值和划分，输出论文 Table 10 对照。

## HyperPINN

`burgers_reference.py` 在 `../../data/paper_fidelity/hyperpinn_burgers/` 生成稳定的
低黏度 Burgers 真值。`run_hyperpinn_paper_burgers.py` 使用论文报告的网络规模：

- target PINN：6 个 width-8 隐层，393 参数；
- hypernetwork：`1→32→32→32→16→393`，9385 参数；
- small PINN：401 参数；
- large PINN：9665 参数；
- 黏度区间：`ν∈[0.001,0.1]`；
- 初值/边界数据：50 个初值点和 50 个边界点。

论文没有公开 optimizer steps 和 collocation 数量，因此这些字段必须随结果显式保存；
当前实现称“论文结构独立复现”，不称官方代码复现。

`benchmark_hyperpinn_inference.py` 同时测函数式切片路径和“生成一次后物化成普通 target
网络”的论文原生路径，并校验两者预测完全一致。正式延迟结论使用物化 target；动态路径
只作为 Python 开销诊断。

## Penwarden Meta-PINN

Meta-PINN 继续使用 `../metapinn_reproduction/run_burgers.py`。参数
`--paper-fidelity` 固定论文 Burgers 的 16 个 Latin-hypercube support、32 个均匀测试
参数、`5×5` PINN、100 个 BC/IC 点和 10,000 个 collocation 点。中心/support 训练预算
及 L-BFGS 最大迭代数仍需随配置报告，因为论文未给出所有离线训练细节。该入口强制读取
`../../data/paper_fidelity/metapinn_burgers_256x100/` 的谱方法稳定真值，并按原文
`256×100` 网格评估；旧 Cole--Hopf 评估器不再用于这批低黏度论文门禁。早期已完成但
使用 `161×81` 日志网格的 checkpoint 可由 `evaluate_metapinn_paper_grid.py` 只读复评，
不需要重训。论文口径还固定每任务一套 LHS collocation，中心模型只作 support 权重
对齐，不进入 16 点 spline 数据。

`validate_fidelity_results.py` 对 P2INN、HyperPINN、Meta-PINN 的正式产物做路径边界、
实体数、唯一性、有限值、参数量、配置、验证/测试隔离和方法排序检查，结果写到
`../../results/new_runs/paper_fidelity/validation_report.json`。

所有输出写到 `../../results/new_runs/paper_fidelity/`；不得修改项目根目录的
`cl_pinn/`、`data/` 或 `results/`。
