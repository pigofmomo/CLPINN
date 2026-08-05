# 复现记录：Penwarden model-aware Meta-PINN

日期：2026-07-21

## 结论

已完成一个不依赖原作者代码、可独立运行的 Burgers 最小复现。实现表明这条路线可以作为后续 CL-PINN 对比方法：在完全相同的新任务适配预算下，中心参数 warm-start 和权重样条初始化均明显优于 Xavier，样条又稳定优于中心初始化。

这里的“Meta-PINN”特指 Penwarden 等在 JCP 2023 提出的 model-aware 权重初始化方法，而不是 Reptile/MAML。它的关键步骤是：

1. 在参数域中心训练一个充分收敛的 PINN；
2. 所有支持参数任务都从该中心 checkpoint 出发训练，保持隐藏单元/权重坐标对齐；
3. 对训练后扁平权重向量 `w(nu)` 逐坐标构造样条代理；
4. 在未见参数上用 `w_hat(nu)` 初始化，再使用与基线相同的 Adam/L-BFGS 预算适配。

论文与正式版本：

- https://arxiv.org/abs/2110.13361
- https://doi.org/10.1016/j.jcp.2023.111912

## 已验证内容

- Burgers 强形式残差 `u_t + u u_x - nu u_xx = 0`；
- 初值 `u(x,0)=-sin(pi x)` 和齐次 Dirichlet 边界；
- 论文 Burgers 网络结构：5 个隐藏层、每层宽度 5、tanh；
- 中心 checkpoint 对齐支持任务；
- 权重展平、恢复和自然三次样条；
- Xavier / center / spline 三种初始化的统一适配；
- Cole-Hopf 变换后的 Neumann 热方程谱展开参考解；
- relative L2、physics loss、适配时间、完整曲线与 checkpoint 导出；
- CPU smoke 和 RTX 5090 先导实验均已跑通。

## RTX 5090 先导结果

先导配置不是论文满预算：5 个支持参数（论文为 16），2048 个内部点（论文为 10000），中心训练 `1000 Adam + 100 L-BFGS`，支持任务 `500 + 50`，新任务统一 `200 + 50`。测试参数为 `nu={0.011, 0.023, 0.041}`，seed 为 2026。

| 初始化 | 平均初始 relative L2 | 平均适配后 relative L2 | 平均适配时间 |
| --- | ---: | ---: | ---: |
| Xavier/random | 0.9743 | 0.3292 | 6.09 s |
| center warm-start | 0.2736 | 0.2289 | 5.74 s |
| spline Meta-PINN | **0.2374** | **0.2053** | **5.67 s** |

逐参数最终 relative L2：

| nu | random | center | spline |
| ---: | ---: | ---: | ---: |
| 0.011 | 0.5308 | 0.2779 | **0.2249** |
| 0.023 | 0.2617 | 0.2372 | **0.2338** |
| 0.041 | 0.1951 | 0.1715 | **0.1574** |

离线中心与支持任务训练总时间约 74.0 s。样条相对 random 将平均最终误差降低约 37.6%，相对 center 再降低约 10.3%。三个测试点方向一致。

这些结果只能视为“方法趋势复现”，不能声称复现论文表格：预算、支持点数和采样点数均更小，绝对误差尚未充分收敛。正式比较前应使用 16 个支持点、10000 个残差点、至少 3 个 seed，并把离线训练总成本计入。

## 已核验的作者代码

截至本次核验：

- Penwarden JCP 2023：未找到论文作者公开的对应实验仓库，本项目按论文重新实现；
- Meta-PDE（MAML/LEAP）：作者仓库 https://github.com/sunnytqin/meta-pde ，JAX/FEniCS，README 称最短 Poisson+MAML 完整训练也约 5–6 小时，依赖较旧；
- GPT-PINN：https://github.com/skoohy/GPT-PINN ，直接提供 Burgers 和 Allen–Cahn，PyTorch 为主，是另一候选；
- P2INN：https://github.com/WooJin-Cho/Parameterized-Physics-informed-Neural-Networks ，有官方 PyTorch 代码和 checkpoint，但它是零样本参数条件化 PINN，不是 test-time adaptation 元学习；
- DATS：https://github.com/maryamTolou/DATS_ICLR2024 ，含 Burgers 等多个 PDE，但它是叠加在 HyperPINN/MAD 上的任务采样扩展。官方commit `af2b641b416e5899f40cc42493c8df0b9f9f1c61`已审计：Burgers目标网是7个Linear层（6个width-8 hidden layers），超网为`1-64-32-16-16-393`，不是早期独立筛选使用的双7×8结构。当前只新增了官方网络形状的共同协议适配；尚未实现DATS自适应采样，二者不得混称。

上述四个 GitHub 仓库在核验时都没有被 GitHub 识别出明确 LICENSE。它们可以作为论文复现参考，但若把原代码直接合入并再分发，应先向作者确认许可。当前目录是根据论文独立实现，不复制这些仓库代码。

## 接入 CL-PINN 时需要的最小接口

以后拿到 `cl_pinn/` 后，无需重写本方法，只需把以下四处换成现有 DeepXDE 实现：

1. `new_model()`：返回与 CL-PINN 单任务基线完全相同的网络；
2. `BurgersProblem.loss()`：调用现有 PDE/BC/IC loss；
3. `flatten_parameters()` / `load_flat_parameters()`：若 DeepXDE backend 是 PyTorch，可直接复用；
4. `relative_l2()`：改用 CL-PINN 已有参考解与统一测试网格。

公平比较时保留 random、nearest/center warm-start、Meta-PINN 三者相同的残差点、Adam/L-BFGS 步数、学习率、网络结构和测试参数划分。

## 2026-07-23 GPT-PINN / Reptile边界补记

官方GPT-PINN Burgers使用129个候选、9个完整4×20 basis，并给每个basis最多60,000步训练；
本地旧3-basis pilot只是机制验证。新的共同协议短预算适配固定9 basis×2,000 Adam steps，
其官方固定`lr=0.02`系数更新在100点中只有23点finite。复用同一checkpoint的最近两basis
零步插值mean L2为`0.05409`，Armijo稳定化mean L2为`0.03109`，但后者需要约
`1.34 s/参数`在线更新。这些结果都必须写成独立预算适配，不能称官方复现。

`reptile.py`仅实现plain first-order Reptile，不包含NRPINN论文的监督/无监督/半监督任务
方案；旧pilot不能标成完整NRPINN结果，也不再扩展。
