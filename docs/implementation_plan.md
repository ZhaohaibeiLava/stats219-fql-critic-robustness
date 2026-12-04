# FQL 实施计划

依据 [Proposal §3–7](../Stats219_FQL_Critic_Robustness_Proposal.md) 和 [Implementation Guide](../output/pdf/Stats219_FQL_Implementation_Guide.pdf)。研究比较共享冻结 BC flow 与评分函数时，critic 误差对 FQL 式一步 actor 和 IFQL 式 best-of-N 的影响。一步动作执行后终止，以解析的真实回报 q* 统一评价。讲义的手算例和关卡用于验证实现。

## 目录和职责

目标结构如下。目录及模块在对应关卡获准后落地。

```text
project/
├── AGENTS.md
├── README.md
├── environment.yml
├── config.py
├── src/
│   ├── environment.py
│   ├── dataset.py
│   ├── critic.py
│   ├── bc_flow.py
│   ├── fql.py
│   ├── ifql.py
│   └── evaluation.py
├── scripts/
│   ├── plot_environment.py
│   ├── run_experiment.py
│   └── analyze_results.py
├── tests/
├── outputs/
│   ├── figures/
│   ├── results/
│   └── checkpoints/
└── docs/
    ├── implementation_plan.md
    └── progress.md
```

- `README.md` 记录项目与运行方式。`environment.yml` 记录复现实验所需的 Conda 依赖，日常使用已有 `stats-219` 环境。`config.py` 集中管理实验条件和训练参数。
- `src/environment.py` 维护状态、动作范围、模式中心和真实回报；`src/dataset.py` 依赖环境常量，负责离线行为样本；`src/critic.py` 复用 q* 与中心并构造可微扰动。
- `src/bc_flow.py` 负责条件 flow 训练及 Euler 采样；`src/fql.py` 调用其采样接口取得教师目标，通过评分 callable 训练一步 actor，执行时用单次前向推理。两个模型共享状态编码。
- `src/ifql.py` 调用 BC flow 缓存候选，按评分选出动作；`src/evaluation.py` 接收已构造的策略和配对输入，计算真实回报、oracle、机制诊断及纯统计量。候选分块处理保持组与候选顺序。
- `scripts/plot_environment.py` 负责阶段 A 样本检查与绘图；`scripts/run_experiment.py` 调度实验与落盘；`scripts/analyze_results.py` 读取结果表和快照，可独立于训练与权重运行。入口从根目录用 `conda run -n stats-219 python -m scripts.<module>` 调用。测试放在 `tests/`。
- 迁移阶段 A 时，把现有 `environment.py` 中的评分、状态与行为生成分别移入 `src/environment.py` 和 `src/dataset.py`，把 `run_step1.py` 的验证及绘图移入 `scripts/plot_environment.py`。如需保留旧命令，使用薄入口转发。迁移验收以现有 seed 0 CSV 逐字节比对和三状态图为依据。

## 接口与张量契约

下列签名描述调用边界，实际类型定义在引入相关模块时落地。阶段 A 迁移时保留已有函数签名。所有训练接口接收已校验的局部配置；训练所需随机输入由显式发生器或配对批次提供。

| 模块 | 核心接口与语义 |
|---|---|
| `src/dataset.py` | `generate_behavior_data(seed) -> (states, actions)` 返回平行 NumPy 向量。 |
| `src/environment.py` | `sample_state(rng) -> int` 等概率抽状态；`q_star(state, action) -> Tensor` 支持整数状态与浮点动作广播并保留动作梯度；`encode_states(ids, *, dtype) -> Tensor` 供两个网络共享。 |
| `src/bc_flow.py` | `VelocityField.forward(states, t, x) -> velocity`；`flow_matching_loss(flow, states, actions, z, t) -> scalar`；`train_flow(data, config, rngs) -> (flow, history)`；`sample_flow(flow, states, z, *, steps=20) -> actions` 从调用者提供的 z 生成固定输出。 |
| `src/critic.py` | `draw_fourier_coefficients(rng, *, length_scale, n_features) -> coefficients`；`make_critic(family, strength, config, coefficients=None) -> score`，其中 `score(states, actions) -> Tensor` 与 q* 的广播、dtype 和梯度契约一致。 |
| `src/fql.py` | `OneStepActor.forward(states, z) -> actions`；`distill_actor(flow, config, rngs) -> (actor, history)`；`train_guided_actor(initial_state, batches, score, config) -> (actor, history)`。共享批次给出 `(states, z, teacher_actions)`，按优化步对齐。 |
| `src/ifql.py` | `build_candidates(flow, z) -> (actions, true_values)`；`select_best(scores, true_values) -> (winner_indices, chosen_values, oracle_values)`。 |
| `src/evaluation.py` | `evaluate_actor(actor, states, z_first) -> (actions, true_values)`；`actor_diagnostics(states, teacher, a_zero, a_current, score, config) -> diagnostics`。 |
| `scripts/run_experiment.py` | `run_seed(config, seed, run_paths) -> seed_summary`，其中 run_paths 含结果、图片和权重目录。 |
| `src/evaluation.py`（统计） | `compute_paired_drops(seed_rows) -> paired_rows`；`bootstrap_seed_means(paired_rows, *, n_resamples, rng) -> intervals`。 |

- 状态索引 `int64`，`0/1/2` 对应论文/图中的 s₁/s₂/s₃；one-hot 顺序一致，最后一轴长度 3。行为表 `states/actions` 均为 `[3000]`，现有原始动作保留 NumPy `float64`。在训练边界统一转动作至 Torch `float32`。
- 模型批次 `states,t,x,z,a,v` 都用 `[B]`；进入线性层时为标量特征加最后一轴。flow 输入 `[B,5]`，actor 输入 `[B,4]`，网络的单输出轴回到 `[B]`。损失和单个评分明确区分标量与批轴。浮点输入、模型、one-hot 在同一 device 与 dtype。
- 评估数组轴为 `[state,group,candidate] = [3,2000,N]`，状态广播为 `[3,1,1]`；选中值、oracle 值、actor 单动作、位移和梯度为 `[3,2000]`，相应状态广播为 `[3,1]`。需要调用网络时对齐展开再恢复轴。索引为 `int64`，掩码用布尔型，傅里叶系数 u、v、ω 各为 `[3,64]`。运行内张量默认 CPU float32，统计归约用 float64，解析值及梯度测试可用 float64。动作范围为 `[-2,2]`；标准正态 z 和 Euler 中间位置允许越界。
- BC 训练从行为表取动作，独立抽时间和 z，令 `x_t = (1−t)z + t a`，回归速度 `a−z` 的 MSE。生成时从 z 积分 20 步并只裁剪最终动作。actor 输出 `2 tanh(raw)`。蒸馏与 Q 指导都使用相同 (s,z) 的教师；指导损失为 `mean(−q(s,a) + α(a−teacher)²)`。冻结教师并在无梯度模式下计算教师目标；固定 critic 参数，保留 q 对当前 actor 动作的梯度。
- 候选评分沿最后一轴取 argmax，平分取最早位置。真实回报由 q* 计算。两种扰动的零强度复用同一零扰动 Q 指导 actor，每个种子主实验共 13 个 Q 指导 actor 加 1 个纯蒸馏 actor。每个指导条件从同一纯蒸馏权重和新建的同配置优化器状态开始。

## 配置与配对

用 `config.py` 的小型 dataclass 区分训练设置与实验条件。已确定的量集中定义一次，环境常量留在 `src/environment.py`。运行入口选择阶段、种子及输出路径，通过快照保存完全解析后的参数。试跑可缩小烟雾检查规模，正式配置校验提案规格。

| 项目 | 已确定的规格 |
|---|---|
| 环境 | 三状态等概率，(g,b) 为 (-0.9,0.9)、(0.9,-0.9)、(-0.6,0.7)。q* 是基值 0.10 加振幅 0.90、宽度 0.20 的高峰与振幅 0.40、宽度 0.25 的次峰，两项均为 Gaussian。每状态 1000 条，40% / 56% 权重的截断正态分量（截断前 SD 0.20）与 4% 均匀背景。 |
| 局部高估 | q* 加以 b 为中心、宽度 w=0.06、峰高 δ 的 Gaussian；δ = 0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0。 |
| 平滑误差 | q* 加 σh；σ = 0, 0.05, 0.10, 0.20, 0.30, 0.45, 0.60。每状态 h 是 64 项 `u cos(ωa)+v sin(ωa)` 之和除以 √64；u、v 独立标准正态，ω 独立取方差 ℓ⁻² 的零均值正态，ℓ=0.20。保留该归一化，避免按曲线或动作网格重标定。 |
| 比较 | 主实验 α=1、N=32、每状态 2000 组，模式窗距中心 ≤0.30。正式 20 个独立种子；讲义安排 3 个独立试跑种子。 |
| 试跑起点 | 两个 64 单元 SiLU 隐藏层，Adam 学习率 0.001，batch size 128。 |

试跑冻结 flow、纯蒸馏、Q 指导各自训练步数和最终训练配置，记录试跑与正式种子 ID、留出评估设置、假峰命中范围及分母、近零梯度口径、bootstrap 重抽次数及种子、补充实验代表性强度。定量验收阈值若需添加，在查看正式结果前确认。

- 为每个根 seed 按固定编号派生独立子流，分别供行为数据、flow 初始化/批次、蒸馏初始化/批次、指导批次、傅里叶项与留出评估。可用 NumPy SeedSequence 的固定键及 Torch Generator；模型构造使用按子流设定的隔离 Torch 初始化。记录根 seed、子流编号和实际种子。Bootstrap 使用单独记录的分析 seed。分出试跑和正式根 seed，各条件运行顺序和绘图调用均不影响配对输入。
- 每个种子只生成一个行为数据集、训练一套 BC flow 和一个纯蒸馏起点。每状态一次抽取并保存傅里叶系数；两种方法、全部强度和全部训练步复用。同一指导批次序列为所有强度提供相同状态顺序和 z，可缓存教师动作。
- 为每个种子生成独立于训练的 `[3,2000,128]` 评估 z，主实验取前 32 个候选，N=128 补充复用完整序列。一步 actor、单样本 BC 和纯蒸馏均用组内第一个 z。固定 N 的 oracle 与评分条件无关。补充 α=0.3/3 各自训练零扰动与预定强度；比较 N=128 使用自身零扰动。ℓ 减半沿用 u、v 且令 ω 加倍，复跑相应比较及两类机制诊断。补充实验安排在主实验之后。

## 产物与统计

现有讲义与阶段 A 产物保留在 `output/pdf/` 和 `output/step1/`。新产物按类型写入 `outputs/`，通过统一的 `run_id` 关联。同一 run 对应一份配置快照和一种运行用途。以完成标记区分完整种子与中断结果，统计前验证种子和条件齐全且唯一。运行元数据记录命令、时间、CPU、依赖版本、代码版本或源文件快照；分别记录训练与推理耗时，并报告 N、Euler 步数。

| 路径 | 内容 |
|---|---|
| `outputs/results/<run_id>/config.json` | 实际参数、实验类型、种子清单与运行元数据 |
| `outputs/results/<run_id>/seed_<id>/` | 行为表、子流记录、误差系数、固定评估 z、候选动作及真值（数组可用 NPZ）、逐种子诊断与完成标记。指标表含 seed、方法、扰动族、强度、适用的 α/N/ℓ、分状态 J 和分阶段耗时。 |
| `outputs/results/<run_id>/summary/` | 逐种子 J/L/D、汇总与区间 |
| `outputs/figures/<run_id>/` | 主图、降幅差图和诊断图 |
| `outputs/checkpoints/<run_id>/seed_<id>/` | flow、纯蒸馏及按条件命名的指导 actor 权重（CPU state_dict） |

阶段 A 的新运行可分别写入 `outputs/results/step1/` 与 `outputs/figures/step1/`。

对每状态 2000 组真值先组均值，再三状态等权得到种子内 J。每种方法和适用配置用自身零扰动算 `L=J(0)−J(t)`，然后取 `D=L_best-of-N−L_FQL`。对完整种子标识有放回重抽，保留方法和条件配对，以 2.5% / 97.5% 分位数报告 95% 逐点区间，并交付逐种子结果。主图按 δ、σ 分两面板，共用真实回报轴；另一张图给 D 与区间。

诊断记录候选 oracle 减赢家真值、按预先定义口径统计假峰命中；使用固定 (s,z) 对齐教师动作、零扰动与受扰动 actor，记录位移、在零扰动动作处的真实/受扰动梯度、误差绝对值及近零口径下的方向一致性。留出共享 z 上给教师与纯蒸馏的配对 MSE、按状态两模式质量和直方图，并用于解释指导后的模式变化。

## 关卡与验收

| 关卡 | 交付与通过条件 |
|---|---|
| A 环境及数据 | 手算核验 s₁、s₂ 在 −0.9 的 q*；核对三状态各 1000 行、动作边界、截断抽样、两峰直方图及同 seed CSV 可重现。 |
| B BC flow | 小批核对输入、插值、目标速度和损失（讲义例 x=0.05、速度 −1.50、预测 −1.20 时误差 0.09）；验证 20 次速度调用和最终裁剪、固定输入复算；交付训练损失与三状态留出直方图和模式质量，确认学到两峰后冻结教师。 |
| C 扰动与候选 | 两族零强度等于 q*，核验假峰中心加分和误差斜率、傅里叶参数复算与动作梯度；手查评分、赢家、真值和 oracle 损失；验证平分规则、同序列前缀、零扰动逐组等于 oracle、真实回报随强度逐组单调不增（容许浮点误差）。 |
| D 一步 actor | 交蒸馏 MSE、模式质量和图；Q 项单独反传时，在有明显斜率的样本上 actor 参数出现非零梯度；核验教师不更新、独立优化器及配对初始化、批次、z；展示固定 (s,z) 四种动作对照，检查评估每组只用首 z。 |
| E1 全链路与配置冻结 | 先完成一个完整种子并记录训练与推理耗时，再用共三个独立试跑种子验证权重、表和图可追溯；核对 13 个指导条件、配对与候选 oracle 恒定，逐组排序损失增量等于 best-of-N 真值降幅。用手算表核验 J/L/D、状态等权与种子级配对 bootstrap。提交冻结配置待验收。 |
| E2 正式分析 | 冻结后运行 20 个独立正式种子，校验完整键与试跑隔离，核对逐种子数据可重算统计和两张结果图，并交付机制诊断。 |
| E3 补充分析 | 主实验验收后按预定强度复跑 α、N 和 ℓ 检查；验证自身零扰动、候选前缀与频率加倍复用，重新测量排序和梯度。拟合带噪奖励的共享 critic 属于 Proposal 可选延伸，另行授权。 |

每关提交命令、实际输出及未验证事项，等用户验收后推进。

## 运行记录与接口落地

本轮按用户授权自动执行逐关验收。Phase 1–6 与原 A–E 对应，主实验按种子串行。阶段 A 旧入口通过薄转发保留。实现以 `teacher_batches` 和 `train_actor` 共享纯蒸馏、Q 指导的优化循环。评分通过 `make_critic(..., frequency_scale=1)` 构造；补充检查传入频率倍率 2。评估与固定候选分别由 `src/evaluation.py`、`src/ifql.py` 负责。

归档使用 `outputs/results/<phase>/seed_<id>/complete.json` 作为种子级完成标记，配对数组使用 NPZ。续跑跳过已完成种子。新版运行入口也会复用完整的共享输入与权重，跳过中断种子内拥有完整标记的条件。统计脚本从完成清单、条件汇总及诊断归档读数据，生成逐种子和逐点区间 CSV。覆盖损失以每状态真实价值网格最大值（20,001 点）减同组候选 oracle 定义，排序损失为 oracle 减真实选择值，两项之和与真实最优值减选择值核对。
