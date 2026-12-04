# 开发进度

## 2026-11-30 架构规划，待审核

- 阅读 Proposal 和 13 页 Implementation Guide，核对两类扰动公式、阶段顺序、配对与统计口径。
- 已有 `environment.py`、`run_step1.py`、`output/step1/` 的 seed 0 CSV 和 PNG。另有 `midterm/` 课程材料、`park25f.pdf` 和 `output/pdf/` 实施讲义。当前目录未检测到 Git 仓库。
- 本轮新增 `AGENTS.md`、`docs/implementation_plan.md`、`docs/progress.md`。已有实验脚本和项目产物均保留，复跑结果写在临时目录。

### 实际检查

从项目根目录运行：

```sh
run_dir=$(mktemp -d /tmp/stats219-review.XXXXXX)
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$run_dir/mpl" conda run -n stats-219 python run_step1.py --seed 0 --output-dir "$run_dir/step1"
cmp output/step1/behavior_seed_0.csv "$run_dir/step1/behavior_seed_0.csv"
```

命令通过。三个状态各 1,000 行，动作均在 [-2,2]。在 a=-0.9 时，s₁、s₂ 显示回报 1.000000、0.500000。CSV 与已有结果逐字节一致。复跑直方图中三个状态均在预期中心附近出现两峰。此次检查覆盖现有阶段 A 的 seed 0 路径，阶段验收仍由用户确认。

### 阶段清单

- [x] 交付项目级规范、架构与验收计划
- [x] 用户指定采用截图中的目录架构，规划已更新
- [x] 迁移阶段 A 文件并自动验收
- [x] B 条件 BC flow 与 20 步 Euler 采样
- [x] C 两类扰动及固定候选 best-of-N
- [x] D 纯蒸馏与 Q 指导 actor
- [x] E1 单种子计时、三个试跑种子验证及冻结配置
- [x] E2 二十个独立正式种子、配对统计和出图
- [x] E3 预设补充实验

训练预算、试跑和正式种子清单、诊断口径、bootstrap 设置与补充强度留待试跑阶段记录和冻结。B 及之后的模型、训练和统计尚未实现或测试。下一步见本页最新记录。

## 2026-12-01 按截图调整架构

- 更新三份规划文档，采用根目录配置、`src/` 核心模块、`scripts/` 入口与按类型归档的 `outputs/`。
- 本轮只修改 Markdown。现有 A 脚本与历史产物仍在原位置。已检查目标树、接口表和产物路径一致，且 Markdown 本地链接可解析；本轮未运行实验。
- 下一步在用户授权后迁移 A 的环境、数据和绘图代码，以已有 seed 0 CSV 及逐状态直方图复验。阶段 A 验收后再进入 B。

## 无人值守实现

已审查现有阶段 A、提案、讲义和规划。当前目录无 Git 元数据。已有环境成功导入 Torch、NumPy 和 Matplotlib。新任务授权自动通过各阶段验证后推进。

### 阶段 A–D 与 pilot 实际验收

- A：环境与数据模块已迁移，旧入口保留。新入口重跑 seed 0，CSV 与历史文件逐字节一致。
- B：条件速度场、线性流匹配、20 步 Euler、冻结教师及权重保存已实现。三个 pilot 的最大模式质量差分别为 5.25、4.55、3.80 个百分点。
- C：两类解析扰动和固定候选已实现；测试覆盖零扰动、局部峰、有限差分、傅里叶单点矩和 argmax 平分。
- D：同一纯蒸馏模型、配对批次、独立优化器；Q 项单独反传测试通过。三个 pilot 的蒸馏模式质量差均不超过 2.30 个百分点。
- E1：5 项单元测试通过。Smoke seed 91 两次运行的 14 个 NPZ 数组文件逐项值一致，所有非计时指标一致。三个 pilot（101–103）已完成并出图。冻结 flow/蒸馏/指导步数 6000/2500/1200，其他训练规格沿用讲义起点；正式种子 1001–1020。代表性扰动设为 δ=0.60、σ=0.30，命中定义为距次优中心 ≤w，近零梯度阈值 1e-5，配对 bootstrap 10,000 次，分析种子 2026。

- 恢复测试通过。在独立 smoke 运行模拟缺失最后一条条件完成记录，续跑保留先前条件与计时，复算最后条件得到相同非计时指标；完整运行再次启动时被跳过。
- 测试增至 6 项并全过，新增冻结教师、配对训练、原始 actor 权重和候选前缀验证。归档审计已核验 pilot 的 3 个 seed 与 39 个条件。

### E2 正式主实验

- 已完成正式种子 1001–1020，260 份主条件归档全部通过重算审计。无正式种子排除。
- 已保存 20 个种子的逐种子结果、配对 bootstrap 区间、主图和诊断图。命令见 README。
- E3 正在执行。补充结果与主结果使用同一个正式种子清单，单独归档。

### E3 补充实验与交付

- 20 个种子均完成 α=0.3/3、N=128 和 ℓ=0.10 的补充检查，逐种子数据和配对区间已保存。280 份补充条件归档通过审计，正式与补充图分别有 18 和 19 组 PNG/PDF。
- 已交付根目录 README、Conda 配置、冻结的运行清单、模型权重、实验日志和基于实际数据的报告。
- 主实验与预定补充条件均执行完成。可选拟合 critic 扩展留待后续。优先人工核对局部高估排序阈值的解释、平滑误差种子间异质性，以及报告中的绝对回报与自身基线降幅。

## 2026-12-01 汇报资料包

- 以正式和补充运行的配置、已存汇总、完成记录与现有实验报告为输入，交付 [英文汇报说明](../Presentation_Materials/results_summary.md)、5 张原图的 PNG/PDF、分运行归档的数据和 本地归档 `Presentation_Materials.zip`。
- 正式和补充运行各有 20 个已完成种子，分别覆盖 260、280 个种子与扰动条件组合。核对了已复制的 20 个源文件、英文说明中的相对链接和两张数字表。ZIP 的 21 个文件通过完整性检查。
- 从项目根目录复验压缩包可用 `unzip -tq Presentation_Materials.zip`。原图可用 `cmp outputs/figures/formal/true_return.png Presentation_Materials/figures/true_return.png` 复验，其他图表和数据的源路径见英文说明。
- 主实验和预定补充实验均已完成。资料包保留了较弱扰动下的相反结果、平滑误差的种子差异、单个种子的 BC 模式质量偏差，以及未运行的拟合 critic 扩展。本轮未重跑实验。

## 汇报图精简

- 从正式汇总 CSV 重绘真实回报和 IFQL 候选损失图，生成 `Presentation_Materials/figures/*_slides.pdf` 和对应的 PNG。回报图只保留 FQL 和 IFQL，损失图保留覆盖损失和排序损失。左右面板采用同一置信区间画法。
- 使用 `conda run -n stats-219 python scripts/plot_presentation.py` 成功生成两份单页 PDF 和两份 2160 × 828 PNG。

## 实验设计流程图

- 根据 Proposal §3–5 与实施计划整理[主实验 Mermaid 流程图](../Presentation_Materials/experiment_flow.md)，核对了两种方法使用扰动评分的时点、共享评估输入和真实回报汇总口径。实验结果沿用正式运行归档。

## 汇报第 12 页

- 在 `Presentation_Materials/main.tex` 中用三栏 Experimental Design 替换交接页，保留现有 Beamer 主题。两类扰动公式与 `src/critic.py` 一致，曲线标注为示意，页底给出评估层级。
- `tectonic -C Presentation_Materials/main.tex` 编译通过。已从包含动画覆盖页的 PDF 第 17 页渲染并检查 Beamer 第 12 页。编译器仍报告原有标题页和备份页的警告。

- 第 13 页真实回报图增加四个正式均值标注（局部 δ=0.60，平滑 σ=0.30），保留逐点 95% bootstrap 区间。复跑 `MPLCONFIGDIR=/tmp/stats219-mpl conda run -n stats-219 python scripts/plot_presentation.py` 通过，并检查 PNG 的标注和引线。

## Final presentation 英文演讲稿

- [演讲稿](../Presentation_Materials/final_presentation_script.md)覆盖实验设计、真实回报、配对降幅、候选损失及讨论。正文 444 词，含指图和翻页约 3 分 40 秒，实际时长待口头彩排确认。
- 按 `Presentation_Materials/results/{formal,supplement}/intervals.csv` 核对基线、两类误差的代表值及候选数比较。本轮沿用已归档结果。

## 2026-12-03 GitHub 首次发布

- 发布范围包含现阶段代码、测试、实验规格、复现说明和汇报源文件。正式和补充运行保留配置、逐种子汇总、区间及报告引用的 8 张 PDF 图。汇报说明和绘图脚本共用正式归档路径。
- 本地原始数组、检查点、试跑、日志、重复图表和打包副本已加入忽略规则。README 的复跑命令将新结果写入 `outputs/reproduction/`。
- 用 `conda run -n stats-219 python -m unittest discover -s tests -v` 验证，6 项测试通过。用 `conda run -n stats-219 python -m scripts.check_results formal` 和对应的 `supplement` 命令审计现有归档，两组各 20 个种子，分别通过 260 和 280 个条件归档。
