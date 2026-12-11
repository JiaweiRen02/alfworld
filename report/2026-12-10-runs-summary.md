# ALFWorld 新增实验汇总（2026-12-04 至 2026-12-10）

截至 **2026-12-10 07:41 UTC**，本地 `runs/` 有 **27 组**自 12 月 4 日起启动且已有评测记录的在线实验。**21 组已完成，6 组已有部分结果**。另有 1 项基于 18 条成功轨迹的离线计划裁剪实验。

在 4B 的 unseen 六类任务流上，按任务类型重置时，普通 ASCENT 首次成功 **73/134**。Top-3 加失败重试首次成功 **88/134**，累计解决 **114/134**。为恢复另外 26 个任务，后者付出了 147 次重试、6,384 个环境步。关闭重试后，使用反思计划相对过滤计划在 seen 多成功 5 个，在 unseen 少成功 6 个。

## 统计口径

所有在线运行均用 Qwen3.5、seed 42、admissible 动作和每局最多 50 次尝试。首次成功率以已评测的原任务为分母。重试成功/次数以额外尝试为分母。累计解决按任务 ID 对首次与重试的成功取并集。步数取 `environment_calls`，只计策略实际调用环境的次数。格式错误可能消耗尝试而未产生环境步，计划验证回放、oracle 示范和训练开销另计。

同一 split 的六类实验已核对任务 ID 和顺序。seen 为 140 条，unseen 为 134 条，合并流为 274 条。合并流在每类内先 seen 后 unseen，只在换类时重置。同类 seen 会影响随后的 unseen。表中每行是一条在线适应流，结果来自单个随机种子。

## 12 月 4 日 · 9B 五级检索与确定性设置

Top-3 按任务类、场景、物体及目标的五级优先序，从成功桶抽至多 3 条蒸馏。每轮至多重试 3 个失败任务，每个任务最多重试 5 次。四组均跨任务类型保留模型与桶。det 强制使用确定性算法，nondet 放开此限制，两者保留相同 seed。

| 方法 | 任务流 | 首次成功 | 首次步数（均值） | 重试成功/次数 | 重试步数 | 累计解决 | 累计步数 |
|---|---|---:|---:|---:|---:|---:|---:|
| [9B Top-3 det](../runs/valid-seen-task-blocked-ascent-buckets-relevant5-retry5-det-seed42-20261204T022458Z/) | seen | 91/140（65.0%） | 3,891（27.79） | 23/176 | 8,232 | 114/140（81.4%） | 12,123 |
| [9B Top-3 nondet](../runs/valid-seen-task-blocked-ascent-buckets-relevant5-retry5-nondet-seed42-20261204T022458Z/) | seen | 94/140（67.1%） | 3,509（25.06） | 17/178 | 8,352 | 111/140（79.3%） | 11,861 |
| [9B Top-3 det](../runs/valid-unseen-task-blocked-ascent-buckets-relevant5-retry5-det-seed42-20261204T022458Z/) | unseen | 99/134（73.9%） | 3,495（26.08） | 16/130 | 6,079 | 115/134（85.8%） | 9,574 |
| [9B Top-3 nondet](../runs/valid-unseen-task-blocked-ascent-buckets-relevant5-retry5-nondet-seed42-20261204T022458Z/) | unseen | 89/134（66.4%） | 3,703（27.63） | 30/132 | 5,689 | 119/134（88.8%） | 9,392 |

开启确定性后，seen 首次成功少 3 个，累计多解决 3 个。unseen 首次多成功 10 个，累计少解决 4 个。两种口径给出的排序相反。

## 12 月 5–6 日 · 4B 普通 ASCENT 与 Top-3

**12 月 5 日，跨类保留状态。** 普通 ASCENT 在成功轨迹上更新。Top-3 以原成功记录（`success_record`）作为教师信息，并允许失败重试。

| 方法 | 任务流 | 首次成功 | 首次步数（均值） | 重试成功/次数 | 重试步数 | 累计解决 | 累计步数 |
|---|---|---:|---:|---:|---:|---:|---:|
| [ASCENT](../runs/valid-seen-task-blocked-ascent-qwen35-4b-det-seed42-20261205T023255Z/) | seen | 92/140（65.7%） | 3,455（24.68） | — | — | 92/140（65.7%） | 3,455 |
| [Top-3 success_record / retry5](../runs/valid-seen-task-blocked-ascent-buckets-relevant5-retry5-qwen35-4b-det-seed42-20261205T023255Z/) | seen | 90/140（64.3%） | 4,074（29.10） | 30/168 | 7,679 | 120/140（85.7%） | 11,753 |
| [ASCENT](../runs/valid-unseen-task-blocked-ascent-qwen35-4b-det-seed42-20261205T023255Z/) | unseen | 75/134（56.0%） | 3,809（28.43） | — | — | 75/134（56.0%） | 3,809 |
| [Top-3 success_record / retry5](../runs/valid-unseen-task-blocked-ascent-buckets-relevant5-retry5-qwen35-4b-det-seed42-20261205T023255Z/) | unseen | 83/134（61.9%） | 4,092（30.54） | 31/176 | 8,047 | 114/134（85.1%） | 12,139 |

**12 月 6 日，换类重置。** 进入下一任务类时恢复初始 LoRA、优化器和随机状态，清空经验桶。合并流中 Top-3 首次成功的 177 条分为 seen 82/140、unseen 95/134。普通 ASCENT 的 168 条分为 74/140、94/134。

| 方法 | 任务流 | 首次成功 | 首次步数（均值） | 重试成功/次数 | 重试步数 | 累计解决 | 累计步数 |
|---|---|---:|---:|---:|---:|---:|---:|
| [ASCENT](../runs/valid-seen-family-reset-ascent-qwen35-4b-det-seed42-20261206T025042Z/) | seen | 82/140（58.6%） | 4,094（29.24） | — | — | 82/140（58.6%） | 4,094 |
| [Top-3 success_record / retry5](../runs/valid-seen-family-reset-ascent-buckets-relevant5-retry5-qwen35-4b-det-seed42-20261206T025042Z/) | seen | 77/140（55.0%） | 4,550（32.50） | 33/178 | 8,011 | 110/140（78.6%） | 12,561 |
| [ASCENT](../runs/valid-unseen-family-reset-ascent-qwen35-4b-det-seed42-20261206T025042Z/) | unseen | 73/134（54.5%） | 4,137（30.87） | — | — | 73/134（54.5%） | 4,137 |
| [Top-3 success_record / retry5](../runs/valid-unseen-family-reset-ascent-buckets-relevant5-retry5-qwen35-4b-det-seed42-20261206T025042Z/) | unseen | 88/134（65.7%） | 3,986（29.75） | 26/147 | 6,384 | 114/134（85.1%） | 10,370 |
| [ASCENT](../runs/valid-seen-unseen-family-reset-ascent-qwen35-4b-det-seed42-20261206T025042Z/) | 合并 | 168/274（61.3%） | 7,977（29.11） | — | — | 168/274（61.3%） | 7,977 |
| [Top-3 success_record / retry5](../runs/valid-seen-unseen-family-reset-ascent-buckets-relevant5-retry5-qwen35-4b-det-seed42-20261206T025042Z/) | 合并 | 177/274（64.6%） | 7,435（27.14） | 57/297 | 13,188 | 234/274（85.4%） | 20,623 |

单独运行的 seen 上，换类重置后普通 ASCENT 首次成功由 92 降到 82，Top-3 由 90 降到 77。unseen 上 Top-3 的首次成功由 83 升到 88，两种设置累计都解决 114 条。

## 12 月 7–8 日 · 4B 教师轨迹消融

五组均换类重置、使用 Top-3、关闭失败重试。`success_record` 提供原始成功记录。`filtered_plan` 提供过滤无效及无效果步骤后的动作。`reflected_plan` 让关闭 LoRA 的基座模型从过滤轨迹中选步，候选缩短且在同一任务回放验证成功时采用，否则回退到过滤计划。

| 方法 | 任务流 | 首次成功 | 首次步数（均值） |
|---|---|---:|---:|
| [Top-3 success_record / retry0](../runs/valid-seen-family-reset-ascent-buckets-relevant5-retry0-qwen35-4b-det-seed42-20261207T031746Z/) | seen | 73/140（52.1%） | 4,485（32.04） |
| [Top-3 filtered_plan / retry0](../runs/valid-seen-top3-filtered_plan-4b-seed42-20261208T033535Z/) | seen | 76/140（54.3%） | 4,184（29.89） |
| [Top-3 reflected_plan / retry0](../runs/valid-seen-top3-reflected_plan-4b-seed42-20261208T033535Z/) | seen | 81/140（57.9%） | 4,111（29.36） |
| [Top-3 filtered_plan / retry0](../runs/valid-unseen-top3-filtered_plan-4b-seed42-20261208T034534Z/) | unseen | 91/134（67.9%） | 3,622（27.03） |
| [Top-3 reflected_plan / retry0](../runs/valid-unseen-top3-reflected_plan-4b-seed42-20261208T034534Z/) | unseen | 85/134（63.4%） | 3,486（26.01） |

seen 上首次成功依次为 73、76、81。unseen 上过滤计划 91 条、反思计划 85 条，本期缺少同条件的 unseen 原始记录对照。查看各次更新中首次生成的计划（`cache_hit=false`），seen 有 36/81 条通过缩短验证，教师计划合计减少 311 个动作，计划准备共耗时 170.6 秒。unseen 为 42/85 条、减少 240 个动作，准备耗时 217.5 秒。上述缩短量衡量教师输入，策略实际步数见表。[seen 计划核对记录](../runs/valid-seen-top3-plan-comparison-20261208T033535Z.json)

按任务类看，seen 中反思计划比过滤计划在 Light 多成功 2 条、Cool 多 4 条、Pick2 少 1 条。Heat 两者均为 0/16。unseen 中最大差距出现在 Cool，过滤计划为 18/21，反思计划为 14/21。

## 12 月 7 日 · 9B 单类 ICL-2 与 oracle 示范

Light 和 Pick2 分别独立运行，每类先给 2 条带推理的 oracle 示范，随后保留前两局 ReAct 历史。示范各占 6 步和 17 步，从表中分母与步数剔除。

| 方法 | 任务流 | 首次成功 | 首次步数（均值） |
|---|---|---:|---:|
| [Light ICL-2](../runs/light-icl2-react-oracle-warm2-seed42/) | 合并 | 28/29（96.6%） | 337（11.62） |
| [Pick2 ICL-2](../runs/pick2-icl2-react-oracle-warm2-seed42/) | 合并 | 37/39（94.9%） | 709（18.18） |

Light 的已评测后缀中，seen 为 10/11、unseen 为 18/18。Pick2 分别为 20/22、17/17。两组覆盖单一任务类，并使用示范前缀，与六类流的总成功率有不同的评测范围。

## 12 月 8 日 · 18 条成功轨迹的离线计划裁剪

从 12 月 7 日 seen 的 4B Top-3 / retry0 成功记录中，每类抽 3 条，在原任务上重放。原轨迹、过滤轨迹和 oracle 均成功 18/18，总步数分别为 290、276 和 104。直接生成动作文本时，4B 回放成功 5/18，9B 为 10/18。下表比较四种要求模型输出步骤编号的提示。每格依次给出**回放成功数 / 更短且每步均有效的成功数 / 采用合格缩短计划后的总步数**。未通过验证的样本或长度未缩短的样本回退到过滤轨迹。[回放明细](../runs/reflection-plan-pilot-seen18/) · [提示对照数据](../runs/reflection-plan-pilot-seen18/pruning-prompt-summary.json)

| 编号选择提示 | 4B（条 / 条 / 步） | 9B（条 / 条 / 步） |
|---|---:|---:|
| 直接选编号 | 12 / 5 / 228 | 13 / 6 / 231 |
| 明确要求裁剪 | 15 / 2 / 270 | 10 / 7 / 224 |
| Few-shot 示例 | 12 / 7 / 224 | 13 / 8 / 215 |
| 过滤后连续编号的 few-shot | 13 / 11 / 180 | 15 / 11 / 185 |

连续编号版本在两种模型上均得到 11/18 条合格的缩短计划。这里的 18 条全部取自已成功轨迹，回放结果衡量计划压缩能力。

## 12 月 9–10 日 · 六组未完成评测的已提交进度

截至上方快照时间，每行取本地 `commit.json.completed`，去除恢复后重跑的未提交轨迹。“进度”按已访问/计划任务数，首次与累计比例的分母均为已访问任务。12 月 9 日四组均为 4B、跨类保留状态、反思计划、retry5。DMPO 组用重试成功与该任务最近一次失败组成偏好对，在有恢复的轮次上增加一次更新。12 月 10 日新增两条 4B unseen 对照，DC-Cumulative 累积更新文字备忘，Memoryless 逐局独立。

| 方法 | 任务流 | 进度 | 首次成功 | 首次步数（均值） | 重试成功/次数 | 重试步数 | 累计解决 | 累计步数 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [Top-3 reflected_plan / retry5](../runs/valid-seen-top3-reflected-replay-stream-retry5-4b-seed42-20261209T020410Z/) | seen | 100/140 | 61/100（61.0%） | 2,543（25.43） | 20/122 | 5,219 | 81/100（81.0%） | 7,762 |
| [Top-3 reflected_plan / retry5 + DMPO](../runs/valid-seen-top3-reflected-replay-dmpo-stream-retry5-4b-seed42-20261209T025231Z/) | seen | 90/140 | 62/90（68.9%） | 1,649（18.32） | 15/84 | 3,269 | 77/90（85.6%） | 4,918 |
| [Top-3 reflected_plan / retry5](../runs/valid-unseen-top3-reflected-replay-stream-retry5-4b-seed42-20261209T020410Z/) | unseen | 110/134 | 67/110（60.9%） | 2,869（26.08） | 22/155 | 6,621 | 89/110（80.9%） | 9,490 |
| [Top-3 reflected_plan / retry5 + DMPO](../runs/valid-unseen-top3-reflected-replay-dmpo-stream-retry5-4b-seed42-20261209T025231Z/) | unseen | 130/134 | 69/130（53.1%） | 1,617（12.44） | 34/218 | 3,089 | 103/130（79.2%） | 4,706 |
| [dc-cumulative](../runs/valid-unseen-task-blocked-dc-cumulative-qwen35-4b-det-seed42-20261210T022315Z/) | unseen | 29/134 | 25/29（86.2%） | 664（22.90） | — | — | 25/29（86.2%） | 664 |
| [memoryless](../runs/valid-unseen-task-blocked-memoryless-qwen35-4b-det-seed42-20261210T024820Z/) | unseen | 95/134 | 41/95（43.2%） | 3,216（33.85） | — | — | 41/95（43.2%） | 3,216 |

在完全对齐的前缀上，seen 前 90 条的无 DMPO / 有 DMPO 首次成功分别为 **57 / 62**。unseen 前 110 条为 **67 / 57**。unseen 前 110 条中，DMPO 有 1,789 次格式错误，无 DMPO 有 71 次，解释较低环境步数时要考虑未执行的动作。DC-Cumulative 和 Memoryless 在相同 unseen 前 29 条上均为 **25/29**，首次步数分别为 664 和 548。

DC-Cumulative 曾因 GPU 显存耗尽中断，阶段结果取恢复后同步到本地的记录。Memoryless 也使用本地镜像。12 月 9 日两次 retry0 预检均在配置校验时退出，实际评测使用 retry5。12 月 10 日新增的“本轮失败任务推迟到下一位置再重试”规则用于新启动的桶实验，上表四组沿用先前协议。[DC 恢复日志](../runs/launches/valid-unseen-task-blocked-dc-cumulative-qwen35-4b-det-seed42-20261210T022315Z/recovery-n4-1/stdout.log) · [retry5 启动记录](../runs/launches/top3-reflected-stream-seed42-20261209T020410Z/)

## 上期两组未完成实验的最终结果

这两组 9B 旧版检索运行于 12 月 2 日启动，12 月 3 日当天完成。上期报告分别记到 seen 60/140、unseen 70/134，以下补上最终分母，这两组归入上期。[12 月 3 日报告](2026-12-03-runs-summary.md)

| 方法 | 任务流 | 首次成功 | 首次步数（均值） | 重试成功/次数 | 重试步数 | 累计解决 | 累计步数 |
|---|---|---:|---:|---:|---:|---:|---:|
| [Top-3 success_record / retry5](../runs/valid-seen-task-blocked-ascent-buckets-relevant-retry5-seed42-20261202T084337Z/) | seen | 84/140（60.0%） | 3,954（28.24） | 30/199 | 8,992 | 114/140（81.4%） | 12,946 |
| [Top-3 success_record / retry5](../runs/valid-unseen-task-blocked-ascent-buckets-relevant-retry5-seed42-20261202T084337Z/) | unseen | 90/134（67.2%） | 3,560（26.57） | 28/129 | 5,476 | 118/134（88.1%） | 9,036 |

## 数据复核

表中方法名链接到本机运行目录。完整运行逐条比对了 `manifest.json` 的 ID 与顺序、`commit.json` 和 `episodes.csv` 的成功标记及步数，再与 `summary.json` 核对总成功率和各类成功数。桶实验还核对了 `retests.json`、首次及重试步数和去重后的累计解决率。阶段结果仅使用快照时已提交的记录。

## 12 月 10 日快照后补跑 · unseen 教师输入对照

`n4-1` 补齐了 Qwen3.5-4B 的 `success_record` 对照。三组均在同一 seed 42 的 134 条 valid_unseen 任务上按相同顺序执行，按任务类重置，使用 Top-3 成功轨迹蒸馏，重试次数均为零。以下步数仅统计策略与环境交互。[补跑校验记录](../runs/launches/valid-unseen-top3-success_record-4b-seed42-20261210T084011Z/verified.json)

| 教师输入 | 首次成功 | 环境总步数 | 每任务平均步数 | Heat | Cool |
|---|---:|---:|---:|---:|---:|
| [success_record](../runs/valid-unseen-top3-success_record-4b-seed42-20261210T084011Z/summary.json) | 85/134（63.4%） | 4,108 | 30.66 | 15/23 | 10/21 |
| [filtered_plan](../runs/valid-unseen-top3-filtered_plan-4b-seed42-20261208T034534Z/summary.json) | 91/134（67.9%） | 3,622 | 27.03 | 9/23 | 18/21 |
| [reflected_plan](../runs/valid-unseen-top3-reflected_plan-4b-seed42-20261208T034534Z/summary.json) | 85/134（63.4%） | 3,486 | 26.01 | 8/23 | 14/21 |

相对 `success_record`，`filtered_plan` 净增 6 个成功任务（4.5 个百分点），少用 486 个环境步。逐任务配对后，21 条只有过滤计划成功，15 条只有原始成功记录成功。任务类的差异集中在 Cool（过滤计划多 8 条）和 Heat（少 6 条）。`reflected_plan` 与原始成功记录总成功数相同，各有 19 条仅本组成功。
