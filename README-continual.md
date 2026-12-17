# ALFWorld streaming continual learning

本框架比较跨 episode 更新 **context** 与更新 **LoRA 参数**。默认数据来自 `valid_seen`，
也支持 `valid_unseen` 和合并 seen/unseen 的 `valid_heat_place` 子集，
结果是在线适应（streaming adaptation）结果，不是冻结模型的标准验证成绩。
初始实验使用本地 `/data/jiawei/models/Qwen3.5-9B`，仅运行 ALFWorld 文本环境。

HF 后端在模型加载前固定 Python、NumPy、PyTorch 随机种子，并启用
`torch.use_deterministic_algorithms(True, warn_only=False)`，设置
`CUBLAS_WORKSPACE_CONFIG=:4096:8`、`cudnn.benchmark=False` 和
`cudnn.deterministic=True`。除 Online GRPO 使用随机采样外，推理使用 `do_sample=False`。遇到 PyTorch 已知的
无确定性实现的算子会报错；这些设置可能降低速度，且不保证跨硬件、软件版本、
GPU 分片方式或第三方自定义 kernel 的逐位复现。旧进程需要重新启动才会生效；
比较重复实验应从同一初始模型开始，而不是从旧实验的中间 checkpoint 开始。

所有方法推理时都先包含当前局全部历史。使用 `truncate_oldest` 时，超预算先删除历史局或
辅助上下文；当前局仍超预算，再删除当前局最早的交互。截断数量记录在 `input_truncation` 中。
显式设置 `context_overflow: error` 仍保持报错。success-only-sft 的旧窗口实验不能直接续跑。

## 安装和最小运行

在仓库根目录，使用 Python 3.11+：

```bash
uv sync --locked --extra continual
uv run --locked --extra continual alfworld-download --text-only
uv run --locked --extra continual python -m alfworld.continual \
  --config configs/continual.yaml \
  --method memoryless --stream-order shuffled --action-mode admissible \
  --device cuda:0 --output-dir runs/memoryless-shuffled-admissible
```

默认 BF16，不量化；选择有足够显存的 GPU。加载前要求至少 24 GiB 空闲显存，
这只是最低检查，不代表长上下文或训练的显存保证；完整实验建议使用空闲 H100 80GB。
默认超长输入按下文规则删除最旧历史并记录截断；显存不足、模型加载不完整时直接报错，不静默量化。

推理方法及 `ascent`/`ascent-icl`/`tt-opsd`/`sdpo` 支持跨 GPU 按连续 decoder 层分配（不是张量并行，也不保证加速）。例如
`--devices cuda:0 cuda:1 --gpu-memory-gib 32 24`，或在 `model.devices` 和
`model.gpu_memory_gib` 中填写对应列表。设备编号相对于 `CUDA_VISIBLE_DEVICES`；
模型的输入设备须为列表第一项。每卡实际分配上限取配置值与当时空闲显存减 3 GiB 的较小值。
不进行 CPU offload 或量化，当前不支持用此模式训练 NTP。
模型层拆分可减少每卡权重和缓存，但单层长输入的临时张量仍可能导致 OOM，
因此不能仅凭卡数保证目标上下文长度可运行。

推理、ASCENT、TT-OPSD 和 SDPO 恢复时允许更改上述 GPU 布局，任务、窗口、解码和训练配置仍必须一致。
每次启动的 `invocation.json` 和 `placement.json` 记录有效配置和实际层分布；
旧的单卡 checkpoint 仍可恢复，多卡运行也保存各设备 RNG 状态。

`continual` extra 独立于 `full/vis`，不需要 AI2-THOR、视觉检测器或训练 BUTLER。
基础 `uv sync --locked` 仍然只安装原来的文本环境依赖。
Linux x86_64、Python 3.11+ 的 Torch/TorchVision 使用官方 CUDA 12.8 wheel 源，
以兼容本机 570 系列驱动；直接使用 PyPI 的 CUDA 13.x wheel 会导致 CUDA 初始化失败。
该源仅用于这两个包，其他依赖继续使用 PyPI，具体版本由 `uv.lock` 固定。
安装后可运行 `uv run --locked --extra continual python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"`
检查，最后一项应为 `True`。运行前还须准备 `model.path` 指定的本地模型权重，
并选择空闲显存满足要求的 GPU；安装依赖不会自动下载模型。
底层 Qwen3.5 线性注意力在没有可选优化 kernel 时使用正确但较慢的 PyTorch 实现。
当前实现优先验证实验语义，没有自动安装 `flash-linear-attention` 或 `causal-conv1d`。

## Heat&place 专用子集（seen + unseen）

`valid_heat_place` 合并 `valid_seen` 的 **16** 个和 `valid_unseen` 的 **23** 个
`pick_heat_then_place_in_recep` 游戏，共 **39** 个。它是逻辑合并，直接加载原始游戏，
无需复制数据或创建软链接；沿用 solvable、非 Sliced/非 movable 等原有筛选规则。
每个 episode ID 带来源 split 前缀，manifest 的 `source_split` 保留 seen/unseen 来源。
先合并再按 seed 打乱，跨来源持续保留历史、cheatsheet 或 LoRA。

统一配置为 `configs/continual-heat-place.yaml`，固定清单为
`configs/manifests/valid_heat_place.seed42.json`。清单包含相对数据路径和 SHA-256，
三种方法使用同样的 39 个任务和 seed=42 顺序。仓库根目录下运行：

```bash
for method in icl dc-cumulative ascent; do
  .venv/bin/python -m alfworld.continual \
    --config configs/continual-heat-place.yaml \
    --method "$method" --device cuda:0 \
    --output-dir "runs/heat-place-${method}-seed42"
done
```

`--data-dir` 或 `ALFWORLD_DATA` 可指定包含 `json_2.1.1/` 的数据目录。
默认每种方法都从基座重新开始；运行中断后用相同命令加 `--resume`。
扩展的 **heat&place 200** 使用 `configs/continual-heat-place-200.yaml`，清单为
`configs/manifests/heat_place_200.seed42.json`：保留原 39 个任务，从训练集补入 161 个，
全部仍为 heat&place。采样优先补足当前任务数最少的房间，再优先不同的房间/物体/目标组合，
最后兼顾物体和放置目标的数量；seed=42 固定打破平局并打乱最终顺序。
最终覆盖 28 个房间：原 valid_unseen 的 FloorPlan10 保留 23 个，FloorPlan4 只有 5 个
可用训练任务，其余 26 个房间各 6–7 个。原 39-task 配置保持不变。
此清单混合训练与验证数据，用于 streaming adaptation，不能作为纯 held-out 验证集成绩。
清单的 `sampling` 字段记录房间、物体和放置目标分布；可在仓库根目录重建：

```bash
python scripts/sample_heat_place.py
python -m alfworld.continual --config configs/continual-heat-place-200.yaml \
  --method icl --output-dir runs/heat-place-200-icl
```

200-task 流还提供以下单次实验配置（沿用 seed=42、50 步上限和相同 manifest）：

- `configs/continual-heat-place-200-dc-cumulative.yaml`：DC，无参数更新。
- `configs/continual-heat-place-200-success-only-sft.yaml`：`sft.updates_per_batch: 4`，每个有效 batch（2×4 个样本，末批可不足）连续更新四次。
- `configs/continual-heat-place-200-negative-ul.yaml`：`training.negative_ul_steps: 4`，每次可训练负反馈更新四次，每步重新计算候选分数。
- `configs/continual-heat-place-200-projected-kl.yaml`：`projected_kl.optimizer_steps: 4`，每次可训练负反馈更新四次，四步共享更新前的投影目标。

前两个新增训练步数字段默认均为 1，以保留已有实验行为；它们与 whole-trajectory `sft.optimizer_steps` 独立。
所有 HF 方法共用严格确定性初始化，实际开关值记录在每次运行的 `traces/<timestamp>/determinism.json`。

要换 seed/order，可将配置的 `stream.manifest` 设为 `null` 自动生成新顺序，
或在其他现有配置上添加 `--split valid_heat_place --seed <seed>`。
该别名要求 seen/unseen 两个来源均存在，不会在缺失一个来源时静默运行缩小的数据集。

只检查数据、环境和流程而不加载模型，可在单种方法命令后添加
`--backend mock --max-steps 1`，并使用独立输出目录。Mock 不验证真实模型训练或效果。

**失败轨迹研究的当前边界：** ICL 保留失败局历史，DC 的 curator 也接收失败局及其结果；
当前 Ascent 遇到失败局会记录 `skip_reason: unsuccessful_episode`，只有成功局才更新参数。
因此三者可以直接运行在此子集上，但当前 Ascent 是成功轨迹学习对照，
若要让它从失败轨迹更新参数，仍需单独定义并实现新的学习目标。
合并后的成绩是混合 seen/unseen 的在线适应结果，不是标准 unseen 泛化成绩。

## 方法和交互协议

| 方法 | 每步输入 | 局后更新 |
| --- | --- | --- |
| `memoryless` | 当前局完整历史 | 无 |
| `icl` | 最近 K−1 局 + 当前局完整历史 | 保存本局；淘汰最旧历史 |
| `dc-cumulative` | 累计 cheatsheet + 当前局完整历史 | 额外调用一次同一模型，更新完整 cheatsheet |
| `history-ntp` | 当前局完整历史 | 用本局完整文本执行一轮 LoRA NTP |
| `history-ntp-assistant` | 当前局完整历史 | 所有 episode，仅训练 assistant reasoning/action |
| `history-ntp-assistant-success` | 当前局完整历史 | 仅成功 episode，训练 assistant reasoning/action |
| `ascent` | 当前局完整历史 | 仅成功 episode，冻结基座 teacher 提供 hindsight 分布，更新 LoRA |
| `ascent-icl` | 最近 K−1 局 + 当前局完整历史 | 仅成功 episode 执行 ASCENT 更新；成功和失败局都保留到上下文窗口 |
| `tt-opsd` | 当前局完整历史 | 仅成功 episode，teacher 逐轮接收任务、该轮回复及返回观察，更新 LoRA |
| `new-sft` | 当前局完整历史 | 只对成功局做整轨迹 SFT，屏蔽无效回复 |
| `sdpo` | 当前局完整历史 | 每题 greedy 一次，成功用本局解答，失败用逐轮反馈，当前策略自蒸馏 |
| `online-grpo` | 每条 rollout 的局内历史 | 每题默认采样 4 次，按终局成功信号做组内相对策略优化 |
| `sft` | 当前局完整历史 | 成功和失败局均以整条轨迹训练，屏蔽无效回复，默认更新 LoRA 两次 |

`window_episodes` 默认 4，**包含当前局**；K=1 的 ICL 与 memoryless 输入一致。

`icl` 和 `ascent-icl` 可设置 `icl_success_only: true`（命令行 `--icl-success-only`）。
开启后，历史窗口只保存最近 K−1 个包含有效交互的成功 episode；失败局不占窗口。
有效交互沿用 ASCENT 标准：格式正确、动作已执行，且属于执行前的 admissible commands。
无效动作的 reasoning/action 及对应反馈一起移除，保留初始任务观察、有效动作及反馈和终局信息。
当前局仍使用完整交互历史，原始 episode 日志和参数更新逻辑不变。
默认 `false` 保持保存所有轨迹的行为；`--no-icl-success-only` 可覆盖 YAML 中的开启设置。
`icl` 和 `ascent-icl` 也可设置 `icl_nothing_happen_only: true`（命令行 `--icl-nothing-happen-only`），
与 `icl_success_only` 互斥。历史只保留实际执行且返回 `Nothing happens.` 的 reasoning/action 和对应反馈，
不要求 episode 成功，也不要求动作属于 admissible commands；匹配忽略大小写、首尾空白和末尾句点。
保留初始任务观察和终局信息；没有匹配交互的 episode 不占窗口，最多保留最近 K−1 个非空 episode。
当前 episode 的交互仍完整保留，原始日志和参数更新逻辑不变。
默认 `false`；`--no-icl-nothing-happen-only` 可覆盖 YAML 中的开启设置。
每个方法在独立输出目录从同一初始模型开始。默认 `memory_scope: stream`，
切换任务类型时不清除历史或参数。

使用 `--stream-order task_blocked --memory-scope task_type` 运行按类别独立积累记忆的对照：
类别内照常学习，进入下一类别前，ICL 清空历史，DC 清空 cheatsheet，NTP 恢复本次运行
初始的 LoRA 参数、空优化器状态和更新计数。冻结的基础模型不变，各类也恢复初始 RNG 状态。
这一模式要求分块顺序，避免在 shuffled 中反复切换类别造成含义不同的重置。
它不改变类别内部的任务顺序，也不需要为 memoryless 额外重复一份对照。
训练方法除每 10 局和最终保存外，还在类别末尾保存 checkpoint；恢复时根据保存的当前类别
判断是否需要重置，避免把上一类别的学习带入新类别。边界事件记录在 `steps.jsonl`。

模型每步显式输出：

```text
Reasoning: I should inspect the countertop to locate the mug.
Action: go to countertop 1
```

默认 greedy decoding，关闭模型 chat template 的内置 thinking，使用显式 `Reasoning:`。
输出预算 **1024 tokens**，同时包含 reasoning 和 action。默认输入预算 **65536 tokens**，
额外预留输出空间。`model.context_overflow: truncate_oldest` 默认保留系统指令，优先删除最旧的
完整对话轮次，直到输入落入预算；最新单条观察仍过长时，从其正文开头删除 token，保留末尾的
近期反馈和合法命令。截断只改变本次推理输入，不删除原始 episode traces 或 NTP 训练文本。
ICL 的 K 是最多保留的 episode 数，实际输入还受 token 预算约束。
`steps.jsonl` 的 `messages`、`prompt` 和 token IDs 对应实际送入模型的截断后内容；
`input_truncation` 记录原始/实际 token 数、丢弃消息数及正文截断 token 数。
`last_request.json` 保留该步截断前的完整请求。设置 `context_overflow: error` 可恢复超限报错行为。

Reasoning 可多行，Action 必须是最后一行且仅出现一次。只执行 action，绝不把 reasoning
交给环境。缺失字段、格式错误或达到输出上限而未输出 EOS 时，不执行动作，返回格式反馈；
默认最多 50 次尝试，格式错误也计入。格式正确的非法动作仍交给环境处理，不替换动作。

所有方法共用的 system prompt 提醒模型：动作返回 `Nothing happens.` 或类似无变化反馈时，
重新检查最新观察并尝试其他动作，避免重复无效动作序列；相关条件改变后才重试失败动作。
这是提示词引导，不会自动拦截或替换动作，也不保证消除循环。

动作模式可配置：

- `free`：给出 ReAct 输出格式，不展示当前合法动作列表。
- `admissible`（默认）：每步直接展示环境给出的当前合法动作列表，要求原样选择其中一条；不附带通用动作语法示例。

两种模式都将合法动作列表保存到日志以便分析，不提供专家解法或额外评审。

## Stream 顺序及对比实验

默认 seed=42，单遍串行运行全部 140 个可用 `valid_seen` 游戏：

- `shuffled`：先按相对路径排序，再固定种子打乱一次。
- `task_blocked`：按 `task_order` 排列任务块；块内排序后用固定种子打乱。
  默认任务 ID 为 `[1, 2, 3, 4, 5, 6]`，对应放置、灯下查看、清洗、加热、冷却、放置两个物体。

每次运行保存完整 `manifest.json`，包括 episode 顺序和数据 SHA256。不同方法可显式复用：

```bash
uv run --locked --extra continual python -m alfworld.continual \
  --method icl --window-episodes 4 --stream-order shuffled --action-mode admissible \
  --manifest runs/memoryless-shuffled-admissible/manifest.json \
  --output-dir runs/icl-shuffled-admissible

uv run --locked --extra continual python -m alfworld.continual \
  --method history-ntp --stream-order shuffled --action-mode admissible \
  --manifest runs/memoryless-shuffled-admissible/manifest.json \
  --output-dir runs/ntp-shuffled-admissible
```

manifest 中的 seed、顺序类型、任务块顺序必须与配置一致，否则报错。三种方法的实际交互
会随策略变化；共享的是任务顺序、交互协议和初始模型，不要求产生相同轨迹。
通过 `--stream-order task_blocked` 可切换任务块顺序；`--action-mode free` 可显式切换为不提供合法命令列表。

其他常用参数：`--limit 2 --max-steps 3` 用于冒烟验证，`--device cuda:6` 指定设备，
`--data-dir /path/to/alfworld` 指定数据根目录。数据路径优先级：CLI > 调用者设置的
`ALFWORLD_DATA` > YAML。完整参数和训练超参数见 [`configs/continual.yaml`](configs/continual.yaml)。

## Dynamic Cheatsheet（DC-Cumulative）

参考 [上游 DC-Cumulative 实现](https://github.com/suzgunmirac/dynamic-cheatsheet/blob/main/dynamic_cheatsheet/language_model.py)
和 [curator prompt](https://github.com/suzgunmirac/dynamic-cheatsheet/blob/main/prompts/curator_prompt_for_dc_cumulative.txt)，
采用每局一次 curator 调用的 ALFWorld 适配版本：

1. 从空 cheatsheet 开始。行动时输入系统指令、当前累计 cheatsheet、当前局完整历史。
2. 每局结束并记分后，把旧 cheatsheet、本局任务、原始 reasoning/action、环境观察和终局结果
   交给同一个冻结模型，额外生成一次总结；成功和失败 episode 都执行。
3. 模型输出一份完整替代旧版的 cheatsheet：保留旧的有效知识，合并新策略、失败教训、
   示例和 episode 引用，并按证据维护成功使用次数。下一局开始使用新版。

不做梯度更新、不检索旧轨迹，也不在当前局重新解题。curator 使用独立提示词，
不受行动阶段 ReAct 输出格式约束。提示词针对 ALFWorld 改写，加入环境反馈，
强调物品 ID、位置和背包状态不能跨局复用；因此这是环境适配版本，并非原论文基准的逐字复现。
提示词和解析逻辑见 `alfworld/continual/cheatsheet.py`。

```bash
uv run --locked python -m alfworld.continual \
  --method dc-cumulative --stream-order shuffled --action-mode admissible \
  --cheatsheet-max-new-tokens 2048 --output-dir runs/dc-cumulative
```

`cheatsheet_max_new_tokens` 默认 2048，仅控制 curator 输出（行动输出仍由
`model.max_new_tokens` 控制）。总结要在预算内包含完整 `<cheatsheet>...</cheatsheet>`；
输出截断、空内容或标签无效时保留旧版，记录原因，不额外重试。curator 输入同样遵循
`model.context_overflow`，并在更新日志记录输入截断。与上游相比，这里的提取器更严格，
拒绝不完整的标签和截断输出。

`update.json` 保存总结的完整 messages/prompt、原始输出、token IDs、耗时、接受状态、
更新前后 cheatsheet 和版本；`curator_request.json` 在调用前写入，便于排查模型调用异常。
`episodes.csv` 的 `curator_input_tokens`、`curator_output_tokens`、`curator_generation_seconds`
单独统计总结开销，不混入行动或训练开销。`model_version_after` 始终为 0，
`cheatsheet_version_after` 记录成功接受的总结次数。
每局原子保存 cheatsheet 和进度；使用相同参数加 `--resume` 恢复。模型调用异常会中止本次运行，
恢复时重跑未提交的 episode，已提交局不会重复总结。

## NTP 和参数设置

通过 `--method history-ntp-assistant` 或 `--method history-ntp-assistant-success`
选择新增版本。两者保留完整对话作为输入，只对 assistant 原始正文（包括 reasoning、
action 和 `<think>` 内容）计算 loss；system、user、环境反馈及模板标记的 label
设为 -100。仅完整落在 assistant 正文内的 token 参与 loss，跨正文边界的 token 被 mask。
不含有效预测目标的分块跳过更新。`update.json` 保存 `training_labels` 和 `loss_scope`。
成功版本依据环境记录的 `episode.outcome.success` 筛选，失败局记录跳过原因，
不更新参数、优化器或模型版本。两个版本均支持 checkpoint/resume。

以下完整文本训练说明针对原有 `history-ntp`：

默认 LoRA rank=16、alpha=32、dropout=0，覆盖语言模型线性层，排除输出头。
基础模型冻结；不合并 adapter，不回放旧 episode，成功和失败都训练。
AdamW 默认 lr=1e-5、weight_decay=0、梯度裁剪=1.0，优化器状态跨局保留。

每个 episode 结束后，序列化一次完整对话：系统指令、任务和初始观察、各步原始
reasoning/action、反馈、终局反馈。所有非 padding 文本 token 都参与 NTP，**不做
assistant-only mask**。不会把每步重复包含历史的推理 prompt 展开成多份训练样本。
即使模型输出格式错误，原始文本也会保留；chat template 不会删除其中的 `<think>` 内容。

训练按最多 2048 tokens 连续分块，前一块末尾 token 用作下一块的预测上下文，
每个可预测 token 每轮恰好作为目标一次。micro-batch=1，每片段更新一次，每局一遍。
训练关闭 cache、开启 gradient checkpointing；结束后切回 eval 并清除旧推理 cache。
当前局先记分，参数更新仅影响后续局。

## ASCENT：成功经验的在线自蒸馏

实现依据：[ASCENT 论文](https://arxiv.org/pdf/2610.05303) §3.3、Figure 6 和附录 B.3。
这是当前 continual 交互协议下的核心算法复现，不是论文全部实验的逐项复现。
保留本仓库的 `Reasoning:/Action:`、合法动作列表、greedy decoding、50 步预算和
Qwen3.5-9B；没有引入论文的 action 标签协议或 unseen/WebShop/AppWorld 实验。

使用独立配置（以下仅为运行命令示例）：

```bash
uv run --locked --extra continual python -m alfworld.continual \
  --config configs/continual-ascent.yaml \
  --manifest runs/memoryless-shuffled-admissible/manifest.json \
  --output-dir runs/ascent-shuffled-admissible
```

不指定 manifest 时按配置生成任务流。与 `memoryless`、`history-ntp-assistant-success`
比较时应使用相同任务顺序和交互配置。NTP 保留原训练超参数，因此该比较不能单独归因于 loss。
`--method ascent` 也会采用独立 `ascent` 配置的默认值，不读取 `training` 下的 NTP 超参数。

每个成功 episode 在记分后执行以下流程，失败局不改变参数、优化器或模型版本：

1. 从初始环境观察提取 `Your task is to:` 后的目标，按 Figure 6 构造成功声明与编号后的
   reasoning/action 记录。不加入 observation、分数或终局消息。解析失败和不在当时合法动作
   列表中的轮次不进入此记录；合法但没有状态变化的动作仍然保留。
2. 读取每步生成时的精确 input/output token IDs。student 使用原始前缀；teacher 在其前面
   加成功记录的 token IDs，关闭 LoRA 并禁用梯度。成功记录独立编码后拼接，不重新编码
   student 前缀，不调用模型生成新的监督答案。
3. 在所有生成响应 token（含 EOS、格式错误及非法动作轮次）上计算全词表
   默认 forward KL `KL(teacher || student)`。先平均每轮 token，再平均轮次。system/user/模板和成功记录
   本身不作为目标；超长推理已经截断的前缀也按当时实际 token 原样复用。
4. 默认每个成功局执行两次完整 episode 梯度累积与 AdamW 更新，LoRA 和优化器状态跨局延续。
   可用 `ascent.replay_buffer_size: 10`（或 `--replay-buffer-size 10`）启用最近 10 个
   成功且有响应 token 的 episode 回放，包含当前局；默认 `1` 保持单局训练。

Replay 适用于 `ascent` 和 `ascent-icl`。每次成功局结束后，将当前训练数据加入 FIFO，
淘汰最旧数据，然后均匀、不放回地采样 `ascent.replay_batch_size` 个 episode（默认 4，
CLI 为 `--replay-batch-size`）；不足 4 局时全部使用。当前局参与采样，但不保证被抽中。
同一次训练的 `optimizer_steps` 次更新（默认 2 次）复用同一个 batch。
每个 optimizer step 遍历 batch 全部轮次，先平均每轮响应 token，再平均每局轮次，
最后对 batch 中各局的 loss 求平均，因此每个 episode 等权。逐轮累积梯度后统一更新参数。
失败局不入队、不触发回放，
也不挤占窗口。每局保留各自原始响应、训练前缀和成功记录，teacher 分布在训练时重新计算；
ASCENT+ICL 仍只用对应 episode 自身的训练前缀。推理上下文窗口与训练 buffer 相互独立。

Buffer 仅保存 CPU token 列表，随 adapter/optimizer checkpoint 保存和恢复；
`memory_scope: task_type` 切换任务类型时一起清空，`stream` 则跨类型保留。
采样使用 runner 已设种子并随 checkpoint 保存恢复的 Python RNG，断点续跑可复现采样。
旧单局运行的缺省容量视为 `1`；旧版全 buffer 回放的 loss 权重不同，需新建运行。
改变容量或 batch 大小也需要新 output directory。
`update.json` 记录 buffer 容量、实际 episode 数、来源 IDs、各局训练轮数，
以及 `replay_batch_size`、`replay_batch_episodes`、`replay_sampled_episode_ids`。
`target_tokens`/`training_turns` 仅统计本次采样 batch；loss 标记为
`mean_of_episode_turn_token_means`。按轮处理避免同时保留多局计算图，
batch 满 4 局时训练计算量约为长度相近单局的 4 倍，CPU 内存与 checkpoint 按 buffer 容量增长。
这是 replay 扩展，成功率收益需与单局基线实测比较。

普通 `ascent` 还可以用 `--replay` 或 YAML 的 `ascent.replay: true` 开启失败任务重试，默认关闭。
每个主 episode 结束后，无论首访成败，都从此前失败的任务中随机、不放回地抽取最多
`buckets.retry_batch_size` 个（默认 3），用原游戏和种子重试。当前任务从下一局起才有资格。
`buckets.max_retries_per_task` 限制每个任务的重试次数（默认不限，设为 0 则无重试）。
同批重试使用同一模型版本。重试成功后移出失败桶，每条成功轨迹独立做一次 ASCENT 蒸馏，
使用配置的 `ascent.optimizer_steps`，直接训练该轨迹。首访成功轨迹仍按原成功回放配置训练。
`success_rate` 统计首访，`solved_rate` 包含重试找回的任务；每条成功重试的蒸馏记录在其 `update.json`。

```bash
.venv/bin/python -m alfworld.continual \
  --config configs/continual-ascent-replay10.yaml \
  --manifest runs/memoryless-shuffled-admissible/manifest.json \
  --output-dir runs/ascent-replay10-shuffled-admissible
```

论文给出的参数为 `down_proj`、rank=16、scale=32、lr=1.5e-4、每局两次更新。
这里把 scale 实现为 PEFT `lora_alpha=32`，采用默认 alpha/r 缩放。
论文未明确的细节采用 dropout=0、weight decay=0、max grad norm=1、AdamW 默认 betas/eps、
蒸馏温度=1，以及上述 EOS 处理方式。这些属于实现假设，不声称来自作者代码。

可通过 YAML `ascent.kl_direction: reverse` 或 CLI `--kl-direction reverse` 使用
reverse KL `KL(student || teacher)`。默认 `forward` 保持原目标；两种方向都在 FP32 中
计算全词表分布，teacher 无梯度，reverse 的 student 概率权重也参与求导。
该设置适用于 `ascent`、`ascent-icl` 以及共用训练器的 `tt-opsd`。
它仍使用原 rollout 响应位置，不重新采样。`config.json` 和训练 `update.json` 记录方向；
旧 checkpoint 缺省视为 forward，恢复时不允许切换方向。

例如在 heat&place 39 局上使用 reverse KL：

```bash
.venv/bin/python -m alfworld.continual \
  --config configs/continual-heat-place.yaml --method ascent \
  --kl-direction reverse --device cuda:0 \
  --output-dir runs/heat-place-ascent-reverse-kl-seed42
```

teacher/student 共享基座权重；decoder 开启 gradient checkpointing，输出头和 KL 按
`ascent.logits_chunk_tokens`（默认 32）个响应位置进行 checkpointed 分块计算。
每块仍计算完整词表，不使用 top-k 或 2048-token 历史切块。该参数只控制输出头计算的显存，
不能保证长前缀训练不 OOM。可通过 `--devices` 将 decoder 层分配到多张 GPU。
若 teacher 成功记录加完整前缀超过模型位置上限，更新前报错，不静默删减上下文或跳过该局。

ASCENT 多卡训练使用 PyTorch 可求导的设备间拷贝和层输入 hooks，支持梯度 checkpoint 重计算；
不使用 Accelerate 的推理卸载 hooks。权重加载时暂存 CPU，运行时各层常驻对应 GPU。
仅响应位置的 hidden states 传到输出头所在卡计算 KL；梯度裁剪覆盖所有卡上的 LoRA 参数。
单卡 checkpoint 中的 LoRA 和 AdamW 状态可恢复到新布局，新增设备的 RNG 从已存主卡状态初始化；
后续 checkpoint 保存每张卡的 RNG。改变布局可能改变浮点运算结果，不保证与单卡轨迹逐位相同。

ASCENT 复用训练方法的 checkpoint 提交和恢复语义：每 10 局、最终局、按类别重置模式的
类别末尾保存；恢复时回滚至已提交边界。`memory_scope: task_type` 是附加对照，论文式
跨任务学习应使用默认 `stream`。
`update.json` 保存 teacher 记录及 token IDs、保留/过滤轮次、每次更新的逐轮 KL、
梯度范数、目标 token 数、耗时和版本；逐步日志与 `episode.json` 保留精确训练前缀。

新增测试覆盖 KL 方向、teacher 冻结、token 对齐、无效轮次过滤、成功门控、分块等价性、
LoRA 更新、恢复与 runner 集成。2026-11-02 执行以下套件，23 项测试全部通过
（CPU 小型随机 Qwen3.5 + mock 环境调度；未运行完整 9B 或正式实验）。测试命令：

```bash
uv run --locked --extra continual python -m unittest discover -s tests -p 'test_continual*.py' -v
```

## TT-OPSD

依据 [论文 Section 4.1 和 Appendix B.2–B.3](https://arxiv.org/pdf/2610.05303)，
TT-OPSD 是本文对 OPSD 的 test-time 改编。这里单独提供 `--method tt-opsd`：

| 项目 | ASCENT | TT-OPSD |
| --- | --- | --- |
| teacher 的额外信息 | 整条成功轨迹的过滤后 reasoning/action | `z[i,t] = (任务, 本轮原始回复, 本轮返回观察)` |
| 无效动作轮次的额外信息 | 从成功记录中过滤 | 保留本轮回复及失败反馈 |
| 训练位置 | 全部非空回复，包括无效动作轮次 | 相同 |
| 更新时机与目标 | episode 成功后，冻结初始 teacher，forward KL | 相同 |

teacher 仍接收该轮 rollout 的原始 student 前缀（包含当时可见的历史），额外信息不含后续
轮次或整局成功声明。训练先平均每轮的响应 token loss，再平均轮次；每个成功 episode
累积全部轮次的梯度后执行 AdamW，一共两次。失败局不更新；不额外采样、不回放、不逐轮更新。
LoRA 和优化器状态跨 episode 保留。

```bash
uv run --locked --extra continual python -m alfworld.continual \
  --config configs/continual-tt-opsd.yaml \
  --output-dir runs/tt-opsd-shuffled-admissible
```

比较 ASCENT 时可加 `--manifest <相同任务流的manifest.json>`，保持交互配置一致。
TT-OPSD 共用 YAML 的 **`ascent:` 优化器配置块**，包括 `down_proj` LoRA、rank=16、alpha=32、
lr=1.5e-4、`optimizer_steps=2`；`training:` 仍只供 NTP 使用。支持同样的多卡布局和 `--resume`。
`update.json` 用 `kind: tt-opsd` 标识，`teacher_records` 按轮保存文本及其 token IDs，
`retained_turns` 包含所有轮次，`filtered_turns` 为空。student 的精确 token 前缀保存在 `episode.json`。
教师上下文超限会在任何更新前报错，不静默截断或跳过轮次。

论文未给出 TT-OPSD 的具体文字模板，本实现用 Task / Current response / Returned observation
包装上述三元组。沿用本仓库的 ReAct 格式和环境反馈：未解析出动作时环境没有执行，使用
runner 实际返回的格式错误反馈，不把未变化的旧 observation 冒充动作反馈。
其余未明确的超参数和 EOS 处理沿用上面的 ASCENT 实现假设；这不是论文成绩的复现声明。

验证命令：

```bash
uv run --locked --extra continual python -m unittest discover -s tests -p 'test_continual*.py' -v
```

TT-OPSD 测试覆盖逐轮信息隔离、无效及格式错误反馈、原始 token 前缀、全词表 KL 与直接
forward 的一致性、冻结 teacher、LoRA 更新、分块等价性、失败门控、空响应、更新前超限检查、
优化器恢复和中断后重跑未提交 episode。模型计算测试使用 CPU 上的小型随机 Qwen3.5，
runner 测试使用假环境；没有据此声称完成完整 9B benchmark 或多卡实测。

## ASCENT + ICL

`ascent-icl` 在 ASCENT 参数更新之外，保留最近 `window_episodes - 1` 局的原始对话。
默认窗口为 4（最近 3 局加当前局），成功和失败局都进入窗口；只有成功局更新 LoRA。
使用 `memory_scope: stream` 时，LoRA、优化器和上下文窗口都跨任务 block 延续。
窗口仍受输入 token 预算约束，沿用 `truncate_oldest` 规则。

ICL 仅用于推理。每步额外构造训练前缀：system prompt + 当前局截至该步之前的对话，
不包含其他 episode，也不包含当前回复或后续反馈。它使用与普通 ASCENT 推理相同的
chat template、输入预算和截断规则。student 和 teacher 的训练输入都使用这个局内前缀；
teacher 仍为关闭 LoRA 的冻结基座，并额外接收当前成功局的成功记录。
训练目标保持为 ICL 推理实际生成的回复 token（含 EOS），不重新生成或重新编码回复。
loss 仍只覆盖当前局回复，原有成功门控、KL、LoRA 和每局两次更新不变。

`steps.jsonl` 分别保存推理的 `input_token_ids` 和训练的 `training_input_token_ids`、
`training_messages`、`training_prompt`、`training_input_truncation`；`episode.json` 保留两套前缀 IDs。
`update.json` 标记 `training_context_scope: current_episode` 并记录各轮训练前缀长度。
checkpoint 同时保存历史窗口、LoRA 和优化器，恢复时一并回到已提交边界。
新版 metadata 标记 `ascent_icl_training_context: current_episode_v1`。
旧版把 ICL 历史带入训练的运行必须从初始模型重跑；禁止用新版续接旧 checkpoint 混合实验语义。

```bash
uv run --locked --extra continual python -m alfworld.continual \
  --config configs/continual-ascent-icl.yaml \
  --seed 42 --stream-order task_blocked --memory-scope stream \
  --output-dir runs/ascent-icl-task-blocked-admissible
```

该组合支持单卡或多卡分层训练，默认学习率、LoRA 设置、每个成功局的两次更新与 ASCENT 相同。
例如六卡运行时加 `--devices cuda:0 cuda:1 cuda:2 cuda:3 cuda:4 cuda:5`。

多卡梯度、teacher 冻结、生成及单卡优化器 checkpoint 迁移验证（至少两张空闲卡）：

```bash
CUDA_VISIBLE_DEVICES=2,3 ALFWORLD_TEST_MULTIGPU=1 \
  uv run --locked --extra continual python -m unittest discover -s tests -p test_continual_multigpu.py -v
```

## 日志、分析和恢复

每个输出目录包含：

```text
config.json                 # CLI 覆盖后的完整配置
metadata.json               # Git 状态、依赖版本、实验协议
model.json                  # 模型文件标识、LoRA 模块和可训练参数量
manifest.json               # 完整 stream
commit.json                 # 已提交 episode 和最新 checkpoint 指针
checkpoints/*.pkl            # 仅训练方法：最新 LoRA、优化器、方法和 RNG 状态
state/*.pkl                  # 轻量恢复状态，不含模型参数（历史、cheatsheet、RNG、进度）
traces/<UTC启动时间戳>/
  invocation.json           # 本次启动的配置、版本和系统 prompt
  episodes/<序号>/<attempt>/
    steps.jsonl               # reset、每步交互和终局事件
    last_request.json         # 推理异常时也能看到最后一次尝试的输入
    last_generation.json      # 环境调用异常时也能看到最后一次模型输出
    episode.json              # 本局对话；ASCENT 另保留逐步 token 前缀
    curator_request.json      # 仅 DC：总结调用前保存的输入和预算
    update.json               # NTP/ASCENT 训练记录，或 DC 总结更新记录
    error.json                # 仅异常尝试存在
summary.json                # 已提交结果汇总
episodes.csv                # 逐局指标和累计/滚动成功率
task_summary.csv            # 六类各自的局数、成功局数和成功率
```

每次启动（包括 `--resume`）新建一个 UTC 时间戳 traces 子目录，集中保存该次启动的所有 episode traces；旧目录保留。检查点和提交索引仍在实验根目录，分析按 `attempt_dir` 查找记录，兼容旧目录结构。正在运行的旧进程不会改变日志路径。

逐步日志包含精确 prompt/messages、输入和输出 token IDs、原始输出、reasoning、解析 action、
实际执行动作、前后观察、候选动作、分数、成功/结束状态和耗时。每步 flush 并 fsync。
长 ReAct 历史会产生较大的日志，这是为还原实际模型输入保留的审计数据。

模型 checkpoint 不保存在逐步 traces 中。`checkpoint_interval` 默认 **10**，也可通过
`--checkpoint-interval 10` 指定，必须为正整数，适用于 NTP 和 ASCENT：每完成 10 个 episode
保存一次 LoRA 和优化器状态，结束时即使不足 10 局也保存。不会每个训练 step 保存模型。
`memoryless`、`icl` 和 `dc-cumulative` 不保存模型 checkpoint，只在每局结束保存轻量恢复状态；
ICL 包含历史对话，DC 包含累计 cheatsheet。

只统计 `commit.json` 中的已提交 episode。训练方法在 checkpoint 成功后一次提交对应的一批结果；
非训练方法逐局提交。中途崩溃的尝试仍保留，但不计入分析。
使用**完全相同的配置和覆盖参数**追加 `--resume`：

```bash
uv run --locked --extra continual python -m alfworld.continual \
  --method history-ntp --stream-order shuffled --action-mode admissible \
  --manifest runs/memoryless-shuffled-admissible/manifest.json \
  --output-dir runs/ntp-shuffled-admissible --resume
```

恢复验证配置、依赖版本、模型标识和数据摘要，从上一已提交边界继续。
训练方法恢复到最近 checkpoint 的权重，重跑之后未提交的 episode（默认最多 9 个已完成局，
以及中断中的当前局）；旧 traces 保留，不会重复统计或在已经更新的权重上重复学习。
尚无训练 checkpoint 时从初始模型重跑。checkpoint 为本项目生成的本地 pickle，只加载可信运行目录。
默认仅保留最新 checkpoint；最终完成后该文件就是最终 LoRA/优化器状态。
旧版每局保存的 checkpoint 仍可恢复；旧配置缺少 `checkpoint_interval` 时按 10 处理。

重新生成分析（不加载模型）：

```bash
uv run --locked python -m alfworld.continual.analysis runs/ntp-shuffled-admissible --rolling-window 20
```

输出包括累计/滚动/按任务类型成功率、格式错误率、非法动作率、平均 reasoning 字符数、
输出 token 数、总输入 token、生成和训练耗时。错误尝试和未提交更新不会污染指标。
`summary.json.by_task` 和 `task_summary.csv` 始终包含六类，未运行类别的成功率为空；
`episodes.csv` 另外提供类别内的 episode 序号、累计成功率和滚动成功率，窗口不跨类别混算。
其中 `invalid_action_rate` 定义为已执行动作不在当前候选列表中的比例，
用于诊断，不等同于环境解析器确认的语法错误率。

## 验证

```bash
# 协议、流顺序、异常、恢复测试；无需 GPU
uv run --locked python -m unittest discover -s tests -p test_continual.py -v

# 真实 Qwen3.5 架构的小型随机模型：NTP 梯度、LoRA、恢复和生成
uv run --locked --extra continual python -m unittest discover -s tests -p test_continual_model.py -v

# 假模型 + 真实 TextWorld，只验证调度，不产生有效模型实验结果
uv run --locked python -m alfworld.continual --backend mock --method icl \
  --stream-order task_blocked --action-mode admissible \
  --limit 2 --max-steps 2 --output-dir runs/mock-smoke
```

`mock` 结果明确标记为测试，其 token IDs 为 UTF-8 bytes，不是模型 tokenizer IDs，
NTP 更新也是模拟的。真正的参数更新由小型 Qwen3.5 测试验证。
模型完整规模验证应在空闲 GPU 上分别运行三种方法的两局短实验；不得把 mock 或小模型
测试当作本地 Qwen3.5-9B 的实际实验结果。

模块职责：`stream/environment` 管理任务与环境；`prompting/types` 管理 ReAct 和轨迹；
`methods` 管理跨局状态；`model/training` 管理生成和 NTP；`runner` 调度；
`logging/analysis` 负责可恢复日志和离线指标。所有代码在 `alfworld/continual/`。

## UnseenNoPick 上的 New-SFT、SDPO 和 Online GRPO

三个方法都按 seed 42 的固定顺序访问 110 个任务。每局最多 50 步，按任务类别分块，
跨类别保留 LoRA 和 AdamW 状态。以下命令分别启动 4B 实验。
将配置文件名中的 `4b` 改为 `9b` 可运行对应的 Qwen3.5-9B 预设。

```bash
.venv/bin/python -m alfworld.continual --config configs/continual-unseennopick-new-sft-4b-seed42.yaml
.venv/bin/python -m alfworld.continual --config configs/continual-unseennopick-sdpo-4b-seed42.yaml
.venv/bin/python -m alfworld.continual --config configs/continual-unseennopick-online-grpo-4b-seed42.yaml
```

### New-SFT

`new-sft` 每题 greedy 运行一次。成功后复用整轨迹 SFT 的交错 mask，
对全部有效回复的 reasoning、action 和 EOS 按 token 等权计算 loss。
无效回复保留在上下文中。失败、无有效目标或推理前缀曾被截断时跳过更新。
默认对同一条完整序列更新两次。训练前检查 Qwen 历史回复的模板与推理前缀一致。

### SDPO（单 rollout）

`sdpo` 每题 greedy 一次，整局结束后按 [SDPO 论文](https://arxiv.org/abs/2601.20802)
式 (1) 和表 2 做自蒸馏。ALFWorld 的多轮适配只给 teacher 增加以下前缀。

- 成功时，每轮共享本局按顺序拼接的全部原始回复，包含无效回复。
- 失败时，每轮只提供该轮实际返回的反馈（含格式错误提示）及终局失败原因。

Teacher 保留当前 LoRA，每次优化前在无梯度模式下重新计算。Student 使用原始推理输入，
两者沿用同一生成序列。按全局回复 token 等权平均全词表 `KL(student || teacher)`，
包含实际生成的 EOS。没有回复 token 时跳过。无需额外生成，不使用 EMA、trust-region 或回放。

预设复用 `ascent` 配置块，要求 `kl_direction: reverse`。LoRA 采用 all-linear（排除
`lm_head`），rank 16，alpha 32，学习率 1e-5，每局两次更新。`update.json` 记录
teacher 前缀、逐轮 KL 和优化步骤。`episodes.csv` 汇总每局 loss 和更新次数。

### Online GRPO / TTRL

`online-grpo` 为同一题建立独立环境，使用相同环境 seed 和同一版本的策略，
同步推进尚未结束的轨迹。默认每题采样 4 次，共 440 条轨迹。
可用 `grpo.num_rollouts` 或 `--num-rollouts` 修改组大小，最小为 2。
默认 temperature 为 1.0，关闭 top-k 和 top-p 截断。组内每条轨迹独立采样。
模型只看到本局历史。采样期间参数固定，整组结束后才更新。

环境最终成功记 1，其他结果记 0。每条轨迹使用
`(reward - mean) / (population_std + 1e-8)` 作为所有回复 token 的优势。
全成功或全失败时跳过更新，模型版本和优化器状态保持不变。
混合组按每轮实际输入和生成 token 计算旧策略 log-prob，两个更新步骤共享旧值。
使用 token 级 clipped GRPO，默认 epsilon 为 0.2，无 reference KL。
每条轨迹内部按生成 token 平均，再对轨迹等权平均。包含无效动作、格式错误回复和
实际生成的 EOS。环境反馈与提示词只作为条件。按轮次分批累积梯度，每步覆盖全组。

- `episodes.csv` 每题一行，`success_rate` 按第一条采样轨迹统计。与 greedy 方法对比时需注明解码策略不同。
- `rollouts.csv` 逐条记录任务位置、组内索引、模型版本、reward、advantage、交互成本和轨迹目录。
- `summary.json` 另报 `rollout_success_rate`（全部采样的平均成功率）和 `pass_at_k`（至少一次成功的任务比例，默认 pass@4），以及更新率、全成功率、全失败率、总环境调用数和更新组平均 `clip_fraction`。
- `update.json` 保存每组奖励、优势及跳过原因或各步 loss、梯度范数与裁剪统计。
- 默认每 10 题和流结束时保存 checkpoint。用原命令追加 `--resume` 从最近已提交的完整任务边界恢复。中断时尚未提交的组会重新采样，旧尝试保留在 traces 中，不计入成绩。

## 整轨迹 SFT：交错 mask，每局更新两次

`sft` 在每个 episode 完成评估后训练，包括成功和失败局。推理使用当前局完整历史，
跨 episode 只保留 LoRA 参数，不加入过去局的 ICL 历史。
整条轨迹通过同一聊天模板序列化一次，系统提示、observation、反馈、终局结果、
消息头和无效回复的 labels 都为 `-100`；只有有效回复的完整 reasoning/action 和结束 EOS
是监督目标。mask 不删除输入，后续有效回复仍能利用无效动作和反馈；因果注意力阻止未来信息泄漏。

有效性沿用 `success-only-sft` 的严格筛选：排除格式错误或截断、未执行或非 admissible 动作；
对未报告成功的步骤，还排除 `Nothing happens.` 和 observation 未变化。
含聊天控制 token 的回复也不作为监督目标。被排除步骤的 reasoning/action 一起 mask。
这里的“有效”只表示通过交互筛选，不保证 reasoning 正确或动作有助于最终成功。

每局对同一序列、同一 labels 执行 `sft.optimizer_steps: 2` 次完整前向、反向和 AdamW 更新。
第二次使用第一次更新后的参数重新计算梯度，不重新采样轨迹，也不复用梯度。
loss 对整条轨迹所有有效目标 token 等权平均，所以较长回复占更大权重。
没有有效目标时不更新参数和模型版本。`update.json` 保存完整训练序列及 labels、
有效步骤、剔除原因、目标 token 区间，以及两次更新各自的 loss 和全局 optimizer step。
模型版本按有更新的 episode 递增一次，optimizer step 默认每局递增两次。

默认 LoRA 为 `all-linear`（排除 `lm_head`），rank=16、alpha=32、dropout=0、学习率 `1e-5`。
`sft.batch_size`、`sft.gradient_accumulation_steps`、`sft.history_interactions` 和
`training.chunk_tokens` 不用于此方法。`sft.logits_chunk_tokens: 32` 只控制词表投影的
显存占用：decoder 每次仍处理完整轨迹，所有有效目标的梯度合并后只执行一次 optimizer step。

专用配置固定 heat&place 的 39 个任务、seed=42、每局最多 50 步，默认单 GPU：

```bash
.venv/bin/python -m alfworld.continual \
  --config configs/continual-sft.yaml \
  --device cuda:0 --output-dir runs/heat-place-sft-seed42
```

推理默认 `model.context_overflow: truncate_oldest`；输入预算 64512、生成预算 1024，
整条训练序列（包括模板和终局消息）上限 65536，且不超过模型上下文上限。
推理超预算时截断并记录。若 rollout 已截断，整轨迹 SFT 跳过该局更新并记录
`rollout_context_truncated`；未截断的整条训练序列仍受训练长度上限约束，超限报错，不切块。
使用相同配置加 `--resume` 从已提交的 episode 边界恢复；默认每 10 局和结束时保存参数状态。
`success-only-sft` 保留成功门控和 minibatch 语义；推理与样本构造均使用当前局完整历史。

## Success-only SFT：按交互构造训练样本

`success-only-sft` 仅在整局成功后更新，并逐步排除格式错误、截断、未执行或列表外动作、
`Nothing happens.` 以及非终局的 observation 未变化步骤。ALFWorld 没有逐步进展奖励，
这里的“成功交互”是可核查的有效交互筛选，不保证每步都是最短成功路径必需的动作。
失败/无效步骤仍保留在当前局历史上下文中，但不会成为监督目标。

每条训练样本单独包含 system prompt、从初始 observation 提取的 task description、
当前局从初始任务开始的全部 observation / reasoning / action / feedback 和合法命令，
再接本次完整的 reasoning/action 和 EOS。loss 仅覆盖本次回答和 EOS，历史回答与所有用户信息
都 mask 为 `-100`。构造回答前缀直接使用与推理相同的 generation template；新方法推理时也
使用同样的当前局完整历史，不向模型提供当前交互的未来反馈或整局成功结果。
`history_interactions` 仅为旧配置兼容字段，不再限制历史。样本仍受 `max_seq_tokens` 限制，
超长训练样本整条跳过；扩大推理历史不会自动扩大训练显存预算。

不再按 `training.chunk_tokens` 切块。使用 mini-batch 和梯度累积，沿用 `training` 中的 LoRA 和 AdamW 参数。
默认 `sft.batch_size: 2`、`sft.gradient_accumulation_steps: 4`，有效 batch 为 8 条交互样本。
每个成功 episode 的更新次数为 `ceil(有效样本数 / 8)`；最后不足 8 条也更新一次，
按实际样本数归一化，各回答内部按目标 token 取均值。Padding、历史和观察不参与 loss，
梯度裁剪与 optimizer.step 只在累积窗口结束时执行，不跨 episode 保留梯度。
`update.json` 分别记录样本数、micro-batch 数和 optimizer steps。`sft.max_seq_tokens` 限制 prompt + 当前回答 + EOS 的总长：
超限整条跳过并记录长度，不截断 action/EOS，也不删除要求的历史。
原始默认值为 2048；对历史 207 个成功局的 2653 个有效交互进行长度检查后，2048 会排除
755 条（28.5%），4096 只排除 7 条（0.26%），所以方法配置使用 4096。

```bash
uv run --locked --extra continual python -m alfworld.continual \
  --config configs/continual-success-only-sft.yaml \
  --device cuda:0 --output-dir runs/success-only-sft-seed42
```

`update.json` 保留每条完整样本的 messages、prompt、input_ids、labels、历史步骤编号、
训练统计及拒绝原因；零有效样本不更新参数或模型版本。`task_type` 重置及事务 checkpoint
与其他参数训练方法一致。

长度审计和少量真实训练可单独执行，不改变已有实验 checkpoint：

```bash
.venv/bin/python scripts/pilot_success_only_sft.py \
  --runs runs/continual-matrix-20261101T135608Z/history-ntp-assistant-success-stream-1 \
  --output runs/sft-pilot/check.json --max-seq-tokens 4096 \
  --train-samples 9 --batch-size 2 --gradient-accumulation-steps 4 \
  --device cuda:0 --memory-gib 30
```

不传 `--train-samples` 时只加载本地 tokenizer 并统计长度，不加载模型。试跑结果仅验证样本构造
和训练可执行性，不是新方法的 ALFWorld 成功率评测。

旧版每条样本更新一次的 SFT 运行若要继续恢复，需显式设 `batch_size: 1` 和
`gradient_accumulation_steps: 1`；直接改成新默认值会触发 resume 配置不一致保护。

## Negative Unlikelihood（Negative-UL）

`negative-ul` 和 `projected-kl` 的有效动作必须同时满足：属于执行前的
`admissible_commands`、反馈不是 `Nothing happen(s)`、执行后的原始 observation 与执行前不同。
实际执行的动作只要违反任一条件，就触发负反馈更新；`negative_feedback_reasons` 记录
`inadmissible_action`、`nothing_happens`、`unchanged_observation`（可同时出现）。
格式错误和未执行动作不作为动作候选训练；与上一条原始 observation 精确比较，不比较提示词
或命令列表。当前局保留完整历史，
跨局仅保留参数和优化器，不增加跨局 ICL。终局负反馈也更新，episode 结束不重复训练。

候选集合是**执行前**的 `admissible_commands` 去重后补入实际负动作。所有候选共用
实际生成时的历史、本步 Reasoning 和 `Action:` 前缀；候选续写统一为一个空格、完整动作、EOS。
以动作及 EOS 的 token log-prob **求和**得到 `z_a`，再用温度 1 的 softmax 得到候选概率。
目标为 `-log(1-softmax(z)[bad])`，稳定计算为 `softplus(z_bad-logsumexp(z_other))`。
这是单负动作的集合归一化 UL，不是逐 token UL；其余候选不被标注为正确动作。
本次环境反馈不进入评分输入。单候选或无法可靠对齐生成 token 的步骤明确记录跳过原因。

这两个方法使用 FFN-only LoRA（`gate_proj`、`up_proj`、`down_proj`），不挂注意力层或 lm_head；
rank=16、alpha=32、dropout=0、
AdamW lr=1e-5、weight decay=0、梯度裁剪=1，每次负反馈一个 optimizer step。
首版仅支持单 GPU。评分不截断候选或二次裁剪历史，超过模型上下文容量时明确报错。
通过两遍精确链式求导控制显存：先计算所有候选分数及 `dL/dz`，再逐候选重算并累积梯度，
最后更新一次；所有候选都参与梯度，不省略 softmax 分母。强制 dropout=0 保证两遍一致。

```bash
.venv/bin/python -m alfworld.continual \
  --config configs/continual-negative-ul.yaml --device cuda:0
```

该配置固定 heat&place 39 局、seed=42、每局最多 50 步，输出到
`runs/heat-place-negative-ul-seed42`。短程验证可另设 `--limit 1 --output-dir runs/negative-ul-smoke`。
`steps.jsonl` 中 `negative_ul_update` 事件记录候选、token 输入、分数、负动作概率、loss、
梯度范数、耗时和模型版本；`episode.json` 保存对应更新，episode 末尾 `update.json` 只做汇总。
`summary.json` 增加负反馈率、实际 optimizer steps 和训练耗时；mock 更新不计为真实训练。
恢复沿用 episode 边界事务 checkpoint；崩溃后重跑最近未提交的 episode，不做局内恢复。
有效性判定已升级为 v2，旧规则 checkpoint 禁止直接 resume，必须使用新输出目录开始实验。
此规则能识别 observation 不变的检查循环，但不能识别所有改变 observation 的开关/拿放循环。

## Projected-KL

`projected-kl` 沿用上述强化有效性判定、FFN-only LoRA、候选集合和评分输入，
将本次不满足有效性条件的实际动作作为唯一坏动作。候选分布是完整动作（含 EOS）序列
log-prob 求和后的 softmax，条件包含实际生成的 Reasoning；本次反馈不进入评分输入。

每次更新开始前，用当前 Student 在 `no_grad` 下计算 reference 分数，屏蔽坏动作后
对其余候选重新 softmax，得到冻结目标 `q`。这等价于坏动作概率清零再归一化，但避免
`1 - p_bad` 的数值消减。随后优化 `KL(q || Student)`；坏动作的目标概率严格为零，
其余动作保留 reference 的相对偏好，并不被标注为正确动作。不加载额外 Teacher。

`projected_kl.optimizer_steps` 默认 **2**，必须为正整数。同一次反馈的所有子步共享
最初的 `q`，每步重新计算 Student 分布；下一次反馈重新构造 reference 和目标。
其余 LoRA/AdamW 参数沿用 `training`，强制 dropout=0，首版仅支持单 GPU。
使用 Negative-UL 的两遍链式求导以限制显存，所有候选都参与 Student 的归一化分母。
没有替代候选或 token 无法对齐时记录跳过；上下文超限和非有限分数明确报错。

```bash
.venv/bin/python -m alfworld.continual \
  --config configs/continual-projected-kl.yaml --device cuda:0
```

配置沿用 heat&place 39 局、seed=42、每局最多 50 步，输出到
`runs/heat-place-projected-kl-seed42`。设置 `--limit 1 --output-dir runs/projected-kl-smoke`
可进行短程验证；配置为一个 optimizer step 可对照单步 Negative-UL。
更新起点两者梯度相同；默认两步时计算预算更高，不能把结果解释为等计算预算比较。
Projected-KL 是本组合目标的描述性命名。

`steps.jsonl` 的 `projected_kl_update` 事件与 `episode.json` 保存样本、reference 分数、
固定 `target_probabilities`、每个 `substeps` 的更新前 KL/候选分数/坏动作概率/梯度范数，
以及累计步数、耗时和模型版本。顶层 `loss` 是最后一个子步更新前的 KL，不是更新后评估。
一次反馈完成全部子步后版本加一，真实 optimizer steps 单独累计；mock 只记录模拟步数。
终局负反馈也更新，episode 结束仅汇总。跨局保留参数和优化器，不累计坏动作或跨局 ICL。
恢复沿用 episode 边界事务 checkpoint，未提交 episode 重跑，不支持局内恢复。

## Episode-end SFT + Negative-UL

`method: sft-negative-ul` 在每局结束后联合更新，成功和失败局均参与；局内参数固定。
完整 trajectory 保留所有历史，仅格式合法、动作已执行且反馈不是 `Nothing happens`
的 assistant（Reasoning、Action、EOS）计算正向 CE。此方法不额外检查 admissibility
或 observation 是否相同；无效响应、user 和模板位置均 mask。

负样本沿用 `negative-ul` 的候选集合归一化动作 UL，context 包含动作前历史及本次
Reasoning/`Action:`，不包含该动作返回的反馈。候选动作及 EOS 的 log-prob 求和后
softmax；负 loss 为 `-log(1-q_bad)`。单候选或 token 无法对齐的样本记录跳过原因。
同一状态段内同一失败动作只保留第一次的 context：`Nothing happens` 和格式错误
不推进状态段，其他已执行动作开启新段。不同无效动作分别保留；去重仅限当前局。
这是无效动作循环的近似去重，不识别经有效动作离开后返回同一真实状态的循环。

`loss = pos_loss + training.lambda_neg * neg_loss`，正项按有效 token 平均，负项按
去重后可训练的负动作样本平均。每次联合更新在同一参数下累积全部梯度，统一裁剪并
执行一次 optimizer step；`sft.optimizer_steps` 控制每局重复次数，
`training.negative_ul_steps` 不用于此方法。无正样本可仅做 UL，无负样本可仅做 SFT，
均无有效目标则跳过；`lambda_neg: 0` 禁用负项。要求 dropout=0、单 GPU。
推理可截断；截断的局跳过整轨迹联合更新，避免训练前缀与实际 rollout 不一致。

Heat & place 200 配置复用固定的 `heat_place_200.seed42.json`，默认 lambda=1、每局
2 次联合更新。`update.json` 保存正负 loss、负样本及跳过原因、原始/去重/可训练数量；
摘要也记录 loss 和负样本计数。

```bash
.venv/bin/python -m alfworld.continual \
  --config configs/continual-heat-place-200-sft-negative-ul.yaml
```

ICL 的 action-only 对照使用 `configs/continual-heat-place-200-icl-action-only.yaml`：
`output_format: action_only`、`window_episodes: 4`（当前局＋最近三局），其余沿用
200-task、seed=42 配置。模型仅输出 `Action: <command>` 一行；提示词、格式校验和
格式错误反馈均与此一致。`react` 仍是默认格式。输出格式不同的实验不能互相 resume。

```bash
.venv/bin/python -m alfworld.continual \
  --config configs/continual-heat-place-200-icl-action-only.yaml
```

### ASCENT buckets with failure retests

Run with `python -m alfworld.continual --config configs/continual-ascent-buckets.yaml`.
This independent `ascent-buckets` method supports `memory_scope: stream` or
`memory_scope: task_type` with a task-blocked stream.
Each first visit stores its complete trajectory in an unbounded success/failure
bucket. Uniformly sample up to `buckets.train_batch_size` (default 3) successes
without replacement and perform one ASCENT update (default two optimizer steps,
frozen base teacher, equal episode weights). This also happens after failed visits.
After an update, sample up to `buckets.retry_batch_size` (default 3) failures from
earlier stream positions. A newly failed task becomes eligible on the next position.
Runs started with the v1 retest protocol keep same-round eligibility on resume.
Restart each sampled game with its original environment seed using the updated
model. Successful retests move their new successful trajectories to the success
bucket; unsuccessful retests remain eligible. Retests never recursively train.
An empty success bucket skips training and retests. Recovered trajectories become
training candidates on the next first visit; there is no extra final training pass.

This protocol permits repeated environment interaction. `episodes.csv` keeps
first-visit outcomes, while `retests.json` / `retests.csv` contain committed
retests. Summaries separately report first-visit success, retest success, solved
fraction among seen tasks, and primary/retest interaction costs. Buckets, model,
optimizer and RNG are checkpointed together at the configured interval; unfinished
intervals replay on resume and their old traces remain uncommitted.

Set `buckets.max_retries_per_task: 5` to allow at most five retests of each
original stream task (the first visit does not count). Exhausted failures remain
in the failure bucket and unresolved-task statistics, but are excluded from
sampling. Fewer than three eligible failures means fewer retests; none means no
retests. Retry counts survive checkpoints. The default `null` preserves unlimited
retests for existing experiments. Use
`configs/continual-heat-place-200-ascent-buckets-retry5.yaml` for a fresh heat200 run.

Set `buckets.success_sampling: relevant` to replace random success sampling with
top-3 task retrieval (the batch remains at most three episodes). Query using the
current primary stream task, after inserting its trajectory. Match tiers, in order:
1. Same family (task type), floorplan, object and destination.
2. Same family, object and destination; a different floorplan is allowed.
3. Remaining successes from the same family.
4. Different family, same object.
5. Remaining successes from different families.

Each candidate belongs to its highest matching tier; ties are sampled randomly
without replacement. Lower tiers fill the batch when higher tiers have too few
candidates. Three available same-family successes therefore exclude cross-family
samples. The current successful episode remains eligible, without a reserved slot.
Retrieval reads only task type, floorplan, object and destination labels from the
verified trajectory metadata; it does not use expert plans or object locations.
Metadata is retained in checkpoints, and update logs record query, selections and
tiers. Failure sampling remains random with the configured retry cap. The default
`random` preserves existing runs. A fresh heat200 configuration is provided at
`configs/continual-heat-place-200-ascent-buckets-relevant-retry5.yaml`.

Set `buckets.teacher_privilege` in YAML or pass `--teacher-privilege` on the CLI.
The default `success_record` uses the original valid responses, including valid
commands that returned “Nothing happens.” The `filtered_plan` mode supplies only
valid executed actions with an effect. A consecutive run of identical valid, effective
commands contributes its first action. An intervening different command or excluded
step ends the run. Returning to a location after visiting another is preserved. In
`reflected_plan` mode the run's base model, with LoRA disabled, selects numbered
steps from that filtered trace. A shorter selection must win on its final action
in a fresh replay of the same game and seed. Otherwise the filtered plan is used.
Filtered and reflected teacher plans default to actions only. Set
`buckets.teacher_plan_include_reasoning: true` or pass `--teacher-plan-include-reasoning`
to pair each retained action with its recorded ReAct reasoning in the teacher prefix.
A step with no recorded reasoning contributes just its action.
Each selected trajectory stores its final privilege in the success bucket on
first use, including fallback decisions. Checkpoints preserve the cache.
In each attempt's `update.json`, `teacher_plans` follows `sampled_positions` order.
The `source_indices` field lists zero-based positions in the original rollout for the final plan.
DMPO can populate the same cache on first use of a recovered trajectory. Count each source
trajectory once when measuring plan preparation (the `seconds` field includes replay).

The policy is recorded as `family_five_tier_v2` in run metadata and update logs.
Old six-tier relevant runs cannot resume under this policy; start a fresh run.
Random-sampling runs are unaffected.

### DMPO after successful retests

Use `--dmpo --output-dir <fresh-run-directory>` with an `ascent-buckets` preset,
or run the heat200 preset directly:

```bash
.venv/bin/python -m alfworld.continual --config configs/continual-heat-place-200-ascent-buckets-relevant-retry5-dmpo.yaml
```

Each successful retest with a nonempty chosen selection contributes one training pair with the latest failed attempt for
the same stream position and seed. After all retests for the primary episode
finish, a batch with at least one recovery triggers one optimizer step over all
pairs accumulated in the current memory scope. Each pair has equal weight.
The preference bucket is checkpointed and follows the existing task-reset policy.

The implementation uses Eq. 16, summing the response token log probabilities
on the retained chosen turns and on every turn of the latest failed attempt. The chosen
selection follows the final filtered or replay-verified reflected teacher plan. With
`success_record` teacher privilege, DMPO applies the deterministic filter to the chosen
side. Each chosen prefix starts with the original task prompt and includes only earlier
retained responses and their returned feedback. Response targets retain the tokens
generated during rollout. The rejected side uses its original prefixes and responses.
Turn weights are computed separately over these two sequences. The reference
for the entire bucket is the active LoRA immediately after this round's ASCENT
distillation, the same policy that generated the retests. Each round takes a
single DMPO step from its reference, so the pre-step loss is always log(2).
The gradient still depends on the weighted chosen and rejected responses.
DMPO shares the ASCENT adapter and AdamW optimizer. The heat200 preset starts with `buckets.dmpo_beta: 0.1` and
`buckets.dmpo_gamma: 0.9`. The primary attempt's `dmpo_update.json` records the
loss, pair positions, and model versions for each triggered update.
[Direct Multi-Turn Preference Optimization for Language Agents](https://arxiv.org/pdf/2406.14868)

### Deterministic algorithm control

`deterministic: true` (default), or `--deterministic`, enforces strict PyTorch
deterministic algorithms, deterministic cuDNN, and `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
`deterministic: false`, or `--no-deterministic`, disables that enforcement, enables
cuDNN benchmarking, and removes the cuBLAS workspace restriction before model load.
Both modes still seed Python, NumPy and PyTorch using `stream.seed`; task ordering,
environment seeds, greedy decoding, dropout and training settings are unchanged.
Allowing nondeterminism does not guarantee different outcomes. Resume must retain
the original mode; old configs without this field default to deterministic mode.
Each invocation records requested and effective settings in `determinism.json`.

The four seed42 five-tier comparisons use
`configs/continual-valid-{seen,unseen}-task-blocked-ascent-buckets-relevant5-retry5-{det,nondet}.yaml`.
They share the existing manifests, two optimizer steps, equal episode weights,
three training/retry candidates, and a five-retry cap.

### Family-isolated Qwen3.5-4B comparisons

`memory_scope: task_type` restores the initial LoRA adapter, optimizer, training
step counter, replay state and RNG at each family transition. It also clears both
success and failure buckets: failures from a completed family are not retried in
later families. Frozen base weights stay unchanged. Cumulative success/solved
statistics still include completed families; bucket sizes describe only the
current family. Each family end is checkpointed, including before a resume.

The six `configs/continual-valid-*-family-reset-*-qwen35-4b-det.yaml` presets compare
original ASCENT and five-tier top-3 on seen (140), unseen (134), and combined (274)
tasks using seed42 and deterministic algorithms. The `valid_seen_unseen` combined
manifest concatenates the existing seen block then unseen block within each
family, preserving their original seed42 orders and prefixing IDs with the source
split. There is no reset between seen and unseen inside a family; reset occurs
only on moving to the next family. Environment seeds retain the runner convention
`stream.seed + stream position` in each run. These are online adaptation results,
not frozen transfer evaluation.

For these 4B family-reset runs, `model.gpu_memory_gib: [22]` caps the single-GPU
PyTorch allocator at 22 GiB. Startup requires that budget plus 1 GiB free headroom.
Without an explicit single-GPU cap, the existing 24 GiB free-memory check remains.
