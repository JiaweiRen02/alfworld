# ALFWorld experiment summary, December 10–17, 2026

As of **2026-12-17 07:48 UTC**, **20 of the 23 evaluation runs** launched since December 10 had finished. Three had partial results. Four more runs launched on December 9 and listed in the [previous report](2026-12-10-runs-summary.md) finished during this period. This report covers **27 runs** in total, counting each run once across restarts and local mirrors.

## Key findings

- **Without retries**, DC-Cumulative with the new prompt had the highest success rate among completed UnseenNoPick runs at both model sizes. The 4B and 9B models each solved **69/110 tasks (62.7%)**. They solved 47 tasks in common and 22 each that the other model missed.
- **With retries**, 4B Top-3 + DMPO with actions only solved the most UnseenNoPick tasks overall at **90/110 (81.8%)**. The 9B version solved more tasks on the first pass (73 vs. 65) but finished two tasks behind while using 1,866 fewer environment steps.
- **The new DC prompt** improved the 4B score on the full six-family unseen stream from **57/134 to 99/134**. Clean and Light accounted for 32 of the additional successes. Invalid tags caused 119 rejected cheatsheet updates with the original prompt and none with the new prompt.
- **New-SFT** solved 3 fewer UnseenNoPick tasks than Memoryless at 4B and 5 fewer at 9B. Section 4 reports interim results for Online GRPO and SDPO.

## How to read the results

All evaluation runs used Qwen3.5, seed 42, a fixed task order grouped by family, ReAct output, admissible actions, and at most 50 action attempts per episode. Online methods carried state across task families unless explicitly reset. Each run used a single seed, so the comparisons describe these runs only.

- **First-pass success** counts tasks solved on the first episode. Retries and updates on earlier tasks can affect later first-pass results. **Solved including retries** counts each successful task ID once across all episodes. The retry fraction uses the number of extra episodes as its denominator.
- **Steps** count `environment_calls`. Total steps include the first pass and retries. Teacher plan verification, cheatsheet generation, and training costs are excluded. A format error consumes an action attempt without calling the environment. The tables count format errors on the first pass only.
- **NoPick** removes simple pick-and-place tasks (Pick) and retains examining objects under a light (Light), cleaning (Clean), heating (Heat), cooling (Cool), and placing two objects (Pick2). [UnseenNoPick](../configs/manifests/unseennopick.task_blocked.seed42.json) contains 110 tasks and [SeenNoPick](../configs/manifests/seennopick.task_blocked.seed42.json) contains 105. Each stream starts independently at its first Light task.

## 1. UnseenNoPick at 4B and 9B

### One episode per task with greedy decoding

Memoryless treats each episode independently. ASCENT uses online self-distillation after a success. DC-Cumulative (DC) revises a text cheatsheet after each episode using feedback from successes and failures. New-SFT takes two supervised optimization steps on valid responses from each successful trajectory. It took 84 optimizer steps at 4B and 110 at 9B.

| Start | Model and method | First-pass success | First-pass steps, total (mean) | First-pass format errors |
|---|---|---:|---:|---:|
| 12-11 | [4B Memoryless](../runs/unseennopick-memoryless-4b-seed42/) | 45/110 (40.9%) | 4,008 (36.44) | 115 |
| 12-11 | [4B ASCENT](../runs/unseennopick-ascent-4b-seed42/) | 51/110 (46.4%) | 3,844 (34.95) | 1 |
| 12-16 | [4B DC (new prompt)](../runs/unseennopick-dc-cumulative-newprompt-4b-seed42/) | 69/110 (62.7%) | 3,286 (29.87) | 60 |
| 12-16 | [4B New-SFT](../runs/unseennopick-new-sft-4b-seed42/) | 42/110 (38.2%) | 4,273 (38.85) | 57 |
| 12-13 | [9B Memoryless](../runs/unseennopick-memoryless-9b-seed42/) | 60/110 (54.5%) | 3,407 (30.97) | 147 |
| 12-13 | [9B ASCENT](../runs/unseennopick-ascent-9b-seed42/) | 59/110 (53.6%) | 3,578 (32.53) | 1 |
| 12-16 | [9B DC (new prompt)](../runs/unseennopick-dc-cumulative-newprompt-9b-seed42/) | 69/110 (62.7%) | 2,728 (24.80) | 306 |
| 12-16 | [9B New-SFT](../runs/unseennopick-new-sft-9b-seed42/) | 55/110 (50.0%) | 3,757 (34.15) | 8 |

With the new prompt, DC solved 24 more tasks than Memoryless at 4B and 9 more at 9B. The 4B model accepted 65/110 cheatsheet updates and the 9B model accepted 92/110. Truncated outputs caused the models to retain their previous cheatsheets in the remaining 45 and 18 episodes, respectively.

The identical overall scores hide large differences by family. Across Heat and Cool, 4B solved 38/44 tasks and 9B solved 17/44. On Clean, 4B solved only 1/31 and 9B solved 17/31.

### Up to 3 retries per task

After each primary episode, ASCENT Replay randomly selects up to 3 previously failed tasks and distills each successful retry separately. Top-3 selects up to 3 relevant successful trajectories. Its teacher receives plans with invalid actions, actions that had no effect, and consecutive duplicates removed. DMPO pairs each successful retry with the most recent failure on that task. If a batch contains any successful retries, DMPO takes one optimization step over all accumulated pairs. Both methods defer retries of newly failed tasks until the next task.

| Start | Model and method | First-pass success | First-pass steps, total (mean) | Retry successes / attempts | Retry steps | Solved incl. retries | Total steps | First-pass format errors |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 12-12 | [4B ASCENT Replay](../runs/unseennopick-ascent-replay-retry3-4b-seed42/) | 57/110 (51.8%) | 3,728 (33.89) | 26/122 | 5,319 | 83/110 (75.5%) | 9,047 | 0 |
| 12-10 | [4B Top-3 + DMPO (actions only)](../runs/unseennopick-top3-filtered-dmpo-retry3-4b-seed42/) | 65/110 (59.1%) | 3,224 (29.31) | 25/107 | 4,475 | 90/110 (81.8%) | 7,699 | 110 |
| 12-11 | [4B Top-3 + DMPO (reasoning and actions)](../runs/unseennopick-top3-filtered-dmpo-retry3-reasoning-action-4b-seed42/) | 43/110 (39.1%) | 3,386 (30.78) | 33/153 | 5,794 | 76/110 (69.1%) | 9,180 | 734 |
| 12-13 | [9B ASCENT Replay](../runs/unseennopick-ascent-replay-retry3-9b-seed42/) | 69/110 (62.7%) | 3,459 (31.45) | 14/106 | 4,963 | 83/110 (75.5%) | 8,422 | 0 |
| 12-13 | [9B Top-3 + DMPO (actions only)](../runs/unseennopick-top3-filtered-dmpo-retry3-9b-seed42/) | 73/110 (66.4%) | 2,696 (24.51) | 15/83 | 3,137 | 88/110 (80.0%) | 5,833 | 261 |

- **Adding reasoning to the 4B teacher plans** reduced first-pass successes by 22 and total tasks solved by 14 while adding 46 retries. First-pass format errors rose from 110 to 734, including 413 on Pick2. First-pass success on Pick2 fell from 16/17 to 6/17. [Paired run comparison](../runs/launches/unseennopick-top3-filtered-dmpo-retry3-reasoning-action-4b-seed42/comparison.json)
- **Top-3 + DMPO with actions only** solved 7 more tasks in 1,348 fewer steps than ASCENT Replay at 4B. At 9B it solved 5 more tasks in 2,589 fewer steps. The methods also differ in trajectory selection, teacher input, and update rules, so this comparison cannot isolate the effect of DMPO.

### Results by task family

Column headers give the number of tasks in each family. A single number gives the success count without retries. An arrow shows first-pass successes → total tasks solved including retries.

| Model and method | Light /18 | Clean /31 | Heat /23 | Cool /21 | Pick2 /17 |
|---|---:|---:|---:|---:|---:|
| 4B Memoryless | 10 | 7 | 5 | 10 | 13 |
| 4B ASCENT | 8 | 11 | 5 | 12 | 15 |
| 4B DC (new prompt) | 17 | 1 | 19 | 19 | 13 |
| 4B New-SFT | 9 | 2 | 9 | 11 | 11 |
| 4B ASCENT Replay | 9 → 15 | 14 → 22 | 5 → 11 | 13 → 18 | 16 → 17 |
| 4B Top-3 + DMPO (actions only) | 12 → 16 | 19 → 23 | 6 → 15 | 12 → 19 | 16 → 17 |
| 4B Top-3 + DMPO (reasoning and actions) | 14 → 18 | 8 → 11 | 8 → 16 | 7 → 16 | 6 → 15 |
| 9B Memoryless | 17 | 9 | 10 | 9 | 15 |
| 9B ASCENT | 14 | 14 | 12 | 7 | 12 |
| 9B DC (new prompt) | 18 | 17 | 12 | 5 | 17 |
| 9B New-SFT | 14 | 15 | 7 | 5 | 14 |
| 9B ASCENT Replay | 15 → 16 | 16 → 20 | 16 → 21 | 7 → 11 | 15 → 15 |
| 9B Top-3 + DMPO (actions only) | 14 → 16 | 19 → 22 | 11 → 18 | 13 → 16 | 16 → 16 |

## 2. SeenNoPick at 4B

All three runs started on December 12 and used the same task order. ASCENT Replay had the most first-pass successes, 16 more than standard ASCENT. Top-3 + DMPO solved 11 fewer tasks than Replay on the first pass but recovered 14 more through retries, finishing 3 tasks ahead. It solved 6 more Clean tasks and 3 fewer tasks each on Heat and Cool.

| Start | Model and method | First-pass success | First-pass steps, total (mean) | Retry successes / attempts | Retry steps | Solved incl. retries | Total steps | First-pass format errors |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 12-12 | [4B ASCENT](../runs/seennopick-ascent-4b-seed42/) | 44/105 (41.9%) | 3,741 (35.63) | — | — | 44/105 (41.9%) | 3,741 | 1 |
| 12-12 | [4B ASCENT Replay](../runs/seennopick-ascent-replay-retry3-4b-seed42/) | 60/105 (57.1%) | 3,164 (30.13) | 18/109 | 4,807 | 78/105 (74.3%) | 7,971 | 0 |
| 12-12 | [4B Top-3 + DMPO (actions only)](../runs/seennopick-top3-filtered-dmpo-retry3-4b-seed42/) | 49/105 (46.7%) | 2,871 (27.34) | 32/122 | 4,161 | 81/105 (77.1%) | 7,032 | 554 |

| Model and method | Light /13 | Clean /27 | Heat /16 | Cool /25 | Pick2 /24 |
|---|---:|---:|---:|---:|---:|
| 4B ASCENT | 3 | 8 | 3 | 12 | 18 |
| 4B ASCENT Replay | 6 → 9 | 11 → 17 | 5 → 9 | 18 → 21 | 20 → 22 |
| 4B Top-3 + DMPO (actions only) | 5 → 11 | 15 → 23 | 2 → 6 | 10 → 18 | 17 → 23 |

## 3. Full six-family `valid_unseen` comparisons at 4B

The [full stream](../configs/manifests/valid_unseen.task_blocked.seed42.json) starts with 24 simple pick-and-place tasks. All four runs disabled retries. Family columns show first-pass success counts. Only the Top-3 run with original success records reset the model and replay buckets at each family boundary.

| Start | Model and method | First-pass success | First-pass steps, total (mean) | Pick /24 | Light /18 | Clean /31 | Heat /23 | Cool /21 | Pick2 /17 | First-pass format errors |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 12-10 | [4B Memoryless](../runs/valid-unseen-task-blocked-memoryless-qwen35-4b-det-seed42-20261210T024820Z/) | 64/134 (47.8%) | 4,551 (33.96) | 23 | 8 | 7 | 3 | 12 | 11 | 100 |
| 12-10 | [4B DC (original prompt)](../runs/valid-unseen-task-blocked-dc-cumulative-qwen35-4b-det-seed42-20261210T022315Z/) | 57/134 (42.5%) | 4,755 (35.49) | 24 | 5 | 5 | 1 | 16 | 6 | 91 |
| 12-11 | [4B DC (new prompt)](../runs/valid-unseen-task-blocked-dc-cumulative-newprompt-qwen35-4b-det-seed42-20261211T014310Z/) | 99/134 (73.9%) | 3,518 (26.25) | 23 | 17 | 25 | 2 | 16 | 16 | 22 |
| 12-10 | [4B Top-3 (original success records)](../runs/valid-unseen-top3-success_record-4b-seed42-20261210T084011Z/) | 85/134 (63.4%) | 4,108 (30.66) | 24 | 10 | 14 | 15 | 10 | 12 | 20 |

### DC prompt changes and rejected updates

The [new prompt](../alfworld/continual/cheatsheet.py) (`4177ce5`) wraps the previous cheatsheet in `<cheatsheet>` tags and asks the model to start and end its response with the same pair of tags. The runs used identical configurations apart from their output directories, with a limit of 2,048 tokens per cheatsheet. The new prompt solved 50 tasks the original missed, while the original solved 8 the new one missed. The net gain was 42 tasks (31.3 percentage points) with 1,237 fewer environment steps.

| 4B DC | Accepted updates | Invalid tags | Truncated outputs | Total tokens generated for cheatsheets |
|---|---:|---:|---:|---:|
| Original prompt | 8/134 | 119 | 7 | 172,473 |
| New prompt | 74/134 | 0 | 60 | 251,797 |

**Running NoPick independently changes the environment seeds and the adaptation history.** Removing Pick from the full-stream results leaves 76/110 for DC with the new prompt and 41/110 for Memoryless. Independent NoPick runs scored 69/110 and 45/110, respectively. Task IDs and relative order match, but the [runner](../alfworld/continual/runner.py) initializes each environment with `seed + position`. Removing the initial tasks shifts every subsequent position and seed. It also changes the cheatsheet DC has when Light begins.

The December 10 **Top-3 run with original success records** scored 85/134. The [two matched runs in the previous report](2026-12-10-runs-summary.md) scored 91/134 with filtered plans and 85/134 with reflected plans. Only the December 10 run counts toward this period’s total.

## 4. UnseenNoPick runs in progress

The rates below use only complete tasks saved in `commit.json`. Each run covers either part of Light or all of Light and part of Clean. These results do not establish performance across the full stream.

### Online GRPO, launched December 16

The policy stays fixed while sampling 4 rollouts per task at temperature 1.0. First-rollout success uses the first sample for each task. Overall rollout success pools all samples. A task counts toward pass@4 if at least one rollout succeeds. Only groups with both successes and failures trigger an update, with two optimizer steps each. The sampling budget and decoding strategy differ from the greedy runs.

| Model | Progress | First rollout success | Overall rollout success | pass@4 | Groups updated | Optimizer steps | First rollout steps | Steps across all rollouts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [4B](../runs/unseennopick-online-grpo-4b-seed42/) | 30/110 | 18/30 (60.0%) | 77/120 (64.2%) | 27/30 (90.0%) | 18 | 36 | 881 | 3,539 |
| [9B](../runs/unseennopick-online-grpo-9b-seed42/) | 40/110 | 27/40 (67.5%) | 109/160 (68.1%) | 36/40 (90.0%) | 19 | 38 | 917 | 3,944 |

On the same first 30 tasks (18 Light and 12 Clean), both models achieved **27/30** at pass@4. The 4B and 9B models recorded 18 and 20 first-rollout successes, respectively. Across all rollouts, they achieved 77/120 and 85/120 successes in 3,539 and 2,739 environment steps.

### SDPO, launched December 17

[4B single-rollout SDPO](../runs/unseennopick-sdpo-4b-seed42/) builds the teacher context from the episode’s successful responses or failure feedback. It can update after either outcome. The first launch ran out of GPU memory. After resuming, the run saved **10/110** tasks, all Light, with **0/10** successes, 496 environment steps, and 20 optimizer steps. Both 4B Memoryless and ASCENT scored 5/10 on those same tasks.

The log showed a success on task 13, beyond the saved checkpoint at the time of this snapshot. The [9B evaluation](../configs/continual-unseennopick-sdpo-9b-seed42.yaml) was queued behind 4B and had yet to start, so it is excluded from the 23 new runs.

## 5. Final results for the four runs launched December 9

These 4B runs finished on December 10–11. All used six-family streams, carried state across families, and used Top-3 reflected plans with up to 5 retries per task. The base model pruned successful plans, and the teacher adopted a shorter plan only if replay succeeded. Under the earlier retry rule, a task could be retried immediately after its first failure.

| Start | Model and method | First-pass success | First-pass steps, total (mean) | Retry successes / attempts | Retry steps | Solved incl. retries | Total steps | First-pass format errors |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 12-09 | [4B seen (reflected plans)](../runs/valid-seen-top3-reflected-replay-stream-retry5-4b-seed42-20261209T020410Z/) | 92/140 (65.7%) | 3,363 (24.02) | 30/152 | 6,341 | 122/140 (87.1%) | 9,704 | 98 |
| 12-09 | [4B seen (reflected plans) + DMPO](../runs/valid-seen-top3-reflected-replay-dmpo-stream-retry5-4b-seed42-20261209T025231Z/) | 87/140 (62.1%) | 2,771 (19.79) | 34/166 | 5,677 | 121/140 (86.4%) | 8,448 | 868 |
| 12-09 | [4B unseen (reflected plans)](../runs/valid-unseen-top3-reflected-replay-stream-retry5-4b-seed42-20261209T020410Z/) | 86/134 (64.2%) | 3,368 (25.13) | 27/166 | 7,010 | 113/134 (84.3%) | 10,378 | 116 |
| 12-09 | [4B unseen (reflected plans) + DMPO](../runs/valid-unseen-top3-reflected-replay-dmpo-stream-retry5-4b-seed42-20261209T025231Z/) | 71/134 (53.0%) | 1,666 (12.43) | 34/221 | 3,121 | 105/134 (78.4%) | 4,787 | 2,205 |

With DMPO, the seen run solved 5 fewer tasks on the first pass and 1 fewer overall. The unseen run solved 15 fewer on the first pass and 8 fewer overall. On unseen, format errors consumed 2,205 of 3,871 first-pass action attempts (57.0%), leaving only 1,666 environment calls. Environment steps alone therefore understate the cost of invalid generations.

## 6. Short validation runs and data checks

Five additional runs used real models on small samples with low step limits. They tested training and checkpoint recovery and are excluded from the evaluation totals.

| Date | Model and method | Tasks × step limit | Result |
|---|---|---:|---|
| 12-16 | 4B New-SFT | 2 × 8 | 0/2, 16 environment steps |
| 12-16 | 4B New-SFT | 2 × 16 | 1/2, 23 environment steps, 2 optimizer steps |
| 12-16 | 4B Online GRPO | 2 × 8 | First rollout 0/2, all rollouts 1/8, pass@4 of 1/2, 61 environment steps |
| 12-17 | 4B and 9B SDPO | 1 × 3 each | Both scored 0/1 and took 2 optimizer steps each, confirming updates after failure |

Local validation records are in `/tmp/alf-grpo-check/` and `/tmp/alfworld-sdpo-s0CXMqRn/`. Additional tests replayed successful trajectories, constructed groups with mixed rewards, and used a mock backend to check parameter updates, optimizer recovery, and scheduling. These tests are excluded from model scores. [Checkpoint recovery log](../runs/launches/unseennopick-training-20261216/checkpoint-test.log)

Method names link to local directories under `runs/`. The report does not include the raw artifacts.

- Task IDs and order matched `manifest.json`. Success counts, format errors, and environment steps were recalculated from `commit.json.completed`.
- For all 24 completed runs, each row in `episodes.csv` was checked against the saved results. Overall success rates and per-family counts matched `summary.json`.
- Retry outcomes matched `retests.json` after checking unique solved task IDs. DC update decisions were checked against each episode’s `update.json`. GRPO metrics were recalculated from the individual `rollouts` in each group.
