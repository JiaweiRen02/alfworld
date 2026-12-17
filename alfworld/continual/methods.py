"""Methods own retained state and step/episode adaptation policy."""
import copy
from .buckets import DMPO_REFERENCE
from .config import SFT_METHODS
from .cheatsheet import curator_messages, extract_cheatsheet, reference_message
from .plan_pruning import cached_teacher_plan, filtered_indices
from .prompting import action_only_history, initial_message, observation_message, system_message


class Method:
    def __init__(self, config, backend):
        self.config = config
        self.backend = backend
        self.history = []
        self.success_bucket = {}
        self.failure_bucket = {}
        self.preference_bucket = {}
        self.version = 0
        self.cheatsheet = ""
        self.cheatsheet_version = 0
        self.current_task = None
        # Capture the original adapter/optimizer before a resume loads adapted state.
        self.initial_backend = (copy.deepcopy(backend.state_dict())
                                if config.memory_scope == "task_type" and config.trains_parameters else None)

    def begin_task(self, task_type):
        reset = (self.config.memory_scope == "task_type" and self.current_task is not None
                 and self.current_task != task_type)
        if reset:
            self.history = []
            self.success_bucket = {}
            self.failure_bucket = {}
            self.preference_bucket = {}
            self.cheatsheet = ""
            self.version = self.cheatsheet_version = 0
            if self.initial_backend is not None:
                self.backend.load_state_dict(copy.deepcopy(self.initial_backend))
        self.current_task = task_type
        return reset

    def build_context(self, episode):
        messages = [system_message(self.config.action_mode, self.config.output_format)]
        if self.config.method == "dc-cumulative":
            messages.append(reference_message(self.cheatsheet))
        for previous in self.history:
            messages.extend(action_only_history(previous)
                            if self.config.history_format == "previous_action_only" else previous)
        messages.extend(episode.messages)
        if self.config.history_format == "action_only":
            messages = action_only_history(messages)
        return copy.deepcopy(messages)

    def observe_step(self, record):
        if self.config.method not in ("negative-ul", "projected-kl"):
            return None
        from .negative_ul import negative_reasons
        record["negative_feedback_reasons"] = negative_reasons(record)
        record["negative_feedback"] = bool(record["negative_feedback_reasons"])
        if not record["negative_feedback"]:
            return None
        result = (self.backend.projected_kl_step(record) if self.config.method == "projected-kl"
                  else self.backend.negative_ul_step(record))
        result["version_before"] = self.version
        if not result.get("skipped", False):
            self.version += 1
        result["version_after"] = self.version
        return result

    def retain_bucket_episode(self, episode, entry, attempt_dir, *, retry=False):
        """One entry per original stream instance; retries replace its latest trace."""
        position = episode.position
        previous = self.failure_bucket.get(position, {})
        record = {"entry": copy.deepcopy(entry),
                  "attempt_dir": attempt_dir, "seed": self.config.stream.seed + position,
                  "retry_count": previous.get("retry_count", 0) + int(retry)}
        if self.config.ascent.replay:
            if episode.outcome["success"]:
                self.failure_bucket.pop(position, None)
            else:
                self.failure_bucket[position] = record
            return
        record["episode"] = copy.deepcopy(episode.to_dict())
        if self.config.buckets.success_sampling == "relevant":
            from .buckets import task_metadata
            record["relevance"] = (copy.deepcopy(previous["relevance"]) if "relevance" in previous
                                   else task_metadata(self.config, entry))
        if episode.outcome["success"]:
            if retry and self.config.buckets.dmpo:
                # Preserve the failed rollout exactly as scored by the acting policy.
                self.preference_bucket[position] = {
                    "rejected_attempt": previous["attempt_dir"],
                    "rejected_steps": [{key: step[key] for key in ("input_token_ids", "output_token_ids")}
                                       for step in previous["episode"]["steps"]],
                }
            self.success_bucket[position] = record
            self.failure_bucket.pop(position, None)
        else:
            self.failure_bucket[position] = record

    def _compressed_turns(self, episode_id, steps, kept):
        """Encode each response under the task prompt and earlier retained exchanges."""
        if not kept:
            return []
        first = steps[0]
        messages = [system_message(self.config.action_mode, self.config.output_format),
                    initial_message(episode_id, first["observation"], first["admissible_commands"],
                                    self.config.action_mode)]
        turns = []
        for i in kept:
            context = action_only_history(messages) if self.config.history_format == "action_only" else messages
            _, _, prefix, _ = self.backend.prepare_input(context)
            step = steps[i]
            turns.append({"input_token_ids": prefix, "output_token_ids": step["output_token_ids"]})
            if i != kept[-1]:
                messages.append({"role": "assistant", "content": step["raw_output"]})
                messages.append(observation_message(step["feedback"], step["next_admissible_commands"],
                                                    self.config.action_mode, step["score"]))
        return turns

    def update_preferences(self):
        from .types import Episode

        pairs, positions, selections = [], [], []
        for position, pair in self.preference_bucket.items():
            if "chosen_steps" not in pair:
                entry = self.success_bucket[position]
                episode = Episode(**entry["episode"])
                if self.config.buckets.teacher_privilege == "success_record":
                    # Raw teacher privilege has no cached plan; DMPO still filters its chosen side.
                    kept = filtered_indices(episode.steps)
                else:
                    plan, _ = cached_teacher_plan(self.config, self.backend, episode, entry)
                    kept = plan["source_indices"]
                pair["chosen_steps"] = self._compressed_turns(episode.episode_id, episode.steps, kept)
                pair["chosen_indices"] = kept
            if pair["chosen_steps"]:
                pairs.append((pair["chosen_steps"], pair["rejected_steps"]))
                positions.append(position)
                selections.append({"position": position, "chosen_indices": pair["chosen_indices"],
                                   "rejected_turns": len(pair["rejected_steps"])})
        if not pairs:
            return {"kind": "dmpo", "skipped": True, "skip_reason": "empty_chosen_trajectories",
                    "pair_positions": [], "optimizer_steps": 0, "loss": None, "seconds": 0.0}
        result = self.backend.dmpo_update(pairs)
        before = self.version
        self.version += 1
        return {**result, "kind": "dmpo", "pair_positions": positions, "pair_turns": selections,
                "reference_policy": DMPO_REFERENCE, "reference_model_version": before,
                "version_before": before, "version_after": self.version}

    def sample_failures(self, current_position):
        import random
        cap = self.config.buckets.max_retries_per_task
        keys = [position for position, record in self.failure_bucket.items()
                if position != current_position and (cap is None or record["retry_count"] < cap)]
        return random.sample(keys, min(len(keys), self.config.buckets.retry_batch_size))

    def distill_recovery(self, episode):
        # An explicit singleton trains the recovered trajectory even with FIFO replay enabled.
        result = self.backend.distill_batch([episode])
        before = self.version
        if not result.get("skipped", False):
            self.version += 1
        return {**result, "kind": "ascent", "version_before": before, "version_after": self.version}

    def sample_successes(self, episode):
        import random
        keys = list(self.success_bucket)
        size = min(len(keys), self.config.buckets.train_batch_size)
        if self.config.buckets.success_sampling == "random":
            return random.sample(keys, size), {}
        from .buckets import RELEVANCE_POLICY, relevance_tier
        current = (self.success_bucket if episode.outcome["success"] else self.failure_bucket)[episode.position]
        query = current["relevance"]
        groups = {tier: [] for tier in range(1, 6)}
        for key in keys:
            groups[relevance_tier(query, self.success_bucket[key]["relevance"])].append(key)
        sampled, tiers = [], []
        for tier, candidates in groups.items():
            count = min(size - len(sampled), len(candidates))
            if count:
                sampled.extend(random.sample(candidates, count))
                tiers.extend([tier] * count)
            if len(sampled) == size:
                break
        return sampled, {"relevance_policy": RELEVANCE_POLICY,
                         "relevance_query": copy.deepcopy(query), "sampled_relevance_tiers": tiers,
                         "sampled_task_metadata": [copy.deepcopy(self.success_bucket[k]["relevance"])
                                                   for k in sampled]}

    def observe_group(self, episodes):
        from .grpo import standardize
        if (len(episodes) != self.config.grpo.num_rollouts
                or len({(e.episode_id, e.position) for e in episodes}) != 1):
            raise ValueError("Expected one complete GRPO group for the same task")
        rewards = [int(e.outcome["success"]) for e in episodes]
        advantages = standardize(rewards, self.config.grpo.advantage_eps)
        before = self.version
        if any(advantages):
            result = self.backend.grpo_group(episodes, advantages)
            self.version += 1
        else:
            result = dict(skipped=True, skip_reason="zero_reward_variance", optimizer_steps=0,
                          loss=None, clip_fraction=None, seconds=0.0)
        return dict(result, kind="online-grpo", rewards=rewards, advantages=advantages,
                    version_before=before, version_after=self.version)

    def observe_episode(self, episode):
        if self.config.method == "ascent-buckets":
            from .types import Episode
            sampled, sampling_info = self.sample_successes(episode)
            before = self.version
            entries = [self.success_bucket[k] for k in sampled]
            episodes = [Episode(**entry["episode"]) for entry in entries]
            plans = []
            if self.config.buckets.teacher_privilege != "success_record":
                for entry, source in zip(entries, episodes):
                    plan, cached = cached_teacher_plan(self.config, self.backend, source, entry)
                    plans.append({**plan, "cache_hit": cached})
            kwargs = {"records": [plan["prefix"] for plan in plans]} if plans else {}
            result = (self.backend.distill_batch(episodes, **kwargs) if sampled else
                {"skipped": True, "skip_reason": "empty_success_bucket",
                 "optimizer_steps": 0, "seconds": 0.0, "loss": None})
            if not result.get("skipped", False):
                self.version += 1
            if plans:
                result["teacher_plans"] = plans
            result.update(kind="ascent-buckets", sampled_positions=sampled,
                          success_sampling=self.config.buckets.success_sampling, **sampling_info,
                          version_before=before, version_after=self.version)
            return result
        if self.config.method in ("negative-ul", "projected-kl"):
            key = self.config.method.replace("-", "_") + "_update"
            updates = [s[key] for s in episode.steps if key in s]
            return {"kind": self.config.method, "optimizer_steps": sum(u["optimizer_steps"] for u in updates),
                    "negative_feedback_count": sum(s.get("negative_feedback", False) for s in episode.steps),
                    "seconds": sum(u["seconds"] for u in updates),
                    "version_after": self.version}

        if self.config.uses_icl:
            keep = self.config.window_episodes - 1
            messages = episode.messages
            if self.config.icl_success_only:
                messages = []
                if episode.outcome.get("success"):
                    # Runner messages: initial observation, (response, feedback)*, terminal.
                    # Drop each invalid action together with its resulting feedback.
                    for index, step in enumerate(episode.steps):
                        valid = (step["format_error"] is None and step["executed_action"] is not None
                                 and step["action"] in step["admissible_commands"])
                        if valid:
                            messages.extend(episode.messages[1 + 2 * index:3 + 2 * index])
                    if messages:
                        messages = [episode.messages[0], *messages, episode.messages[-1]]
            elif self.config.icl_nothing_happen_only:
                from .negative_ul import is_no_effect
                messages = []
                for index, step in enumerate(episode.steps):
                    if is_no_effect(step):
                        messages.extend(episode.messages[1 + 2 * index:3 + 2 * index])
                if messages:
                    messages = [episode.messages[0], *messages, episode.messages[-1]]
            if messages:
                if self.config.history_format in ("action_only", "previous_action_only"):
                    messages = action_only_history(messages)
                self.history.append(copy.deepcopy(messages))
            self.history = self.history[-keep:] if keep else []
        # Context retention and parameter updates are independent in ASCENT+ICL.
        if self.config.method == "dc-cumulative":
            before = self.cheatsheet
            version_before = self.cheatsheet_version
            messages = curator_messages(before, episode, self.config.cheatsheet_max_new_tokens)
            generation = self.backend.generate(messages, max_new_tokens=self.config.cheatsheet_max_new_tokens)
            replacement, error = extract_cheatsheet(generation)
            if replacement is not None:
                self.cheatsheet = replacement
                self.cheatsheet_version += 1
            return {"kind": "dc-cumulative", "accepted": error is None, "skip_reason": error,
                    "cheatsheet_before": before, "cheatsheet_after": self.cheatsheet,
                    "cheatsheet_version_before": version_before,
                    "cheatsheet_version_after": self.cheatsheet_version,
                    "messages": generation.input_messages if generation.input_messages is not None else messages,
                    "input_truncation": generation.input_truncation,
                    "prompt": generation.prompt, "raw_output": generation.text,
                    "input_token_ids": generation.input_ids, "output_token_ids": generation.output_ids,
                    "input_tokens": len(generation.input_ids), "output_tokens": len(generation.output_ids),
                    "generation_seconds": generation.seconds, "generation_truncated": generation.truncated,
                    "optimizer_steps": 0}
        elif self.config.is_distillation or self.config.method in SFT_METHODS:
            if self.config.method not in ("sft", "sft-negative-ul", "sdpo") and not episode.outcome["success"]:
                return {"kind": "ascent" if self.config.is_ascent else self.config.method,
                        "skipped": True, "skip_reason": "unsuccessful_episode",
                        "optimizer_steps": 0, "seconds": 0.0, "loss": None,
                        "version_before": self.version, "version_after": self.version}
            result = (self.backend.sft_episode(episode) if self.config.method in SFT_METHODS
                      else self.backend.distill_episode(episode))
            result["version_before"] = self.version
            if not result.get("skipped", False):
                self.version += 1
            result["version_after"] = self.version
            return result
        elif self.config.is_ntp:
            if (self.config.method == "history-ntp-assistant-success"
                    and not episode.outcome["success"]):
                return {"skipped": True, "skip_reason": "unsuccessful_episode",
                        "optimizer_steps": 0, "seconds": 0.0, "loss": None,
                        "version_before": self.version, "version_after": self.version}
            messages = [system_message(self.config.action_mode, self.config.output_format), *episode.messages]
            result = self.backend.train_episode(messages)
            result["version_before"] = self.version
            if not result.get("skipped", False):
                self.version += 1
            result["version_after"] = self.version
            return result
        return None

    def state_dict(self):
        state = {"history": self.history, "version": self.version, "current_task": self.current_task}
        if self.config.method == "dc-cumulative":
            state.update(cheatsheet=self.cheatsheet, cheatsheet_version=self.cheatsheet_version)
        if self.config.method == "ascent-buckets":
            state["success_bucket"] = copy.deepcopy(self.success_bucket)
        if self.config.uses_failure_bucket:
            state["failure_bucket"] = copy.deepcopy(self.failure_bucket)
        if self.config.buckets.dmpo:
            state["preference_bucket"] = copy.deepcopy(self.preference_bucket)
        return state

    def load_state_dict(self, state):
        self.success_bucket = copy.deepcopy(state.get("success_bucket", {}))
        self.failure_bucket = copy.deepcopy(state.get("failure_bucket", {}))
        self.preference_bucket = copy.deepcopy(state.get("preference_bucket", {}))
        self.history = state["history"]
        self.version = state["version"]
        self.cheatsheet = state.get("cheatsheet", "")
        self.cheatsheet_version = state.get("cheatsheet_version", 0)
        self.current_task = state.get("current_task")
