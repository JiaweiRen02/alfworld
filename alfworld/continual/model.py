"""Local Transformers backend and an explicitly labeled control-flow test backend."""
import hashlib
import json
from pathlib import Path
import time
from .types import Generation
from .negative_ul import NegativeULTrainer, build_sample, candidates_for
from .projected_kl import ProjectedKLTrainer
from .training import NTPTrainer
from .grpo import GRPOTrainer
from .ascent import AscentTrainer, AscentReplayBuffer, success_record, current_episode_training_steps
from .tt_opsd import turn_records
from .sdpo import distill_sdpo, teacher_records as sdpo_records
from .sft import SFTTrainer, build_samples
from .sft_negative_ul import JointTrainer, build_joint_sample, positive_error, unique_negatives
from .trajectory_sft import TrajectorySFTTrainer, build_trajectory
from .context import fit_context


def layer_device_map(num_layers, devices):
    """Keep each decoder layer intact and place contiguous blocks on each GPU."""
    if num_layers < len(devices):
        raise ValueError("More GPUs than decoder layers")
    mapping = {"model.embed_tokens": devices[0], "model.rotary_emb": devices[0],
               "model.norm": devices[-1], "lm_head": devices[0]}
    for index in range(num_layers):
        mapping[f"model.layers.{index}"] = devices[index * len(devices) // num_layers]
    return mapping


def place_layers_for_training(model, device_map):
    """Use autograd-preserving transfers, with all parameters resident on GPUs.

    Unlike Accelerate's inference/offload hooks, these pre-hooks execute normally
    during forward and gradient-checkpoint recomputation. Hybrid caches stay as
    objects; each layer initializes its own cache tensors on its local device.
    """
    import torch
    from functools import partial

    def move(value, device):
        if isinstance(value, torch.Tensor):
            return value.to(device)
        if isinstance(value, tuple):
            return tuple(move(item, device) for item in value)
        if isinstance(value, list):
            return [move(item, device) for item in value]
        if isinstance(value, dict):
            return {key: move(item, device) for key, item in value.items()}
        return value

    def move_inputs(module, args, kwargs, *, device):
        return move(args, device), move(kwargs, device)

    if hasattr(model, "_training_placement_hooks"):
        raise ValueError("Training placement has already been installed")
    if any(not str(device).startswith("cuda:") for device in device_map.values()):
        raise ValueError("Training layer placement requires explicit CUDA devices")
    handles = []
    for name, device in device_map.items():
        module = model.get_submodule(name)
        module.to(device)
        handles.append(module.register_forward_pre_hook(
            partial(move_inputs, device=device), with_kwargs=True,
        ))
    model._training_placement_hooks = handles
    model.hf_device_map = dict(device_map)
    return model


class HFBackend:
    def __init__(self, config, model=None, tokenizer=None):
        import torch
        from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForCausalLM
        self.config = config
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(config.model.path, local_files_only=True)
        if model is None:
            if not config.model.device.startswith("cuda") or not torch.cuda.is_available():
                raise RuntimeError("The HF backend requires a CUDA device; use --backend mock for CPU control-flow tests")
            device_map = {"": config.model.device}
            if config.model.devices:
                config.validate()
                available = []
                for index, device in enumerate(config.model.devices):
                    free, total = torch.cuda.mem_get_info(device)
                    cap = free - 3 * 1024**3
                    if config.model.gpu_memory_gib:
                        cap = min(cap, config.model.gpu_memory_gib[index] * 1024**3)
                    if cap < 8 * 1024**3:
                        raise RuntimeError(f"Insufficient memory on {device} after reserving 3 GiB")
                    torch.cuda.set_per_process_memory_fraction(cap / total, device)
                    available.append(cap)
                if sum(available) < 24 * 1024**3:
                    raise RuntimeError("Less than 24 GiB available across selected GPUs")
                architecture = AutoConfig.from_pretrained(config.model.path, local_files_only=True)
                architecture = getattr(architecture, "text_config", architecture)
                device_map = layer_device_map(architecture.num_hidden_layers, config.model.devices)
            else:
                free, total = torch.cuda.mem_get_info(config.model.device)
                if config.model.gpu_memory_gib:
                    # An explicit budget supports smaller models on shared GPUs.
                    # Reserve 1 GiB outside PyTorch's allocator; never take more
                    # than the requested budget or silently shrink the model.
                    config.validate()
                    cap = config.model.gpu_memory_gib[0] * 1024**3
                    if cap + 1024**3 > free:
                        raise RuntimeError("Insufficient free GPU memory for the requested cap plus 1 GiB headroom")
                    torch.cuda.set_per_process_memory_fraction(cap / total, config.model.device)
                elif free < 24 * 1024**3:
                    raise RuntimeError("Less than 24 GiB GPU memory is free. No quantization or device fallback is applied.")
            # Stage distillation weights on CPU only during loading, then install native
            # autograd-aware layer placement. No CPU/disk offload runs at training time.
            native_parallel = config.is_distillation and bool(config.model.devices)
            model, loading = Qwen3_5ForCausalLM.from_pretrained(
                config.model.path, local_files_only=True, dtype=torch.bfloat16,
                device_map={"": "cpu"} if native_parallel else device_map, output_loading_info=True,
            )
            if loading.get("missing_keys") or loading.get("mismatched_keys") or loading.get("error_msgs"):
                raise RuntimeError(f"Incomplete model load: {loading}")
            unexpected = loading.get("unexpected_keys", [])
            if any("visual" not in key and "vision" not in key and "mtp" not in key for key in unexpected):
                raise RuntimeError(f"Unexpected language-model weights: {unexpected}")
        if config.is_distillation and config.model.devices:
            config.validate()
            architecture = getattr(model.config, "text_config", model.config)
            place_layers_for_training(model, layer_device_map(architecture.num_hidden_layers, config.model.devices))
        self.model = model
        self.trainer = None
        self.target_modules = []
        self.model.requires_grad_(False)
        if config.trains_parameters:
            training = config.ascent if config.is_distillation else config.training
            from peft import LoraConfig, get_peft_model
            self.model = get_peft_model(model, LoraConfig(
                task_type="CAUSAL_LM", r=training.rank,
                lora_alpha=training.alpha, lora_dropout=training.dropout,
                target_modules=(["down_proj"] if config.is_ascent or config.is_tt_opsd else
                                ["gate_proj", "up_proj", "down_proj"]
                                if config.method in ("negative-ul", "projected-kl") else "all-linear"),
                exclude_modules=["lm_head"], bias="none",
            ))
            self.target_modules = [name for name, module in self.model.named_modules() if hasattr(module, "lora_A")]
            if not self.target_modules:
                raise RuntimeError("LoRA matched no modules")
            self.trainer = (AscentTrainer(self.model, training, current_policy_teacher=config.method == "sdpo")
                            if config.is_distillation
                            else GRPOTrainer(self.model, training, config.grpo) if config.method == "online-grpo"
                            else ProjectedKLTrainer(self.model, training, config.projected_kl) if config.method == "projected-kl"
                            else NegativeULTrainer(self.model, training) if config.method == "negative-ul"
                            else JointTrainer(self.model, training, config.sft) if config.method == "sft-negative-ul"
                            else TrajectorySFTTrainer(self.model, training, config.sft)
                            if config.method in ("new-sft", "sft")
                            else SFTTrainer(self.model, training, config.sft,
                                            self.tokenizer.pad_token_id or self.tokenizer.eos_token_id)
                            if config.method == "success-only-sft"
                            else NTPTrainer(self.model, training))
        self.model.eval()
        self.model.config.use_cache = True

    def _render(self, messages, generation):
        # Some Qwen templates strip <think> regions from earlier assistant text.
        # Protect message bodies so even malformed raw generations remain exact.
        protected = []
        replacements = {}
        for i, message in enumerate(messages):
            marker = f"ALFWORLD_BODY_{i}_" + hashlib.sha256(message["content"].encode()).hexdigest()
            replacements[marker] = message["content"]
            protected.append({**message, "content": marker})
        text = self.tokenizer.apply_chat_template(
            protected, tokenize=False, add_generation_prompt=generation, enable_thinking=False,
        )
        if getattr(getattr(self, "config", None), "method", None) == "new-sft":
            # Qwen omits the empty think block for historical assistant turns,
            # but includes it in the generation prompt. Whole-trajectory SFT must
            # see the same prefix at EVERY response, including previous turns.
            # Modify protected template text only, never user/assistant bodies.
            header = "<|im_start|>assistant\n"
            for message in protected:
                if message["role"] == "assistant":
                    marker = message["content"]
                    text = text.replace(header + marker,
                                        header + "<think>\n\n</think>\n\n" + marker)
        # Replace in one pass so text inside a body can never trigger a second replacement.
        import re
        pattern = "|".join(re.escape(marker) for marker in replacements)
        spans, parts = [], []
        cursor = length = 0
        roles = {marker: message["role"] for marker, message in zip(replacements, messages)}
        for match in re.finditer(pattern, text):
            prefix, body = text[cursor:match.start()], replacements[match[0]]
            parts.extend((prefix, body))
            length += len(prefix)
            if roles[match[0]] == "assistant":
                spans.append((length, length + len(body)))
            length += len(body)
            cursor = match.end()
        parts.append(text[cursor:])
        return "".join(parts), spans

    def serialize(self, messages, generation):
        text, _ = self._render(messages, generation)
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        return text, ids

    def prepare_input(self, messages, *, max_new_tokens=None):
        """Render/bound a prompt identically for generation and local training context."""
        max_new_tokens = self.config.model.max_new_tokens if max_new_tokens is None else max_new_tokens
        text_config = getattr(self.model.config, "text_config", self.model.config)
        maximum = min(self.config.model.max_input_tokens, text_config.max_position_embeddings - max_new_tokens)
        if maximum < 1:
            raise ValueError("Output budget exceeds model context length and leaves no input space")
        return fit_context(
            messages, maximum, self.serialize, self.tokenizer, self.config.model.context_overflow)

    def generate(self, messages, *, max_new_tokens=None):
        return self.generate_batch([messages], max_new_tokens=max_new_tokens)[0]

    def generate_batch(self, conversations, *, max_new_tokens=None):
        if not conversations:
            return []
        budget = self.config.model.max_new_tokens if max_new_tokens is None else max_new_tokens
        prepared = [self.prepare_input(messages, max_new_tokens=budget) for messages in conversations]
        return self._generate_prepared(prepared, budget)

    def _generate_prepared(self, prepared, budget):
        import torch
        try:
            return self._generate_rows(prepared, budget)
        except torch.OutOfMemoryError:
            if len(prepared) == 1:
                raise
        # Leave the exception handler first so the failed generation's KV cache is released.
        mid = len(prepared) // 2
        return self._generate_prepared(prepared[:mid], budget) + self._generate_prepared(prepared[mid:], budget)

    def _generate_rows(self, prepared, budget):
        import torch
        width = max(len(ids) for _, _, ids, _ in prepared)
        device = next(self.model.parameters()).device
        eos = self.tokenizer.eos_token_id
        pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else eos
        inputs = torch.tensor([[pad] * (width - len(ids)) + ids for _, _, ids, _ in prepared], device=device)
        mask = torch.tensor([[0] * (width - len(ids)) + [1] * len(ids) for _, _, ids, _ in prepared], device=device)
        start = time.perf_counter()
        sampling = {"do_sample": False}
        if self.config.method == "online-grpo":
            sampling.update(do_sample=True, temperature=self.config.grpo.temperature,
                            top_k=0, top_p=1.0, repetition_penalty=1.0)
        with torch.inference_mode():
            output = self.model.generate(
                input_ids=inputs, attention_mask=mask, max_new_tokens=budget, **sampling,
                use_cache=True, eos_token_id=eos, pad_token_id=pad,
            )
        rows = output[:, width:].tolist()
        seconds = time.perf_counter() - start
        generations = []
        for tokens, (messages, text, ids, truncation) in zip(rows, prepared):
            # Finished rows are padded by generate until the last active row ends.
            if eos in tokens:
                tokens = tokens[:tokens.index(eos) + 1]
            truncated = len(tokens) >= budget and tokens[-1] != eos
            decoded = self.tokenizer.decode(tokens[:-1] if tokens[-1] == eos else tokens,
                                            skip_special_tokens=False)
            generations.append(Generation(decoded, text, ids, tokens, seconds, truncated, truncation, messages))
        return generations

    def generate_base_plan(self, messages):
        training = self.model.training
        try:
            self.model.eval()
            with self.model.disable_adapter():
                return self.generate(messages, max_new_tokens=512)
        finally:
            self.model.train(training)

    def projected_kl_step(self, record):
        return self.negative_ul_step(record)

    def negative_ul_step(self, record):
        architecture = getattr(self.model.config, "text_config", self.model.config)
        sample, reason = build_sample(record, self.tokenizer, architecture.max_position_embeddings)
        if sample is None:
            return {"kind": self.config.method, "skipped": True, "skip_reason": reason,
                    "optimizer_steps": 0, "seconds": 0.0, "loss": None}
        return {"kind": self.config.method, **self.trainer.train_sample(sample), "sample": sample}

    def train_episode(self, messages):
        if self.trainer is None:
            raise RuntimeError("Training requested without a LoRA trainer")
        text, spans = self._render(messages, False)
        if self.config.assistant_only:
            encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
            ids = encoded["input_ids"]
            # Only tokens wholly inside raw assistant bodies are prediction targets.
            labels = [token if end > start and any(a <= start and end <= b for a, b in spans)
                      else -100 for token, (start, end) in zip(ids, encoded["offset_mapping"])]
        else:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            labels = list(ids)
        if labels:
            labels[0] = -100
        result = self.trainer.train(ids, labels)
        result.update(training_text=text, training_token_ids=ids, training_labels=labels,
                      loss_scope="assistant" if self.config.assistant_only else "full")
        return result

    def grpo_group(self, episodes, advantages):
        return self.trainer.train_group(episodes, advantages)

    def sft_episode(self, episode):
        if self.config.method in ("new-sft", "sft", "sft-negative-ul") and any(
                s.get("input_truncation", {}).get("dropped_messages", 0)
                or s.get("input_truncation", {}).get("truncated_content_tokens", 0)
                for s in episode.steps):
            # Whole-trajectory training cannot reproduce a truncated rollout
            # prefix. Finish inference, but explicitly skip this episode's update.
            return {"kind": self.config.method, "skipped": True,
                    "skip_reason": "rollout_context_truncated", "optimizer_steps": 0,
                    "loss": None, "seconds": 0.0}
        if self.config.method == "sft-negative-ul":
            architecture = getattr(self.model.config, "text_config", self.model.config)
            sample = build_joint_sample(self.config, episode, self._render, self.tokenizer,
                                        architecture.max_position_embeddings)
            return {"kind": self.config.method, **self.trainer.train_joint(sample), **sample}
        if self.config.method in ("new-sft", "sft"):
            architecture = getattr(self.model.config, "text_config", self.model.config)
            sample = build_trajectory(self.config, episode, self._render, self.tokenizer,
                                      architecture.max_position_embeddings)
            result = self.trainer.train_trajectory(sample)
            result.update(kind=self.config.method, trajectory=sample,
                          loss_scope="valid_response_tokens_including_eos",
                          loss_reduction="mean_over_valid_tokens")
            return result
        if self.config.method != "success-only-sft":
            raise ValueError("SFT requested for another method")
        samples, rejected = build_samples(self.config, episode, self.serialize, self.tokenizer)
        result = self.trainer.train_samples(samples)
        result.update(kind="success-only-sft", samples=samples, rejected=rejected,
                      max_seq_tokens=self.config.sft.max_seq_tokens,
                      loss_scope="current_response_including_eos")
        return result

    def dmpo_update(self, pairs):
        from .dmpo import train_preferences
        return train_preferences(self.trainer, pairs, self.config.buckets.dmpo_beta,
                                 self.config.buckets.dmpo_gamma)

    def distill_batch(self, episodes, records=None):
        if records is None:
            records = [success_record(e)[0] for e in episodes]
        ids = [self.tokenizer.encode(record, add_special_tokens=False) for record in records]
        architecture = getattr(self.model.config, "text_config", self.model.config)
        result = self.trainer.train_batch(episodes, ids, architecture.max_position_embeddings)
        result.update(teacher_records=records, loss_scope="all_generated_response_tokens_including_eos")
        return result

    def distill_episode(self, episode):
        architecture = getattr(self.model.config, "text_config", self.model.config)
        if self.config.method == "sdpo":
            result = distill_sdpo(episode, self.tokenizer, self.trainer, architecture.max_position_embeddings)
        elif not self.config.is_distillation or not episode.outcome.get("success"):
            raise ValueError("Distillation requires a verified successful episode")
        elif self.config.is_tt_opsd:
            records = turn_records(episode)
            for record in records:
                record["teacher_token_ids"] = self.tokenizer.encode(
                    record["teacher_record"], add_special_tokens=False)
            result = self.trainer.train_turns(
                episode.steps, [r["teacher_token_ids"] for r in records],
                architecture.max_position_embeddings,
            )
            result.update(kind="tt-opsd", teacher_records=records,
                          privileged_scope="current_response_and_returned_observation",
                          retained_turns=[s["step"] for s in episode.steps], filtered_turns=[])
        else:
            text, kept, removed = success_record(episode)
            privileged_ids = self.tokenizer.encode(text, add_special_tokens=False)
            steps = (current_episode_training_steps(episode) if self.config.method == "ascent-icl"
                     else episode.steps)
            result = self.trainer.train(steps, privileged_ids, architecture.max_position_embeddings,
                                        episode_id=episode.episode_id)
            result.update(kind="ascent", teacher_record=text, teacher_token_ids=privileged_ids,
                          retained_turns=kept, filtered_turns=removed)
            if self.config.method == "ascent-icl":
                result.update(training_context_scope="current_episode",
                              training_input_tokens=[len(s["input_token_ids"]) for s in steps])
        result.update(loss_scope="all_generated_response_tokens_including_eos")
        result.setdefault("loss_reduction", "mean_of_turn_token_means")
        return result

    def state_dict(self):
        if self.trainer is None:
            return {}
        from peft import get_peft_model_state_dict
        import torch
        def cpu_copy(value):
            if isinstance(value, torch.Tensor):
                return value.detach().cpu().clone()
            if isinstance(value, dict):
                return {k: cpu_copy(v) for k, v in value.items()}
            if isinstance(value, list):
                return [cpu_copy(v) for v in value]
            if isinstance(value, tuple):
                return tuple(cpu_copy(v) for v in value)
            return value
        return cpu_copy({"adapter": get_peft_model_state_dict(self.model), "trainer": self.trainer.state_dict()})

    def load_state_dict(self, state):
        if self.trainer is not None:
            from peft import set_peft_model_state_dict
            result = set_peft_model_state_dict(self.model, state["adapter"])
            if result.unexpected_keys:
                raise ValueError(f"Unexpected adapter keys: {result.unexpected_keys}")
            self.trainer.load_state_dict(state["trainer"])

    def metadata(self):
        path = Path(self.config.model.path)
        hashes = {}
        for name in ("config.json", "model.safetensors.index.json", "tokenizer_config.json", "chat_template.jinja"):
            if (path / name).exists():
                hashes[name] = hashlib.sha256((path / name).read_bytes()).hexdigest()
        return {"backend": "hf", "model_path": str(path.resolve()), "config_hashes": hashes,
                "weights": [{"name": p.name, "size": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
                            for p in sorted(path.glob("*.safetensors"))],
                "trainable_parameters": sum(p.numel() for p in self.model.parameters() if p.requires_grad),
                "lora_modules": self.target_modules}


class MockBackend:
    """Never reported as a model experiment: only checks the protocol and real environment."""
    def __init__(self, config):
        self.config = config
        self.updates = 0
        self.replay = AscentReplayBuffer(config.ascent.replay_buffer_size)

    def prepare_input(self, messages, *, max_new_tokens=None):
        text = json.dumps(messages, ensure_ascii=False)
        ids = list(text.encode())
        return messages, text, ids, {"original_input_tokens": len(ids), "input_tokens": len(ids),
                                    "dropped_messages": 0, "truncated_content_tokens": 0}

    def generate(self, messages, *, max_new_tokens=None):
        prompt = json.dumps(messages, ensure_ascii=False)
        from .cheatsheet import CURATOR_SYSTEM
        if messages[0]["content"] == CURATOR_SYSTEM:
            text = "<cheatsheet>Mock reference: inspect observations and use current admissible commands.</cheatsheet>"
            return Generation(text, prompt, list(prompt.encode()), list(text.encode()), 0.0)
        action = "look"
        if "Admissible commands:\n" in messages[-1]["content"]:
            candidates = messages[-1]["content"].split("Admissible commands:\n")[-1].splitlines()
            if candidates:
                action = candidates[0]
        text = f"Reasoning: This is a control-flow smoke test; inspect the environment.\nAction: {action}"
        return Generation(text, prompt, list(prompt.encode()), list(text.encode()), 0.0)

    def generate_batch(self, conversations):
        return [self.generate(messages) for messages in conversations]

    def generate_base_plan(self, messages):
        return self.generate(messages, max_new_tokens=512)

    def projected_kl_step(self, record):
        return self.negative_ul_step(record)

    def negative_ul_step(self, record):
        candidates = candidates_for(record)
        skipped = len(candidates) < 2
        if not skipped:
            self.updates += 1
        return {"kind": self.config.method, "mock": True, "skipped": skipped,
                "skip_reason": "no_alternative_candidates" if skipped else None,
                "optimizer_steps": 0, "simulated_optimizer_steps": (self.config.projected_kl.optimizer_steps
                    if self.config.method == "projected-kl" else self.config.training.negative_ul_steps) * int(not skipped),
                "candidates": candidates, "seconds": 0.0, "loss": None}

    def train_episode(self, messages):
        self.updates += 1
        return {"mock": True, "optimizer_steps": 0, "training_text": json.dumps(messages), "loss": None}

    def grpo_group(self, episodes, advantages):
        self.updates += self.config.grpo.optimizer_steps
        return dict(mock=True, skipped=False, optimizer_steps=0, loss=None,
                    simulated_optimizer_steps=self.config.grpo.optimizer_steps, clip_fraction=None)

    def sft_episode(self, episode):
        if self.config.method == "sft-negative-ul":
            negatives, stats = unique_negatives(episode.steps)
            count = sum(len(candidates_for(s)) > 1 for s in negatives)
            retained = [s["step"] for s in episode.steps if positive_error(s) is None]
            active = bool(retained or (count and self.config.training.lambda_neg > 0))
            self.updates += self.config.sft.optimizer_steps * int(active)
            return {"kind": self.config.method, "mock": True, "optimizer_steps": 0,
                    "simulated_optimizer_steps": self.config.sft.optimizer_steps * int(active),
                    "skipped": not active, "retained_steps": retained, **stats,
                    "trainable_negative_count": count, "loss": None, "pos_loss": None, "neg_loss": None}
        from .sft import interaction_error
        if self.config.method in ("new-sft", "sft"):
            retained, rejected = [], []
            for step in episode.steps:
                error = interaction_error(step)
                if error:
                    rejected.append({"step": step["step"], "reason": error})
                else:
                    retained.append(step["step"])
            if retained:
                self.updates += self.config.sft.optimizer_steps
            return {"kind": self.config.method, "mock": True, "optimizer_steps": 0,
                    "simulated_optimizer_steps": self.config.sft.optimizer_steps if retained else 0,
                    "skipped": not bool(retained), "skip_reason": None if retained else "no_valid_targets",
                    "retained_steps": retained, "rejected": rejected, "loss": None}
        retained = [s["step"] for s in episode.steps if interaction_error(s) is None] if episode.outcome.get("success") else []
        if retained:
            self.updates += 1
        return {"kind": "success-only-sft", "mock": True, "optimizer_steps": 0,
                "skipped": not bool(retained), "retained_steps": retained, "loss": None}

    def dmpo_update(self, pairs):
        self.updates += 1
        return {"mock": True, "optimizer_steps": 0, "simulated_optimizer_steps": 1,
                "loss": None, "seconds": 0.0}

    def distill_batch(self, episodes, records=None):
        if records is None:
            records = [success_record(e)[0] for e in episodes]
        skipped = not any(s["output_token_ids"] for e in episodes for s in e.steps)
        if not skipped:
            self.updates += 1
        return {"mock": True, "skipped": skipped, "optimizer_steps": 0,
                "seconds": 0.0, "loss": None, "teacher_records": records,
                "loss_reduction": "mean_of_episode_turn_token_means"}

    def distill_episode(self, episode):
        if self.config.method == "sdpo":
            skipped = not any(s["output_token_ids"] for s in episode.steps)
            steps = 0 if skipped else self.config.ascent.optimizer_steps
            self.updates += steps
            return dict(kind="sdpo", mock=True, skipped=skipped, seconds=0.0, loss=None,
                        optimizer_steps=0, simulated_optimizer_steps=steps, teacher_records=sdpo_records(episode))
        if not self.config.is_distillation or not episode.outcome.get("success"):
            raise ValueError("Distillation requires a verified successful episode")
        if self.config.is_tt_opsd:
            records = turn_records(episode)
            skipped = not any(s["output_token_ids"] for s in episode.steps)
            if not skipped:
                self.updates += 1
            return {"kind": "tt-opsd", "mock": True, "optimizer_steps": 0, "loss": None,
                    "teacher_records": records,
                    "privileged_scope": "current_response_and_returned_observation",
                    "retained_turns": [s["step"] for s in episode.steps], "filtered_turns": [],
                    "seconds": 0.0, "skipped": skipped}
        text, kept, removed = success_record(episode)
        steps = (current_episode_training_steps(episode) if self.config.method == "ascent-icl"
                 else episode.steps)
        entries = self.replay.prepare(steps, list(text.encode()), episode.episode_id)
        batch = self.replay.sample(entries, self.config.ascent.replay_batch_size)
        if entries:
            self.replay.entries = entries
            self.updates += 1
        return {"kind": "ascent", "mock": True, "optimizer_steps": 0, "loss": None,
                "teacher_record": text, "retained_turns": kept, "filtered_turns": removed,
                "seconds": 0.0, "skipped": not bool(entries),
                "loss_reduction": "mean_of_episode_turn_token_means",
                **self.replay.summary(batch, self.config.ascent.replay_batch_size)}

    def state_dict(self):
        import copy
        state = {"updates": self.updates}
        if self.config.is_ascent:
            state["replay_buffer"] = copy.deepcopy(self.replay.entries)
        return state

    def load_state_dict(self, state):
        import copy
        self.updates = state["updates"]
        self.replay.entries = copy.deepcopy(state.get("replay_buffer", []))

    def metadata(self):
        return {"backend": "mock", "scientific_result": False, "token_encoding": "UTF-8 bytes, not model tokens"}


def make_backend(config):
    return MockBackend(config) if config.model.backend == "mock" else HFBackend(config)
