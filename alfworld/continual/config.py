"""Experiment configuration, independent of the legacy training configuration."""
from dataclasses import asdict, dataclass, field
from pathlib import Path
import math
import yaml


NTP_METHODS = ("history-ntp", "history-ntp-assistant", "history-ntp-assistant-success")
ASCENT_METHODS = ("ascent", "ascent-icl", "ascent-buckets")
SFT_METHODS = ("success-only-sft", "sft", "new-sft", "sft-negative-ul")
METHODS = ("memoryless", "icl", "dc-cumulative", *NTP_METHODS, *ASCENT_METHODS, "tt-opsd", "sdpo",
           *SFT_METHODS, "negative-ul", "projected-kl", "online-grpo")
STREAM_SPLITS = ("valid_seen", "valid_unseen", "valid_seen_unseen", "valid_heat_place", "heat_place_200")


@dataclass
class StreamConfig:
    order: str = "shuffled"
    seed: int = 42
    task_order: list = field(default_factory=lambda: [1, 2, 3, 4, 5, 6])
    data_dir: str = "~/.cache/alfworld"
    split: str = "valid_seen"
    manifest: str | None = None
    limit: int | None = None


@dataclass
class ModelConfig:
    path: str = "/data/jiawei/models/Qwen3.5-9B"
    device: str = "cuda:0"
    devices: list[str] = field(default_factory=list)  # inference or distillation layer sharding
    gpu_memory_gib: list[float] = field(default_factory=list)  # allocator caps per device
    max_input_tokens: int = 65536
    context_overflow: str = "truncate_oldest"
    max_new_tokens: int = 1024
    # Test backend exercises the real runner/environment without loading weights.
    backend: str = "hf"


@dataclass
class TrainingConfig:
    lambda_neg: float = 1.0
    negative_ul_steps: int = 1  # updates per eligible negative feedback
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.0
    learning_rate: float = 1e-5
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    chunk_tokens: int = 2048


@dataclass
class AscentConfig:
    kl_direction: str = "forward"  # forward: KL(teacher || student); reverse: KL(student || teacher)
    turn_batch_size: int = 4  # decoder rows per bucket distillation / DMPO microbatch
    turn_batch_tokens: int = 8192  # padded tokens; longer rows run alone without truncation
    replay_buffer_size: int = 1  # successful training episodes including current; 1 = baseline
    replay_batch_size: int = 4  # uniformly sample up to this many episodes per training call
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.0
    learning_rate: float = 1.5e-4
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    optimizer_steps: int = 2
    logits_chunk_tokens: int = 32
    replay: bool = False  # retry failed stream tasks after each primary episode


@dataclass
class BucketConfig:
    teacher_privilege: str = "success_record"
    success_sampling: str = "random"  # random | relevant
    train_batch_size: int = 3
    retry_batch_size: int = 3
    max_retries_per_task: int | None = None  # excludes first visit; None = unlimited
    dmpo: bool = False
    dmpo_beta: float = 0.1
    dmpo_gamma: float = 0.9
    teacher_plan_include_reasoning: bool = False


@dataclass
class SFTConfig:
    updates_per_batch: int = 1  # success-only-sft; whole-trajectory sft uses optimizer_steps
    max_seq_tokens: int = 2048
    history_interactions: int = 5  # legacy field; current-episode context is always complete
    batch_size: int = 2
    gradient_accumulation_steps: int = 4
    optimizer_steps: int = 2  # whole-trajectory sft only
    logits_chunk_tokens: int = 32  # vocabulary projection only; never split the context


@dataclass
class GRPOConfig:
    num_rollouts: int = 4
    temperature: float = 1.0
    clip_epsilon: float = 0.2
    optimizer_steps: int = 2
    advantage_eps: float = 1e-8
    turn_batch_size: int = 2
    turn_batch_tokens: int = 8192
    logits_chunk_tokens: int = 32


@dataclass
class ProjectedKLConfig:
    optimizer_steps: int = 2


@dataclass
class Config:
    method: str = "memoryless"
    deterministic: bool = True  # strict PyTorch/CUDA algorithms; seeds apply in both modes
    output_format: str = "react"  # react or action_only (ICL ablation)
    history_format: str = "react"  # react | previous_action_only | action_only
    oracle_warm_start_episodes: int = 0  # replay manifest prefix as demos; exclude from evaluation
    oracle_reasoning_path: str | None = None  # authored annotations matched to oracle actions
    action_mode: str = "admissible"
    window_episodes: int = 4
    icl_success_only: bool = False  # only valid interactions from successful episodes
    icl_nothing_happen_only: bool = False  # only executed actions returning Nothing happens.
    max_steps: int = 50
    output_dir: str = "runs/experiment"
    cheatsheet_max_new_tokens: int = 2048
    checkpoint_interval: int = 10  # training episodes per model/optimizer checkpoint
    checkpoint_keep_positions: list[int] = field(default_factory=list)
    memory_scope: str = "stream"  # stream | task_type (reset on task-block boundaries)
    stream: StreamConfig = field(default_factory=StreamConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    ascent: AscentConfig = field(default_factory=AscentConfig)  # shared distillation optimizer
    buckets: BucketConfig = field(default_factory=BucketConfig)
    sft: SFTConfig = field(default_factory=SFTConfig)
    grpo: GRPOConfig = field(default_factory=GRPOConfig)
    projected_kl: ProjectedKLConfig = field(default_factory=ProjectedKLConfig)

    @property
    def trains_parameters(self):
        return self.is_ntp or self.is_distillation or self.method in (
            *SFT_METHODS, "online-grpo", "negative-ul", "projected-kl")

    @property
    def is_tt_opsd(self):
        return self.method == "tt-opsd"

    @property
    def is_distillation(self):
        return self.is_ascent or self.is_tt_opsd or self.method == "sdpo"

    @property
    def is_ascent(self):
        return self.method in ASCENT_METHODS

    @property
    def uses_failure_bucket(self):
        return self.method == "ascent-buckets" or self.ascent.replay

    @property
    def uses_icl(self):
        return self.method in ("icl", "ascent-icl")

    @property
    def is_ntp(self):
        return self.method in NTP_METHODS

    @property
    def assistant_only(self):
        return self.method in NTP_METHODS[1:]

    def validate(self):
        if type(self.deterministic) is not bool:
            raise ValueError("deterministic must be a boolean")
        count = self.oracle_warm_start_episodes
        if type(count) is not int or count < 0:
            raise ValueError("oracle_warm_start_episodes must be a nonnegative integer")
        if count:
            if self.method != "icl":
                raise ValueError("Oracle warm start requires ICL")
            if self.history_format == "react" and not self.oracle_reasoning_path:
                raise ValueError("ReAct oracle history requires oracle_reasoning_path")
            if count > self.window_episodes - 1:
                raise ValueError("Oracle warm start must fit in the previous-episode window")
            if self.memory_scope != "stream" or self.icl_success_only or self.icl_nothing_happen_only:
                raise ValueError("Oracle warm start requires unfiltered stream-scoped ICL history")
            if self.stream.limit is not None and self.stream.limit <= count:
                raise ValueError("Oracle warm start must leave at least one evaluation episode")
        if self.oracle_reasoning_path is not None:
            if not isinstance(self.oracle_reasoning_path, str) or not self.oracle_reasoning_path.strip():
                raise ValueError("oracle_reasoning_path must be a nonempty path")
            if not count or self.history_format != "react" or self.output_format != "react":
                raise ValueError("Oracle reasoning requires a warm start with ReAct history and output")
        if self.history_format not in ("react", "previous_action_only", "action_only"):
            raise ValueError("Unknown history_format")
        if self.history_format != "react" and self.method != "icl":
            raise ValueError("Action-only history modes currently support ICL only")
        if self.output_format not in ("react", "action_only"):
            raise ValueError("Unknown output_format")
        if self.output_format == "action_only" and self.method != "icl":
            raise ValueError("action_only currently supports ICL only")
        if self.method not in METHODS:
            raise ValueError("Unknown method")
        if type(self.ascent.replay) is not bool:
            raise ValueError("ascent.replay must be a boolean")
        if self.ascent.replay and self.method != "ascent":
            raise ValueError("ascent.replay requires method ascent")
        if not isinstance(self.icl_success_only, bool):
            raise ValueError("icl_success_only must be a boolean")
        if not isinstance(self.icl_nothing_happen_only, bool):
            raise ValueError("icl_nothing_happen_only must be a boolean")
        if self.icl_success_only and self.icl_nothing_happen_only:
            raise ValueError("icl_success_only and icl_nothing_happen_only are mutually exclusive")
        if self.action_mode not in ("free", "admissible"):
            raise ValueError("Unknown action_mode")
        if self.stream.order not in ("shuffled", "task_blocked"):
            raise ValueError("Unknown stream order")
        if self.memory_scope not in ("stream", "task_type"):
            raise ValueError("Unknown memory_scope")
        if self.memory_scope == "task_type" and self.stream.order != "task_blocked":
            raise ValueError("task_type memory_scope requires task_blocked order")
        if self.stream.split not in STREAM_SPLITS:
            raise ValueError(f"stream.split must be one of {STREAM_SPLITS}")
        if sorted(self.stream.task_order) != list(range(1, 7)):
            raise ValueError("task_order must be a permutation of 1..6")
        if self.model.backend not in ("hf", "mock"):
            raise ValueError("Unknown model backend")
        if self.model.context_overflow not in ("truncate_oldest", "error"):
            raise ValueError("Unknown model.context_overflow policy")
        if self.method in ("negative-ul", "projected-kl", "sft-negative-ul"):
            import math
            if self.training.dropout != 0:
                raise ValueError("Action-level two-pass scoring requires dropout=0")
            if any(not math.isfinite(getattr(self.training, name))
                   for name in ("learning_rate", "weight_decay", "max_grad_norm")):
                raise ValueError("Action-level optimizer settings must be finite")
        if (isinstance(self.training.negative_ul_steps, bool)
                or not isinstance(self.training.negative_ul_steps, int)
                or self.training.negative_ul_steps < 1):
            raise ValueError("training.negative_ul_steps must be a positive integer")
        import math
        if (isinstance(self.training.lambda_neg, bool)
                or not isinstance(self.training.lambda_neg, (int, float))
                or not math.isfinite(self.training.lambda_neg) or self.training.lambda_neg < 0):
            raise ValueError("training.lambda_neg must be finite and nonnegative")
        if self.method == "online-grpo":
            if self.training.dropout != 0:
                raise ValueError("Online GRPO requires dropout=0")
            for name in ("num_rollouts", "optimizer_steps", "turn_batch_size", "turn_batch_tokens", "logits_chunk_tokens"):
                value = getattr(self.grpo, name)
                minimum = 2 if name == "num_rollouts" else 1
                if type(value) is not int or value < minimum:
                    raise ValueError(f"grpo.{name} must be an integer >= {minimum}")
            for name in ("temperature", "clip_epsilon", "advantage_eps"):
                value = getattr(self.grpo, name)
                if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"grpo.{name} must be finite and positive")
            if self.grpo.clip_epsilon >= 1:
                raise ValueError("grpo.clip_epsilon must be < 1")
        steps = self.projected_kl.optimizer_steps
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError("projected_kl.optimizer_steps must be a positive integer")
        if self.model.devices:
            if self.trains_parameters and not self.is_distillation:
                raise ValueError("Multi-GPU layer sharding supports inference and distillation methods only")
            if (len(self.model.devices) < 2 or len(set(self.model.devices)) != len(self.model.devices)
                    or any(not isinstance(d, str) or not d.startswith("cuda:")
                           or not d[5:].isdigit() for d in self.model.devices)):
                raise ValueError("model.devices must contain at least two distinct cuda:N devices")
            if self.model.device != self.model.devices[0]:
                raise ValueError("model.device must be the first entry in model.devices")
        if self.model.gpu_memory_gib:
            import math
            if (len(self.model.gpu_memory_gib) != len(self.model.devices or [self.model.device])
                    or any(isinstance(v, bool) or not isinstance(v, (int, float))
                           or not math.isfinite(v) or v <= 0 for v in self.model.gpu_memory_gib)):
                raise ValueError("gpu_memory_gib must specify one positive finite cap per device")
        for name, value in {
            "window_episodes": self.window_episodes, "max_steps": self.max_steps,
            "max_input_tokens": self.model.max_input_tokens,
            "max_new_tokens": self.model.max_new_tokens, "rank": self.training.rank,
            "alpha": self.training.alpha,
            "checkpoint_interval": self.checkpoint_interval,
            "cheatsheet_max_new_tokens": self.cheatsheet_max_new_tokens,
        }.items():
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.stream.limit is not None and self.stream.limit < 1:
            raise ValueError("stream.limit must be positive")
        positions = self.checkpoint_keep_positions
        if (not isinstance(positions, list)
                or any(isinstance(p, bool) or not isinstance(p, int) or p < 1 for p in positions)
                or len(set(positions)) != len(positions)):
            raise ValueError("checkpoint_keep_positions must be distinct positive episode positions")
        if self.stream.limit is not None and any(p > self.stream.limit for p in positions):
            raise ValueError("checkpoint_keep_positions cannot exceed stream.limit")
        if self.training.chunk_tokens < 2:
            raise ValueError("chunk_tokens must be >= 2")
        if not 0 <= self.training.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if self.training.learning_rate <= 0 or self.training.max_grad_norm <= 0:
            raise ValueError("learning_rate and max_grad_norm must be positive")
        if self.training.weight_decay < 0:
            raise ValueError("weight_decay must be nonnegative")
        for name, minimum in (("updates_per_batch", 1), ("max_seq_tokens", 2), ("history_interactions", 0),
                              ("batch_size", 1), ("gradient_accumulation_steps", 1),
                              ("optimizer_steps", 1), ("logits_chunk_tokens", 1)):
            value = getattr(self.sft, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"sft.{name} must be an integer >= {minimum}")
        for name in ("train_batch_size", "retry_batch_size"):
            value = getattr(self.buckets, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"buckets.{name} must be a positive integer")
        if self.buckets.teacher_privilege not in ("success_record", "filtered_plan", "reflected_plan"):
            raise ValueError("Unknown buckets.teacher_privilege")
        if self.buckets.teacher_privilege != "success_record" and self.method != "ascent-buckets":
            raise ValueError("Plan privilege requires ascent-buckets")
        if not isinstance(self.buckets.teacher_plan_include_reasoning, bool):
            raise ValueError("buckets.teacher_plan_include_reasoning must be a boolean")
        if self.buckets.teacher_plan_include_reasoning and self.buckets.teacher_privilege == "success_record":
            raise ValueError("teacher_plan_include_reasoning requires filtered_plan or reflected_plan")
        if self.buckets.success_sampling not in ("random", "relevant"):
            raise ValueError("buckets.success_sampling must be random or relevant")
        if not isinstance(self.buckets.dmpo, bool):
            raise ValueError("buckets.dmpo must be a boolean")
        if self.buckets.dmpo and self.method != "ascent-buckets":
            raise ValueError("DMPO requires ascent-buckets")
        for name in ("dmpo_beta", "dmpo_gamma"):
            value = getattr(self.buckets, name)
            if type(value) not in (float, int) or not math.isfinite(value):
                raise ValueError(f"buckets.{name} must be a finite number")
        if self.buckets.dmpo_beta <= 0 or not 0 <= self.buckets.dmpo_gamma <= 1:
            raise ValueError("DMPO requires beta > 0 and gamma in [0, 1]")
        cap = self.buckets.max_retries_per_task
        if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap < 0):
            raise ValueError("buckets.max_retries_per_task must be a nonnegative integer or null")
        if self.is_distillation:
            a = self.ascent
            if a.kl_direction not in ("forward", "reverse"):
                raise ValueError("ascent.kl_direction must be forward or reverse")
            for name in ("rank", "alpha", "optimizer_steps", "logits_chunk_tokens", "replay_buffer_size", "replay_batch_size",
                         "turn_batch_size", "turn_batch_tokens"):
                value = getattr(a, name)
                if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                    raise ValueError(f"ascent.{name} must be a positive integer")
            if self.method == "sdpo" and a.kl_direction != "reverse":
                raise ValueError("SDPO requires ascent.kl_direction=reverse")
            if not self.is_ascent and a.replay_buffer_size != 1:
                raise ValueError("ascent.replay_buffer_size > 1 requires ascent or ascent-icl")
            import math
            for name in ("learning_rate", "max_grad_norm", "weight_decay", "dropout"):
                if not math.isfinite(getattr(a, name)):
                    raise ValueError(f"ascent.{name} must be finite")
            if a.learning_rate <= 0 or a.max_grad_norm <= 0 or a.weight_decay < 0:
                raise ValueError("Invalid distillation optimizer configuration")
            if a.dropout != 0:
                raise ValueError("Distillation requires dropout=0 for deterministic teacher/student matching")
        return self

    def to_dict(self):
        return asdict(self)


def load_config(path):
    values = yaml.safe_load(Path(path).read_text()) or {}
    for name, cls in (("stream", StreamConfig), ("model", ModelConfig), ("training", TrainingConfig),
                      ("ascent", AscentConfig), ("sft", SFTConfig), ("buckets", BucketConfig),
                      ("grpo", GRPOConfig), ("projected_kl", ProjectedKLConfig)):
        values[name] = cls(**values.get(name, {}))
    return Config(**values)
