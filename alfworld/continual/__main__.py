"""Unified streaming experiment entry point."""
import argparse
import json
import os
# alfworld.info initializes this variable during imports; only honor the caller's value.
DATA_DIR_ENV = os.environ.get("ALFWORLD_DATA")
from .config import METHODS, STREAM_SPLITS, load_config
from .runner import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/continual.yaml")
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--num-rollouts", type=int, help="Online GRPO samples per task (default 4)")
    parser.add_argument("--replay", action=argparse.BooleanOptionalAction, default=None,
                        help="Retry previous failures after each ASCENT episode and distill each recovery")
    parser.add_argument("--kl-direction", choices=["forward", "reverse"],
                        help="ASCENT/ASCENT+ICL/TT-OPSD KL direction (default: forward)")
    parser.add_argument("--replay-buffer-size", type=int,
                        help="ASCENT successful training episodes to retain, including current (default: 1)")
    parser.add_argument("--replay-batch-size", type=int,
                        help="ASCENT episodes sampled per training call (default: 4)")
    parser.add_argument("--stream-order", choices=["shuffled", "task_blocked"])
    parser.add_argument("--split", choices=STREAM_SPLITS)
    parser.add_argument("--action-mode", choices=["free", "admissible"])
    parser.add_argument("--teacher-privilege", choices=["success_record", "filtered_plan", "reflected_plan"])
    parser.add_argument("--teacher-plan-include-reasoning", action=argparse.BooleanOptionalAction, default=None,
                        help="Include retained steps' ReAct reasoning in the distillation teacher plan")
    parser.add_argument("--dmpo", action=argparse.BooleanOptionalAction, default=None,
                        help="Apply one full-bucket DMPO step after a retry batch recovers a task")
    parser.add_argument("--output-dir")
    parser.add_argument("--manifest")
    parser.add_argument("--data-dir")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=None,
                        help="Enforce deterministic PyTorch/CUDA algorithms (default: true); both modes keep --seed")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--window-episodes", type=int)
    parser.add_argument("--oracle-warm-start-episodes", type=int,
                        help="Use the first N manifest walkthroughs as ICL demos; evaluate starting at N+1")
    parser.add_argument("--history-format", choices=["react", "previous_action_only", "action_only"],
                        help="ICL history: full ReAct, strip previous episodes only, or strip all past turns")
    parser.add_argument("--icl-success-only", action=argparse.BooleanOptionalAction, default=None,
                        help="Keep only valid interactions from successful episodes in ICL history")
    parser.add_argument("--icl-nothing-happen-only", action=argparse.BooleanOptionalAction, default=None,
                        help="Keep only interactions returning Nothing happens. in ICL history")
    parser.add_argument("--memory-scope", choices=["stream", "task_type"])
    parser.add_argument("--checkpoint-interval", type=int,
                        help="Save training state every N episodes (default: 10), and at completion")
    parser.add_argument("--cheatsheet-max-new-tokens", type=int,
                        help="DC curator output budget (default: 2048 tokens)")
    parser.add_argument("--device")
    parser.add_argument("--devices", nargs="+", help="Inference or ASCENT/TT-OPSD layer sharding, e.g. cuda:0 cuda:1")
    parser.add_argument("--gpu-memory-gib", nargs="+", type=float,
                        help="Per-device PyTorch allocator caps for --devices")
    parser.add_argument("--backend", choices=["hf", "mock"])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.replay is not None:
        config.ascent.replay = args.replay
    if args.teacher_privilege is not None:
        config.buckets.teacher_privilege = args.teacher_privilege
    if args.teacher_plan_include_reasoning is not None:
        config.buckets.teacher_plan_include_reasoning = args.teacher_plan_include_reasoning
    if args.dmpo is not None:
        config.buckets.dmpo = args.dmpo
    if args.replay_buffer_size is not None:
        if (args.method or config.method) not in ("ascent", "ascent-icl"):
            parser.error("--replay-buffer-size requires ascent or ascent-icl")
        config.ascent.replay_buffer_size = args.replay_buffer_size
    if args.replay_batch_size is not None:
        if (args.method or config.method) not in ("ascent", "ascent-icl"):
            parser.error("--replay-batch-size requires ascent or ascent-icl")
        config.ascent.replay_batch_size = args.replay_batch_size
    if args.kl_direction is not None:
        if (args.method or config.method) not in ("ascent", "ascent-icl", "ascent-buckets", "tt-opsd"):
            parser.error("--kl-direction requires ascent, ascent-icl, ascent-buckets, or tt-opsd")
        config.ascent.kl_direction = args.kl_direction
    for name in ("method", "action_mode", "output_dir", "max_steps", "window_episodes", "checkpoint_interval",
                 "cheatsheet_max_new_tokens", "memory_scope", "icl_success_only", "icl_nothing_happen_only",
                 "history_format", "oracle_warm_start_episodes", "deterministic"):
        value = getattr(args, name)
        if value is not None:
            setattr(config, name, value)
    if args.num_rollouts is not None:
        if config.method != "online-grpo":
            parser.error("--num-rollouts requires online-grpo")
        config.grpo.num_rollouts = args.num_rollouts
    for arg, field in (("stream_order", "order"), ("manifest", "manifest"), ("data_dir", "data_dir"),
                       ("seed", "seed"), ("limit", "limit"), ("split", "split")):
        value = getattr(args, arg)
        if value is not None:
            setattr(config.stream, field, value)
    if args.data_dir is None and DATA_DIR_ENV:
        config.stream.data_dir = DATA_DIR_ENV
    for name in ("device", "backend"):
        if getattr(args, name) is not None:
            setattr(config.model, name, getattr(args, name))
    if args.devices is not None:
        config.model.devices = args.devices
        if args.device is None:
            config.model.device = args.devices[0]
    if args.gpu_memory_gib is not None:
        config.model.gpu_memory_gib = args.gpu_memory_gib
    print(json.dumps(run(config, args.resume), indent=2))


if __name__ == "__main__":
    main()
