"""Sequential evaluate-then-update protocol with transactional episode commits."""
from contextlib import ExitStack, closing
from datetime import datetime, timezone
import copy
import importlib.metadata
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
import numpy as np
from .environment import TextEnvironment
from .buckets import DMPO_REFERENCE, RELEVANCE_POLICY
from .cheatsheet import curator_messages
from .logging import AttemptLog, commit_checkpoint, load_checkpoint, run_lock, write_json
from .methods import Method
from .model import make_backend
from .plan_pruning import FILTER_POLICY
from .prompting import initial_message, observation_message, parse_react, parse_action_only, terminal_message, system_message
from .stream import data_root, prepare_manifest, validate_manifest
from .types import Episode


def seed_all(seed, config):
    random.seed(seed)
    np.random.seed(seed)
    if config.model.backend == "hf":
        # Set before CUDA/cuBLAS initialization and before loading the model.
        if config.deterministic:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        else:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        import torch
        torch.use_deterministic_algorithms(config.deterministic, warn_only=False)
        torch.backends.cudnn.benchmark = not config.deterministic
        torch.backends.cudnn.deterministic = config.deterministic
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def rng_state(config):
    state = {"python": random.getstate(), "numpy": np.random.get_state()}
    if config.model.backend == "hf":
        import torch
        state["torch"] = torch.get_rng_state()
        if config.model.device.startswith("cuda"):
            state["cuda"] = torch.cuda.get_rng_state(config.model.device)
            if config.model.devices:
                state["cuda_devices"] = {d: torch.cuda.get_rng_state(d) for d in config.model.devices}
    return state


def restore_rng(state, config):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    if "torch" in state:
        import torch
        torch.set_rng_state(state["torch"])
        if "cuda" in state:
            torch.cuda.set_rng_state(state["cuda"], config.model.device)
        for device in config.model.devices:
            # Single-GPU checkpoints predate cuda_devices. Initialize added cards
            # from the saved primary state; preserve per-device states when present.
            value = state.get("cuda_devices", {}).get(device, state.get("cuda"))
            if value is not None:
                torch.cuda.set_rng_state(value, device)


def metadata(split="valid_seen", method=None):
    packages = {}
    for name in ("alfworld", "textworld", "torch", "transformers", "peft", "numpy"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    return {"git_commit": commit, "git_dirty": dirty, "packages": packages,
            "bucket_relevance_policy": RELEVANCE_POLICY,
            "plan_filter_policy": FILTER_POLICY,
            "dmpo_reference_policy": DMPO_REFERENCE,
            "python": sys.version,
            "protocol": ("streaming_adaptation_with_failure_retests_v2" if method == "ascent-buckets"
                         else f"{split}_streaming_adaptation"),
            "ascent_icl_training_context": "current_episode_v1",
            "success_only_sft_context": "full_episode_v2",
            "action_negative_feedback": "admissible_changed_observation_v2",
            "trajectory_sft_prefix": "qwen_empty_think_all_turns_v2"}


def episode_turns(config, entry, position, method, log, env_factory):
    """Yield each policy request; the caller may batch independent environments."""
    episode = Episode(entry["episode_id"], entry["task_type"], position)
    env = env_factory(data_root(config.stream) / entry["game"], config.max_steps, config.stream.seed + position)
    score = 0.0
    calls = 0
    success = False
    end_reason = "step_limit"
    started = time.perf_counter()
    try:
        observation, info = env.reset()
        commands = list(info["admissible_commands"])
        episode.messages.append(initial_message(episode.episode_id, observation, commands, config.action_mode))
        log.append({"event": "reset", "episode_id": episode.episode_id, "position": position,
                    "observation": observation, "admissible_commands": commands})
        for step in range(1, config.max_steps + 1):
            messages = method.build_context(episode)
            # Retain the attempted input even if inference raises before producing a step.
            write_json(log.path / "last_request.json", {"step": step, "messages": messages,
                                                       "model_version": method.version})
            generated = yield messages
            parser = parse_action_only if config.output_format == "action_only" else parse_react
            parsed = parser(generated.text, generated.truncated)
            prior_observation = observation
            prior_commands = commands[:]
            record = {"event": "step", "step": step, "model_version": method.version,
                      "observation": prior_observation,
                      "messages": generated.input_messages if generated.input_messages is not None else messages,
                      "input_truncation": generated.input_truncation, "prompt": generated.prompt,
                      "input_token_ids": generated.input_ids, "output_token_ids": generated.output_ids,
                      "input_tokens": len(generated.input_ids), "output_tokens": len(generated.output_ids),
                      "raw_output": generated.text, "reasoning": parsed.reasoning, "action": parsed.action,
                      "format_error": parsed.error, "generation_truncated": generated.truncated,
                      "executed_action": None, "admissible_commands": prior_commands,
                      "invalid_action": parsed.error is None and parsed.action not in prior_commands,
                      "generation_seconds": generated.seconds}
            if config.method == "ascent-icl":
                # Capture before appending this response or feedback: no prior
                # episodes or future turns may enter the training prefix.
                local_context = [system_message(config.action_mode, config.output_format), *episode.messages]
                local_messages, local_prompt, local_ids, local_truncation = method.backend.prepare_input(local_context)
                record.update(training_context_scope="current_episode",
                              training_messages=copy.deepcopy(local_messages), training_prompt=local_prompt,
                              training_input_token_ids=local_ids, training_input_tokens=len(local_ids),
                              training_input_truncation=local_truncation)
            # If env.step fails, preserve the generated reasoning/action as well as its input.
            write_json(log.path / "last_generation.json", record)
            # Keep raw model output, including malformed output, as the training target.
            episode.messages.append({"role": "assistant", "content": generated.text})
            if parsed.error:
                expected = ("one Action: line only" if config.output_format == "action_only"
                            else "Reasoning: followed by one final Action: line")
                feedback = "Format error: " + parsed.error + f" Use {expected}. No action was executed."
                episode.messages.append({"role": "user", "content": feedback})
                done = False
            else:
                observation, score, done, info = env.step(parsed.action)
                score = float(score)
                calls += 1
                commands = list(info["admissible_commands"])
                success = bool(info.get("won", False))
                record["executed_action"] = parsed.action
                feedback = observation
                episode.messages.append(observation_message(observation, commands, config.action_mode, score))
            if success:
                end_reason = "success"
            elif step == config.max_steps:
                end_reason = "step_limit"
            elif done:
                end_reason = "environment_end"
            record.update(feedback=feedback, next_observation=observation, next_admissible_commands=commands,
                          score=score, environment_done=bool(done), success=success,
                          episode_done=bool(done or success or step == config.max_steps))
            if config.method in ("negative-ul", "projected-kl"):
                from .negative_ul import negative_reasons
                record["negative_feedback_reasons"] = negative_reasons(record)
                record["negative_feedback"] = bool(record["negative_feedback_reasons"])
            log.append(record)
            update = method.observe_step(record)
            if update is not None:
                key = config.method.replace("-", "_") + "_update"
                record[key] = update
                log.append({"event": key, "step": step, **update})
            # Preserve both conditioning prefixes and exact generated response tokens.
            preserve_tokens = config.is_distillation or config.method in (
                "new-sft", "online-grpo", "sft", "sft-negative-ul", "negative-ul", "projected-kl")
            omitted = ("training_messages", "training_prompt") if preserve_tokens else (
                "input_token_ids", "output_token_ids")
            episode.steps.append({k: v for k, v in record.items() if k not in ("messages", "prompt", *omitted)})
            if done or success:
                break
        episode.outcome = {"success": success, "end_reason": end_reason, "score": score,
                           "attempts": step, "environment_calls": calls,
                           "interaction_seconds": time.perf_counter() - started}
        episode.messages.append(terminal_message(episode.outcome))
        write_json(log.path / "episode.json", episode.to_dict())
        log.append({"event": "terminal", **episode.outcome})
        return episode
    finally:
        env.close()


def drive_episodes(rollouts, generate):
    """Advance ready environments in lockstep, dropping finished rows immediately."""
    active = {i: next(rollout) for i, rollout in enumerate(rollouts)}
    results = [None] * len(rollouts)
    while active:
        indices = list(active)
        outputs = generate(list(active.values()))
        for index, output in zip(indices, outputs, strict=True):
            try:
                active[index] = rollouts[index].send(output)
            except StopIteration as finished:
                results[index] = finished.value
                del active[index]
    return results


def run_episode(config, entry, position, method, log, env_factory=TextEnvironment):
    with closing(episode_turns(config, entry, position, method, log, env_factory)) as rollout:
        return drive_episodes([rollout], lambda requests: [method.backend.generate(requests[0])])[0]


def run_group(config, entry, index, method, log, root, env_factory):
    # Keep the first sample at the usual path for existing trace readers.
    logs = [log]
    started = time.perf_counter()
    with ExitStack() as stack:
        for i in range(1, config.grpo.num_rollouts):
            child = AttemptLog(log.path / "rollouts", i)
            stack.callback(child.close)
            logs.append(child)
        streams = [stack.enter_context(closing(episode_turns(config, entry, index, method, item, env_factory)))
                   for item in logs]
        episodes = drive_episodes(streams, method.backend.generate_batch)
    elapsed = time.perf_counter() - started
    update = method.observe_group(episodes)
    rows = [dict(e.outcome, position=index, episode_id=e.episode_id, task_type=e.task_type,
                 rollout_index=i, attempt_dir=str(item.path.relative_to(root)),
                 model_version=update["version_before"], reward=update["rewards"][i],
                 advantage=update["advantages"][i],
                 input_tokens=sum(s["input_tokens"] for s in e.steps),
                 output_tokens=sum(s["output_tokens"] for s in e.steps))
            for i, (item, e) in enumerate(zip(logs, episodes))]
    return episodes[0], update, dict(rollouts=rows, group_seconds=elapsed,
                                    rollout_success_rate=sum(update["rewards"]) / len(rows),
                                    pass_at_k=any(update["rewards"]),
                                    total_environment_calls=sum(r["environment_calls"] for r in rows),
                                    clip_fraction=update["clip_fraction"],
                                    updated=not update["skipped"])


def run_retests(config, index, positions, method, log, root, env_factory):
    started = time.perf_counter()
    rollouts, logs = [], []
    with ExitStack() as stack:
        try:
            for pos in positions:
                source = method.failure_bucket[pos]
                retry_log = AttemptLog(log.path / "retests", pos)
                stack.callback(retry_log.close)
                logs.append(retry_log)
                retry_log.append({"event": "retest", "trigger_position": index,
                                  "original_position": pos, "retry_count": source["retry_count"] + 1,
                                  "model_version": method.version, "seed": source["seed"]})
                rollout = episode_turns(config, source["entry"], pos, method, retry_log, env_factory)
                rollouts.append(stack.enter_context(closing(rollout)))
            generate_batch = getattr(method.backend, "generate_batch", None)
            if generate_batch is None:
                def generate_batch(requests):
                    return [method.backend.generate(messages) for messages in requests]
            episodes = drive_episodes(rollouts, generate_batch)
        except BaseException as exc:
            for retry_log in logs:
                write_json(retry_log.path / "error.json", {"type": type(exc).__name__,
                           "message": str(exc), "committed": False})
            raise
        summaries = []
        for pos, episode, retry_log in zip(positions, episodes, logs):
            source = method.failure_bucket[pos]
            path = str(retry_log.path.relative_to(root))
            summaries.append({"trigger_position": index, "position": pos, "episode_id": episode.episode_id,
                              "task_type": episode.task_type, "retry_count": source["retry_count"] + 1,
                              "model_version": method.version, "attempt_dir": path, **episode.outcome,
                              "input_tokens": sum(s["input_tokens"] for s in episode.steps),
                              "output_tokens": sum(s["output_tokens"] for s in episode.steps)})
            method.retain_bucket_episode(episode, source["entry"], path, retry=True)
        rollout_seconds = time.perf_counter() - started
        if config.ascent.replay:
            for episode, retry_log, summary in zip(episodes, logs, summaries):
                summary["training_seconds"] = 0.0
                if episode.outcome["success"]:
                    update = method.distill_recovery(episode)
                    write_json(retry_log.path / "update.json", update)
                    summary["training_seconds"] = update["seconds"]
        return summaries, rollout_seconds


def run(config, resume=False, backend_factory=make_backend, env_factory=TextEnvironment):
    config.validate()
    root = Path(config.output_dir).resolve()
    with run_lock(root):
        run_metadata = metadata(config.stream.split, config.method)
        if config.ascent.replay:
            run_metadata["protocol"] = "ascent_with_failure_retests_v1"
        if (root / "config.json").exists():
            if not resume:
                raise ValueError("Output directory already contains a run; use --resume or a new directory")
            saved_config = json.loads((root / "config.json").read_text())
            # Historical runs always enforced deterministic algorithms.
            saved_config.setdefault("deterministic", True)
            # Older runs predate this storage-only setting; their checkpoints remain readable.
            saved_config.setdefault("output_format", "react")
            saved_config.setdefault("history_format", "react")
            saved_config.setdefault("oracle_warm_start_episodes", 0)
            saved_config.setdefault("oracle_reasoning_path", None)
            saved_config.setdefault("checkpoint_interval", 10)
            saved_config.setdefault("checkpoint_keep_positions", [])
            saved_config.setdefault("cheatsheet_max_new_tokens", 2048)
            saved_config.setdefault("memory_scope", "stream")
            saved_config.setdefault("icl_success_only", False)
            saved_config.setdefault("icl_nothing_happen_only", False)
            saved_config["model"].setdefault("devices", [])
            saved_config["model"].setdefault("gpu_memory_gib", [])
            saved_config["model"].setdefault("context_overflow", "error")
            from dataclasses import asdict
            from .config import AscentConfig, GRPOConfig, SFTConfig, ProjectedKLConfig, BucketConfig
            saved_config.setdefault("buckets", asdict(BucketConfig()))
            saved_config["buckets"].setdefault("max_retries_per_task", None)
            saved_config["buckets"].setdefault("success_sampling", "random")
            for key in ("dmpo", "dmpo_beta", "dmpo_gamma", "teacher_privilege", "teacher_plan_include_reasoning"):
                saved_config["buckets"].setdefault(key, getattr(BucketConfig(), key))
            saved_config.setdefault("projected_kl", asdict(ProjectedKLConfig()))
            saved_config.setdefault("ascent", asdict(AscentConfig()))
            saved_config["ascent"].setdefault("replay", False)
            saved_config["ascent"].setdefault("kl_direction", "forward")
            saved_config["ascent"].setdefault("replay_buffer_size", 1)
            if (saved_config.get("method") in ("ascent", "ascent-icl")
                    and saved_config["ascent"]["replay_buffer_size"] > 1
                    and "replay_batch_size" not in saved_config["ascent"]):
                raise ValueError("ASCENT replay objective changed; start a new run")
            saved_config["ascent"].setdefault("replay_batch_size", 4)
            # Microbatch placement is recorded per invocation; checkpoints contain full optimizer steps.
            for key in ("turn_batch_size", "turn_batch_tokens"):
                saved_config["ascent"][key] = getattr(config.ascent, key)
            saved_config.setdefault("grpo", asdict(GRPOConfig()))
            saved_config.setdefault("sft", asdict(SFTConfig()))
            saved_config["sft"].setdefault("updates_per_batch", 1)
            saved_config["training"].setdefault("negative_ul_steps", 1)
            saved_config["training"].setdefault("lambda_neg", 1.0)
            # Pre-batching SFT runs used one update per sample. Do not silently
            # resume them with the new effective batch size.
            old_sft = saved_config.get("method") == "success-only-sft"
            saved_config["sft"].setdefault("batch_size", 1 if old_sft else SFTConfig().batch_size)
            saved_config["sft"].setdefault("gradient_accumulation_steps", 1 if old_sft else SFTConfig().gradient_accumulation_steps)
            saved_config["sft"].setdefault("optimizer_steps", SFTConfig().optimizer_steps)
            saved_config["sft"].setdefault("logits_chunk_tokens", SFTConfig().logits_chunk_tokens)
            current_config = config.to_dict()
            if not config.trains_parameters or config.is_distillation:
                # Placement changes are recorded per invocation, not experiment semantics.
                for key in ("device", "devices", "gpu_memory_gib"):
                    saved_config["model"][key] = current_config["model"][key]
            if saved_config != current_config:
                raise ValueError("Resume configuration differs from the saved configuration")
            saved_metadata = json.loads((root / "metadata.json").read_text())
            if (config.method == "ascent-buckets"
                    and (config.buckets.teacher_privilege != "success_record" or config.buckets.dmpo)
                    and saved_metadata.get("plan_filter_policy") != FILTER_POLICY):
                raise ValueError("Plan filtering changed; start a new run from the base model")
            if config.buckets.dmpo and saved_metadata.get("dmpo_reference_policy") != DMPO_REFERENCE:
                raise ValueError("DMPO reference policy changed; start a new run")
            if (config.method == "ascent-buckets" and config.buckets.success_sampling == "relevant"
                    and saved_metadata.get("bucket_relevance_policy") != RELEVANCE_POLICY):
                raise ValueError("Bucket relevance policy changed; start a new run")
            if (config.method == "success-only-sft"
                    and saved_metadata.get("success_only_sft_context") != "full_episode_v2"):
                raise ValueError("Success-only SFT context changed; start a new run")
            if (config.method in ("negative-ul", "projected-kl")
                    and saved_metadata.get("action_negative_feedback") != "admissible_changed_observation_v2"):
                raise ValueError("Negative feedback definition changed; start a new run instead of resuming a legacy checkpoint")
            if (config.method == "new-sft"
                    and saved_metadata.get("trajectory_sft_prefix") != "qwen_empty_think_all_turns_v2"):
                raise ValueError("SFT prefix changed; start a new run instead of resuming a legacy checkpoint")
            if (config.method == "ascent-icl"
                    and saved_metadata.get("ascent_icl_training_context") != "current_episode_v1"):
                raise ValueError("ASCENT+ICL training context changed; start a new run instead of resuming a legacy checkpoint")
            if config.method == "ascent-buckets":
                run_metadata["protocol"] = saved_metadata["protocol"]
            if saved_metadata["packages"] != run_metadata["packages"]:
                raise ValueError("Installed package versions changed since the original run")
            manifest = validate_manifest(json.loads((root / "manifest.json").read_text()), config.stream)
        else:
            if resume:
                raise ValueError("Cannot resume: no saved run")
            if any(p.name != ".lock" for p in root.iterdir()):
                raise ValueError("Output directory is not empty")
            manifest = prepare_manifest(config.stream)
            write_json(root / "manifest.json", manifest)
            write_json(root / "config.json", config.to_dict())
            write_json(root / "metadata.json", run_metadata)
        # Keep all traces from one invocation together, including resumed attempts.
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        trace_root = root / "traces" / stamp
        trace_root.mkdir(parents=True, exist_ok=False)
        write_json(trace_root / "invocation.json", {
            "started_at_utc": stamp, "resume": resume, "config": config.to_dict(),
            "metadata": run_metadata, "system_message": system_message(config.action_mode, config.output_format),
        })
        print(f"Execution traces: {trace_root}", flush=True)
        seed_all(config.stream.seed, config)
        if config.model.backend == "hf":
            import torch
            write_json(trace_root / "determinism.json", {
                "requested_deterministic": config.deterministic,
                "algorithms_enabled": torch.are_deterministic_algorithms_enabled(),
                "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
                "cudnn_benchmark": torch.backends.cudnn.benchmark,
                "cudnn_deterministic": torch.backends.cudnn.deterministic,
                "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
                "seed": config.stream.seed,
            })
        backend = backend_factory(config)
        write_json(trace_root / "placement.json", {
            "device": config.model.device, "devices": config.model.devices,
            "gpu_memory_gib": config.model.gpu_memory_gib,
            "device_map": getattr(getattr(backend, "model", None), "hf_device_map", None),
        })
        backend_metadata = backend.metadata()
        if (root / "model.json").exists():
            if json.loads((root / "model.json").read_text()) != backend_metadata:
                raise ValueError("Model identity changed since the original run")
        else:
            write_json(root / "model.json", backend_metadata)
        method = Method(config, backend)
        initial_rng = rng_state(config) if config.memory_scope == "task_type" else None
        position, completed = 0, []
        entries = manifest["episodes"][:config.stream.limit]
        if (root / "commit.json").exists():
            state, completed = load_checkpoint(root)
            method.load_state_dict(state["method"])
            if "backend" in state:
                backend.load_state_dict(state["backend"])
            restore_rng(state["rng"], config)
            position = state["next_position"]
        else:
            if config.oracle_warm_start_episodes:
                from .oracle_warm_start import initialize_oracle_history
                before_oracle_rng = rng_state(config)
                position = initialize_oracle_history(config, entries, method, root, env_factory)
                restore_rng(before_oracle_rng, config)
            commit_checkpoint(root, {"next_position": position, "method": method.state_dict(),
                                    "rng": rng_state(config)}, [], model_checkpoint=False)
        # Reporting spans the entire stream even when task-local buckets reset.
        solved_positions = {r["position"] for r in completed if r["success"]}
        solved_positions.update(t["position"] for r in completed for t in r.get("retests", []) if t["success"])
        for index in range(position, len(entries)):
            log = AttemptLog(trace_root, index)
            try:
                previous_task = method.current_task
                reset = method.begin_task(entries[index]["task_type"])
                if reset:
                    restore_rng(initial_rng, config)
                if previous_task != method.current_task:
                    log.append({"event": "task_boundary", "previous_task": previous_task,
                                "task_type": method.current_task, "memory_scope": config.memory_scope,
                                "memory_reset": reset, "model_version": method.version,
                                "success_bucket_size": len(method.success_bucket),
                                "failure_bucket_size": len(method.failure_bucket)})
                group_stats = {}
                if config.method == "online-grpo":
                    episode, update, group_stats = run_group(
                        config, entries[index], index, method, log, root, env_factory)
                else:
                    episode = run_episode(config, entries[index], index, method, log, env_factory)
                    if config.method == "dc-cumulative":
                        write_json(log.path / "curator_request.json", {
                            "messages": curator_messages(method.cheatsheet, episode, config.cheatsheet_max_new_tokens),
                            "max_new_tokens": config.cheatsheet_max_new_tokens,
                            "cheatsheet_version": method.cheatsheet_version,
                        })
                    if config.uses_failure_bucket:
                        method.retain_bucket_episode(episode, entries[index], str(log.path.relative_to(root)))
                    update = method.observe_episode(episode)
                if update is not None:
                    write_json(log.path / "update.json", update)
                retries = []
                retry_wall_seconds = 0.0
                if config.ascent.replay or (config.method == "ascent-buckets" and not update.get("skipped", False)):
                    # Runs started with v1 also sample the current failure on resume.
                    legacy_retests = run_metadata["protocol"] == "streaming_adaptation_with_failure_retests_v1"
                    positions = method.sample_failures(None if legacy_retests else index)
                    retries, retry_wall_seconds = run_retests(config, index, positions, method, log, root, env_factory)

                dmpo = None
                if config.buckets.dmpo and any(r["success"] for r in retries):
                    dmpo = method.update_preferences()
                    write_json(log.path / "dmpo_update.json", dmpo)

                summary = {"position": index, "episode_id": episode.episode_id,
                           "task_type": episode.task_type, "attempt_dir": str(log.path.relative_to(root)),
                           "memory_scope": config.memory_scope, "memory_reset_before": reset,
                           **episode.outcome, "model_version_after": method.version,
                           "input_tokens": sum(s["input_tokens"] for s in episode.steps),
                           "output_tokens": sum(s["output_tokens"] for s in episode.steps),
                           "format_errors": sum(s["format_error"] is not None for s in episode.steps),
                           "invalid_actions": sum(s["invalid_action"] for s in episode.steps),
                           "reasoning_characters": sum(len(s["reasoning"] or "") for s in episode.steps),
                           "generation_seconds": sum(s["generation_seconds"] for s in episode.steps),
                           "training_seconds": update.get("seconds", 0.0) if update else 0.0}
                if config.method in ("online-grpo", "new-sft", "sdpo"):
                    summary.update(group_stats, optimizer_steps=update["optimizer_steps"], loss=update["loss"])
                if config.buckets.dmpo:
                    summary.update(preference_bucket_size=len(method.preference_bucket),
                                   dmpo_optimizer_steps=dmpo["optimizer_steps"] if dmpo else 0,
                                   dmpo_loss=dmpo["loss"] if dmpo else None)
                    if dmpo:
                        summary["training_seconds"] += dmpo["seconds"]
                if config.method in ("negative-ul", "projected-kl"):
                    summary.update(negative_feedback_count=update["negative_feedback_count"],
                                   optimizer_steps=update["optimizer_steps"])
                if config.method == "sft-negative-ul":
                    summary.update({k: update[k] for k in ("pos_loss", "neg_loss", "loss",
                        "negative_feedback_count", "unique_negative_count", "duplicate_negative_count",
                        "trainable_negative_count", "optimizer_steps")})
                if config.method == "dc-cumulative":
                    summary.update(cheatsheet_version_after=method.cheatsheet_version,
                                   curator_input_tokens=update["input_tokens"],
                                   curator_output_tokens=update["output_tokens"],
                                   curator_generation_seconds=update["generation_seconds"],
                                   cheatsheet_update_accepted=update["accepted"])
                if config.uses_failure_bucket:
                    if episode.outcome["success"]:
                        solved_positions.add(index)
                    solved_positions.update(r["position"] for r in retries if r["success"])
                    summary.update(retests=retries, retest_wall_seconds=retry_wall_seconds,
                                   failure_bucket_size=len(method.failure_bucket),
                                   recovered_tasks=sum(r["success"] for r in retries),
                                   solved_tasks=len(solved_positions),
                                   solved_rate=len(solved_positions) / (index + 1))
                    if config.ascent.replay:
                        summary["training_seconds"] += sum(r["training_seconds"] for r in retries)
                    else:
                        summary.update(success_bucket_size=len(method.success_bucket),
                                       sampled_training_positions=update["sampled_positions"])
                completed.append(summary)
                training = config.trains_parameters
                task_end = (index + 1 == len(entries)
                            or entries[index + 1]["task_type"] != entries[index]["task_type"])
                save_model = training and ((index + 1) % config.checkpoint_interval == 0
                                           or index + 1 in config.checkpoint_keep_positions
                                           or index + 1 == len(entries)
                                           or (config.memory_scope == "task_type" and task_end))
                if not training or save_model:
                    state = {"next_position": index + 1, "method": method.state_dict(),
                             "rng": rng_state(config)}
                    if save_model:
                        state["backend"] = backend.state_dict()
                    # Training results become committed only with their matching weights.
                    commit_checkpoint(root, state, completed, model_checkpoint=save_model,
                                      keep_positions=config.checkpoint_keep_positions)
                print(f"[{index + 1}/{len(entries)}] {config.method}: {episode.outcome}", flush=True)
            except BaseException as exc:
                write_json(log.path / "error.json", {"type": type(exc).__name__, "message": str(exc),
                                                    "traceback": traceback.format_exc(), "committed": False})
                raise
            finally:
                log.close()
        from .analysis import summarize
        return summarize(root)
