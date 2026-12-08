"""Render a successful ALFWorld rollout for offline step selection."""
from .negative_ul import is_no_effect


def format_pruning_record(initial_observation, steps):
    """Number the filtered interactions from one and return their actions in the same order."""
    lines = [initial_observation.strip(), "", "Interactions:"]
    actions = []
    for step in steps:
        if is_no_effect(step):
            continue
        actions.append(step["action"])
        lines.extend([f'{len(actions)}. {step["action"]}', f'Feedback: {step["feedback"]}'])
    return "\n".join(lines), actions


def pruning_messages(template, initial_observation, steps):
    record, actions = format_pruning_record(initial_observation, steps)
    return [
        {"role": "system", "content": template["system_prompt"]},
        {"role": "user", "content": template["user_prompt"].format(record=record)},
    ], actions


def replay_plan(game, seed, max_steps, initial, actions):
    from .environment import TextEnvironment
    env = TextEnvironment(game, max_steps, seed)
    try:
        observation, info = env.reset()
        if observation != initial:
            return "initial_observation_mismatch"
        for index, action in enumerate(actions, 1):
            if action not in info["admissible_commands"]:
                return "inadmissible_action"
            _, _, done, info = env.step(action)
            if info["won"]:
                return "verified" if index == len(actions) else "early_win"
            if done:
                break
        return "did_not_win"
    finally:
        env.close()


def select_plan(generation, actions, verify):
    import json
    truncation = generation.input_truncation or {}
    if generation.truncated or truncation.get("dropped_messages") or truncation.get("truncated_content_tokens"):
        return actions, None, "truncated"
    try:
        indices = json.loads(generation.text)
    except ValueError:
        return actions, None, "invalid_json"
    if (not isinstance(indices, list) or not indices or
            not all(type(i) is int and 1 <= i <= len(actions) for i in indices) or
            indices != sorted(set(indices))):
        return actions, None, "invalid_indices"
    if len(indices) == len(actions):
        return actions, indices, "same_length"
    candidate = [actions[i - 1] for i in indices]
    reason = verify(candidate)
    return (candidate if reason == "verified" else actions), indices, reason


def build_teacher_plan(config, backend, episode, entry):
    import time
    from pathlib import Path
    import yaml
    from .ascent import episode_goal
    from .stream import data_root

    started = time.perf_counter()
    initial = episode.steps[0]["observation"]
    valid = [step for step in episode.steps if step["format_error"] is None
             and step["executed_action"] is not None and step["action"] in step["admissible_commands"]]
    if config.buckets.teacher_privilege == "reflected_plan":
        path = Path(__file__).resolve().parents[2] / "configs/prompts/alfworld-plan-pruning.yaml"
        template = yaml.safe_load(path.read_text())
        messages, actions = pruning_messages(template, initial, valid)
        game = data_root(config.stream) / entry["entry"]["game"]
        plan, indices, reason = select_plan(
            backend.generate_base_plan(messages), actions,
            lambda candidate: replay_plan(game, entry["seed"], config.max_steps, initial, candidate))
    else:
        _, plan = format_pruning_record(initial, valid)
        actions, indices, reason = plan, None, "filtered"
    sequence = "\n".join(f"{i}. {action}" for i, action in enumerate(plan, 1))
    prefix = (f"GOAL ACHIEVED: {episode_goal(episode)}\n"
              f"The task above was SOLVED by the following successful action sequence:\n{sequence}\n"
              "Condition on this successful outcome when choosing the next action.\n\n")
    return {"prefix": prefix, "actions": plan, "candidate_indices": indices, "reason": reason,
            "raw_steps": len(episode.steps), "filtered_steps": len(actions),
            "seconds": time.perf_counter() - started}
