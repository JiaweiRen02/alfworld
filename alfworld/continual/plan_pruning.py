"""Render a successful ALFWorld rollout for offline step selection."""
from .negative_ul import is_no_effect

FILTER_POLICY = "consecutive_action_v1"


def filtered_indices(steps):
    """Keep effective, admissible actions, collapsing adjacent identical commands."""
    previous_action = None
    kept = []
    for i, step in enumerate(steps):
        action = step["executed_action"]
        if (step["format_error"] is not None or action is None or step.get("invalid_action")
                or action not in step["admissible_commands"] or is_no_effect(step)):
            previous_action = None
            continue
        if action != previous_action:
            kept.append(i)
        previous_action = action
    return kept


def _format_record(initial_observation, steps):
    lines = [initial_observation.strip(), "", "Interactions:"]
    actions = []
    for step in steps:
        actions.append(step["executed_action"])
        lines.extend([f'{len(actions)}. {actions[-1]}', f'Feedback: {step["feedback"]}'])
    return "\n".join(lines), actions


def format_pruning_record(initial_observation, steps):
    return _format_record(initial_observation, [steps[i] for i in filtered_indices(steps)])


def _messages(template, record):
    return [
        {"role": "system", "content": template["system_prompt"]},
        {"role": "user", "content": template["user_prompt"].format(record=record)},
    ]


def pruning_messages(template, initial_observation, steps):
    record, actions = format_pruning_record(initial_observation, steps)
    return _messages(template, record), actions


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
    kept = filtered_indices(episode.steps)
    record, actions = _format_record(initial, [episode.steps[i] for i in kept])
    plan, indices, reason = actions, None, "filtered"
    if config.buckets.teacher_privilege == "reflected_plan" and actions:
        path = Path(__file__).resolve().parents[2] / "configs/prompts/alfworld-plan-pruning.yaml"
        template = yaml.safe_load(path.read_text())
        game = data_root(config.stream) / entry["entry"]["game"]
        plan, indices, reason = select_plan(
            backend.generate_base_plan(_messages(template, record)), actions,
            lambda candidate: replay_plan(game, entry["seed"], config.max_steps, initial, candidate))
        if reason == "verified":
            kept = [kept[i - 1] for i in indices]
    include_reasoning = config.buckets.teacher_plan_include_reasoning
    lines = []
    for number, source_index in enumerate(kept, 1):
        step = episode.steps[source_index]
        action = step["executed_action"]
        reasoning = step.get("reasoning") if include_reasoning else None
        turn = f"Reasoning: {reasoning}\nAction: {action}" if reasoning else action
        lines.append(f"{number}. {turn}")
    sequence = "\n".join(lines)
    prefix = (f"GOAL ACHIEVED: {episode_goal(episode)}\n"
              f"The task above was SOLVED by the following successful action sequence:\n{sequence}\n"
              "Condition on this successful outcome when choosing the next action.\n\n")
    return {"prefix": prefix, "filter_policy": FILTER_POLICY, "actions": plan, "candidate_indices": indices, "reason": reason,
            "include_reasoning": include_reasoning, "source_indices": kept, "raw_steps": len(episode.steps), "filtered_steps": len(actions),
            "seconds": time.perf_counter() - started}


def cached_teacher_plan(config, backend, episode, entry):
    plan = entry.get("teacher_plan", {})
    cached = (plan.get("filter_policy") == FILTER_POLICY
              and plan.get("include_reasoning", False) == config.buckets.teacher_plan_include_reasoning)
    if not cached:
        entry["teacher_plan"] = build_teacher_plan(config, backend, episode, entry)
    return entry["teacher_plan"], cached
