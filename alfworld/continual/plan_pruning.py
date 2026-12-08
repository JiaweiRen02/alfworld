"""Render a successful ALFWorld rollout for offline step selection."""
from .negative_ul import is_no_effect


def format_pruning_record(initial_observation, steps):
    """Keep rollout step IDs stable so selected IDs can be replayed directly."""
    lines = [initial_observation.strip(), "", "Interactions:"]
    visible_ids = []
    for step in steps:
        if is_no_effect(step):
            continue
        visible_ids.append(step["step"])
        lines.extend([f'{step["step"]}. {step["action"]}', f'Feedback: {step["feedback"]}'])
    return "\n".join(lines), visible_ids


def pruning_messages(template, initial_observation, steps):
    record, visible_ids = format_pruning_record(initial_observation, steps)
    return [
        {"role": "system", "content": template["system_prompt"]},
        {"role": "user", "content": template["user_prompt"].format(record=record)},
    ], visible_ids
