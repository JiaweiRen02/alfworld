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
