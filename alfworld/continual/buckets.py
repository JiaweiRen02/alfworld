"""Structured task relevance for successful-trajectory retrieval."""
import json
from .stream import data_root


def task_metadata(config, entry):
    # Use task labels only, never expert plans, annotations or object poses.
    path = (data_root(config.stream) / entry["game"]).with_name("traj_data.json")
    data = json.loads(path.read_text())
    # Light tasks have no receptacle; their destination is the target lamp.
    # Keep the checkpoint metadata key so existing placement buckets can resume.
    destination_key = "toggle_target" if data["task_type"] == "look_at_obj_in_light" else "parent_target"
    metadata = {
        "task_type": data["task_type"],
        "floor_plan": data["scene"]["floor_plan"],
        "object_target": data["pddl_params"]["object_target"],
        "parent_target": data["pddl_params"].get(destination_key),
    }
    if not all(isinstance(value, str) and value for value in metadata.values()):
        raise ValueError(f"Relevant sampling requires complete task metadata: {path}")
    return metadata


def relevance_tier(query, candidate):
    """Lower is better; each candidate belongs to its highest matching tier."""
    if query["task_type"] != candidate["task_type"]:
        return 6
    floor = query["floor_plan"] == candidate["floor_plan"]
    obj = query["object_target"] == candidate["object_target"]
    dest = query["parent_target"] == candidate["parent_target"]
    if floor and obj and dest:
        return 1
    if obj and dest:
        return 2
    if floor and obj:
        return 3
    if obj:
        return 4
    if floor:
        return 5
    return 6
