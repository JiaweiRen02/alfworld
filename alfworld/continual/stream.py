"""An explicit, portable, content-checked stream shared across methods."""
import hashlib
from dataclasses import replace
import json
import os
from pathlib import Path
import random
from alfworld.agents.environment.alfred_tw_env import TASK_TYPES
from .config import STREAM_SPLITS


HEAT_PLACE_SPLIT = "valid_heat_place"
HEAT_PLACE_SPLITS = (HEAT_PLACE_SPLIT, "heat_place_200")
HEAT_PLACE_TASK = "pick_heat_then_place_in_recep"
MULTI_SOURCE_SPLITS = (*HEAT_PLACE_SPLITS, "valid_seen_unseen")


def source_splits(config):
    if config.split not in STREAM_SPLITS:
        raise ValueError(f"Unknown stream split: {config.split}")
    if config.split == "heat_place_200":
        return ("valid_seen", "valid_unseen", "train")
    return ("valid_seen", "valid_unseen") if config.split in MULTI_SOURCE_SPLITS else (config.split,)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def data_root(config):
    return Path(os.path.expandvars(config.data_dir)).expanduser().resolve()


def build_manifest(config):
    if config.split == "heat_place_200":
        raise ValueError("heat_place_200 requires a manifest; run scripts/sample_heat_place.py")
    if config.split == "valid_seen_unseen" and config.order == "task_blocked":
        # Preserve each split's seed42 ordering; concatenate seen then unseen
        # inside each family, not six seen families followed by six unseen ones.
        parts = [(source, build_manifest(replace(config, split=source, manifest=None)))
                 for source in source_splits(config)]
        entries = [{**entry, "source_split": source, "episode_id": f"{source}/{entry['episode_id']}"}
                   for task_id in config.task_order for source, part in parts
                   for entry in part["episodes"] if entry["task_type"] == TASK_TYPES[task_id]]
        return {"schema_version": 1, "split": config.split, "order": config.order,
                "seed": config.seed, "task_order": config.task_order, "episodes": entries}
    root = data_root(config)
    entries = []
    for source in source_splits(config):
        split = root / "json_2.1.1" / source
        count_before = len(entries)
        for game in sorted(split.rglob("game.tw-pddl")):
            relative = game.relative_to(root).as_posix()
            if "movable" in relative or "Sliced" in relative:
                continue
            trajectory = game.with_name("traj_data.json")
            if not trajectory.exists():
                continue
            data = json.loads(game.read_text())
            task = json.loads(trajectory.read_text())["task_type"]
            if not data.get("solvable", False) or task not in TASK_TYPES.values():
                continue
            if config.split in HEAT_PLACE_SPLITS and task != HEAT_PLACE_TASK:
                continue
            entry = {"episode_id": game.parent.relative_to(split).as_posix(),
                     "game": relative, "task_type": task,
                     "sha256": digest(game), "trajectory_sha256": digest(trajectory)}
            if config.split in MULTI_SOURCE_SPLITS:
                entry.update(source_split=source, episode_id=f"{source}/{entry['episode_id']}")
            entries.append(entry)
        if len(entries) == count_before:
            raise ValueError(f"No usable games for {config.split} in {split}; run alfworld-download --text-only")
    rng = random.Random(config.seed)
    if config.order == "shuffled":
        rng.shuffle(entries)
    else:
        grouped = []
        for task_id in config.task_order:
            block = [entry for entry in entries if entry["task_type"] == TASK_TYPES[task_id]]
            rng.shuffle(block)
            grouped.extend(block)
        entries = grouped
    return {"schema_version": 1, "split": config.split, "order": config.order,
            "seed": config.seed, "task_order": config.task_order, "episodes": entries}


def validate_manifest(manifest, config):
    if manifest.get("schema_version") != 1 or manifest.get("split") != config.split:
        raise ValueError("Manifest schema or split mismatch")
    # A supplied manifest is authoritative for ordering, but mismatched config is an error.
    for key in ("order", "seed", "task_order"):
        if manifest[key] != getattr(config, key):
            raise ValueError(f"Manifest/config mismatch: {key}")
    root = data_root(config)
    sources = source_splits(config)
    seen = set()
    if not manifest["episodes"]:
        raise ValueError("Empty manifest")
    for entry in manifest["episodes"]:
        if entry["episode_id"] in seen:
            raise ValueError("Duplicate episode in manifest")
        seen.add(entry["episode_id"])
        game = (root / entry["game"]).resolve()
        source = entry.get("source_split") if config.split in MULTI_SOURCE_SPLITS else config.split
        if source not in sources or not game.is_relative_to(root / "json_2.1.1" / source):
            raise ValueError("Game path outside configured split")
        if digest(game) != entry["sha256"] or digest(game.with_name("traj_data.json")) != entry["trajectory_sha256"]:
            raise ValueError(f"Dataset changed: {entry['game']}")
        if config.split in MULTI_SOURCE_SPLITS:
            expected_id = game.parent.relative_to(root / "json_2.1.1").as_posix()
            if entry["episode_id"] != expected_id:
                raise ValueError("Multi-source episode_id must include its source split")
            task = json.loads(game.with_name("traj_data.json").read_text())["task_type"]
            if config.split in HEAT_PLACE_SPLITS and (entry["task_type"] != HEAT_PLACE_TASK or task != HEAT_PLACE_TASK):
                raise ValueError("Non-heat&place task in heat&place manifest")
            if entry["task_type"] != task:
                raise ValueError("Manifest task_type disagrees with trajectory metadata")
    if config.split in MULTI_SOURCE_SPLITS and {e["source_split"] for e in manifest["episodes"]} != set(sources):
        raise ValueError("Multi-source manifest must include both validation splits and all configured sources")
    if config.order == "task_blocked":
        order = {TASK_TYPES[task_id]: index for index, task_id in enumerate(config.task_order)}
        blocks = [order[e["task_type"]] for e in manifest["episodes"]]
        if blocks != sorted(blocks):
            raise ValueError("task_blocked manifest must keep each family in its configured block")
    if config.split == "heat_place_200" and len(manifest["episodes"]) != 200:
        raise ValueError("heat_place_200 requires exactly 200 episodes")
    return manifest


def prepare_manifest(config):
    manifest = json.loads(Path(config.manifest).read_text()) if config.manifest else build_manifest(config)
    return validate_manifest(manifest, config)
