"""Replay the requested manifest prefix as verified ICL demonstrations."""
import hashlib
import json
from pathlib import Path

from .environment import TextEnvironment
from .logging import write_json
from .prompting import initial_message, observation_message, parse_react, terminal_message
from .stream import data_root
from .types import Episode


def replay_oracle(config, entry, position, env_factory=TextEnvironment, reasoning_steps=None):
    game = data_root(config.stream) / entry["game"]
    payload = game.read_bytes()
    if hashlib.sha256(payload).hexdigest() != entry["sha256"]:
        raise ValueError("Oracle source game differs from manifest")
    actions = json.loads(payload).get("walkthrough")
    if not isinstance(actions, list) or not actions or not all(isinstance(a, str) and a for a in actions):
        raise ValueError(f"Missing oracle walkthrough for {entry['episode_id']}")
    if len(actions) > config.max_steps:
        raise ValueError("Oracle walkthrough exceeds max_steps")
    if reasoning_steps is not None:
        if not isinstance(reasoning_steps, list) or len(reasoning_steps) != len(actions):
            raise ValueError("Oracle reasoning must cover every walkthrough step")
        for action, step in zip(actions, reasoning_steps):
            if step.get("action") != action:
                raise ValueError("Oracle reasoning action differs from walkthrough")
            reasoning = step.get("reasoning")
            if not isinstance(reasoning, str) or not reasoning.strip():
                raise ValueError("Oracle reasoning must be nonempty")
            parsed = parse_react(f"Reasoning: {reasoning}\nAction: {action}")
            if parsed.error or parsed.action != action:
                raise ValueError("Oracle reasoning has invalid ReAct formatting")
    elif config.history_format == "react":
        raise ValueError("ReAct oracle history requires reasoning annotations")
    episode = Episode(entry["episode_id"], entry["task_type"], position)
    env = env_factory(game, config.max_steps, config.stream.seed + position)
    try:
        observation, info = env.reset()
        commands = list(info["admissible_commands"])
        episode.messages.append(initial_message(episode.episode_id, observation, commands, config.action_mode))
        for index, action in enumerate(actions):
            if action not in commands:
                raise ValueError(f"Oracle action not admissible at position {position}, step {index + 1}: {action}")
            reasoning = reasoning_steps[index]["reasoning"].strip() if reasoning_steps is not None else None
            response = f"Action: {action}"
            if reasoning is not None:
                response = f"Reasoning: {reasoning}\n" + response
            previous_observation, previous_commands = observation, commands[:]
            observation, score, done, info = env.step(action)
            success = bool(info.get("won", False))
            commands = list(info["admissible_commands"])
            episode.messages.append({"role": "assistant", "content": response})
            episode.messages.append(observation_message(observation, commands, config.action_mode, float(score)))
            episode.steps.append({"step": index + 1, "source": "dataset_walkthrough",
                                  "observation": previous_observation, "admissible_commands": previous_commands,
                                  "raw_output": response, "reasoning": reasoning,
                                  "action": action, "executed_action": action, "format_error": None,
                                  "invalid_action": False, "feedback": observation,
                                  "score": float(score), "success": success, "environment_done": bool(done)})
            if done or success:
                break
        if not success:
            raise ValueError(f"Oracle walkthrough did not win: {entry['episode_id']}")
        episode.outcome = {"success": True, "end_reason": "success", "score": float(score),
                           "attempts": len(episode.steps), "environment_calls": len(episode.steps)}
        episode.messages.append(terminal_message(episode.outcome))
        return episode
    finally:
        env.close()


def initialize_oracle_history(config, entries, method, output_dir, env_factory=TextEnvironment):
    count = config.oracle_warm_start_episodes
    if count >= len(entries):
        raise ValueError("Oracle warm start must leave at least one evaluation episode")
    folder = Path(output_dir) / "warm_start"
    folder.mkdir(exist_ok=True)
    annotations = None
    annotation_hash = None
    if config.oracle_reasoning_path:
        payload = Path(config.oracle_reasoning_path).expanduser().read_bytes()
        annotation_hash = hashlib.sha256(payload).hexdigest()
        annotations = json.loads(payload)
        demos = annotations["episodes"]
        if len(demos) != count:
            raise ValueError("Oracle reasoning episode count differs from warm-start prefix")
        for entry, demo in zip(entries[:count], demos):
            if demo["episode_id"] != entry["episode_id"] or demo["game_sha256"] != entry["sha256"]:
                raise ValueError("Oracle reasoning episode identity differs from manifest prefix")
        (folder / "reasoning_annotations.json").write_bytes(payload)
    sources = []
    for position, entry in enumerate(entries[:count]):
        reasoning_steps = annotations["episodes"][position]["steps"] if annotations is not None else None
        episode = replay_oracle(config, entry, position, env_factory, reasoning_steps)
        path = folder / f"episode-{position + 1:04d}.json"
        write_json(path, episode.to_dict())
        method.begin_task(entry["task_type"])
        method.observe_episode(episode)
        sources.append({"position": position, "episode_id": entry["episode_id"],
                        "game_sha256": entry["sha256"], "episode_file": path.name,
                        "episode_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "success": True, "steps": len(episode.steps)})
    write_json(folder / "provenance.json", {"source": "dataset_walkthrough_replayed_in_environment",
               "history_format": config.history_format, "count": count, "scored": False,
               "reasoning_source": annotations.get("source", "authored_annotations") if annotations else None,
               "reasoning_annotations_sha256": annotation_hash,
               "first_evaluation_position": count, "evaluation_episodes": len(entries) - count,
               "retention": "ordinary_fifo_not_pinned", "episodes": sources})
    return count
