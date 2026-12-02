import copy
import itertools
import json
from pathlib import Path
import tempfile
import unittest

from alfworld.continual.config import Config, load_config
from alfworld.continual.logging import load_checkpoint
from alfworld.continual.model import MockBackend
from alfworld.continual.prompting import action_only_history, parse_react
from alfworld.continual.runner import run
from alfworld.continual.types import Generation
from tests.test_continual import FakeEnv


class ActionHistoryTests(unittest.TestCase):
    def test_reasoning_optional_but_action_still_strict(self):
        for text in ("Action: look", "\nAction: look\n"):
            parsed = parse_react(text)
            self.assertIsNone(parsed.error)
            self.assertIsNone(parsed.reasoning)
            self.assertEqual(parsed.action, "look")
        for text in ("Action:", "Action: look\nAction: inventory",
                     "Action: look\nextra", "inspect the room\nAction: look",
                     "```\nAction: look\n```", "<think>x</think>\nAction: look"):
            self.assertIsNotNone(parse_react(text).error, text)
        self.assertIsNotNone(parse_react("Action: look", truncated=True).error)

    def test_projection_preserves_feedback_and_malformed_attempts(self):
        messages = [
            {"role": "user", "content": "Observation: Reasoning: leave observations alone"},
            {"role": "assistant", "content": "Reasoning: secret\nAction: look"},
            {"role": "assistant", "content": "Reasoning: secret without an action"},
            {"role": "user", "content": "Format error: No action was executed."},
            {"role": "assistant", "content": "Reasoning: secret\nAction: look\nAction: inventory\nextra"},
        ]
        original = copy.deepcopy(messages)
        projected = action_only_history(messages)
        self.assertEqual(messages, original)
        self.assertEqual(projected[0], messages[0])
        self.assertEqual(projected[3], messages[3])
        self.assertEqual(projected[1]["content"], "Action: look")
        self.assertEqual(projected[2]["content"], "[No Action line in previous response.]")
        self.assertEqual(projected[4]["content"], "Action: look\nAction: inventory")
        self.assertEqual(action_only_history(projected), projected)

    def test_multistep_runner_history_output_and_resume(self):
        observed = []

        class Env(FakeEnv):
            def step(self, action):
                self.calls += 1
                done = self.calls == 2
                return "Found it." if done else "Keep looking.", int(done), done, {
                    "admissible_commands": ["look"], "won": done}

        class Backend(MockBackend):
            def generate(self, messages, **kwargs):
                observed.append(copy.deepcopy(messages))
                start = max(i for i, m in enumerate(messages)
                            if m["content"].startswith("BEGIN EPISODE"))
                # First turn reasons; second omits reasoning and must still execute.
                has_previous_turn = any(m["role"] == "assistant" for m in messages[start:])
                text = "Action: look" if has_previous_turn else "Reasoning: inspect the room\nAction: look"
                prompt = json.dumps(messages)
                return Generation(text, prompt, list(prompt.encode()), list(text.encode()), 0.0)

        for previous, history_format in itertools.product((1, 2, 3), ("action_only", "previous_action_only")):
            with self.subTest(previous=previous, history_format=history_format), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                for i in range(5):
                    path = root / "json_2.1.1/valid_seen/pick_and_place_simple" / str(i)
                    path.mkdir(parents=True)
                    (path / "game.tw-pddl").write_text(json.dumps({"solvable": True}))
                    (path / "traj_data.json").write_text(json.dumps({"task_type": "pick_and_place_simple"}))
                c = Config(method="icl", history_format=history_format, window_episodes=previous + 1)
                c.model.backend = "mock"
                c.stream.data_dir = tmp
                c.output_dir = str(root / "run")
                result = run(c, backend_factory=Backend, env_factory=Env)
                self.assertEqual(result["success_rate"], 1)
                context = observed[-1]
                self.assertIn("Reasoning:", context[0]["content"])
                self.assertEqual(sum(m["content"].startswith("BEGIN EPISODE") for m in context), previous + 1)
                past = [m for m in context if m["role"] == "assistant"]
                self.assertEqual(len(past), 2 * previous + 1)
                self.assertTrue(all(m["content"] == "Action: look" for m in past[:-1]))
                self.assertEqual(past[-1]["content"], "Reasoning: inspect the room\nAction: look"
                                 if history_format == "previous_action_only" else "Action: look")
                state, _ = load_checkpoint(root / "run")
                self.assertEqual(len(state["method"]["history"]), previous)
                self.assertNotIn("inspect the room", json.dumps(state["method"]["history"]))
                episodes = list((root / "run").rglob("episode.json"))
                self.assertEqual(len(episodes), 5)
                for path in episodes:
                    episode = json.loads(path.read_text())
                    self.assertEqual(episode["outcome"]["attempts"], 2)
                    self.assertEqual(episode["outcome"]["environment_calls"], 2)
                    for index, step in enumerate(episode["steps"]):
                        self.assertIsNone(parse_react(step["raw_output"]).error)
                        self.assertIsNone(step["format_error"])
                        self.assertEqual(step["reasoning"], "inspect the room" if index == 0 else None)
                        self.assertEqual(step["executed_action"], "look")
                run(c, resume=True, backend_factory=Backend, env_factory=Env)
                c.history_format = "react"
                with self.assertRaisesRegex(ValueError, "Resume configuration differs"):
                    run(c, resume=True, backend_factory=Backend, env_factory=Env)

    def test_config(self):
        c = load_config("configs/continual-heat-place-200-icl-action-history.yaml").validate()
        self.assertEqual(c.output_format, "react")
        self.assertEqual(c.history_format, "action_only")
        with self.assertRaisesRegex(ValueError, "history_format"):
            Config(history_format="unknown").validate()
        with self.assertRaisesRegex(ValueError, "ICL only"):
            Config(method="memoryless", history_format="action_only").validate()
