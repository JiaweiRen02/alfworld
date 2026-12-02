import copy
import json
from pathlib import Path
import tempfile
import unittest

from alfworld.continual.config import Config, load_config
from alfworld.continual.logging import load_checkpoint
from alfworld.continual.model import MockBackend
from alfworld.continual.oracle_warm_start import initialize_oracle_history, replay_oracle
from alfworld.continual.methods import Method
from alfworld.continual.runner import run
from alfworld.continual.stream import prepare_manifest
from tests.test_continual import FakeEnv


class OracleWarmStartTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for i in range(6):
            path = self.root / "json_2.1.1/valid_seen/pick_and_place_simple" / str(i)
            path.mkdir(parents=True)
            (path / "game.tw-pddl").write_text(json.dumps({"solvable": True, "walkthrough": ["look"]}))
            (path / "traj_data.json").write_text(json.dumps({"task_type": "pick_and_place_simple"}))
        self.config = Config(method="icl", history_format="action_only", oracle_warm_start_episodes=3)
        self.config.stream.data_dir = str(self.root)
        self.config.model.backend = "mock"
        self.config.output_dir = str(self.root / "run")

    def test_skip_scoring_fifo_seeds_and_resume(self):
        observed, seeds = [], []

        class Env(FakeEnv):
            def __init__(self, game, max_steps, seed):
                super().__init__()
                seeds.append(seed)

        class Backend(MockBackend):
            fail = True

            def generate(self, messages, **kwargs):
                observed.append(copy.deepcopy(messages))
                if len(observed) == 2 and self.fail:
                    raise RuntimeError("simulated interruption")
                return super().generate(messages, **kwargs)

        c = self.config
        entries = prepare_manifest(c.stream)["episodes"]
        with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
            run(c, backend_factory=Backend, env_factory=Env)
        state, rows = load_checkpoint(Path(c.output_dir))
        self.assertEqual(state["next_position"], 4)
        self.assertEqual([r["position"] for r in rows], [3])
        self.assertEqual([r["episode_id"] for r in rows], [entries[3]["episode_id"]])
        begins = [m["content"].splitlines()[0] for m in observed[0] if m["content"].startswith("BEGIN EPISODE")]
        self.assertEqual(begins, ["BEGIN EPISODE " + e["episode_id"] for e in entries[:4]])
        self.assertIn("Reasoning:", observed[0][0]["content"])
        self.assertEqual([m["content"] for m in observed[0] if m["role"] == "assistant"], ["Action: look"] * 3)
        self.assertEqual([h[0]["content"].splitlines()[0] for h in state["method"]["history"]],
                         ["BEGIN EPISODE " + e["episode_id"] for e in entries[1:4]])
        self.assertEqual(seeds, [42, 43, 44, 45, 46])
        provenance = json.loads((Path(c.output_dir) / "warm_start/provenance.json").read_text())
        self.assertEqual(provenance["evaluation_episodes"], 3)
        self.assertFalse(provenance["scored"])
        self.assertTrue(all(e["success"] for e in provenance["episodes"]))
        seeds.clear()
        Backend.fail = False
        summary = run(c, resume=True, backend_factory=Backend, env_factory=Env)
        self.assertEqual(seeds, [46, 47])  # Oracle prefix is not replayed on resume.
        self.assertEqual(summary["episodes"], 3)
        self.assertEqual(summary["success_rate"], 1)
        state, rows = load_checkpoint(Path(c.output_dir))
        self.assertEqual([r["position"] for r in rows], [3, 4, 5])
        self.assertEqual(state["next_position"], 6)
        self.assertEqual([h[0]["content"].splitlines()[0] for h in state["method"]["history"]],
                         ["BEGIN EPISODE " + e["episode_id"] for e in entries[3:6]])
        c.oracle_warm_start_episodes = 2
        with self.assertRaisesRegex(ValueError, "Resume configuration differs"):
            run(c, resume=True, backend_factory=Backend, env_factory=Env)

    def test_oracle_failures_are_not_accepted_as_demos(self):
        entry = prepare_manifest(self.config.stream)["episodes"][0]

        class InvalidEnv(FakeEnv):
            def reset(self):
                return "observation", {"admissible_commands": ["inventory"], "won": False}

        class LosingEnv(FakeEnv):
            def step(self, action):
                return "Nothing happens.", 0, True, {"admissible_commands": ["look"], "won": False}

        with self.assertRaisesRegex(ValueError, "not admissible"):
            replay_oracle(self.config, entry, 0, InvalidEnv)
        with self.assertRaisesRegex(ValueError, "did not win"):
            replay_oracle(self.config, entry, 0, LosingEnv)
        bad = {**entry, "sha256": "changed"}
        with self.assertRaisesRegex(ValueError, "differs from manifest"):
            replay_oracle(self.config, bad, 0, FakeEnv)

    def test_react_annotations_are_retained_and_only_suffix_is_scored(self):
        c = self.config
        c.history_format = "react"
        c.window_episodes = 3
        c.oracle_warm_start_episodes = 2
        entries = prepare_manifest(c.stream)["episodes"]
        annotations = {"source": "manually_authored_test", "episodes": [
            {"episode_id": e["episode_id"], "game_sha256": e["sha256"],
             "steps": [{"action": "look", "reasoning": "I will inspect the room."}]}
            for e in entries[:2]]}
        path = self.root / "reasoning.json"
        path.write_text(json.dumps(annotations))
        c.oracle_reasoning_path = str(path)
        observed = []

        class Backend(MockBackend):
            def generate(self, messages, **kwargs):
                observed.append(copy.deepcopy(messages))
                return super().generate(messages, **kwargs)

        summary = run(c, backend_factory=Backend, env_factory=FakeEnv)
        self.assertEqual(summary["episodes"], 4)
        self.assertEqual(len(observed), 4)
        first_history = [m["content"] for m in observed[0] if m["role"] == "assistant"]
        self.assertEqual(first_history, ["Reasoning: I will inspect the room.\nAction: look"] * 2)
        self.assertNotIn("I will inspect the room.", json.dumps(observed[2]))  # both demos evicted
        for context in observed:
            self.assertTrue(all(m["content"].startswith("Reasoning:") for m in context if m["role"] == "assistant"))
        state, rows = load_checkpoint(Path(c.output_dir))
        self.assertEqual([r["position"] for r in rows], [2, 3, 4, 5])
        provenance = json.loads((Path(c.output_dir) / "warm_start/provenance.json").read_text())
        self.assertEqual(provenance["history_format"], "react")
        self.assertEqual(provenance["reasoning_source"], "manually_authored_test")
        self.assertIsNotNone(provenance["reasoning_annotations_sha256"])
        self.assertEqual(json.loads((Path(c.output_dir) / "warm_start/reasoning_annotations.json").read_text()), annotations)
        self.assertEqual(run(c, resume=True, backend_factory=Backend, env_factory=FakeEnv), summary)
        self.assertEqual(len(observed), 4)

    def test_reject_mismatched_or_malformed_reasoning(self):
        entry = prepare_manifest(self.config.stream)["episodes"][0]
        self.config.history_format = "react"
        for steps, error in (([], "cover every"),
                             ([{"action": "inventory", "reasoning": "Inspect."}], "action differs"),
                             ([{"action": "look", "reasoning": ""}], "nonempty"),
                             ([{"action": "look", "reasoning": "Inspect.\nAction: inventory"}], "invalid ReAct")):
            with self.subTest(steps=steps), self.assertRaisesRegex(ValueError, error):
                replay_oracle(self.config, entry, 0, FakeEnv, steps)
        with self.assertRaisesRegex(ValueError, "requires reasoning"):
            replay_oracle(self.config, entry, 0, FakeEnv)
        c = self.config
        c.oracle_reasoning_path = str(self.root / "bad.json")
        Path(c.oracle_reasoning_path).write_text(json.dumps({"episodes": [
            {"episode_id": "wrong", "game_sha256": entry["sha256"], "steps": []}
        ] * 3}))
        with self.assertRaisesRegex(ValueError, "identity differs"):
            initialize_oracle_history(c, prepare_manifest(c.stream)["episodes"],
                                      Method(c, MockBackend(c)), self.root, FakeEnv)

    def test_config_guards(self):
        load_config("configs/continual-heat-place-200-icl-action-history-oracle-warm3.yaml").validate()
        load_config("configs/continual-heat-place-200-icl2-react-oracle-warm2.yaml").validate()
        for scope in ("previous-action", "all-action"):
            c = load_config(f"configs/continual-heat-place-200-icl2-{scope}-oracle-warm2.yaml").validate()
            self.assertIsNone(c.oracle_reasoning_path)
            self.assertEqual(c.oracle_warm_start_episodes, 2)
            self.assertEqual(c.window_episodes, 3)
        for key, value in (("oracle_warm_start_episodes", -1), ("oracle_warm_start_episodes", True),
                           ("oracle_warm_start_episodes", 4), ("method", "memoryless"),
                           ("history_format", "react"), ("icl_success_only", True)):
            c = copy.deepcopy(self.config)
            setattr(c, key, value)
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                c.validate()
        self.config.stream.limit = 3
        with self.assertRaisesRegex(ValueError, "leave at least one"):
            self.config.validate()

    def test_identical_action_only_oracles_for_both_history_scopes(self):
        entries = prepare_manifest(self.config.stream)["episodes"]
        histories = []
        for history_format in ("previous_action_only", "action_only"):
            c = copy.deepcopy(self.config)
            c.history_format = history_format
            c.oracle_warm_start_episodes = 2
            c.window_episodes = 3
            c.validate()
            out = self.root / history_format
            out.mkdir()
            method = Method(c, MockBackend(c))
            self.assertEqual(initialize_oracle_history(c, entries, method, out, FakeEnv), 2)
            histories.append(method.history)
            for history in method.history:
                self.assertEqual([m["content"] for m in history if m["role"] == "assistant"], ["Action: look"])
            provenance = json.loads((out / "warm_start/provenance.json").read_text())
            self.assertIsNone(provenance["reasoning_source"])
            self.assertFalse((out / "warm_start/reasoning_annotations.json").exists())
        self.assertEqual(histories[0], histories[1])
