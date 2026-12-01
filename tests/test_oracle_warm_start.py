import copy
import json
from pathlib import Path
import tempfile
import unittest

from alfworld.continual.config import Config, load_config
from alfworld.continual.logging import load_checkpoint
from alfworld.continual.model import MockBackend
from alfworld.continual.oracle_warm_start import replay_oracle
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

    def test_config_guards(self):
        load_config("configs/continual-heat-place-200-icl-action-history-oracle-warm3.yaml").validate()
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
