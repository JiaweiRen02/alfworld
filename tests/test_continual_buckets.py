"""Bucket scheduling, transactional resume, and explicit ASCENT batches."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from alfworld.continual.config import Config, load_config
from alfworld.continual.methods import Method
from alfworld.continual.model import MockBackend
from alfworld.continual.runner import run
from alfworld.continual.logging import load_checkpoint
from alfworld.continual.ascent import AscentTrainer
from test_continual_ascent import episode
import test_continual_ascent as ascent_tests
from test_continual import FakeEnv
import test_continual as protocol_tests


class BucketTests(unittest.TestCase):
    def test_config_and_sampling(self):
        config = load_config("configs/continual-ascent-buckets.yaml").validate()
        config.memory_scope = "task_type"
        with self.assertRaisesRegex(ValueError, "memory_scope"):
            config.validate()
        config.memory_scope = "stream"
        method = Method(config, MockBackend(config))
        e = episode()
        self.assertTrue(method.observe_episode(e)["skipped"])
        for i in range(7):
            e.position = i
            method.retain_bucket_episode(e, {"game": str(i)}, "trace")
        e.outcome["success"] = False
        result = method.observe_episode(e)
        self.assertFalse(result["skipped"])
        self.assertEqual(len(set(result["sampled_positions"])), 3)
        saved = method.state_dict()
        method.success_bucket.clear()
        method.load_state_dict(saved)
        self.assertEqual(len(method.success_bucket), 7)

    def test_failure_retention_and_migration(self):
        config = Config(method="ascent-buckets")
        method = Method(config, MockBackend(config))
        e = episode()
        e.outcome["success"] = False
        for i in range(5):
            e.position = i
            method.retain_bucket_episode(e, {"game": str(i)}, "original")
        self.assertEqual(len(set(method.sample_failures())), 3)
        e.position = 0
        method.retain_bucket_episode(e, {"game": "0"}, "failed-retry", retry=True)
        self.assertEqual(len(method.failure_bucket), 5)
        self.assertEqual(method.failure_bucket[0]["retry_count"], 1)
        e.outcome["success"] = True
        e.steps[0]["output_token_ids"] = [42]
        method.retain_bucket_episode(e, {"game": "0"}, "successful-retry", retry=True)
        self.assertNotIn(0, method.failure_bucket)
        self.assertEqual(method.success_bucket[0]["episode"]["steps"][0]["output_token_ids"], [42])
        self.assertEqual(method.success_bucket[0]["retry_count"], 2)
        self.assertEqual(method.observe_episode(e)["sampled_positions"], [0])

    def test_retry_cap_boundary_and_checkpoint(self):
        config = load_config("configs/continual-heat-place-200-ascent-buckets-retry5.yaml").validate()
        self.assertEqual(config.buckets.max_retries_per_task, 5)
        for invalid in (-1, True, 1.5, "5"):
            config.buckets.max_retries_per_task = invalid
            with self.assertRaisesRegex(ValueError, "max_retries_per_task"):
                config.validate()
        config.buckets.max_retries_per_task = 5
        method = Method(config, MockBackend(config))
        e = episode()
        e.outcome["success"] = False
        method.retain_bucket_episode(e, {}, "first")
        for i in range(5):
            self.assertEqual(method.sample_failures(), [0])
            method.retain_bucket_episode(e, {}, "retry", retry=True)
        self.assertEqual(method.failure_bucket[0]["retry_count"], 5)
        restored = Method(config, MockBackend(config))
        restored.load_state_dict(method.state_dict())
        self.assertEqual(restored.sample_failures(), [])
        self.assertIn(0, restored.failure_bucket)
        e.position = 1
        restored.retain_bucket_episode(e, {}, "new")
        self.assertEqual(restored.sample_failures(), [1])
        config.buckets.max_retries_per_task = 0
        self.assertEqual(restored.sample_failures(), [])
        config.buckets.max_retries_per_task = None
        self.assertEqual(set(restored.sample_failures()), {0, 1})

    def test_runner_stops_at_five_retests(self):
        fixture = protocol_tests.ProtocolTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        config = fixture.config
        config.method = "ascent-buckets"
        config.buckets.max_retries_per_task = 5
        config.stream.limit = 9
        config.checkpoint_interval = 2

        class Env(FakeEnv):
            crash = True
            def __init__(self, game, steps, seed):
                super().__init__()
                self.position = seed - config.stream.seed
            def reset(self):
                if self.position == 5 and Env.crash:
                    raise RuntimeError("interrupted before cap")
                return super().reset()
            def step(self, action):
                won = self.position != 1
                return "Done.", int(won), True, {"admissible_commands": ["look"], "won": won}

        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            run(config, backend_factory=MockBackend, env_factory=Env)
        Env.crash = False
        run(config, resume=True, backend_factory=MockBackend, env_factory=Env)
        root = Path(config.output_dir)
        state, rows = load_checkpoint(root)
        retries = [t for r in rows for t in r["retests"]]
        self.assertEqual([t["retry_count"] for t in retries], [1, 2, 3, 4, 5])
        self.assertEqual(state["method"]["failure_bucket"][1]["retry_count"], 5)
        self.assertEqual(rows[-1]["failure_bucket_size"], 1)
        self.assertEqual(rows[-1]["retests"], [])
        self.assertEqual(state["backend"]["updates"], 9)

        # Old saved bucket configs omitted the cap; they retain unlimited semantics.
        config.buckets.max_retries_per_task = None
        saved = json.loads((root / "config.json").read_text())
        saved["buckets"].pop("max_retries_per_task")
        (root / "config.json").write_text(json.dumps(saved))
        run(config, resume=True, backend_factory=MockBackend, env_factory=Env)

    def test_explicit_batch_episode_weights(self):
        trainer = object.__new__(AscentTrainer)
        first, second = episode(), episode()
        second.steps = second.steps[:1]
        with patch.object(trainer, "train_turns", return_value={}) as train:
            trainer.train_batch([first, second], [[1], [2]], 4096)
        self.assertEqual(train.call_args.kwargs["turn_weights"], [.25, .25, .5])
        self.assertEqual(train.call_args.args[1], [[1], [1], [2]])

    def test_schedule_recovery_and_resume(self):
        # Use existing fake manifest setup without inheriting its entire suite.
        fixture = protocol_tests.ProtocolTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        config = fixture.config
        config.method = "ascent-buckets"
        config.stream.limit = 5
        config.checkpoint_interval = 2

        class Backend(MockBackend):
            active = None
            def __init__(self, config):
                super().__init__(config)
                Backend.active = self

        class Env(FakeEnv):
            fail = None
            def __init__(self, game, steps, seed):
                super().__init__()
                self.position = seed - config.stream.seed
            def reset(self):
                if Env.fail == "after_train" and self.position == 1 and Backend.active.updates == 2:
                    raise RuntimeError("injected")
                if Env.fail == "during_retry" and self.position == 2 and Backend.active.updates == 3:
                    raise RuntimeError("injected")
                return super().reset()
            def step(self, action):
                # First episode succeeds, later first visits fail; their retests succeed.
                won = self.position == 0 or Backend.active.updates > self.position
                return "Done.", int(won), True, {"admissible_commands": ["look"], "won": won}

        def execute(name, resume=False):
            config.output_dir = str(fixture.root / name)
            result = run(config, resume=resume, backend_factory=Backend, env_factory=Env)
            state, rows = load_checkpoint(Path(config.output_dir))
            return result, state, rows

        result, clean, rows = execute("clean")
        self.assertEqual([r["success"] for r in rows], [True, False, False, False, False])
        self.assertEqual(result["success_rate"], .2)
        self.assertEqual(result["solved_rate"], 1.)
        self.assertEqual(result["retest_episodes"], 4)
        self.assertEqual(clean["backend"]["updates"], 5)
        self.assertFalse(clean["method"]["failure_bucket"])
        self.assertEqual(rows[1]["retests"][0]["position"], 1)
        self.assertNotIn(1, rows[1]["sampled_training_positions"])
        for fail in ("after_train", "during_retry"):
            Env.fail = fail
            with self.assertRaisesRegex(RuntimeError, "injected"):
                execute(fail)
            Env.fail = None
            resumed_result, resumed, resumed_rows = execute(fail, resume=True)
            self.assertEqual(resumed["backend"], clean["backend"])
            self.assertEqual(resumed["rng"]["python"], clean["rng"]["python"])
            self.assertEqual([r["sampled_training_positions"] for r in resumed_rows],
                             [r["sampled_training_positions"] for r in rows])
            self.assertEqual(resumed_result["solved_rate"], 1.)
            for pos, record in resumed["method"]["success_bucket"].items():
                self.assertEqual(record["retry_count"], int(pos != 0))
                self.assertTrue(record["episode"]["outcome"]["success"])


class BucketRealModelTests(unittest.TestCase):
    setUp = ascent_tests.AscentModelTests.setUp
    check_model = ascent_tests.AscentModelTests.check_model
    # Run the existing tiny real Qwen numerical checks through the new batch API.
    def test_bucket_batch_real_model(self):
        from alfworld.continual.model import HFBackend
        original = HFBackend.distill_batch
        with patch.object(HFBackend, "distill_episode", lambda backend, e: original(backend, [e])):
            self.check_model("ascent-buckets")
