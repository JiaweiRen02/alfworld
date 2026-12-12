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
    def test_plain_ascent_distills_each_recovery_and_resumes(self):
        fixture = protocol_tests.ProtocolTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        config = fixture.config
        config.method = "ascent"
        config.ascent.replay = True
        config.ascent.replay_buffer_size = 5
        config.buckets.max_retries_per_task = 2
        config.checkpoint_interval = 1
        config.stream.limit = 6
        root = Path(config.output_dir)

        class Env(FakeEnv):
            latest = -1

            def __init__(self, game, steps, seed):
                super().__init__()
                self.pos = seed - config.stream.seed
                Env.latest = max(Env.latest, self.pos)

            def step(self, action):
                won = self.pos >= 3 or (self.pos < 2 and Env.latest >= 2)
                return "Done.", int(won), True, {"admissible_commands": ["look"], "won": won}

        class Backend(MockBackend):
            interrupt = True

            def distill_batch(self, episodes):
                if Backend.interrupt and self.updates == 1:
                    raise RuntimeError("interrupted during recovery distillation")
                result = super().distill_batch(episodes)
                result["positions"] = [e.position for e in episodes]
                return result

        with self.assertRaisesRegex(RuntimeError, "interrupted during recovery"):
            run(config, backend_factory=Backend, env_factory=Env)
        state, rows = load_checkpoint(root)
        self.assertEqual(len(rows), 2)
        self.assertEqual(state["method"]["failure_bucket"][0]["retry_count"], 1)
        self.assertEqual(state["backend"]["updates"], 0)
        Backend.interrupt = False
        result = run(config, resume=True, backend_factory=Backend, env_factory=Env)
        state, rows = load_checkpoint(root)
        self.assertEqual([r["failure_bucket_size"] for r in rows], [1, 2, 1, 1, 1, 1])
        self.assertEqual([len(r["retests"]) for r in rows], [0, 1, 2, 1, 1, 0])
        self.assertEqual(state["method"]["failure_bucket"][2]["retry_count"], 2)
        self.assertEqual(state["backend"]["updates"], 5)
        self.assertEqual([e["episode_id"] for e in state["backend"]["replay_buffer"]],
                         [r["episode_id"] for r in rows[3:]])
        self.assertEqual(result["success_rate"], 3 / 6)
        self.assertEqual(result["solved_rate"], 5 / 6)
        recovered = rows[2]["retests"]
        self.assertEqual({r["position"] for r in recovered}, {0, 1})
        for i, retry in enumerate(recovered):
            self.assertTrue(retry["success"])
            self.assertEqual(retry["model_version"], 0)
            update = json.loads((root / retry["attempt_dir"] / "update.json").read_text())
            self.assertEqual(update["positions"], [retry["position"]])
            self.assertEqual((update["version_before"], update["version_after"]), (i, i + 1))

        config.ascent.replay = False
        with self.assertRaisesRegex(ValueError, "Resume configuration differs"):
            run(config, resume=True, backend_factory=Backend, env_factory=Env)
        config.output_dir = str(fixture.root / "disabled")
        Env.latest = -1
        result = run(config, backend_factory=Backend, env_factory=Env)
        state, _ = load_checkpoint(Path(config.output_dir))
        self.assertEqual(state["backend"]["updates"], 3)
        self.assertNotIn("failure_bucket", state["method"])
        self.assertNotIn("retest_episodes", result)
        config_path = Path(config.output_dir) / "config.json"
        legacy = json.loads(config_path.read_text())
        del legacy["ascent"]["replay"]
        config_path.write_text(json.dumps(legacy))
        run(config, resume=True, backend_factory=Backend, env_factory=Env)

    def test_config_and_sampling(self):
        config = load_config("configs/continual-ascent-buckets.yaml").validate()
        config.memory_scope = "task_type"
        config.stream.order = "shuffled"
        with self.assertRaisesRegex(ValueError, "task_blocked"):
            config.validate()
        config.stream.order = "task_blocked"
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
        self.assertEqual(len(set(method.sample_failures(5))), 3)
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
            self.assertEqual(method.sample_failures(1), [0])
            method.retain_bucket_episode(e, {}, "retry", retry=True)
        self.assertEqual(method.failure_bucket[0]["retry_count"], 5)
        restored = Method(config, MockBackend(config))
        restored.load_state_dict(method.state_dict())
        self.assertEqual(restored.sample_failures(2), [])
        self.assertIn(0, restored.failure_bucket)
        e.position = 1
        restored.retain_bucket_episode(e, {}, "new")
        self.assertEqual(restored.sample_failures(2), [1])
        config.buckets.max_retries_per_task = 0
        self.assertEqual(restored.sample_failures(2), [])
        config.buckets.max_retries_per_task = None
        self.assertEqual(set(restored.sample_failures(2)), {0, 1})

    def test_runner_stops_at_five_retests(self):
        self.check_retry_cap_on_resume(legacy=False)

    def test_legacy_resume_keeps_same_round_retests(self):
        self.check_retry_cap_on_resume(legacy=True)

    def check_retry_cap_on_resume(self, legacy):
        fixture = protocol_tests.ProtocolTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        config = fixture.config
        config.method = "ascent-buckets"
        config.buckets.max_retries_per_task = 5
        config.stream.limit = 9
        config.checkpoint_interval = 1 if legacy else 2
        interrupt_position = 1 if legacy else 5

        class Env(FakeEnv):
            crash = True
            def __init__(self, game, steps, seed):
                super().__init__()
                self.position = seed - config.stream.seed
            def reset(self):
                if self.position == interrupt_position and Env.crash:
                    raise RuntimeError("interrupted before cap")
                return super().reset()
            def step(self, action):
                won = self.position != 1
                return "Done.", int(won), True, {"admissible_commands": ["look"], "won": won}

        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            run(config, backend_factory=MockBackend, env_factory=Env)
        root = Path(config.output_dir)
        if legacy:
            path = root / "metadata.json"
            saved = json.loads(path.read_text())
            saved["protocol"] = "streaming_adaptation_with_failure_retests_v1"
            path.write_text(json.dumps(saved))
        Env.crash = False
        run(config, resume=True, backend_factory=MockBackend, env_factory=Env)
        state, rows = load_checkpoint(root)
        retries = [t for r in rows for t in r["retests"]]
        self.assertEqual(retries[0]["trigger_position"], 1 if legacy else 2)
        self.assertEqual([t["retry_count"] for t in retries], [1, 2, 3, 4, 5])
        self.assertEqual(state["method"]["failure_bucket"][1]["retry_count"], 5)
        self.assertEqual(rows[-1]["failure_bucket_size"], 1)
        self.assertEqual(rows[-1]["retests"], [])
        self.assertEqual(state["backend"]["updates"], 9)

        # Old saved bucket configs omitted the cap; they retain unlimited semantics.
        config.buckets.max_retries_per_task = None
        saved = json.loads((root / "config.json").read_text())
        saved["buckets"].pop("max_retries_per_task")
        saved["buckets"].pop("success_sampling")
        (root / "config.json").write_text(json.dumps(saved))
        run(config, resume=True, backend_factory=MockBackend, env_factory=Env)

    def test_relevance_tiers_selection_ties_and_metadata(self):
        import random
        from alfworld.continual.buckets import relevance_tier, task_metadata
        config = load_config("configs/continual-heat-place-200-ascent-buckets-relevant-retry5.yaml").validate()
        query = {"task_type": "heat", "floor_plan": "FloorPlan1",
                 "object_target": "Mug", "parent_target": "Cabinet"}
        candidates = [
            query,
            {**query, "floor_plan": "FloorPlan2"},
            {**query, "floor_plan": "FloorPlan2", "object_target": "Cup"},
            {**query, "task_type": "clean"},
            {**query, "task_type": "clean", "object_target": "Cup"},
        ]
        self.assertEqual([relevance_tier(query, c) for c in candidates], [1, 2, 3, 4, 5])
        # Same-family weak matches always beat cross-family exact object matches.
        for changes in ({"parent_target": "Shelf"}, {"object_target": "Cup"},
                        {"floor_plan": "FloorPlan2", "parent_target": "Shelf"}):
            self.assertEqual(relevance_tier(query, {**query, **changes}), 3)
        method = Method(config, MockBackend(config))
        e = episode()
        with patch("alfworld.continual.buckets.task_metadata", side_effect=candidates):
            for i in reversed(range(5)):
                e.position = i
                method.retain_bucket_episode(e, {}, "trace")
        e.position = 4  # current success, tier 1; insertion order must not determine ranking
        keys, info = method.sample_successes(e)
        self.assertEqual(keys, [4, 3, 2])
        self.assertEqual(info["sampled_relevance_tiers"], [1, 2, 3])
        self.assertEqual(info["relevance_policy"], "family_five_tier_v2")
        # Sparse same-family buckets fall back to same-object cross-family first.
        del method.success_bucket[2]
        self.assertEqual(method.sample_successes(e)[0], [4, 3, 1])
        config.buckets.train_batch_size = 9
        self.assertEqual(method.sample_successes(e)[0], [4, 3, 1, 0])
        config.buckets.train_batch_size = 3
        for record in method.success_bucket.values():
            record["relevance"] = copy.deepcopy(query)
        rng = random.getstate()
        first = method.sample_successes(e)[0]
        restored = Method(config, MockBackend(config))
        restored.load_state_dict(method.state_dict())
        random.setstate(rng)
        self.assertEqual(restored.sample_successes(e)[0], first)
        self.assertEqual(len(set(first)), 3)
        selections = {tuple(method.sample_successes(e)[0]) for _ in range(12)}
        self.assertGreater(len(selections), 1)
        # Empty success bucket still logs the failed query and skips training.
        e.position = 7
        e.outcome["success"] = False
        with patch("alfworld.continual.buckets.task_metadata", return_value=query):
            restored.retain_bucket_episode(e, {}, "failed")
        restored.success_bucket.clear()
        self.assertTrue(restored.observe_episode(e)["skipped"])
        self.assertEqual(restored.sample_failures(7), [])
        self.assertEqual(restored.sample_failures(8), [7])
        with tempfile.TemporaryDirectory() as tmp:
            config.stream.data_dir = tmp
            Path(tmp, "traj_data.json").write_text(json.dumps({
                "task_type": "heat", "scene": {"floor_plan": "FloorPlan1", "object_poses": "unused"},
                "pddl_params": {"object_target": "Mug", "parent_target": "Cabinet"},
                "plan": "unused"}))
            self.assertEqual(task_metadata(config, {"game": "game.tw-pddl"}), query)
        config.buckets.success_sampling = "invalid"
        with self.assertRaisesRegex(ValueError, "success_sampling"):
            config.validate()

    def test_light_task_relevance_uses_target_lamp(self):
        from alfworld.continual.buckets import relevance_tier, task_metadata
        config = Config(method="ascent-buckets")
        data = {"task_type": "look_at_obj_in_light",
                "scene": {"floor_plan": "FloorPlan216"},
                "pddl_params": {"object_target": "Statue", "parent_target": "",
                                "toggle_target": "DeskLamp"}}
        with tempfile.TemporaryDirectory() as tmp:
            config.stream.data_dir = tmp
            path = Path(tmp, "traj_data.json")
            path.write_text(json.dumps(data))
            query = task_metadata(config, {"game": "game.tw-pddl"})
            self.assertEqual(query["parent_target"], "DeskLamp")
            self.assertEqual(relevance_tier(query, query), 1)
            self.assertEqual(relevance_tier(query, {**query, "parent_target": "FloorLamp"}), 3)
            # A lamp must not substitute for a missing placement destination.
            data["task_type"] = "pick_and_place_simple"
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "complete task metadata"):
                task_metadata(config, {"game": "game.tw-pddl"})
            data["task_type"] = "look_at_obj_in_light"
            del data["pddl_params"]["toggle_target"]
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "complete task metadata"):
                task_metadata(config, {"game": "game.tw-pddl"})

    def test_explicit_batch_episode_weights(self):
        trainer = object.__new__(AscentTrainer)
        first, second = episode(), episode()
        second.steps = second.steps[:1]
        with patch.object(trainer, "train_turns", return_value={}) as train:
            trainer.train_batch([first, second], [[1], [2]], 4096)
        self.assertEqual(train.call_args.kwargs["turn_weights"], [.25, .25, .5])
        self.assertEqual(train.call_args.args[1], [[1], [1], [2]])

    def test_schedule_recovery_and_resume(self):
        self.check_schedule_recovery("random")

    def test_relevant_schedule_recovery_and_resume(self):
        self.check_schedule_recovery("relevant")

    def check_schedule_recovery(self, sampling):
        # Use existing fake manifest setup without inheriting its entire suite.
        fixture = protocol_tests.ProtocolTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        config = fixture.config
        config.method = "ascent-buckets"
        config.stream.limit = 5
        config.checkpoint_interval = 2
        config.buckets.success_sampling = sampling
        for i, path in enumerate(sorted(Path(config.stream.data_dir).rglob("traj_data.json"))):
            data = json.loads(path.read_text())
            data.update(scene={"floor_plan": f"FloorPlan{i % 3}"},
                        pddl_params={"object_target": "Mug", "parent_target": "Cabinet"})
            path.write_text(json.dumps(data))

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
                if Env.fail == "after_train" and self.position == 1 and Backend.active.updates == 3:
                    raise RuntimeError("injected")
                if Env.fail == "during_retry" and self.position == 2 and Backend.active.updates == 4:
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
        self.assertEqual(result["solved_rate"], .8)
        self.assertEqual(result["retest_episodes"], 3)
        self.assertEqual(clean["backend"]["updates"], 5)
        self.assertEqual(set(clean["method"]["failure_bucket"]), {4})
        self.assertEqual([[t["position"] for t in row["retests"]] for row in rows],
                         [[], [], [1], [2], [3]])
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
            self.assertEqual(resumed_result["solved_rate"], .8)
            for row in resumed_rows:
                update = json.loads((Path(config.output_dir) / row["attempt_dir"] / "update.json").read_text())
                self.assertEqual(update["success_sampling"], sampling)
                if sampling == "relevant":
                    self.assertEqual(len(update["sampled_relevance_tiers"]), len(update["sampled_positions"]))
            for pos, record in resumed["method"]["success_bucket"].items():
                self.assertEqual(record["retry_count"], int(pos != 0))
                self.assertTrue(record["episode"]["outcome"]["success"])

        if sampling == "relevant":
            path = Path(config.output_dir) / "metadata.json"
            saved = json.loads(path.read_text())
            saved.pop("bucket_relevance_policy")
            path.write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError, "relevance policy changed"):
                run(config, resume=True, backend_factory=Backend, env_factory=Env)


class BucketRealModelTests(unittest.TestCase):
    setUp = ascent_tests.AscentModelTests.setUp
    check_model = ascent_tests.AscentModelTests.check_model
    # Run the existing tiny real Qwen numerical checks through the new batch API.
    def test_bucket_batch_real_model(self):
        from alfworld.continual.model import HFBackend
        original = HFBackend.distill_batch
        with patch.object(HFBackend, "distill_episode", lambda backend, e: original(backend, [e])):
            self.check_model("ascent-buckets")
