"""Family-isolated replay and split concatenation, including boundary recovery."""
import copy
import json
from pathlib import Path
import shutil
import unittest

from alfworld.continual.config import Config
from alfworld.continual.logging import load_checkpoint
from alfworld.continual.methods import Method
from alfworld.continual.model import MockBackend
from alfworld.continual.runner import run
from alfworld.continual.stream import build_manifest, validate_manifest
from test_continual import FakeEnv
import test_continual as protocol_tests


class FamilyResetTests(unittest.TestCase):
    def test_single_gpu_budget_preflight(self):
        from unittest.mock import patch
        from alfworld.continual.model import HFBackend
        config = Config(method="ascent")
        config.model.gpu_memory_gib = [22]
        config.validate()
        with patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.mem_get_info", return_value=(int(23.9 * 1024**3), 80 * 1024**3)), \
                patch("torch.cuda.set_per_process_memory_fraction") as set_cap, \
                patch("transformers.Qwen3_5ForCausalLM.from_pretrained", side_effect=RuntimeError("reached model load")):
            with self.assertRaisesRegex(RuntimeError, "reached model load"):
                HFBackend(config, tokenizer=object())
            set_cap.assert_called_once_with(22 / 80, "cuda:0")
            config.model.gpu_memory_gib = [24]
            with self.assertRaisesRegex(RuntimeError, "headroom"):
                HFBackend(config, tokenizer=object())
            config.model.gpu_memory_gib = []
            with self.assertRaisesRegex(RuntimeError, "24 GiB"):
                HFBackend(config, tokenizer=object())
        config.model.gpu_memory_gib = [22, 22]
        with self.assertRaisesRegex(ValueError, "one positive finite cap per device"):
            config.validate()

    def setUp(self):
        self.fixture = protocol_tests.ProtocolTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.tearDown)
        self.config = self.fixture.config
        self.config.stream.order = "task_blocked"
        self.config.stream.limit = None
        self.config.memory_scope = "task_type"

    def test_combined_manifest_preserves_each_family_source_order(self):
        config = self.config.stream
        data = Path(config.data_dir) / "json_2.1.1"
        shutil.copytree(data / "valid_seen", data / "valid_unseen")
        seen = build_manifest(config)
        config.split = "valid_unseen"
        unseen = build_manifest(config)
        config.split = "valid_seen_unseen"
        merged = build_manifest(config)
        validate_manifest(merged, config)
        self.assertEqual(len(merged["episodes"]), 24)
        self.assertEqual(len({e["episode_id"] for e in merged["episodes"]}), 24)
        self.assertEqual(merged, build_manifest(config))
        for family in dict.fromkeys(e["task_type"] for e in seen["episodes"]):
            block = [e for e in merged["episodes"] if e["task_type"] == family]
            expected = [{**e, "source_split": source, "episode_id": f"{source}/{e['episode_id']}"}
                        for source, part in (("valid_seen", seen), ("valid_unseen", unseen))
                        for e in part["episodes"] if e["task_type"] == family]
            self.assertEqual(block, expected)
        for corruption in ("source", "identity", "family", "interleaved"):
            bad = copy.deepcopy(merged)
            if corruption == "source":
                bad["episodes"][0]["source_split"] = "train"
            elif corruption == "identity":
                bad["episodes"][0]["episode_id"] = "missing-source"
            elif corruption == "family":
                bad["episodes"][0]["task_type"] = "look_at_obj_in_light"
            else:
                bad["episodes"][1], bad["episodes"][-1] = bad["episodes"][-1], bad["episodes"][1]
            with self.subTest(corruption=corruption), self.assertRaises(ValueError):
                validate_manifest(bad, config)

    def test_buckets_reset_and_cumulative_metrics_survive_boundary_resume(self):
        config = self.config
        config.method = "ascent-buckets"
        config.buckets.success_sampling = "relevant"
        config.buckets.max_retries_per_task = 5
        data = Path(config.stream.data_dir)
        for family in (data / "json_2.1.1/valid_seen").iterdir():
            shutil.copytree(family / "0", family / "2")
        for path in data.rglob("traj_data.json"):
            value = json.loads(path.read_text())
            value.update(scene={"floor_plan": "FloorPlan1"},
                         pddl_params={"object_target": "Mug", "parent_target": "Cabinet",
                                      "toggle_target": "DeskLamp"})
            path.write_text(json.dumps(value))

        class Backend(MockBackend):
            active = None
            def __init__(self, config):
                super().__init__(config)
                Backend.active = self

        class Env(FakeEnv):
            interrupt = False
            def __init__(self, game, steps, seed):
                super().__init__()
                self.position = seed - config.stream.seed
            def reset(self):
                if self.position == 3 and Env.interrupt:
                    raise RuntimeError("family boundary interrupted")
                return super().reset()
            def step(self, action):
                phase = self.position % 3
                won = phase == 1 or (phase == 0 and Backend.active.updates > 0)
                return "Done.", int(won), True, {"admissible_commands": ["look"], "won": won}

        run(config, backend_factory=Backend, env_factory=Env)
        clean_state, clean_rows = load_checkpoint(Path(config.output_dir))
        config.output_dir = str(self.fixture.root / "interrupted")
        Env.interrupt = True
        with self.assertRaisesRegex(RuntimeError, "family boundary interrupted"):
            run(config, backend_factory=Backend, env_factory=Env)
        state, rows = load_checkpoint(Path(config.output_dir))
        self.assertEqual(state["next_position"], 3)
        self.assertEqual(set(state["method"]["failure_bucket"]), {2})
        Env.interrupt = False
        result = run(config, resume=True, backend_factory=Backend, env_factory=Env)
        state, rows = load_checkpoint(Path(config.output_dir))
        self.assertEqual([r["success"] for r in rows], [False, True, False] * 6)
        self.assertEqual([r["model_version_after"] for r in rows], [0, 1, 2] * 6)
        self.assertEqual([r["success_bucket_size"] for r in rows], [0, 2, 2] * 6)
        self.assertEqual([r["sampled_training_positions"] for r in rows],
                         [r["sampled_training_positions"] for r in clean_rows])
        self.assertEqual(state["backend"], clean_state["backend"])
        self.assertEqual(state["rng"]["python"], clean_state["rng"]["python"])
        self.assertEqual(set(state["method"]["success_bucket"]), {15, 16})
        self.assertEqual(set(state["method"]["failure_bucket"]), {17})
        self.assertEqual(rows[-1]["solved_tasks"], 12)
        self.assertEqual(result["solved_tasks"], 12)
        self.assertEqual(result["solved_rate"], 12 / 18)
        for row in rows:
            self.assertTrue(all(p // 3 == row["position"] // 3 for p in row["sampled_training_positions"]))
            self.assertTrue(all(t["position"] // 3 == row["position"] // 3 for t in row["retests"]))
            if row["position"] % 3 == 0:
                self.assertFalse(row["sampled_training_positions"])
                self.assertFalse(row["retests"])
                self.assertEqual(row["memory_reset_before"], row["position"] > 0)

    def test_same_family_across_source_boundary_keeps_state(self):
        config = self.config
        config.method = "ascent-buckets"
        method = Method(config, MockBackend(config))
        method.begin_task("pick_and_place_simple")
        method.success_bucket[0] = {"source_split": "valid_seen"}
        method.failure_bucket[1] = {}
        method.backend.updates = 7
        self.assertFalse(method.begin_task("pick_and_place_simple"))
        self.assertEqual(method.backend.updates, 7)
        self.assertTrue(method.success_bucket)
        self.assertTrue(method.begin_task("look_at_obj_in_light"))
        self.assertEqual(method.backend.updates, 0)
        self.assertFalse(method.success_bucket)
        self.assertFalse(method.failure_bucket)
