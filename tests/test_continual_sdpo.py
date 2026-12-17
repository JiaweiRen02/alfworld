"""Single-rollout SDPO protocol and dense KL on a tiny real Qwen3.5."""
import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from alfworld.continual.config import load_config
from alfworld.continual.logging import load_checkpoint
from alfworld.continual.methods import Method
from alfworld.continual.model import MockBackend
from alfworld.continual.runner import run
from alfworld.continual.sdpo import teacher_records
import test_continual as protocol
import test_continual_ascent as ascent_tests
from test_continual_tt_opsd import local_episode, tiny_backend


def preset(size=4):
    return load_config(f"configs/continual-unseennopick-sdpo-{size}b-seed42.yaml").validate()


class SDPOTests(unittest.TestCase):
    def test_presets_and_feedback(self):
        for size in (4, 9):
            config = preset(size)
            self.assertTrue(config.is_distillation and config.trains_parameters)
            self.assertEqual(config.method, "sdpo")
            self.assertEqual(len(json.loads(Path(config.stream.manifest).read_text())["episodes"]), 110)
            config.ascent.kl_direction = "forward"
            with self.assertRaisesRegex(ValueError, "reverse"):
                config.validate()

        e = local_episode()
        solution, = teacher_records(e)
        self.assertIn("\n".join(s["raw_output"] for s in e.steps), solution["teacher_record"])
        self.assertNotIn("Nothing happens.", solution["teacher_record"])
        e.outcome.update(success=False, end_reason="step_limit")
        e.steps[1].update(feedback="Format error", next_observation="stale")
        records = teacher_records(e)
        for i, record in enumerate(records):
            text = record["teacher_record"]
            self.assertIn(e.steps[i]["feedback"], text)
            self.assertIn("step_limit", text)
            self.assertNotIn(e.steps[1-i]["feedback"], text)
            self.assertNotIn("stale", text)
            self.assertNotIn("Correct solution", text)

    def test_one_rollout_per_task_and_no_teacher_in_prompt(self):
        fixture = protocol.ProtocolTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        config = fixture.config
        config.method = "sdpo"
        config.ascent.kl_direction = "reverse"
        prompts = []

        class Backend(MockBackend):
            def generate(self, messages):
                prompts.append(str(messages))
                return super().generate(messages)

        class Env(protocol.FakeEnv):
            def step(self, action):
                return "feedback only", 0, True, {"won": False, "admissible_commands": []}

        run(config, backend_factory=Backend, env_factory=Env)
        run(config, resume=True, backend_factory=Backend, env_factory=Env)
        state, rows = load_checkpoint(Path(config.output_dir))
        self.assertEqual(len(prompts), 2)
        self.assertNotIn("feedback only", str(prompts))
        self.assertEqual([r["model_version_after"] for r in rows], [1, 2])
        self.assertEqual(state["method"]["history"], [])
        self.assertTrue(all(r["environment_calls"] == 1 for r in rows))

    def test_current_policy_reverse_kl_token_mean_and_resume(self):
        import torch
        ascent_tests.AscentModelTests.setUp(self)  # PyTorch fallbacks for CPU tests.
        backend = tiny_backend(preset())
        method = Method(backend.config, backend)
        self.assertTrue(any("q_proj" in name for name in backend.target_modules))
        e = local_episode()
        initial = backend.state_dict()
        success = method.observe_episode(e)
        self.assertEqual(success["optimizer_steps"], 2)
        saved = backend.state_dict()
        self.assertTrue(any(not torch.equal(saved["adapter"][k], v) for k, v in initial["adapter"].items()))

        e.outcome.update(success=False, end_reason="step_limit")
        expected = 0.
        with torch.no_grad():
            for step, record in zip(e.steps, teacher_records(e)):
                z = backend.tokenizer.encode(record["teacher_record"])
                ids = step["input_token_ids"] + step["output_token_ids"][:-1]
                n = len(step["output_token_ids"])

                def logp(tokens):
                    logits = backend.model(input_ids=torch.tensor([tokens]), use_cache=False).logits
                    return logits[0, -n:].float().log_softmax(-1)

                p, q = logp(ids), logp(z + ids)
                expected += (p.exp() * (p - q)).sum().item()

        calls = []
        original = backend.trainer._response_hidden

        def capture(ids, length):
            calls.append((torch.is_grad_enabled(), backend.model.training))
            return original(ids, length)

        with patch.object(backend.trainer, "_response_hidden", capture), \
                patch.object(backend.model, "disable_adapter", side_effect=AssertionError):
            result = method.observe_episode(e)
        self.assertEqual(calls, [(False, False), (True, True)] * 4)
        self.assertEqual(result["target_tokens"], 5)  # Includes invalid command and both EOS.
        self.assertEqual(result["version_after"], 2)
        self.assertAlmostEqual(result["updates"][0]["loss"], expected / 5, places=6)
        final = backend.state_dict()
        backend.load_state_dict(saved)
        backend.distill_episode(e)
        torch.testing.assert_close(backend.state_dict(), final, rtol=0, atol=0)

        empty = copy.deepcopy(e)
        for step in empty.steps:
            step["output_token_ids"] = []
        self.assertTrue(method.observe_episode(empty)["skipped"])
        self.assertEqual(method.version, 2)
