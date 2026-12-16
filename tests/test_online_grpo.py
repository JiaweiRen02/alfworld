"""Success-gated trajectory SFT and on-policy group updates."""
import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from alfworld.continual.config import Config, load_config
from alfworld.continual.grpo import clipped_loss
from alfworld.continual.logging import load_checkpoint
from alfworld.continual.methods import Method
from alfworld.continual.model import HFBackend, MockBackend
from alfworld.continual.runner import run
from alfworld.continual.types import Episode
import test_continual as protocol
import test_trajectory_sft as trajectory
import test_continual_ascent as ascent_tests
from test_continual_tt_opsd import tiny_backend


def group(rewards):
    episodes = []
    for i, r in enumerate(rewards):
        e = Episode("game", "pick", 0, outcome={"success": bool(r)})
        e.steps = [dict(input_token_ids=[3, 5] + [6] * j,
                        output_token_ids=[7 + i] * (i + 1) + [2],
                        format_error="bad" if i == 1 else None) for j in range(1 + i % 2)]
        episodes.append(e)
    return episodes


class ProtocolTests(unittest.TestCase):
    def test_new_sft_gate_and_trajectory(self):
        c = trajectory.config()
        c.method = "new-sft"
        backend = trajectory.backend(c)
        backend.model = Mock()
        backend.model.config.text_config.max_position_embeddings = 8192
        backend.trainer = Mock()
        backend.trainer.train_trajectory.return_value = dict(skipped=False, optimizer_steps=2)
        method = Method(c, backend)
        e = trajectory.episode()
        self.assertEqual(method.observe_episode(e)["skip_reason"], "unsuccessful_episode")
        backend.trainer.train_trajectory.assert_not_called()
        self.assertEqual(method.version, 0)
        e.outcome["success"] = True
        result = method.observe_episode(e)
        self.assertEqual(result["kind"], "new-sft")
        self.assertEqual(result["trajectory"]["retained_steps"], [1, 3])
        backend.trainer.train_trajectory.assert_called_once_with(result["trajectory"])
        e.steps[2]["input_token_ids"] = [1]
        with self.assertRaisesRegex(ValueError, "prefix differs"):
            method.observe_episode(e)
        e.steps[0]["input_truncation"] = {"dropped_messages": 1}
        self.assertEqual(method.observe_episode(e)["skip_reason"], "rollout_context_truncated")
        self.assertEqual(method.version, 1)

    def test_presets_and_validation(self):
        for size in (4, 9):
            for name in ("new-sft", "online-grpo"):
                c = load_config(f"configs/continual-unseennopick-{name}-{size}b-seed42.yaml").validate()
                self.assertTrue(c.trains_parameters)
                self.assertEqual(c.method, name)
                self.assertEqual(c.grpo.num_rollouts, 4)
                self.assertEqual(len(json.loads(Path(c.stream.manifest).read_text())["episodes"]), 110)
        for key, value in (("num_rollouts", 1), ("temperature", 0), ("clip_epsilon", 1),
                           ("advantage_eps", float("nan")), ("optimizer_steps", True)):
            c = Config(method="online-grpo")
            setattr(c.grpo, key, value)
            with self.assertRaises(ValueError):
                c.validate()

    def test_advantages_and_skip(self):
        c = Config(method="online-grpo")
        backend = MockBackend(c)
        method = Method(c, backend)
        for reward in (0, 1):
            result = method.observe_group(group([reward] * 4))
            self.assertEqual(result["advantages"], [0] * 4)
            self.assertTrue(result["skipped"])
            self.assertEqual((method.version, backend.updates), (0, 0))
        for rewards, expected in [([1, 0, 1, 0], [1, -1, 1, -1]),
                                  ([1, 0, 0, 0], [3**.5] + [-3**-.5] * 3)]:
            actual = method.observe_group(group(rewards))
            for x, y in zip(actual["advantages"], expected):
                self.assertAlmostEqual(x, y)
        self.assertEqual((method.version, backend.updates), (2, 4))
        with self.assertRaises(ValueError):
            method.observe_group(group([1, 0]))

    def test_group_metrics_and_resume(self):
        fixture = protocol.ProtocolTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        config = fixture.config
        config.method = "online-grpo"
        config.checkpoint_interval = 1
        seeds = []

        class Env(protocol.FakeEnv):
            def __init__(self, game, steps, seed):
                super().__init__()
                self.won = len(seeds) % 4 == 1
                seeds.append(seed)

            def step(self, action):
                return "Done", 1, True, {"won": self.won, "admissible_commands": []}

        class Backend(MockBackend):
            def generate_batch(self, conversations):
                if self.updates:
                    raise RuntimeError("interrupted")
                return super().generate_batch(conversations)

        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            run(config, backend_factory=Backend, env_factory=Env)
        root = Path(config.output_dir)
        state, rows = load_checkpoint(root)
        self.assertEqual((len(rows), state["method"]["version"]), (1, 1))
        result = run(config, resume=True, env_factory=Env)
        self.assertEqual(seeds, [42] * 4 + [43] * 8)
        self.assertEqual(result["success_rate"], 0)
        self.assertEqual(result["rollout_success_rate"], .25)
        self.assertEqual(result["pass_at_k"], 1)
        self.assertEqual(result["total_environment_calls"], 8)
        with (root / "rollouts.csv").open() as f:
            samples = list(csv.DictReader(f))
        self.assertEqual([int(r["model_version"]) for r in samples], [0] * 4 + [1] * 4)
        self.assertEqual(len((root / "episodes.csv").read_text().splitlines()), 3)


class GRPOModelTests(unittest.TestCase):
    def test_clip_and_gradient_signs(self):
        import torch
        logp = torch.tensor([1., 1., 1.4, .6]).log().requires_grad_()
        loss, _ = clipped_loss(logp, torch.zeros(4), torch.tensor([1., -1., 1., -1.]), .2)
        loss.sum().backward()
        torch.testing.assert_close(logp.grad, torch.tensor([-1., 1., 0., 0.]))

    def test_sampling_and_microbatch_equivalence(self):
        import torch
        from transformers import Qwen3_5ForCausalLM
        ascent_tests.AscentModelTests.setUp(self)
        tiny = tiny_backend()
        c = Config(method="online-grpo")
        c.model.device = "cpu"
        c.grpo.temperature = .8
        c.grpo.logits_chunk_tokens = 2
        backend = HFBackend(c, model=Qwen3_5ForCausalLM(tiny.model.config), tokenizer=tiny.tokenizer)
        backend.tokenizer.eos_token_id = 2
        backend.tokenizer.pad_token_id = 0
        backend.tokenizer.decode = lambda ids, **kw: str(ids)
        with patch.object(backend.model, "generate", return_value=torch.tensor([[3, 7, 2]])) as generate:
            backend._generate_rows([([], "", [3], {})], 2)
            args = generate.call_args.kwargs
            self.assertTrue(args["do_sample"])
            self.assertEqual((args["temperature"], args["top_k"], args["top_p"]), (.8, 0, 1.))
        initial = copy.deepcopy(backend.state_dict())
        rewards = [1, 0, 1, 0]
        episodes = group(rewards)
        clip = torch.nn.utils.clip_grad_norm_

        def train(size):
            c.grpo.turn_batch_size = size
            grads = []

            def capture(params, *args, **kw):
                grads.append([p.grad.detach().clone() for p in params])
                return clip(params, *args, **kw)

            with patch("torch.nn.utils.clip_grad_norm_", capture):
                update = Method(c, backend).observe_group(episodes)
            self.assertEqual(update["rollout_tokens"], [2, 6, 4, 10])
            self.assertEqual(update["optimizer_steps"], 2)
            self.assertLess(update["records"][0]["max_ratio_deviation"], 1e-5)
            self.assertGreater(update["records"][1]["max_ratio_deviation"], 0)
            self.assertGreater(update["records"][0]["gradient_norm"], 0)
            return grads

        # Independent first-step reference. At ratio=1 the gradient is
        # exactly that of advantage-weighted, per-trajectory mean NLL.
        reference = 0
        for e, advantage in zip(episodes, [1., -1., 1., -1.]):
            losses = []
            for step in e.steps:
                prompt, response = step["input_token_ids"], step["output_token_ids"]
                ids = torch.tensor([prompt + response[:-1]])
                logits = backend.model(input_ids=ids, use_cache=False).logits[0, -len(response):]
                losses.append(torch.nn.functional.cross_entropy(
                    logits / .8, torch.tensor(response), reduction="none"))
            reference += advantage * torch.cat(losses).mean() / len(episodes)
        expected_grads = torch.autograd.grad(reference, backend.trainer.parameters)
        serial = train(1)
        for expected, actual in zip(expected_grads, serial[0]):
            torch.testing.assert_close(expected, actual, atol=1e-6, rtol=1e-4)
        backend.load_state_dict(initial)
        batched = train(6)
        for expected, actual in zip(serial, batched):
            for a, b in zip(expected, actual):
                torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-4)
