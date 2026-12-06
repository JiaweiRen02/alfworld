import copy
import json
import math
import unittest
from pathlib import Path
from types import SimpleNamespace

from alfworld.continual.config import Config
from alfworld.continual.logging import load_checkpoint
from alfworld.continual.model import MockBackend, HFBackend
from alfworld.continual.runner import run
import test_continual as protocol


class DmpoTests(unittest.TestCase):
    def test_recovery_batch_triggers_and_accumulation_after_resume(self):
        fixture = protocol.ProtocolTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        config = fixture.config
        config.method = "ascent-buckets"
        config.buckets.dmpo = True
        config.buckets.max_retries_per_task = 5
        config.stream.limit = 5
        config.checkpoint_interval = 1
        visits = {}

        class Env(protocol.FakeEnv):
            crash = True

            def __init__(self, game, steps, seed):
                super().__init__()
                self.position = seed - config.stream.seed
                if self.position == 3 and Env.crash:
                    raise RuntimeError("interrupted")
                visits[self.position] = visits.get(self.position, 0) + 1

            def step(self, action):
                won = self.position in (2, 4) or visits[self.position] > 1
                return "Done.", int(won), True, {"admissible_commands": ["look"], "won": won}

        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            run(config, backend_factory=MockBackend, env_factory=Env)
        Env.crash = False
        run(config, resume=True, backend_factory=MockBackend, env_factory=Env)
        root = Path(config.output_dir)
        state, rows = load_checkpoint(root)
        self.assertEqual([r["preference_bucket_size"] for r in rows], [0, 0, 2, 3, 3])
        self.assertEqual([r["model_version_after"] for r in rows], [0, 0, 2, 4, 5])
        self.assertEqual([r["model_version"] for r in rows[2]["retests"]], [1, 1])
        for i, expected in ((2, {0, 1}), (3, {0, 1, 3})):
            update = json.loads((root / rows[i]["attempt_dir"] / "dmpo_update.json").read_text())
            self.assertEqual(set(update["pair_positions"]), expected)
            self.assertEqual(update["reference_policy"], "post_ascent_lora")
            self.assertEqual(update["reference_model_version"], rows[i]["retests"][0]["model_version"])
        self.assertEqual(set(state["method"]["preference_bucket"]), {0, 1, 3})

    def test_pair_uses_latest_failure_and_resets_with_task(self):
        from alfworld.continual.methods import Method
        from test_continual_ascent import episode

        config = Config(method="ascent-buckets", memory_scope="task_type")
        config.buckets.dmpo = True
        method = Method(config, MockBackend(config))
        method.begin_task("heat")
        e = episode()
        e.outcome["success"] = False
        method.retain_bucket_episode(e, {}, "original")
        e.steps[0]["output_token_ids"] = [15]
        method.retain_bucket_episode(e, {}, "failed-retry", retry=True)
        e.steps[0]["output_token_ids"] = [25]
        e.outcome["success"] = True
        method.retain_bucket_episode(e, {}, "recovered", retry=True)
        pair = method.preference_bucket[e.position]
        self.assertEqual(pair["rejected_attempt"], "failed-retry")
        self.assertEqual(pair["rejected_steps"][0]["output_token_ids"], [15])
        self.assertTrue(method.begin_task("cool"))
        self.assertEqual(method.preference_bucket, {})

    def test_streamed_gradient_matches_equation_16(self):
        import torch
        import torch.nn.functional as F
        from transformers import Qwen3_5TextConfig, Qwen3_5ForCausalLM
        from alfworld.continual.dmpo import turn_weight

        torch.set_num_threads(2)
        torch.manual_seed(42)
        config = Config(method="ascent-buckets")
        config.model.device = "cpu"
        config.buckets.dmpo = True
        config.buckets.dmpo_gamma = 0.5
        config.ascent.dropout = 0.1
        config.ascent.logits_chunk_tokens = 1
        arch = Qwen3_5TextConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            layer_types=["full_attention"], max_position_embeddings=256,
            rope_parameters={"rope_type": "default", "rope_theta": 10000., "partial_rotary_factor": 1.,
                             "mrope_section": [1, 1, 2]})
        backend = HFBackend(config, model=Qwen3_5ForCausalLM(arch), tokenizer=SimpleNamespace())
        trainer = backend.trainer
        trainer.optimizer = torch.optim.SGD(trainer.parameters, lr=0.2)
        model = trainer.model
        model.eval()
        with torch.no_grad():
            for n, param in model.named_parameters():
                if "lora_B" in n:
                    param.normal_(std=0.1)

        def step(prompt, response):
            return dict(input_token_ids=prompt, output_token_ids=response)

        a, b, c = step([1, 7], [4, 2]), step([1, 7, 4, 25], [6]), step([1, 7], [9])
        pairs = [([a, b], [c]), ([b], [a])]
        beta = config.buckets.dmpo_beta

        def logp(policy, s):
            prefix, target = s["input_token_ids"], s["output_token_ids"]
            logits = policy(input_ids=torch.tensor([prefix + target[:-1]]), use_cache=False).logits
            return -F.cross_entropy(logits[0, -len(target):], torch.tensor(target), reduction="sum")

        for round_number in (1, 2):
            frozen_ref = copy.deepcopy(model).eval().requires_grad_(False)
            ra, rb, rc = [logp(model, s) - logp(frozen_ref, s) for s in (a, b, c)]
            margins = torch.stack([ra + rb / 3 - rc, rb - ra])
            loss = -F.logsigmoid(beta * margins).mean()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(trainer.parameters, config.ascent.max_grad_norm)
            self.assertGreater(norm.item(), 0.0)
            expected = [p.detach() - 0.2 * p.grad for p in trainer.parameters]
            trainer.optimizer.zero_grad(set_to_none=True)
            update = backend.dmpo_update(pairs)
            self.assertAlmostEqual(update["loss"], math.log(2))
            self.assertAlmostEqual(update["loss"], loss.item(), places=6)
            self.assertEqual((trainer.steps, update["optimizer_steps"]), (round_number, 1))
            for p, value in zip(trainer.parameters, expected):
                torch.testing.assert_close(p, value, rtol=1e-5, atol=1e-7)
        self.assertEqual([turn_weight(1, 2, g) for g in (0, 1)], [0, 0.5])
