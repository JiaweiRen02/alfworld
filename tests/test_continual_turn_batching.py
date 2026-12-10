"""Serial references for microbatched bucket training and lockstep retests."""
import copy
import unittest
from unittest.mock import patch

from alfworld.continual.runner import drive_episodes
import test_continual_ascent as ascent_tests
from test_continual_tt_opsd import tiny_backend


class TurnBatchTests(unittest.TestCase):
    def setUp(self):
        ascent_tests.AscentModelTests.setUp(self)

    def test_unequal_distillation_weights_gradients_and_two_optimizer_steps(self):
        import torch
        trainer = tiny_backend().trainer
        first, second = ascent_tests.episode(), ascent_tests.episode()
        second.steps = second.steps[:1]
        second.steps[0].update(input_token_ids=[8, 9], output_token_ids=[7, 2])
        prefixes = [[11], [15, 16, 17]]
        initial = copy.deepcopy(trainer.model.state_dict())
        optimizer = copy.deepcopy(trainer.state_dict())
        clip = torch.nn.utils.clip_grad_norm_

        def train(size):
            trainer.config.turn_batch_size = size
            gradients = []

            def capture(params, *args, **kwargs):
                gradients.append([p.grad.detach().clone() for p in params])
                return clip(params, *args, **kwargs)

            with patch("torch.nn.utils.clip_grad_norm_", capture):
                result = trainer.train_batch([first, second], prefixes, 4096)
            return result, gradients, [p.detach().clone() for p in trainer.parameters]

        serial, expected_grads, expected_params = train(1)
        trainer.model.load_state_dict(initial)
        trainer.load_state_dict(optimizer)
        parallel, grads, params = train(2)
        self.assertEqual(parallel["turn_batch_sizes"], [2, 1])
        self.assertEqual(len(grads), 2)
        self.assertEqual(parallel["target_tokens"], serial["target_tokens"])
        for i in range(2):
            self.assertEqual([r["loss_weight"] for r in parallel["updates"][i]["turns"]], [.25, .25, .5])
            for expected, actual in zip(expected_grads[i], grads[i]):
                torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)
        for expected, actual in zip(expected_params, params):
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)
        trainer.config.turn_batch_tokens = 10
        self.assertEqual(list(trainer.turn_batches([19, 3, 2, 9])), [[2, 1], [3], [0]])

    def test_greedy_generation_padding_and_per_row_eos(self):
        import torch
        backend = tiny_backend()
        backend.tokenizer.eos_token_id = 2
        backend.tokenizer.pad_token_id = 0
        backend.tokenizer.decode = lambda ids, **kwargs: str(ids)
        requests = [[3, 5, 7, 9, 3], [6, 8]]
        with patch.object(backend, "prepare_input", side_effect=lambda r, **kw: (r, str(r), r, {})):
            serial = [backend.generate(r, max_new_tokens=4) for r in requests]
            parallel = backend.generate_batch(requests, max_new_tokens=4)
            self.assertEqual([g.output_ids for g in parallel], [g.output_ids for g in serial])

            def unequal_eos(input_ids, attention_mask, **kwargs):
                self.assertEqual(input_ids.tolist(), [requests[0], [0, 0, 0] + requests[1]])
                self.assertEqual(attention_mask.tolist(), [[1] * 5, [0, 0, 0, 1, 1]])
                return torch.cat([input_ids, torch.tensor([[7, 2, 0], [4, 5, 6]])], dim=1)

            with patch.object(backend.model, "generate", side_effect=unequal_eos):
                a, b = backend.generate_batch(requests, max_new_tokens=3)
            self.assertEqual((a.input_ids, a.output_ids, a.text, a.truncated), (requests[0], [7, 2], "[7]", False))
            self.assertEqual((b.input_ids, b.output_ids, b.truncated), (requests[1], [4, 5, 6], True))

    def test_finished_retries_drop_out_and_keep_sample_order(self):
        batches = []

        def generate(requests):
            batches.append(list(requests))
            return list(requests)

        def rollout(name, turns):
            outputs = []
            for i in range(turns):
                outputs.append((yield (name, i)))
            return outputs

        result = drive_episodes([rollout("a", 2), rollout("b", 1), rollout("c", 3)], generate)
        self.assertEqual(batches, [[("a", 0), ("b", 0), ("c", 0)], [("a", 1), ("c", 1)], [("c", 2)]])
        self.assertEqual(result, [[("a", 0), ("a", 1)], [("b", 0)], [("c", 0), ("c", 1), ("c", 2)]])
