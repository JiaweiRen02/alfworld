import copy
import json
import unittest
from unittest.mock import patch

from alfworld.continual.ascent import success_record
from alfworld.continual.config import Config
from alfworld.continual.methods import Method
from alfworld.continual.model import MockBackend
from alfworld.continual.plan_pruning import filtered_indices, format_pruning_record, select_plan
from alfworld.continual.types import Generation
from test_continual_ascent import episode


class TeacherPlanTests(unittest.TestCase):
    def test_cache_alignment_and_resume(self):
        config = Config(method="ascent-buckets")
        config.buckets.teacher_privilege = "reflected_plan"
        backend = MockBackend(config)
        method = Method(config, backend)
        for position in range(3):
            e = episode()
            e.position = position
            step = e.steps[0]
            step["feedback"] = "Nothing happens."
            step["reasoning"] = "excluded reasoning"
            for i, action in enumerate(["inventory", f"take mug {position}"], 3):
                e.steps.append({**step, "step": i, "action": action, "executed_action": action,
                                "admissible_commands": [action], "feedback": "OK",
                                "reasoning": f"source {i}" if i == 4 else None})
            self.assertIn("Action: look", success_record(e)[0])
            method.retain_bucket_episode(e, {"game": str(position)}, "trace")

        def candidate(messages):
            self.assertNotIn("Nothing happens.", messages[-1]["content"].split("following ALFWorld record.")[-1])
            return Generation("[2]", "", [], [], 0)

        def verify(game, seed, limit, initial, actions):
            return "verified" if game.name != "1" else "did_not_win"

        with patch.object(backend, "generate_base_plan", side_effect=candidate) as generate, patch(
                "alfworld.continual.plan_pruning.replay_plan", side_effect=verify) as replay:
            for hit in (False, True, True):
                result = method.observe_episode(e)
                for pos, prefix, plan in zip(result["sampled_positions"], result["teacher_records"],
                                             result["teacher_plans"]):
                    self.assertEqual(plan["cache_hit"], hit)
                    self.assertEqual(plan["actions"], (["inventory"] if pos == 1 else []) + [f"take mug {pos}"])
                    self.assertIn(f"take mug {pos}", prefix)
                    self.assertNotIn("look", prefix)
                    self.assertNotIn("Reasoning:", prefix)
                state = method.state_dict()
                method = Method(config, backend)
                method.load_state_dict(state)
            self.assertEqual(generate.call_count, 3)
            self.assertEqual(replay.call_count, 3)
        config.buckets.teacher_privilege = "filtered_plan"
        method = Method(config, backend)
        method.retain_bucket_episode(e, {"game": "unused"}, "trace")
        self.assertEqual(method.observe_episode(e)["teacher_plans"][0]["actions"], ["inventory", "take mug 2"])
        config.buckets.teacher_plan_include_reasoning = True
        result = method.observe_episode(e)
        self.assertFalse(result["teacher_plans"][0]["cache_hit"])
        prefix = result["teacher_records"][0]
        self.assertIn("1. inventory\n2. Reasoning: source 4\nAction: take mug 2", prefix)
        self.assertNotIn("excluded reasoning", prefix)
        self.assertTrue(method.observe_episode(e)["teacher_plans"][0]["cache_hit"])

    def test_only_collapse_adjacent_identical_effective_commands(self):
        base = episode().steps[0]
        steps = []
        for obs, action, feedback in [("desk 1", "go to desk 2", "Nothing happens."),
                                      ("desk 1", "go to desk 2", "first visit"),
                                      ("desk 2", "go to desk 2", "repeat"),
                                      ("desk 2", "go to desk 2", "repeat again"),
                                      ("desk 2", "go to desk 1", "return to desk 1"),
                                      ("desk 1", "go to desk 2", "second visit"),
                                      ("desk 2", "take clock", "taken"),
                                      ("desk 2", "invalid", "bad"), ("desk 2", "look", "malformed")]:
            steps.append({**base, "observation": obs, "action": action, "executed_action": action,
                          "admissible_commands": ["go to desk 1", "go to desk 2", "take clock"], "feedback": feedback})
        steps[-1].update(format_error="parse error", executed_action=None)
        self.assertEqual(filtered_indices(steps), [1, 4, 5, 6])
        text, actions = format_pruning_record("task", steps)
        self.assertEqual(actions, ["go to desk 2", "go to desk 1", "go to desk 2", "take clock"])
        self.assertIn("3. go to desk 2\nFeedback: second visit", text)
        self.assertNotIn("repeat", text)

    def test_dmpo_compresses_only_chosen_and_reuses_final_teacher_selection(self):
        for mode, decision, kept in [("filtered_plan", "filtered", [0, 2, 4]),
                                     ("reflected_plan", "verified", [0, 4]),
                                     ("reflected_plan", "did_not_win", [0, 2, 4])]:
            with self.subTest(mode=mode, decision=decision):
                config = Config(method="ascent-buckets")
                config.buckets.teacher_privilege = mode
                config.buckets.teacher_plan_include_reasoning = True
                config.buckets.dmpo = True
                backend = MockBackend(config)
                method = Method(config, backend)
                e = episode()
                first = e.steps[0]
                e.steps = []
                for i, (action, obs) in enumerate([("look", first["observation"]), ("bogus", "hall"),
                                                   ("look", "table"), ("look", "table"), ("take", "table")]):
                    e.steps.append({**first, "step": i + 1, "observation": obs, "action": action,
                                    "executed_action": action, "admissible_commands": ["look", "take"],
                                    "feedback": f"feedback_{i}", "next_admissible_commands": ["look", "take"],
                                    "score": 0, "reasoning": f"reason_{i}", "raw_output": f"response_{i}", "input_token_ids": [20 + i],
                                    "output_token_ids": [40 + i, 2]})
                e.outcome["success"] = False
                method.retain_bucket_episode(e, {"game": "game"}, "failure")
                rejected = [{key: step[key] for key in ("input_token_ids", "output_token_ids")} for step in e.steps]
                e = copy.deepcopy(e)
                e.outcome["success"] = True
                method.retain_bucket_episode(e, {"game": "game"}, "success", retry=True)
                entry = method.success_bucket[e.position]
                entry["teacher_plan"] = {"actions": ["stale cached loop"]}
                with patch.object(backend, "generate_base_plan", return_value=Generation("[1,3]", "", [], [], 0)) as gen, patch(
                        "alfworld.continual.plan_pruning.replay_plan", return_value=decision), patch.object(
                        backend, "dmpo_update", wraps=backend.dmpo_update) as update:
                    result = method.update_preferences()
                    chosen, actual_rejected = update.call_args.args[0][0]
                    self.assertEqual(actual_rejected, rejected)
                    self.assertEqual(result["pair_turns"][0]["chosen_indices"], kept)
                    self.assertEqual([t["output_token_ids"] for t in chosen], [e.steps[i]["output_token_ids"] for i in kept])
                    for j, turn in enumerate(chosen):
                        messages = json.loads(bytes(turn["input_token_ids"]))
                        self.assertIn("Your task is to", messages[1]["content"])
                        self.assertEqual([m["content"] for m in messages if m["role"] == "assistant"],
                                         [f"response_{i}" for i in kept[:j]])
                        self.assertEqual(len(messages), 2 + 2 * j)
                        for feedback, i in zip(messages[3::2], kept[:j]):
                            self.assertIn(f"feedback_{i}", feedback["content"])
                    resumed = Method(config, backend)
                    resumed.load_state_dict(method.state_dict())
                    with patch.object(backend, "distill_batch", wraps=backend.distill_batch) as distill:
                        teacher = resumed.observe_episode(e)["teacher_plans"][0]
                        self.assertEqual(distill.call_args.args[0][0].steps, e.steps)
                    self.assertTrue(teacher["cache_hit"])
                    self.assertEqual((teacher["source_indices"], teacher["reason"]), (kept, decision))
                    for i, step in enumerate(e.steps):
                        self.assertEqual(step["reasoning"] in teacher["prefix"], i in kept)
                    resumed.update_preferences()
                    self.assertEqual(update.call_args.args[0][0], (chosen, rejected))
                    self.assertEqual(gen.call_count, int(mode == "reflected_plan"))

    def test_raw_teacher_mode_still_filters_dmpo_and_skips_empty_chosen(self):
        config = Config(method="ascent-buckets")
        config.buckets.dmpo = True
        backend = MockBackend(config)
        method = Method(config, backend)
        e = episode()
        e.outcome["success"] = False
        method.retain_bucket_episode(e, {}, "failed")
        e.outcome["success"] = True
        method.retain_bucket_episode(e, {}, "won", retry=True)
        with patch.object(backend, "dmpo_update", wraps=backend.dmpo_update) as update:
            method.update_preferences()
            chosen, rejected = update.call_args.args[0][0]
            self.assertEqual([t["output_token_ids"] for t in chosen], [e.steps[0]["output_token_ids"]])
            self.assertEqual(len(rejected), len(e.steps))

            empty = Method(config, backend)
            e.steps[0]["feedback"] = "Nothing happens."
            e.outcome["success"] = False
            empty.retain_bucket_episode(e, {}, "failed")
            e.outcome["success"] = True
            empty.retain_bucket_episode(e, {}, "won", retry=True)
            result = empty.update_preferences()
            self.assertTrue(result["skipped"])
            self.assertEqual((result["optimizer_steps"], empty.version, update.call_count), (0, 0, 1))

    def test_invalid_selection_falls_back_without_replay(self):
        actions = ["inventory", "look"]
        for raw in ["oops", "[true]", "[]", "[2,1]", "[2,2]", "[0]", "[3]", "[1,2]"]:
            with self.subTest(raw=raw):
                final, _, reason = select_plan(Generation(raw, "", [], [], 0), actions, self.fail)
                self.assertEqual(final, actions)
                self.assertNotEqual(reason, "verified")
