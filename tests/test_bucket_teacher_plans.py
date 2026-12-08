import unittest
from unittest.mock import patch

from alfworld.continual.ascent import success_record
from alfworld.continual.config import Config
from alfworld.continual.methods import Method
from alfworld.continual.model import MockBackend
from alfworld.continual.plan_pruning import select_plan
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
            for i, action in enumerate(["inventory", f"take mug {position}"], 3):
                e.steps.append({**step, "step": i, "action": action, "executed_action": action,
                                "admissible_commands": [action], "feedback": "OK"})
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
                state = method.state_dict()
                method = Method(config, backend)
                method.load_state_dict(state)
            self.assertEqual(generate.call_count, 3)
            self.assertEqual(replay.call_count, 3)
        config.buckets.teacher_privilege = "filtered_plan"
        method = Method(config, backend)
        method.retain_bucket_episode(e, {"game": "unused"}, "trace")
        self.assertEqual(method.observe_episode(e)["teacher_plans"][0]["actions"], ["inventory", "take mug 2"])

    def test_invalid_selection_falls_back_without_replay(self):
        actions = ["inventory", "look"]
        for raw in ["oops", "[true]", "[]", "[2,1]", "[2,2]", "[0]", "[3]", "[1,2]"]:
            with self.subTest(raw=raw):
                final, _, reason = select_plan(Generation(raw, "", [], [], 0), actions, self.fail)
                self.assertEqual(final, actions)
                self.assertNotEqual(reason, "verified")
