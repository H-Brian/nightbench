"""Synthetic unit fixtures for log semantics; not robotics experiments."""
import unittest
from audit import audit, inspect_episode, FEEDBACK


def ep(i, goal, statuses, ids=None):
    ids = list(range(1,len(statuses)+1)) if ids is None else ids
    return {"model_name":"fixture", "eval_set":"test", "episode_id":i,
            "success":goal, "trajectory":[{"executable_plan":[
                {"step_id":j,"action_success":s,"env_feedback":FEEDBACK.get(s)}
                for j,s in zip(ids,statuses)]}]}


class TestAudit(unittest.TestCase):
    def test_counterexamples(self):
        r = audit([ep(0,0,[1,1]), ep(1,1,[0,1]), ep(2,1,[1]),
                   ep(3,0,[0]), ep(4,0,[])])["overall"]
        self.assertEqual(r["baselines"]["all_positive"],
                         {"tp":1,"fp":1,"tn":1,"fn":1,"unknown":1,
                          "precision_when_positive":0.5})
        self.assertEqual(r["baselines"]["last_positive"]["tp"],2)
        self.assertEqual(r["counts"]["goal_success_with_command_failure"],1)
    def test_unknown_status(self):
        self.assertIsNone(inspect_episode(ep(0,1,[None]))["predictions"]["all_positive"])
        self.assertIsNone(inspect_episode(ep(0,1,["1"]))["predictions"]["all_positive"])
    def test_missing_goal(self):
        r = audit([ep(0,None,[1])])["overall"]
        self.assertEqual(r["baselines"]["last_positive"]["unknown"],1)
    def test_invalid_step_sequence(self):
        r = inspect_episode(ep(0,1,[1,1],[1,3]))
        self.assertFalse(r["complete"])
        self.assertIsNone(r["predictions"]["last_positive"])
    def test_feedback_mismatch(self):
        x = ep(0,1,[1])
        x["trajectory"][0]["executable_plan"][0]["env_feedback"] = FEEDBACK[0]
        self.assertEqual(inspect_episode(x)["inconsistent"],1)
    def test_duplicate_key(self):
        with self.assertRaises(ValueError):
            audit([ep(0,0,[1]),ep(0,0,[1])])


if __name__ == "__main__":
    unittest.main()
