import unittest

from intentcompiler.policy import Budget, PolicyEngine, PolicyError


def make_intent(local_only: bool = False) -> dict:
    return {
        "constraints": {
            "budget": {
                "max_cloud_calls": 3,
                "max_cost_usd": 0.01,
                "max_latency_s": 60,
            },
            "privacy": {
                "sensitivity": "internal",
                "local_only": local_only,
                "redact_before_cloud": True,
            },
            "forbidden": [],
        }
    }


class BudgetTest(unittest.TestCase):
    def test_spend_and_limit(self):
        budget = Budget(max_calls=2, max_cost_usd=0.01)
        budget.spend(1, 0.004)
        self.assertEqual(budget.remaining_calls, 1)
        with self.assertRaises(PolicyError):
            budget.spend(2, 0.0)
        with self.assertRaises(PolicyError):
            budget.spend(1, 0.02)


class PolicyTest(unittest.TestCase):
    def test_local_only_blocks_cloud(self):
        engine = PolicyEngine(make_intent(local_only=True), "cloud")
        with self.assertRaises(PolicyError):
            engine.preflight()

    def test_mock_allows_local_only(self):
        engine = PolicyEngine(make_intent(local_only=True), "mock")
        engine.preflight()

    def test_sanitize_redacts_pii_for_cloud(self):
        engine = PolicyEngine(make_intent(), "cloud")
        text = engine.sanitize("联系 alice@example.com 或 13800138000")
        self.assertNotIn("alice@example.com", text)
        self.assertNotIn("13800138000", text)
        self.assertTrue(engine.redactions_applied)


if __name__ == "__main__":
    unittest.main()
