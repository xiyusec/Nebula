import unittest

from intentcompiler.config import ROOT
from intentcompiler.routing import load_methods, route


def make_intent() -> dict:
    return {
        "intent_type": "verify",
        "raw_intent": "核实睡眠不足是否会显著增加阿尔茨海默病风险，给出证据。",
        "normalized_goal": "睡眠不足会显著增加阿尔茨海默病风险",
        "entities": [
            {"name": "睡眠不足", "type": "topic", "value": "sleep deprivation"},
            {"name": "阿尔茨海默病", "type": "topic", "value": "Alzheimer's disease"},
        ],
        "candidate_methods": [
            {"method_id": "m_claim_verify", "version": "0.1.0", "score": 0.93}
        ],
    }


class RoutingTest(unittest.TestCase):
    def test_claim_verify_is_first_for_verification(self):
        routes = route(make_intent(), load_methods(ROOT / "methods/seed"))
        self.assertTrue(routes)
        self.assertEqual(routes[0].method_id, "m_claim_verify")

    def test_claim_verify_is_first_without_model_candidate(self):
        intent = make_intent()
        intent["candidate_methods"] = []
        routes = route(intent, load_methods(ROOT / "methods/seed"))
        self.assertEqual(routes[0].method_id, "m_claim_verify")

    def test_candidates_are_not_routable(self):
        routes = route(make_intent(), load_methods(ROOT / "methods/seed"))
        for item in routes:
            self.assertIn(item.method["status"], {"trial", "active"})


if __name__ == "__main__":
    unittest.main()
