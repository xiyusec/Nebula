import json
import tempfile
import unittest
from pathlib import Path

from intentcompiler.config import ROOT, Config
from intentcompiler.pipeline.verify import (
    RunOptions,
    VerifyPipeline,
    coerce_intent_type,
)
from intentcompiler.providers import MockProvider
from intentcompiler.routing import load_methods
from intentcompiler.schema import Validator


class FakeLLM:
    """Deterministic stand-in for Ollama; dispatches on decode schema."""

    def __init__(self) -> None:
        self.calls = 0

    def json_call(self, *, system, user, schema, validate=None, retries=0, **kwargs):
        self.calls += 1
        properties = schema.get("properties", {})
        if "intent_type" in properties:
            obj = {
                "normalized_goal": "睡眠不足与阿尔茨海默病风险升高相关，但不能证明因果关系",
                "intent_type": "verify",
                "entities": [
                    {"name": "睡眠不足", "type": "topic", "value": "sleep deprivation"},
                    {"name": "阿尔茨海默病", "type": "topic", "value": "Alzheimer's disease"},
                ],
                "success_criteria": ["结论引用证据", "区分相关与因果"],
                "ambiguities": [],
                "candidate_methods": [
                    {"method_id": "m_claim_verify", "score": 0.93}
                ],
                "clarification_needed": False,
                "routing_confidence": 0.9,
            }
        elif "queries" in properties:
            obj = {"queries": ["sleep deprivation Alzheimer risk", "睡眠不足 阿尔茨海默 风险"]}
        elif "overall_confidence" in properties:
            obj = {
                "conclusion": "观察性证据支持睡眠不足与痴呆风险升高相关，但不足以证明因果。",
                "claims": [
                    {
                        "text": "观察性研究与系统综述显示睡眠不足与痴呆风险升高存在关联。",
                        "status": "supported",
                        "confidence": 0.8,
                        "evidence_refs": ["ev_1", "ev_2", "ev_3"],
                    },
                    {
                        "text": "现有证据不足以证明睡眠不足直接导致阿尔茨海默病。",
                        "status": "supported",
                        "confidence": 0.82,
                        "evidence_refs": ["ev_1"],
                    },
                    {
                        "text": "“显著增加”的强因果表述与系统综述的弱关联结论存在冲突。",
                        "status": "conflicting",
                        "confidence": 0.7,
                        "evidence_refs": ["ev_1", "ev_4"],
                    },
                ],
                "overall_confidence": 0.74,
                "confidence_basis": "综述与队列方向一致，但缺少全文与因果证据。",
                "gaps": ["综述全文与利益冲突声明不可得"],
            }
        else:
            raise AssertionError("unexpected schema")
        if validate:
            validate(obj)
        return obj


class LowTrustLLM(FakeLLM):
    """Every claim cites only the mock news article (low trust)."""

    def json_call(self, **kwargs):
        obj = super().json_call(**kwargs)
        if "overall_confidence" in obj:
            obj = {
                **obj,
                "claims": [
                    {
                        "text": "睡眠不足会显著增加阿尔茨海默病风险。",
                        "status": "supported",
                        "confidence": 0.9,
                        "evidence_refs": ["ev_4"],
                    }
                ],
                "gaps": [],
            }
        return obj


class EmptyProvider(MockProvider):
    kind = "mock"
    cost_per_search = 0.0
    cost_per_extract = 0.0

    def search(self, query, max_results=5):
        return []


class IntentTypeTest(unittest.TestCase):
    def test_one_shot_verify_is_corrected(self):
        intent_type, note = coerce_intent_type(
            "核实睡眠不足是否会显著增加阿尔茨海默病风险", "monitor"
        )
        self.assertEqual(intent_type, "verify")
        self.assertIsNotNone(note)

    def test_recurring_monitor_is_kept(self):
        intent_type, note = coerce_intent_type(
            "每周监控这款产品的价格是否变化", "monitor"
        )
        self.assertEqual(intent_type, "monitor")
        self.assertIsNone(note)

    def test_other_types_are_untouched(self):
        self.assertEqual(coerce_intent_type("整理本地笔记", "organize")[0], "organize")


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.methods = load_methods(ROOT / "methods/seed")
        self.schemas = {
            "conclusion": json.loads(
                (ROOT / "schemas/conclusion-card.schema.json").read_text()
            ),
            "evidence": json.loads(
                (ROOT / "schemas/evidence-pack.schema.json").read_text()
            ),
            "intent": json.loads(
                (ROOT / "schemas/intent-card.schema.json").read_text()
            ),
        }

    def _run(self, provider, tmp):
        config = Config(model="fake-model", runs_dir=Path(tmp) / "runs")
        pipeline = VerifyPipeline(
            FakeLLM(), provider, config=config, methods=self.methods
        )
        return pipeline.run(
            "核实睡眠不足是否会显著增加阿尔茨海默病风险",
            RunOptions(max_cloud_calls=6, max_sources=4),
        )

    def test_end_to_end_with_mock_provider(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self._run(MockProvider(ROOT / "fixtures/mock"), tmp)
            # M1 semantics: conflicting is a decidable refutation; draft gap
            # is non-blocking advisory, so all claims are decidable -> ok.
            self.assertEqual(result.status, "ok")
            self.assertIsNotNone(result.conclusion)
            self.assertIsNotNone(result.evidence)
            self.assertEqual(result.conclusion["decision"]["verdict"], "mixed")
            self.assertEqual(result.conclusion["gaps"], [])
            self.assertTrue(result.conclusion["advisories"])

            Validator(self.schemas["conclusion"]).validate(result.conclusion)
            Validator(self.schemas["evidence"]).validate(result.evidence)

            evidence_ids = {
                item["evidence_id"] for item in result.evidence["items"]
            }
            self.assertGreaterEqual(len(evidence_ids), 3)
            for claim in result.conclusion["claims"]:
                for ref in claim["evidence_refs"]:
                    self.assertIn(ref, evidence_ids)

            claim_statuses = {
                claim["status"] for claim in result.conclusion["claims"]
            }
            self.assertIn("conflicting", claim_statuses)
            self.assertEqual(result.conclusion["confidence"]["overall"], 0.74)

            for name in [
                "intent.json",
                "evidence.json",
                "conclusion.json",
                "report.md",
                "trace.jsonl",
            ]:
                self.assertTrue((result.run_dir / name).exists(), name)

            trace = (result.run_dir / "trace.jsonl").read_text().splitlines()
            events = {json.loads(line)["event"] for line in trace}
            self.assertTrue({"intent", "route", "search", "fetch", "conclusion"} <= events)

    def test_low_trust_only_claim_is_downgraded(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Config(model="fake-model", runs_dir=Path(tmp) / "runs")
            pipeline = VerifyPipeline(
                LowTrustLLM(),
                MockProvider(ROOT / "fixtures/mock"),
                config=config,
                methods=self.methods,
            )
            result = pipeline.run(
                "核实睡眠不足是否会显著增加阿尔茨海默病风险", RunOptions()
            )
            claim = result.conclusion["claims"][0]
            self.assertEqual(claim["evidence_refs"], ["ev_4"])
            self.assertLessEqual(claim["confidence"], 0.45)
            self.assertTrue(
                any("低可信来源" in gap for gap in result.conclusion["gaps"])
            )

    def test_blocked_when_no_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self._run(EmptyProvider(ROOT / "fixtures/mock"), tmp)
            self.assertEqual(result.status, "blocked")
            self.assertIsNotNone(result.conclusion)
            Validator(self.schemas["conclusion"]).validate(result.conclusion)
            self.assertEqual(
                result.conclusion["claims"][0]["status"], "unsupported"
            )
            self.assertTrue(result.conclusion["gaps"])


if __name__ == "__main__":
    unittest.main()
