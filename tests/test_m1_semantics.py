import json
import unittest

from intentcompiler.conclusion import (
    DECISION_RULE_VERSION,
    LOW_TRUST_CONFIDENCE_CAP,
    assemble_conclusion,
    blocked_conclusion,
    classify_partial_categories,
    clean_advisory_gaps,
)
from intentcompiler.config import ROOT
from intentcompiler.pipeline.verify import _trust
from intentcompiler.schema import Validator


def _claim(
    status: str,
    *,
    text: str = "待核验主张",
    refs: list[str] | None = None,
    confidence: float = 0.5,
    gap_reason: str | None = None,
    gap_category: str | None = None,
) -> dict:
    claim = {
        "text": text,
        "status": status,
        "confidence": confidence,
        "evidence_refs": refs if refs is not None else [],
    }
    if gap_reason is not None:
        claim["gap_reason"] = gap_reason
    if gap_category is not None:
        claim["gap_category"] = gap_category
    return claim


def _assemble(
    draft_claims: list[dict],
    *,
    evidence: list[dict] | None = None,
    gaps: list[str] | None = None,
    missing: list[str] | None = None,
    conclusion_text: str = "测试结论",
) -> dict:
    intent = {"intent_id": "int_test", "raw_intent": "x"}
    if evidence is None:
        evidence = [
            {"evidence_id": "ev_1", "trust": "high", "ttl_s": 3600},
            {"evidence_id": "ev_2", "trust": "medium", "ttl_s": 86400},
        ]
    pack = {
        "evidence_pack_id": "evp_test",
        "coverage": {"missing": missing or []},
    }
    draft = {
        "conclusion": conclusion_text,
        "claims": draft_claims,
        "overall_confidence": 0.7,
        "confidence_basis": "测试",
        "gaps": gaps or [],
    }
    return assemble_conclusion(
        intent,
        draft,
        evidence,
        pack,
        model_name="fake-model",
        redactions_applied=False,
        method_cards=[],
        run_id="run_test",
    )


class TerminalSemanticsTest(unittest.TestCase):
    def setUp(self):
        self.schema = json.loads(
            (ROOT / "schemas/conclusion-card.schema.json").read_text(
                encoding="utf-8"
            )
        )

    def test_conflicting_claim_is_ok_refuted(self):
        conclusion = _assemble([_claim("conflicting", refs=["ev_1", "ev_2"])])
        self.assertEqual(conclusion["status"], "ok")
        self.assertEqual(conclusion["decision"]["verdict"], "refuted")
        self.assertTrue(conclusion["decision"]["sufficient"])
        self.assertEqual(conclusion["decision"]["rule_version"], "0.3.0")
        self.assertEqual(conclusion["gaps"], [])
        self.assertNotIn("partial_categories", conclusion)
        Validator(self.schema).validate(conclusion)

    def test_supported_with_advisory_is_ok(self):
        conclusion = _assemble(
            [_claim("supported", refs=["ev_1"])],
            evidence=[
                {"evidence_id": "ev_1", "trust": "high", "ttl_s": 3600}
            ],
            gaps=["仅有观察性研究，存在混杂限制"],
            missing=["https://example.com/missing"],
        )
        self.assertEqual(conclusion["status"], "ok")
        self.assertEqual(conclusion["decision"]["verdict"], "supported")
        self.assertEqual(conclusion["gaps"], [])
        advisories = conclusion["advisories"]
        self.assertIn("仅有观察性研究，存在混杂限制", advisories)
        self.assertIn("来源不可用：https://example.com/missing", advisories)
        self.assertTrue(
            any("仅获取到 1 条证据，交叉验证不足" in item for item in advisories)
        )
        Validator(self.schema).validate(conclusion)

    def test_unsupported_partial_categories(self):
        for category, expected in [
            ("evidence_irrelevant", "evidence_irrelevant"),
            ("evidence_insufficient", "evidence_insufficient"),
            ("unresolved_conflict", "unresolved_conflict"),
            ("unknown", "unknown"),
        ]:
            conclusion = _assemble(
                [
                    _claim(
                        "unsupported",
                        gap_reason="缺口说明",
                        gap_category=category,
                    )
                ]
            )
            self.assertEqual(conclusion["status"], "partial", category)
            self.assertEqual(
                conclusion["partial_categories"], [expected], category
            )
            self.assertFalse(conclusion["decision"]["sufficient"])
            self.assertIn("c1", conclusion["decision"]["blocking_claim_ids"])
            self.assertTrue(conclusion["gaps"])
            Validator(self.schema).validate(conclusion)

    def test_unresolved_conflict_only_from_unsupported(self):
        conclusion = _assemble(
            [
                _claim(
                    "unsupported",
                    gap_reason="证据内部矛盾",
                    gap_category="unresolved_conflict",
                )
            ]
        )
        self.assertEqual(conclusion["decision"]["verdict"], "unresolved_conflict")
        self.assertEqual(
            classify_partial_categories(conclusion), ["unresolved_conflict"]
        )
        conflicting = _assemble([_claim("conflicting", refs=["ev_1"])])
        self.assertNotIn("unresolved_conflict", conflicting.get("partial_categories", []))
        self.assertEqual(conflicting["decision"]["verdict"], "refuted")

    def test_mixed_verdict(self):
        conclusion = _assemble(
            [
                _claim("supported", text="部分成立", refs=["ev_1"]),
                _claim("conflicting", text="部分不成立", refs=["ev_2"]),
            ]
        )
        self.assertEqual(conclusion["status"], "ok")
        self.assertEqual(conclusion["decision"]["verdict"], "mixed")
        self.assertTrue(conclusion["decision"]["sufficient"])
        Validator(self.schema).validate(conclusion)

    def test_gap_placeholder_sanitization(self):
        dirty = [
            "",
            "  ",
            "无",
            "无。",
            "None",
            "n/a",
            "NA",
            "null",
            "no_gap",
            "no_gaps",
            "missing",
            "evidence_insufficient",
            "unresolved_conflict",
            "ev_1",
            "ev_abc123",
            "真实限制 A",
            "真实限制 A",
        ]
        self.assertEqual(
            clean_advisory_gaps(dirty), ["真实限制 A"]
        )
        many = [f"缺口 {i}" for i in range(15)]
        cleaned = clean_advisory_gaps(many)
        self.assertEqual(len(cleaned), 10)
        self.assertEqual(cleaned[0], "缺口 0")
        long_text = "长" * 500
        self.assertEqual(len(clean_advisory_gaps([long_text])[0]), 300)

    def test_low_trust_trigger_and_boundaries(self):
        low_evidence = [
            {"evidence_id": "ev_1", "trust": "low", "ttl_s": 3600},
            {"evidence_id": "ev_2", "trust": "high", "ttl_s": 3600},
        ]
        # 0.9 -> 0.45, structured marker + blocking partial
        conclusion = _assemble(
            [_claim("supported", refs=["ev_1"], confidence=0.9)],
            evidence=low_evidence,
        )
        claim = conclusion["claims"][0]
        self.assertEqual(claim["confidence"], LOW_TRUST_CONFIDENCE_CAP)
        self.assertEqual(
            claim["confidence_adjustment"],
            {"reason": "low_trust_only", "cap": 0.45, "original": 0.9},
        )
        self.assertEqual(conclusion["status"], "partial")
        self.assertEqual(conclusion["partial_categories"], ["evidence_insufficient"])
        self.assertTrue(conclusion["decision"]["low_trust_downgraded"])
        self.assertEqual(conclusion["decision"]["verdict"], "low_trust_only")
        self.assertTrue(
            any("低可信来源" in gap for gap in conclusion["gaps"])
        )
        Validator(self.schema).validate(conclusion)

        # 0.4 -> stays 0.4 but still marked
        conclusion = _assemble(
            [_claim("supported", refs=["ev_1"], confidence=0.4)],
            evidence=low_evidence,
        )
        claim = conclusion["claims"][0]
        self.assertEqual(claim["confidence"], 0.4)
        self.assertEqual(claim["confidence_adjustment"]["original"], 0.4)
        self.assertEqual(conclusion["status"], "partial")

        # low + high mixed refs -> no downgrade, ok
        conclusion = _assemble(
            [_claim("supported", refs=["ev_1", "ev_2"], confidence=0.9)],
            evidence=low_evidence,
        )
        claim = conclusion["claims"][0]
        self.assertEqual(claim["confidence"], 0.9)
        self.assertNotIn("confidence_adjustment", claim)
        self.assertEqual(conclusion["status"], "ok")
        self.assertFalse(conclusion["decision"]["low_trust_downgraded"])

        # medium/high only -> no downgrade
        conclusion = _assemble(
            [_claim("supported", refs=["ev_2"], confidence=0.9)],
            evidence=low_evidence,
        )
        self.assertNotIn("confidence_adjustment", conclusion["claims"][0])
        self.assertEqual(conclusion["status"], "ok")

        # unsupported never triggers low-trust downgrade
        conclusion = _assemble(
            [
                _claim(
                    "unsupported",
                    gap_reason="证据不足",
                    gap_category="evidence_insufficient",
                )
            ],
            evidence=low_evidence,
        )
        self.assertFalse(conclusion["decision"]["low_trust_downgraded"])

    def test_host_trust_boundaries(self):
        self.assertEqual(_trust("https://pubmed.ncbi.nlm.nih.gov/x"), "high")
        self.assertEqual(_trust("https://www.cdc.gov/x"), "high")
        self.assertEqual(_trust("https://www.zhihu.com/x"), "low")
        self.assertEqual(_trust("https://medium.com/x"), "low")
        self.assertEqual(_trust("https://unknown-site.test/x"), "medium")

    def test_conclusion_text_fallback(self):
        empty_supported = _assemble(
            [_claim("supported", refs=["ev_1"])], conclusion_text=""
        )
        self.assertEqual(empty_supported["conclusion"], "证据支持该主张。")
        empty_refuted = _assemble(
            [_claim("conflicting", refs=["ev_1"])], conclusion_text=""
        )
        self.assertEqual(
            empty_refuted["conclusion"], "证据反驳该主张，该主张不成立。"
        )
        repeated = _assemble(
            [
                _claim(
                    "conflicting",
                    text="抗生素可以治疗病毒性感冒",
                    refs=["ev_1"],
                )
            ],
            conclusion_text=" 抗生素可以治疗病毒性感冒。 ",
        )
        self.assertEqual(
            repeated["conclusion"], "证据与主张冲突，该主张不成立。"
        )

    def test_decision_schema_optional_backcompat(self):
        old_example = json.loads(
            (ROOT / "examples/conclusion-card.example.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertNotIn("decision", old_example)
        Validator(self.schema).validate(old_example)
        conclusion = _assemble(
            [_claim("conflicting", refs=["ev_1", "ev_2"])]
        )
        Validator(self.schema).validate(conclusion)
        without_optional = json.loads(json.dumps(conclusion))
        for key in ("decision", "advisories"):
            without_optional.pop(key, None)
        Validator(self.schema).validate(without_optional)

    def test_blocked_conclusion_has_decision(self):
        intent = {"intent_id": "int_test", "raw_intent": "x"}
        pack = {"evidence_pack_id": "evp_test", "coverage": {"missing": []}}
        conclusion = blocked_conclusion(
            intent,
            pack,
            model_name="fake-model",
            redactions_applied=False,
            method_cards=[],
        )
        self.assertEqual(conclusion["status"], "blocked")
        self.assertFalse(conclusion["decision"]["sufficient"])
        self.assertEqual(conclusion["decision"]["verdict"], "blocked")
        self.assertEqual(
            conclusion["decision"]["rule_version"], DECISION_RULE_VERSION
        )
        Validator(self.schema).validate(conclusion)


if __name__ == "__main__":
    unittest.main()
