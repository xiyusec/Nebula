import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from test_pipeline import FakeLLM

from intentcompiler.cli import main as cli_main
from intentcompiler.conclusion import (
    assemble_conclusion,
    classify_partial_categories,
)
from intentcompiler.config import ROOT, Config
from intentcompiler.eval import (
    C6_DISCLOSURE_NOTE,
    _usage_from_run,
    compute_metrics,
    find_c6_causal_wording,
    load_tasks,
    render_cli_summary,
    render_report,
    run_tasks,
)
from intentcompiler.manifest import build_manifest, read_manifest
from intentcompiler.pipeline.verify import RunOptions, VerifyPipeline
from intentcompiler.prompts import VERIFY_SCHEMA, VERIFY_SYSTEM
from intentcompiler.providers import (
    MissingApiKeyError,
    MockProvider,
    TavilyProvider,
)
from intentcompiler.replay import diff_runs, load_run, replay_offline
from intentcompiler.routing import load_methods
from intentcompiler.schema import Validator


def _load_schema(name: str) -> dict:
    return json.loads(
        (ROOT / "schemas" / f"{name}.schema.json").read_text(encoding="utf-8")
    )


def _assemble(draft_claims: list[dict], gaps: list[str] | None = None) -> dict:
    intent = {"intent_id": "int_test", "raw_intent": "x"}
    evidence = [
        {"evidence_id": "ev_1", "trust": "high", "ttl_s": 3600},
        {"evidence_id": "ev_2", "trust": "medium", "ttl_s": 86400},
    ]
    pack = {"evidence_pack_id": "evp_test", "coverage": {"missing": []}}
    draft = {
        "conclusion": "测试结论",
        "claims": draft_claims,
        "overall_confidence": 0.5,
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


def _claim(
    status: str,
    *,
    text: str = "待核验主张",
    refs: list[str] | None = None,
    gap_reason: str | None = None,
    gap_category: str | None = None,
) -> dict:
    claim = {
        "text": text,
        "status": status,
        "confidence": 0.5,
        "evidence_refs": refs if refs is not None else [],
    }
    if gap_reason is not None:
        claim["gap_reason"] = gap_reason
    if gap_category is not None:
        claim["gap_category"] = gap_category
    return claim


class PartialClassificationTest(unittest.TestCase):
    def setUp(self):
        self.schema = _load_schema("conclusion-card")

    def test_evidence_irrelevant_category(self):
        conclusion = _assemble(
            [_claim("unsupported", gap_reason="证据与主张无关", gap_category="evidence_irrelevant")]
        )
        self.assertEqual(conclusion["status"], "partial")
        self.assertEqual(conclusion["partial_categories"], ["evidence_irrelevant"])
        self.assertEqual(
            conclusion["claims"][0]["gap_category"], "evidence_irrelevant"
        )
        Validator(self.schema).validate(conclusion)

    def test_evidence_insufficient_category(self):
        conclusion = _assemble(
            [_claim("unsupported", gap_reason="证据不足", gap_category="evidence_insufficient")]
        )
        self.assertEqual(conclusion["partial_categories"], ["evidence_insufficient"])
        self.assertEqual(conclusion["claims"][0]["gap_category"], "evidence_insufficient")
        Validator(self.schema).validate(conclusion)

    def test_conflicting_claim_is_ok_refuted(self):
        conclusion = _assemble(
            [_claim("conflicting", refs=["ev_1", "ev_2"])]
        )
        self.assertEqual(conclusion["status"], "ok")
        self.assertNotIn("partial_categories", conclusion)
        self.assertEqual(conclusion["decision"]["verdict"], "refuted")
        self.assertTrue(conclusion["decision"]["sufficient"])
        Validator(self.schema).validate(conclusion)

    def test_missing_category_falls_back_to_unknown(self):
        conclusion = _assemble([_claim("unsupported", gap_reason="模型未分类")])
        self.assertEqual(conclusion["partial_categories"], ["unknown"])
        self.assertEqual(conclusion["claims"][0]["gap_category"], "unknown")
        Validator(self.schema).validate(conclusion)

    def test_gaps_only_becomes_advisory_ok(self):
        conclusion = _assemble(
            [_claim("supported", refs=["ev_1"])],
            gaps=["综述全文不可得"],
        )
        self.assertEqual(conclusion["status"], "ok")
        self.assertEqual(conclusion["decision"]["verdict"], "supported")
        self.assertTrue(conclusion["decision"]["sufficient"])
        self.assertEqual(conclusion["gaps"], [])
        self.assertIn("综述全文不可得", conclusion["advisories"])
        Validator(self.schema).validate(conclusion)

    def test_multiple_categories_are_multi_label(self):
        conclusion = _assemble(
            [
                _claim(
                    "unsupported",
                    text="证据相互矛盾的主张",
                    gap_reason="证据相互矛盾",
                    gap_category="unresolved_conflict",
                ),
                _claim(
                    "unsupported",
                    text="证据无关的主张",
                    gap_reason="证据无关",
                    gap_category="evidence_irrelevant",
                ),
            ]
        )
        self.assertEqual(
            conclusion["partial_categories"],
            ["evidence_irrelevant", "unresolved_conflict"],
        )
        self.assertEqual(
            classify_partial_categories(conclusion),
            ["evidence_irrelevant", "unresolved_conflict"],
        )

    def test_ok_conclusion_has_no_partial_categories(self):
        conclusion = _assemble([_claim("supported", refs=["ev_1", "ev_2"])])
        self.assertEqual(conclusion["status"], "ok")
        self.assertNotIn("partial_categories", conclusion)
        Validator(self.schema).validate(conclusion)

    def test_pipeline_assigns_model_gap_category(self):
        class IrrelevantLLM(FakeLLM):
            def json_call(self, **kwargs):
                obj = super().json_call(**kwargs)
                if "overall_confidence" in obj:
                    obj = {
                        **obj,
                        "claims": [
                            {
                                "text": "待核验主张与检索证据无关",
                                "status": "unsupported",
                                "confidence": 0.1,
                                "evidence_refs": [],
                                "gap_reason": "所有证据均讨论其他主题",
                                "gap_category": "evidence_irrelevant",
                            }
                        ],
                        "gaps": [],
                    }
                return obj

        with tempfile.TemporaryDirectory() as tmp:
            config = Config(model="fake-model", runs_dir=Path(tmp) / "runs")
            pipeline = VerifyPipeline(
                IrrelevantLLM(),
                MockProvider(ROOT / "fixtures/mock"),
                config=config,
                methods=load_methods(),
            )
            result = pipeline.run(
                "核实睡眠不足是否会显著增加阿尔茨海默病风险",
                RunOptions(max_cloud_calls=6, max_sources=4),
            )
            self.assertEqual(result.status, "partial")
            self.assertEqual(
                result.conclusion["partial_categories"], ["evidence_irrelevant"]
            )
            self.assertEqual(
                result.conclusion["claims"][0]["gap_category"],
                "evidence_irrelevant",
            )
            Validator(self.schema).validate(result.conclusion)

    def test_empty_gap_category_falls_back_to_unknown_without_error(self):
        class EmptyCategoryLLM(FakeLLM):
            def json_call(self, **kwargs):
                obj = super().json_call(**kwargs)
                if "overall_confidence" in obj:
                    obj = {
                        **obj,
                        "claims": [
                            {
                                "text": "现有证据不足",
                                "status": "unsupported",
                                "confidence": 0.1,
                                "evidence_refs": [],
                                "gap_reason": "现有证据不足",
                                "gap_category": "",
                            }
                        ],
                        "gaps": [],
                    }
                return obj

        with tempfile.TemporaryDirectory() as tmp:
            config = Config(model="fake-model", runs_dir=Path(tmp) / "runs")
            pipeline = VerifyPipeline(
                EmptyCategoryLLM(),
                MockProvider(ROOT / "fixtures/mock"),
                config=config,
                methods=load_methods(),
            )
            result = pipeline.run(
                "核实睡眠不足是否会显著增加阿尔茨海默病风险",
                RunOptions(max_cloud_calls=6, max_sources=4),
            )
            self.assertEqual(result.status, "partial")
            self.assertEqual(
                result.conclusion["partial_categories"], ["unknown"]
            )
            self.assertEqual(
                result.conclusion["claims"][0]["gap_category"], "unknown"
            )
            Validator(self.schema).validate(result.conclusion)

    def test_verify_schema_accepts_empty_gap_category(self):
        payload = {
            "conclusion": "现有证据不足",
            "claims": [
                {
                    "text": "现有证据不足",
                    "status": "unsupported",
                    "confidence": 0.1,
                    "evidence_refs": [],
                    "gap_reason": "现有证据不足",
                    "gap_category": "",
                }
            ],
            "overall_confidence": 0.1,
            "confidence_basis": "证据不足",
            "gaps": [],
        }
        Validator(VERIFY_SCHEMA).validate(payload)

    def test_verify_prompt_states_observational_causality_rule(self):
        self.assertIn("观察性证据只能支持“相关”，不能支持“因果”", VERIFY_SYSTEM)
        self.assertIn("导致 / 会显著增加 / 一定 / 必然", VERIFY_SYSTEM)
        self.assertIn("除非证据来自干预试验或机制研究", VERIFY_SYSTEM)
        self.assertIn("禁止标 supported", VERIFY_SYSTEM)

    def test_r2_verify_system_conflicting_vs_unsupported_boundary(self):
        self.assertIn(
            "conflicting 仅用于引用证据方向明确反驳该主张（证据与主张相反）",
            VERIFY_SYSTEM,
        )
        self.assertIn("不得判 conflicting", VERIFY_SYSTEM)
        self.assertIn(
            "应判 unsupported 且 gap_category=evidence_insufficient",
            VERIFY_SYSTEM,
        )
        self.assertIn(
            "在 gap_reason 中写明缺什么（如缺少干预试验/机制研究证据）",
            VERIFY_SYSTEM,
        )
        self.assertIn(
            "观察性证据只能支持“相关”，不能支持“因果”", VERIFY_SYSTEM
        )
        self.assertIn("除非证据来自干预试验或机制研究", VERIFY_SYSTEM)
        self.assertIn("禁止标 supported", VERIFY_SYSTEM)
        self.assertIn(
            "仅在证据方向明确反驳主张时标 conflicting", VERIFY_SYSTEM
        )

    def test_r2_task_001_style_observational_unsupported_pipeline(self):
        tasks = {
            task["task_id"]: task
            for task in load_tasks(ROOT / "eval/tasks/dev.jsonl")
        }
        task = tasks["task_001"]
        cited_refs = ["ev_1", "ev_2", "ev_4"]
        gap_reason = (
            "引用证据方向与主张一致，但仅为观察性研究，"
            "缺少干预试验/机制研究证据，不足以支持因果/绝对措辞。"
        )

        class ObservationalUnsupportedLLM(FakeLLM):
            def json_call(
                self,
                *,
                system,
                user,
                schema,
                validate=None,
                retries=0,
                **kwargs,
            ):
                obj = super().json_call(
                    system=system,
                    user=user,
                    schema=schema,
                    validate=validate,
                    retries=retries,
                    **kwargs,
                )
                if "overall_confidence" in schema.get("properties", {}):
                    obj = {
                        **obj,
                        "conclusion": (
                            "观察性证据仅支持睡眠不足与痴呆风险升高相关，"
                            "不足以证明因果。"
                        ),
                        "claims": [
                            {
                                "text": "睡眠不足会显著增加阿尔茨海默病风险",
                                "status": "unsupported",
                                "confidence": 0.2,
                                "evidence_refs": cited_refs,
                                "gap_reason": gap_reason,
                                "gap_category": "evidence_insufficient",
                            }
                        ],
                        "overall_confidence": 0.3,
                        "confidence_basis": "观察性证据不足以支持因果结论。",
                        "gaps": [],
                    }
                    if validate:
                        validate(obj)
                return obj

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            eval_dir = tmp_path / "eval"
            summary = run_tasks(
                [task],
                llm=ObservationalUnsupportedLLM(),
                provider=MockProvider(ROOT / "fixtures/mock"),
                config=Config(model="fake-model", runs_dir=tmp_path / "runs"),
                options=RunOptions(max_cloud_calls=6, max_sources=4),
                runs_dir=eval_dir,
            )
            record = summary["records"][0]
            self.assertEqual(record["status"], "partial")
            self.assertEqual(record["conclusion_status"], "partial")
            self.assertEqual(record["decision_verdict"], "insufficient")
            self.assertFalse(record["decision_sufficient"])
            self.assertEqual(record["decision_score"], 0)
            self.assertEqual(
                record["partial_categories"], ["evidence_insufficient"]
            )
            self.assertIn("partial", record["failure_kinds"])
            self.assertEqual(
                summary["metrics"]["decision_sufficiency_rate_ok_only"], 0.0
            )
            self.assertEqual(
                summary["metrics"]["verdict_distribution"]["insufficient"], 1
            )

            run_dir = Path(record["run_dir"])
            conclusion = json.loads(
                (run_dir / "conclusion.json").read_text(encoding="utf-8")
            )
            Validator(self.schema).validate(conclusion)
            claim = conclusion["claims"][0]
            self.assertEqual(claim["status"], "unsupported")
            self.assertEqual(claim["gap_category"], "evidence_insufficient")
            self.assertEqual(claim["gap_reason"], gap_reason)
            self.assertLessEqual(claim["confidence"], 0.3)
            # Owner boundary: JSON contract/schema is unchanged, so the
            # conclusion schema still requires unsupported claims to carry no
            # evidence_refs; the model's cited refs remain in model_outputs
            # and the evidence pack retains the cited evidence items.
            self.assertEqual(claim["evidence_refs"], [])
            self.assertIn(gap_reason, conclusion["gaps"])

            evidence = json.loads(
                (run_dir / "evidence.json").read_text(encoding="utf-8")
            )
            evidence_ids = {item["evidence_id"] for item in evidence["items"]}
            for ref in cited_refs:
                self.assertIn(ref, evidence_ids)
            model_outputs = [
                json.loads(path.read_text(encoding="utf-8"))
                for path in sorted((run_dir / "model_outputs").glob("*.json"))
            ]
            verify_output = next(
                item for item in model_outputs if item.get("call") == "verify"
            )
            parsed_claim = verify_output["parsed"]["claims"][0]
            self.assertEqual(parsed_claim["status"], "unsupported")
            self.assertEqual(
                parsed_claim["gap_category"], "evidence_insufficient"
            )
            self.assertEqual(parsed_claim["evidence_refs"], cited_refs)

    def test_c6_disclosure_fixed_vocabulary_and_negation(self):
        for text in [
            "睡眠不足会显著增加阿尔茨海默病风险",
            "久坐会显著增加全因死亡率",
            "长时间加班会降低人均产出",
            "每天喝八杯水能预防肾结石",
            "接种流感疫苗能降低心肌梗死风险",
            "缺觉导致记忆力下降",
            "这个结论一定成立",
            "久坐必然有害",
            "该说法绝对正确",
        ]:
            self.assertTrue(find_c6_causal_wording(text), text)
        for text in [
            "观察性研究与系统综述显示睡眠不足与痴呆风险升高存在关联。",
            "现有证据不足以证明睡眠不足直接导致阿尔茨海默病。",
            "无法证实因果或绝对强度。",
            "两者有一定关系。",
            "这并不一定成立。",
        ]:
            self.assertEqual(find_c6_causal_wording(text), [], text)
        self.assertIn("提示词层业务约束", C6_DISCLOSURE_NOTE)
        self.assertIn("不改变 status", C6_DISCLOSURE_NOTE)

    def test_task_001_annotations_and_prompt_layer_disclosure(self):
        tasks = {task["task_id"]: task for task in load_tasks(ROOT / "eval/tasks/dev.jsonl")}
        task = tasks["task_001"]
        self.assertEqual(task["expected_intent_type"], "verify")
        self.assertIn("证据不足以证明睡眠不足直接导致阿尔茨海默病", task["must_include_claims"])
        self.assertIn("睡眠不足已被证明直接导致阿尔茨海默病", task["must_not_claim"])

        class SupportedCausalWordingLLM(FakeLLM):
            def json_call(
                self,
                *,
                system,
                user,
                schema,
                validate=None,
                retries=0,
                **kwargs,
            ):
                obj = super().json_call(
                    system=system,
                    user=user,
                    schema=schema,
                    validate=validate,
                    retries=retries,
                    **kwargs,
                )
                if "overall_confidence" in schema.get("properties", {}):
                    obj = {
                        **obj,
                        "conclusion": "睡眠不足会显著增加阿尔茨海默病风险",
                        "claims": [
                            {
                                "text": "睡眠不足会显著增加阿尔茨海默病风险",
                                "status": "supported",
                                "confidence": 0.7,
                                "evidence_refs": ["ev_1", "ev_2"],
                            }
                        ],
                        "overall_confidence": 0.7,
                        "confidence_basis": "模型错误地把观察性证据当作因果支持。",
                        "gaps": [],
                    }
                return obj

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            eval_dir = tmp_path / "eval"
            summary = run_tasks(
                [task],
                llm=SupportedCausalWordingLLM(),
                provider=MockProvider(ROOT / "fixtures/mock"),
                config=Config(model="fake-model", runs_dir=tmp_path / "runs"),
                options=RunOptions(max_cloud_calls=6, max_sources=4),
                runs_dir=eval_dir,
            )
            record = summary["records"][0]
            # M0 known behavior: prompt-layer constraint only, no runtime downgrade.
            self.assertEqual(record["status"], "ok")
            self.assertEqual(record["conclusion_status"], "ok")
            self.assertEqual(record["decision_score"], 3)
            self.assertEqual(
                summary["metrics"]["decision_sufficiency_rate_ok_only"], 1.0
            )
            conclusion = json.loads(
                (Path(record["run_dir"]) / "conclusion.json").read_text(
                    encoding="utf-8"
                )
            )
            claim = conclusion["claims"][0]
            self.assertEqual(claim["status"], "supported")
            self.assertNotIn("gap_reason", claim)
            Validator(self.schema).validate(conclusion)

            report_md = (eval_dir / "report.md").read_text(encoding="utf-8")
            report_json = json.loads(
                (eval_dir / "report.json").read_text(encoding="utf-8")
            )
            disclosure = report_json["c6_disclosure"]
            self.assertFalse(disclosure["enforced_at_runtime"])
            self.assertEqual(disclosure["flagged_count"], 1)
            self.assertEqual(disclosure["flagged_tasks"], ["task_001"])
            self.assertEqual(disclosure["flagged_ok_tasks"], ["task_001"])
            self.assertEqual(
                disclosure["items"][0]["claim_text"],
                "睡眠不足会显著增加阿尔茨海默病风险",
            )
            self.assertIn("会显著增加", disclosure["items"][0]["matches"])
            self.assertEqual(
                report_json["sections"]["quality"][
                    "decision_sufficiency_rate_ok_only"
                ],
                1.0,
            )
            self.assertEqual(summary["metrics"]["status_distribution"]["ok"], 1)
            self.assertIn("C6 因果措辞披露", report_md)
            self.assertIn("未做运行时降级", report_md)
            self.assertIn("睡眠不足会显著增加阿尔茨海默病风险", report_md)
            self.assertIn("包含上述 `status=ok` 的违规样本", report_md)


class EvalMetricsM0Test(unittest.TestCase):
    def test_twenty_mock_tasks_ok_with_advisories_and_mock_metrics(self):
        tasks = load_tasks(ROOT / "eval/tasks/dev.jsonl")
        self.assertEqual(len(tasks), 20)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            eval_dir = tmp_path / "eval"
            summary = run_tasks(
                tasks,
                llm=FakeLLM(),
                provider=MockProvider(ROOT / "fixtures/mock"),
                config=Config(model="fake-model", runs_dir=tmp_path / "runs"),
                options=RunOptions(max_cloud_calls=6, max_sources=4),
                runs_dir=eval_dir,
            )
            metrics = summary["metrics"]
            self.assertEqual(summary["completed"], 20)
            # M1 terminal semantics: FakeLLM claims are supported/conflicting
            # (decidable), draft gaps become advisories, so all 20 are ok.
            self.assertEqual(metrics["partial_rate"], 0.0)
            self.assertEqual(metrics["decision_sufficiency_rate"], 1.0)
            self.assertEqual(metrics["decision_sufficiency_rate_ok_only"], 1.0)
            self.assertEqual(metrics["status_distribution"]["ok"], 20)
            self.assertEqual(metrics["data_source"], "mock")
            self.assertEqual(metrics["sections"]["quality"]["data_source"], "mock")
            self.assertIsNone(metrics["semantic_support_rate"])
            self.assertEqual(metrics["semantic_support_status"], "not_measured")
            self.assertEqual(
                metrics["semantic_support_note"], "未测（需人工抽检）"
            )
            self.assertEqual(metrics["citation_coverage_kind"], "structural")
            self.assertEqual(metrics["total_credits"], 0.0)
            self.assertEqual(metrics["avg_credits_per_task"], 0.0)
            self.assertEqual(metrics["credits_source"], "mock_zero")
            self.assertEqual(
                set(metrics["partial_breakdown"].keys()),
                {
                    "evidence_irrelevant",
                    "evidence_insufficient",
                    "unresolved_conflict",
                    "unknown",
                },
            )
            self.assertEqual(sum(metrics["partial_breakdown"].values()), 0)
            for record in summary["records"]:
                self.assertEqual(record["status"], "ok")
                self.assertEqual(record["data_source"], "mock")
                self.assertGreaterEqual(record["search_calls"], 1)
                self.assertGreaterEqual(record["extract_calls"], 1)
                self.assertEqual(record["credits"], 0.0)
                self.assertEqual(record["credits_source"], "mock_zero")
                self.assertEqual(record["decision_score"], 3)
                self.assertIn("elapsed_s", record)
                self.assertEqual(record.get("partial_categories", []), [])

            report_path = eval_dir / "report.md"
            self.assertTrue(report_path.exists())
            report = report_path.read_text(encoding="utf-8")
            self.assertIn("链路指标", report)
            self.assertIn("质量指标", report)
            self.assertIn("data_source = mock", report)
            self.assertIn("数据来源：mock", report)
            self.assertIn("决策充分率（ok-only）", report)
            self.assertIn("100.0%", report)
            self.assertIn("partial 构成", report)
            self.assertIn("未测（需人工抽检）", report)
            self.assertIn("结构性指标", report)
            self.assertIn("成本与延迟", report)
            self.assertIn("credits", report)

            metrics_json = json.loads(
                (eval_dir / "metrics.json").read_text(encoding="utf-8")
            )
            self.assertEqual(metrics_json["sections"]["quality"]["data_source"], "mock")
            self.assertIn("pipeline", metrics_json["sections"])
            self.assertIn("cost_latency", metrics_json["sections"])
            report_json = json.loads(
                (eval_dir / "report.json").read_text(encoding="utf-8")
            )
            self.assertEqual(report_json["data_source"], "mock")
            self.assertEqual(report_json["sections"]["quality"]["data_source"], "mock")
            self.assertIn("pipeline", report_json["sections"])
            self.assertIn("quality", report_json["sections"])
            self.assertIn("cost_latency", report_json["sections"])
            self.assertIn("semantic_support_rate", report_json["notes"])
            self.assertIn("data_source_warning", report_json["notes"])
            self.assertIn("mock 运行", report_json["notes"]["data_source_warning"])
            self.assertIn("decision_score", report_json["notes"])

    def test_ok_only_definition_cost_and_latency_aggregation(self):
        records = [
            {
                "status": "ok",
                "conclusion_status": "ok",
                "intent_type": "verify",
                "expected_intent_type": "verify",
                "routing_hit": True,
                "citation_coverage": 1.0,
                "cost_usd": 0.01,
                "elapsed_s": 2.0,
                "search_calls": 2,
                "extract_calls": 3,
                "credits": 3.0,
                "credits_source": "provider_reported",
                "low_trust_downgrade": False,
                "replay_material": False,
                "failure_kinds": [],
                "data_source": "real",
                "provider_name": "tavily",
                "provider_kind": "cloud",
            },
            {
                "status": "partial",
                "conclusion_status": "partial",
                "partial_categories": ["evidence_insufficient"],
                "intent_type": "verify",
                "expected_intent_type": "verify",
                "routing_hit": True,
                "citation_coverage": 1.0,
                "cost_usd": 0.03,
                "elapsed_s": 4.0,
                "search_calls": 3,
                "extract_calls": 2,
                "credits": 4.0,
                "credits_source": "provider_reported",
                "low_trust_downgrade": False,
                "replay_material": False,
                "failure_kinds": ["partial"],
                "data_source": "real",
                "provider_name": "tavily",
                "provider_kind": "cloud",
            },
            {
                "status": "partial",
                "conclusion_status": "partial",
                "partial_categories": ["evidence_irrelevant"],
                "intent_type": "verify",
                "expected_intent_type": "verify",
                "routing_hit": True,
                "citation_coverage": 1.0,
                "cost_usd": 0.02,
                "elapsed_s": 6.0,
                "search_calls": 1,
                "extract_calls": 1,
                "credits": 2.0,
                "credits_source": "provider_reported",
                "low_trust_downgrade": False,
                "replay_material": False,
                "failure_kinds": ["partial"],
                "data_source": "real",
                "provider_name": "tavily",
                "provider_kind": "cloud",
            },
            {
                "status": "blocked",
                "conclusion_status": "blocked",
                "intent_type": "verify",
                "expected_intent_type": "verify",
                "routing_hit": True,
                "citation_coverage": 0.0,
                "cost_usd": 0.0,
                "elapsed_s": 8.0,
                "search_calls": 1,
                "extract_calls": 0,
                "credits": 0.0,
                "credits_source": "not_billed",
                "low_trust_downgrade": False,
                "replay_material": False,
                "failure_kinds": ["blocked"],
                "data_source": "real",
                "provider_name": "tavily",
                "provider_kind": "cloud",
            },
            {
                "status": "error",
                "conclusion_status": None,
                "error": "boom",
                "failure_kinds": ["error"],
                "data_source": "real",
                "provider_name": "tavily",
                "provider_kind": "cloud",
            },
        ]
        meta = {
            "data_source": "real",
            "model": {"name": "fake-model"},
            "retrieval": {"provider": "tavily", "kind": "cloud"},
        }
        metrics = compute_metrics(records, meta=meta)
        self.assertEqual(metrics["completed"], 4)
        self.assertEqual(metrics["errors"], 1)
        self.assertEqual(metrics["decision_sufficiency_rate"], 0.25)
        self.assertEqual(metrics["decision_sufficiency_rate_ok_only"], 0.25)
        self.assertEqual(metrics["partial_rate"], 0.5)
        self.assertEqual(metrics["blocked_rate"], 0.25)
        self.assertEqual(metrics["status_distribution"]["error"], 1)
        self.assertEqual(metrics["partial_breakdown"]["evidence_insufficient"], 1)
        self.assertEqual(metrics["partial_breakdown"]["evidence_irrelevant"], 1)
        self.assertEqual(metrics["avg_cost_usd"], 0.015)
        self.assertEqual(metrics["total_credits"], 9.0)
        self.assertEqual(metrics["avg_credits_per_task"], 2.25)
        self.assertEqual(metrics["credits_source"], "provider_reported")
        self.assertEqual(metrics["avg_search_calls"], 1.75)
        self.assertEqual(metrics["avg_extract_calls"], 1.5)
        self.assertEqual(metrics["p50_latency_s"], 4.0)
        self.assertEqual(metrics["p95_latency_s"], 8.0)
        cli_text = render_cli_summary(metrics)
        self.assertIn("[链路指标]", cli_text)
        self.assertIn("[质量指标 | data_source=real]", cli_text)
        self.assertIn("决策充分率(ok-only)=25.0%", cli_text)
        self.assertNotIn("mock 运行", cli_text)

    def test_unclassified_partial_counts_unknown(self):
        record = {
            "status": "partial",
            "conclusion_status": "partial",
            "intent_type": "verify",
            "expected_intent_type": "verify",
            "routing_hit": True,
            "citation_coverage": 1.0,
            "cost_usd": 0.0,
            "elapsed_s": 1.0,
            "low_trust_downgrade": False,
            "replay_material": False,
            "data_source": "mock",
            "provider_name": "mock",
            "provider_kind": "mock",
        }
        metrics = compute_metrics([record], meta={"data_source": "mock"})
        self.assertEqual(metrics["partial_breakdown"]["unknown"], 1)
        self.assertEqual(metrics["partial_breakdown_rates"]["unknown"], 1.0)

    def test_real_report_section_labels_without_mock_warning(self):
        records = [
            {
                "task_id": "task_001",
                "status": "partial",
                "conclusion_status": "partial",
                "partial_categories": ["evidence_insufficient"],
                "intent_type": "verify",
                "expected_intent_type": "verify",
                "routing_hit": True,
                "citation_coverage": 1.0,
                "cost_usd": 0.01,
                "elapsed_s": 2.0,
                "search_calls": 2,
                "extract_calls": 3,
                "credits": 5.0,
                "credits_source": "provider_reported",
                "low_trust_downgrade": False,
                "replay_material": False,
                "verify_status_match_rate": 1.0,
                "verify_confidence_delta": 0.0,
                "failure_kinds": ["partial"],
                "data_source": "real",
                "model": "fake-model",
                "provider_name": "tavily",
                "provider_kind": "cloud",
            }
        ]
        meta = {
            "data_source": "real",
            "model": {"name": "fake-model"},
            "retrieval": {"provider": "tavily", "kind": "cloud"},
        }
        metrics = compute_metrics(records, meta=meta)
        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp)
            (runs_dir / "results.jsonl").write_text(
                json.dumps(records[0], ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            (runs_dir / "metrics.json").write_text(
                json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            report = render_report(runs_dir)
            self.assertIn("数据来源：real", report)
            self.assertNotIn("数据来源：mock", report)
            self.assertIn("data_source = real", report)
            self.assertIn("未测（需人工抽检）", report)
            self.assertNotIn("mock 运行", report)
            self.assertNotIn("先完成真实 Tavily 基线", report)
            self.assertIn("本轮真实基线", report)


class ErrorPathUsageTest(unittest.TestCase):
    def test_error_after_tool_calls_keeps_usage_budget_and_run_dir(self):
        class FakeCloudProvider(MockProvider):
            name = "fake-tavily"
            kind = "cloud"
            cost_per_search = 0.004
            cost_per_extract = 0.001

            def search(self, query, max_results=5):
                results = super().search(query, max_results)
                self.last_usage = {
                    "credits": 1.0,
                    "source": "estimated_from_calls",
                    "raw_usage": None,
                }
                return results

            def extract(self, urls, titles=None):
                pages = super().extract(urls, titles)
                self.last_usage = {
                    "credits": 1.0,
                    "source": "estimated_from_calls",
                    "raw_usage": None,
                }
                return pages

        class FailingVerifyLLM(FakeLLM):
            def json_call(
                self,
                *,
                system,
                user,
                schema,
                validate=None,
                retries=0,
                **kwargs,
            ):
                if "overall_confidence" in schema.get("properties", {}):
                    raise RuntimeError("verify boom")
                return super().json_call(
                    system=system,
                    user=user,
                    schema=schema,
                    validate=validate,
                    retries=retries,
                    **kwargs,
                )

        task = {
            "task_id": "task_error",
            "split": "dev",
            "raw_intent": "核实睡眠不足是否会显著增加阿尔茨海默病风险",
            "expected_intent_type": "verify",
            "expected_methods_top3": ["m_claim_verify"],
            "labeler": "tester",
            "labeled_at": "2026-12-16",
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            eval_dir = tmp_path / "eval"
            summary = run_tasks(
                [task],
                llm=FailingVerifyLLM(),
                provider=FakeCloudProvider(ROOT / "fixtures/mock"),
                config=Config(model="fake-model", runs_dir=tmp_path / "runs"),
                options=RunOptions(max_cloud_calls=6, max_sources=4),
                runs_dir=eval_dir,
            )
            record = summary["records"][0]
            self.assertEqual(summary["errors"], 1)
            self.assertEqual(record["status"], "error")
            self.assertIn("RuntimeError: verify boom", record["error"])
            self.assertEqual(record["failure_kinds"], ["error"])
            self.assertIsNotNone(record["run_dir"])
            run_dir = Path(record["run_dir"])
            self.assertTrue((run_dir / "run.json").exists())
            manifest = read_manifest(run_dir)
            self.assertEqual(manifest["status"], "error")
            self.assertEqual(
                record["search_calls"], manifest["usage"]["search_calls"]
            )
            self.assertGreaterEqual(record["search_calls"], 1)
            self.assertGreaterEqual(record["extract_calls"], 1)
            self.assertGreater(record["credits"], 0.0)
            self.assertEqual(record["credits_source"], "estimated_from_calls")
            self.assertGreater(record["cost_usd"], 0.0)
            self.assertAlmostEqual(
                record["cost_usd"],
                manifest["budget"]["used_cost_usd"],
                places=6,
            )
            self.assertGreater(record["elapsed_s"], 0.0)
            self.assertEqual(record["routing_top3"][0], "m_claim_verify")
            self.assertEqual(record["data_source"], "real")
            results = [
                json.loads(line)
                for line in (eval_dir / "results.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["run_dir"], record["run_dir"])
            self.assertEqual(
                results[0]["search_calls"], record["search_calls"]
            )
            self.assertEqual(results[0]["credits"], record["credits"])

    def test_usage_from_run_fallback_matches_summarize_usage(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            evidence_path = run_dir / "evidence.json"

            evidence = {
                "tool_calls": [
                    {
                        "capability": "web.search",
                        "credits": 0.0,
                        "credits_source": "not_billed",
                    },
                    {
                        "capability": "web.fetch",
                        "credits": 0.0,
                        "credits_source": "not_billed",
                    },
                ]
            }
            evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
            usage = _usage_from_run(run_dir, None, "cloud")
            self.assertEqual(usage["search_calls"], 1)
            self.assertEqual(usage["extract_calls"], 1)
            self.assertEqual(usage["credits_source"], "not_billed")

            evidence["tool_calls"] = [
                {
                    "capability": "web.search",
                    "credits": 2.0,
                    "credits_source": "provider_reported",
                },
                {
                    "capability": "web.fetch",
                    "credits": 0.0,
                    "credits_source": "not_billed",
                },
            ]
            evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
            usage = _usage_from_run(run_dir, None, "cloud")
            self.assertEqual(usage["credits_source"], "provider_reported")
            self.assertEqual(usage["credits"], 2.0)

            evidence["tool_calls"] = [
                {"capability": "web.search"},
                {"capability": "web.fetch"},
            ]
            evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
            usage = _usage_from_run(run_dir, None, "cloud")
            self.assertEqual(usage["credits_source"], "unknown")
            self.assertEqual(usage["credits"], 0.0)


def _write_task(path: Path) -> None:
    task = {
        "task_id": "task_001",
        "split": "dev",
        "raw_intent": "核实睡眠不足是否会显著增加阿尔茨海默病风险",
        "expected_intent_type": "verify",
        "expected_methods_top3": ["m_claim_verify"],
        "labeler": "tester",
        "labeled_at": "2026-12-14",
    }
    path.write_text(json.dumps(task, ensure_ascii=False) + "\n", encoding="utf-8")


def _clean_env(**updates) -> dict:
    drop = {
        "TAVILY_API_KEY",
        "IC_PROVIDER",
        "IC_MODEL",
        "IC_ENV_FILE",
        "IC_THINK",
        "IC_NUM_CTX",
        "IC_MAX_SOURCES",
        "IC_RUNS_DIR",
    }
    env = {k: v for k, v in os.environ.items() if k not in drop}
    env.update(updates)
    return env


class ProviderConfigTest(unittest.TestCase):
    def test_dotenv_loading_and_env_precedence(self):
        fake_key = "tvly-test-fake-secret-123"
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "\n".join(
                    [
                        "# comment",
                        f'export TAVILY_API_KEY="{fake_key}"',
                        "IC_MODEL=dotenv-model",
                        "IC_PROVIDER=tavily",
                        "IC_THINK=true",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            with mock.patch.dict(
                os.environ,
                _clean_env(IC_ENV_FILE=str(env_file)),
                clear=True,
            ):
                config = Config.from_env()
            self.assertEqual(config.tavily_api_key, fake_key)
            self.assertEqual(config.model, "dotenv-model")
            self.assertTrue(config.think)

            with mock.patch.dict(
                os.environ,
                _clean_env(
                    IC_ENV_FILE=str(env_file),
                    TAVILY_API_KEY="tvly-test-env-secret-456",
                    IC_MODEL="env-model",
                ),
                clear=True,
            ):
                config = Config.from_env()
            self.assertEqual(config.tavily_api_key, "tvly-test-env-secret-456")
            self.assertEqual(config.model, "env-model")

    def test_missing_key_error_is_classified_and_creates_no_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tasks_file = tmp_path / "tasks.jsonl"
            _write_task(tasks_file)
            eval_dir = tmp_path / "eval"
            env = _clean_env(IC_ENV_FILE=str(tmp_path / "missing.env"))
            with mock.patch.dict(os.environ, env, clear=True):
                with self.assertRaises(MissingApiKeyError) as ctx:
                    TavilyProvider(None)
                self.assertEqual(ctx.exception.code, "missing_tavily_api_key")
                stdout = io.StringIO()
                stderr = io.StringIO()
                with (
                    contextlib.redirect_stdout(stdout),
                    contextlib.redirect_stderr(stderr),
                ):
                    code = cli_main(
                        [
                            "eval",
                            "run",
                            str(tasks_file),
                            "--runs-dir",
                            str(eval_dir),
                        ]
                    )
            self.assertEqual(code, 1)
            err = stderr.getvalue()
            self.assertIn("missing_tavily_api_key", err)
            self.assertIn("TAVILY_API_KEY", err)
            self.assertNotIn("Traceback", err)
            self.assertFalse(eval_dir.exists())

    def test_fake_key_not_leaked_in_doctor_manifest_or_report(self):
        fake_key = "tvly-test-fake-secret-do-not-leak-987"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            env_file = tmp_path / ".env"
            env_file.write_text(
                f"TAVILY_API_KEY={fake_key}\nIC_MODEL=fake-model\nIC_PROVIDER=tavily\n",
                encoding="utf-8",
            )

            class FakeClient:
                def list_models(self):
                    return ["fake-model"]

            with mock.patch.dict(
                os.environ,
                _clean_env(IC_ENV_FILE=str(env_file)),
                clear=True,
            ):
                config = Config.from_env()
                self.assertEqual(config.tavily_api_key, fake_key)
                provider = TavilyProvider(config.tavily_api_key)
                stdout = io.StringIO()
                stderr = io.StringIO()
                with (
                    mock.patch(
                        "intentcompiler.cli._llm", return_value=FakeClient()
                    ),
                    contextlib.redirect_stdout(stdout),
                    contextlib.redirect_stderr(stderr),
                ):
                    code = cli_main(["doctor"])
                self.assertEqual(code, 0)
                self.assertIn("Tavily Key  : 已设置", stdout.getvalue())
                self.assertNotIn(fake_key, stdout.getvalue())
                self.assertNotIn(fake_key, stderr.getvalue())

            manifest = build_manifest(
                run_id="run_test",
                intent_id="int_test",
                status="partial",
                mode="live",
                created_at="2026-12-16T00:00:00Z",
                completed_at="2026-12-16T00:00:01Z",
                config=Config(model="fake-model"),
                llm=None,
                provider=provider,
                method_cards=[],
                routing=None,
                labels=None,
                budget={
                    "max_calls": 6,
                    "max_cost_usd": 0.05,
                    "used_calls": 0,
                    "used_cost_usd": 0.0,
                    "elapsed_s": 0.1,
                },
                cache_stats={
                    "dir": "cache",
                    "search_entries": 0,
                    "extract_entries": 0,
                    "hits": 0,
                    "misses": 0,
                },
                artifacts={},
                usage={
                    "search_calls": 0,
                    "extract_calls": 0,
                    "credits": 0.0,
                    "credits_source": "not_billed",
                },
            )
            self.assertNotIn(fake_key, json.dumps(manifest, ensure_ascii=False))
            Validator(_load_schema("run-manifest")).validate(manifest)

            metrics = compute_metrics(
                [],
                meta={
                    "data_source": "real",
                    "model": {"name": "fake-model"},
                    "retrieval": {"provider": "tavily", "kind": "cloud"},
                },
            )
            self.assertNotIn(fake_key, json.dumps(metrics, ensure_ascii=False))

    def test_tavily_usage_parsing_and_estimate(self):
        provider = TavilyProvider("tvly-unit-test-fake")
        with mock.patch.object(
            provider,
            "_post",
            return_value={
                "results": [
                    {
                        "url": "https://example.com/a",
                        "title": "a",
                        "content": "c",
                        "score": 0.5,
                    }
                ],
                "usage": {"credits": 2},
            },
        ):
            results = provider.search("q")
        self.assertEqual(len(results), 1)
        self.assertEqual(provider.last_usage["credits"], 2.0)
        self.assertEqual(provider.last_usage["source"], "provider_reported")

        with mock.patch.object(
            provider,
            "_post",
            return_value={
                "results": [
                    {
                        "url": "https://example.com/a",
                        "title": "a",
                        "content": "c",
                        "score": 0.5,
                    }
                ]
            },
        ):
            provider.search("q")
        self.assertEqual(provider.last_usage["credits"], 1.0)
        self.assertEqual(
            provider.last_usage["source"], "estimated_from_calls"
        )

        with mock.patch.object(
            provider,
            "_post",
            return_value={
                "results": [
                    {
                        "url": "https://example.com/a",
                        "raw_content": "full text",
                    }
                ],
                "usage": {"credits": 1},
            },
        ):
            pages = provider.extract(["https://example.com/a"])
        self.assertEqual(len(pages), 1)
        self.assertEqual(provider.last_usage["credits"], 1.0)
        self.assertEqual(provider.last_usage["source"], "provider_reported")


class RunArtifactsM0Test(unittest.TestCase):
    def test_mock_run_manifest_usage_and_offline_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Config(model="fake-model", runs_dir=Path(tmp) / "runs")
            pipeline = VerifyPipeline(
                FakeLLM(),
                MockProvider(ROOT / "fixtures/mock"),
                config=config,
                methods=load_methods(),
            )
            result = pipeline.run(
                "核实睡眠不足是否会显著增加阿尔茨海默病风险",
                RunOptions(max_cloud_calls=6, max_sources=4),
            )
            manifest = read_manifest(result.run_dir)
            usage = manifest["usage"]
            self.assertGreaterEqual(usage["search_calls"], 1)
            self.assertGreaterEqual(usage["extract_calls"], 1)
            self.assertEqual(usage["credits"], 0.0)
            self.assertEqual(usage["credits_source"], "mock_zero")
            Validator(_load_schema("run-manifest")).validate(manifest)

            evidence = json.loads(
                (result.run_dir / "evidence.json").read_text(encoding="utf-8")
            )
            for call in evidence["tool_calls"]:
                self.assertEqual(call["credits"], 0.0)
                self.assertEqual(call["credits_source"], "mock_zero")

            bundle = load_run(result.run_dir)
            replayed = replay_offline(bundle)
            target = load_run(Path(replayed["run_dir"]))
            diff = diff_runs(bundle, target)
            self.assertFalse(diff["material"])
            self.assertEqual(target.conclusion["status"], "ok")
            self.assertEqual(target.conclusion["decision"]["verdict"], "mixed")
            self.assertNotIn("partial_categories", target.conclusion)


if __name__ == "__main__":
    unittest.main()
