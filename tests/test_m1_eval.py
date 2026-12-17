import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from intentcompiler.annotations import (
    AnnotationError,
    compute_semantic_metrics,
    load_annotations,
    sample_annotations,
)
from intentcompiler.cli import main as cli_main
from intentcompiler.config import ROOT
from intentcompiler.eval import (
    build_eval_summary,
    collect_c6_disclosure,
    compute_metrics,
    find_c6_causal_wording,
    render_cli_summary,
    render_report,
    write_eval_summary,
)
from intentcompiler.schema import Validator


def _claim(
    claim_id: str,
    status: str,
    text: str = "待核验主张",
    refs: list[str] | None = None,
    *,
    gap_category: str | None = None,
    gap_reason: str | None = None,
    confidence: float = 0.8,
) -> dict:
    claim = {
        "claim_id": claim_id,
        "text": text,
        "status": status,
        "confidence": confidence,
        "evidence_refs": refs if refs is not None else [],
    }
    if status == "unsupported":
        claim["gap_reason"] = gap_reason or "证据不足"
        claim["gap_category"] = gap_category or "evidence_insufficient"
    return claim


def _make_eval_dir(
    root: Path,
    specs: list[dict],
    *,
    data_source: str = "real",
    model_name: str = "fake-model",
) -> Path:
    runs_dir = root / "runs"
    eval_dir = root / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for spec in specs:
        task_id = spec["task_id"]
        status = spec.get("status", "ok")
        verdict = spec.get("verdict")
        if verdict is None:
            verdict = "supported" if status == "ok" else "insufficient"
        claims = spec.get("claims") or [
            _claim("c1", "supported" if status == "ok" else "unsupported", refs=["ev_1"] if status == "ok" else [])
        ]
        run_dir = runs_dir / f"run_{task_id}"
        run_dir.mkdir(parents=True, exist_ok=True)
        conclusion = {
            "schema_version": "0.1.0",
            "conclusion_id": f"con_{task_id}",
            "intent_id": f"int_{task_id}",
            "created_at": "2026-12-16T00:00:00Z",
            "status": status,
            "conclusion": "测试结论",
            "claims": claims,
            "confidence": {"overall": 0.8, "basis": "测试", "calibration": "weak"},
            "freshness": {
                "as_of": "2026-12-16T00:00:00Z",
                "ttl_s": 3600,
                "stale": False,
            },
            "gaps": spec.get("gaps", []),
            "advisories": spec.get("advisories", []),
            "decision": {
                "sufficient": status == "ok",
                "verdict": verdict,
                "rule_version": "0.3.0",
                "blocking_claim_ids": [],
                "low_trust_downgraded": False,
            },
            "options": [
                {
                    "label": "查看原始证据",
                    "description": "查看",
                    "action": "查看",
                    "risk": "low",
                    "requires_approval": False,
                }
            ],
            "appeal": {"channel": "test", "instructions": "test"},
            "audit": {
                "trace_id": f"trc_{task_id}",
                "evidence_pack_id": f"evp_{task_id}",
                "method_cards": [],
                "models": [{"role": "verifier", "name": model_name}],
                "redactions_applied": False,
                "replayable": True,
            },
            "value_judgment_deferred": True,
        }
        if status == "partial":
            conclusion["partial_categories"] = spec.get(
                "partial_categories", ["evidence_insufficient"]
            )
        (run_dir / "conclusion.json").write_text(
            json.dumps(conclusion, ensure_ascii=False), encoding="utf-8"
        )
        evidence_items = []
        for ref in sorted(
            {
                ref
                for claim in claims
                for ref in (claim.get("evidence_refs") or [])
            }
        ):
            evidence_items.append(
                {
                    "evidence_id": ref,
                    "source_type": "web",
                    "uri": f"https://example.org/{task_id}/{ref}",
                    "title": f"evidence {ref}",
                    "retrieved_at": "2026-12-16T00:00:00Z",
                    "content_hash": "sha256:" + "a" * 64,
                    "excerpt": "excerpt",
                    "full_ref": f"raw/{ref}.txt",
                    "trust": "medium",
                    "ttl_s": 3600,
                }
            )
        (run_dir / "evidence.json").write_text(
            json.dumps(
                {
                    "schema_version": "0.1.0",
                    "evidence_pack_id": f"evp_{task_id}",
                    "intent_id": f"int_{task_id}",
                    "created_at": "2026-12-16T00:00:00Z",
                    "items": evidence_items,
                    "tool_calls": [],
                    "coverage": {"requested": 1, "returned": 1, "missing": []},
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        record = {
            "task_id": task_id,
            "split": spec.get("split", "dev"),
            "raw_intent": f"核实 {task_id}",
            "expected_intent_type": "verify",
            "expected_methods_top3": ["m_claim_verify"],
            "status": status,
            "error": None,
            "run_dir": str(run_dir),
            "intent_type": "verify",
            "routing_top3": ["m_claim_verify"],
            "routing_hit": True,
            "conclusion_status": status,
            "decision_verdict": verdict,
            "decision_sufficient": status == "ok",
            "advisories": spec.get("advisories", []),
            "partial_categories": spec.get("partial_categories", [])
            if status == "partial"
            else [],
            "citation_coverage": 1.0 if any(c.get("evidence_refs") for c in claims) else 0.0,
            "decision_score": 3 if status == "ok" else 0,
            "cost_usd": 0.01,
            "elapsed_s": 2.0,
            "search_calls": 2,
            "extract_calls": 2,
            "credits": 4.0,
            "credits_source": "provider_reported",
            "low_trust_downgrade": spec.get("low_trust_downgraded", False),
            "low_trust_downgraded": spec.get("low_trust_downgraded", False),
            "degraded": spec.get("degraded", False),
            "causal_wording_flagged": spec.get("causal_wording_flagged", False),
            "replay_material": False,
            "replay_degraded": False,
            "verify_status_match_rate": 1.0,
            "verify_confidence_delta": 0.0,
            "verify_matched_claims": 1,
            "gaps": spec.get("gaps", []),
            "failure_kinds": ["partial"] if status == "partial" else [],
            "data_source": data_source,
            "model": model_name,
            "provider_name": "mock" if data_source == "mock" else "tavily",
            "provider_kind": "mock" if data_source == "mock" else "cloud",
        }
        records.append(record)
    meta = {
        "data_source": data_source,
        "model": {"name": model_name},
        "retrieval": {
            "provider": "mock" if data_source == "mock" else "tavily",
            "kind": "mock" if data_source == "mock" else "cloud",
        },
        "latency_soft_budget_s": 90,
        "latency_hard_budget_s": 120,
        "retention": {
            "raw_retention_days": 14,
            "disabled": False,
            "candidate_files": 0,
            "auto_purged_files": 0,
            "auto_purged_bytes": 0,
            "warnings": [],
        },
    }
    metrics = compute_metrics(records, meta=meta)
    (eval_dir / "results.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )
    (eval_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (eval_dir / "report.json").write_text(
        json.dumps(
            {"schema_version": "0.3.0", "data_source": data_source},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (eval_dir / "report.md").write_text("# placeholder\n", encoding="utf-8")
    return eval_dir


def _six_plus_ten_plus_one_specs() -> list[dict]:
    specs = []
    for index in range(6):
        specs.append(
            {
                "task_id": f"task_supported_{index}",
                "status": "ok",
                "verdict": "supported",
            }
        )
    for index in range(10):
        specs.append(
            {
                "task_id": f"task_refuted_{index}",
                "status": "ok",
                "verdict": "refuted",
                "claims": [_claim("c1", "conflicting", refs=["ev_1"])],
            }
        )
    specs.append(
        {
            "task_id": "task_mixed_0",
            "status": "ok",
            "verdict": "mixed",
            "claims": [
                _claim("c1", "supported", refs=["ev_1"]),
                _claim("c2", "conflicting", text="反驳", refs=["ev_2"]),
            ],
        }
    )
    return specs


class EvalMetricsM1Test(unittest.TestCase):
    def test_verdict_distribution_and_ok_rate(self):
        records = [
            {
                "task_id": "task_1",
                "status": "ok",
                "conclusion_status": "ok",
                "decision_verdict": "supported",
                "expected_intent_type": "verify",
                "intent_type": "verify",
                "routing_hit": True,
                "citation_coverage": 1.0,
                "elapsed_s": 1.0,
            },
            {
                "task_id": "task_2",
                "status": "ok",
                "conclusion_status": "ok",
                "decision_verdict": "refuted",
                "expected_intent_type": "verify",
                "intent_type": "verify",
                "routing_hit": True,
                "citation_coverage": 1.0,
                "elapsed_s": 2.0,
            },
            {
                "task_id": "task_3",
                "status": "partial",
                "conclusion_status": "partial",
                "decision_verdict": "insufficient",
                "partial_categories": ["evidence_insufficient"],
                "expected_intent_type": "verify",
                "intent_type": "verify",
                "routing_hit": True,
                "citation_coverage": 0.0,
                "elapsed_s": 3.0,
            },
            {
                "task_id": "task_4",
                "status": "error",
                "conclusion_status": None,
                "decision_verdict": None,
                "expected_intent_type": "verify",
                "elapsed_s": 0.0,
            },
        ]
        metrics = compute_metrics(
            records,
            meta={
                "data_source": "real",
                "model": {"name": "fake"},
                "retrieval": {"provider": "tavily", "kind": "cloud"},
                "latency_soft_budget_s": 90,
                "latency_hard_budget_s": 120,
            },
        )
        self.assertEqual(metrics["decision_rule_version"], "0.3.0")
        self.assertIn("supported/conflicting", metrics["decision_sufficiency_definition"])
        self.assertEqual(
            metrics["decision_sufficiency_rate_ok_only"], round(2 / 3, 3)
        )
        self.assertEqual(metrics["decision_sufficiency_rate"], round(2 / 3, 3))
        self.assertEqual(metrics["verdict_distribution"]["supported"], 1)
        self.assertEqual(metrics["verdict_distribution"]["refuted"], 1)
        self.assertEqual(metrics["verdict_distribution"]["insufficient"], 1)
        self.assertEqual(metrics["verdict_distribution"]["unknown"], 1)
        self.assertEqual(metrics["partial_breakdown"]["evidence_insufficient"], 1)
        self.assertEqual(metrics["partial_breakdown"]["unresolved_conflict"], 0)
        cli_text = render_cli_summary(metrics)
        self.assertIn("决策语义版本=0.3.0", cli_text)
        self.assertIn("verdict 分布=", cli_text)

    def test_partial_breakdown_excludes_refuted(self):
        records = [
            {
                "task_id": "task_a",
                "status": "ok",
                "conclusion_status": "ok",
                "decision_verdict": "refuted",
                "expected_intent_type": "verify",
                "intent_type": "verify",
                "routing_hit": True,
                "citation_coverage": 1.0,
            },
            {
                "task_id": "task_b",
                "status": "partial",
                "conclusion_status": "partial",
                "decision_verdict": "unresolved_conflict",
                "partial_categories": ["unresolved_conflict"],
                "expected_intent_type": "verify",
                "intent_type": "verify",
                "routing_hit": True,
                "citation_coverage": 0.0,
            },
        ]
        metrics = compute_metrics(records)
        self.assertEqual(metrics["partial_breakdown"]["unresolved_conflict"], 1)
        self.assertEqual(metrics["verdict_distribution"]["refuted"], 1)

    def test_low_trust_metric_structured_and_legacy_fallback(self):
        records = [
            {
                "task_id": "task_1",
                "status": "partial",
                "conclusion_status": "partial",
                "low_trust_downgraded": True,
                "low_trust_downgrade": False,
                "expected_intent_type": "verify",
                "intent_type": "verify",
                "routing_hit": True,
            },
            {
                "task_id": "task_2",
                "status": "partial",
                "conclusion_status": "partial",
                "low_trust_downgrade": True,
                "expected_intent_type": "verify",
                "intent_type": "verify",
                "routing_hit": True,
            },
            {
                "task_id": "task_3",
                "status": "ok",
                "conclusion_status": "ok",
                "expected_intent_type": "verify",
                "intent_type": "verify",
                "routing_hit": True,
            },
        ]
        metrics = compute_metrics(records)
        self.assertEqual(metrics["low_trust_downgrade_rate"], round(2 / 3, 3))

    def test_split_metrics_dev_holdout(self):
        records = [
            {
                "task_id": "task_dev_1",
                "split": "dev",
                "status": "ok",
                "conclusion_status": "ok",
                "decision_verdict": "supported",
                "expected_intent_type": "verify",
                "intent_type": "verify",
                "routing_hit": True,
            },
            {
                "task_id": "task_dev_2",
                "split": "dev",
                "status": "partial",
                "conclusion_status": "partial",
                "decision_verdict": "insufficient",
                "expected_intent_type": "verify",
                "intent_type": "verify",
                "routing_hit": True,
            },
            {
                "task_id": "task_holdout_1",
                "split": "holdout",
                "status": "ok",
                "conclusion_status": "ok",
                "decision_verdict": "refuted",
                "expected_intent_type": "verify",
                "intent_type": "verify",
                "routing_hit": True,
            },
        ]
        metrics = compute_metrics(records)
        self.assertEqual(metrics["split_metrics"]["dev"]["tasks"], 2)
        self.assertEqual(
            metrics["split_metrics"]["dev"]["decision_sufficiency_rate"], 0.5
        )
        self.assertEqual(
            metrics["split_metrics"]["holdout"]["decision_sufficiency_rate"], 1.0
        )

    def test_causal_wording_negation_boundaries_f1(self):
        for text in [
            "睡眠不足会显著增加阿尔茨海默病风险",
            "久坐会显著增加全因死亡率",
            "长时间加班会降低人均产出",
            "每天喝八杯水能预防肾结石",
            "缺觉导致记忆力下降",
            "这个结论一定成立",
            "久坐必然有害",
        ]:
            self.assertTrue(find_c6_causal_wording(text), text)
        for text in [
            "不会显著增加风险",
            "不会降低发病率",
            "不能预防肾结石",
            "不能降低风险",
            "并不是必然成立",
            "不一定成立",
            "观察性研究显示风险升高相关",
        ]:
            self.assertEqual(find_c6_causal_wording(text), [], text)

    def test_causal_wording_disclosure_known_vs_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            eval_dir = _make_eval_dir(
                Path(tmp),
                [
                    {
                        "task_id": "task_001",
                        "status": "ok",
                        "verdict": "supported",
                        "claims": [
                            _claim(
                                "c1",
                                "supported",
                                text="睡眠不足会显著增加阿尔茨海默病风险",
                                refs=["ev_1"],
                            )
                        ],
                        "causal_wording_flagged": True,
                    },
                    {
                        "task_id": "task_003",
                        "status": "ok",
                        "verdict": "supported",
                        "claims": [
                            _claim(
                                "c1",
                                "supported",
                                text="缺觉导致记忆力下降",
                                refs=["ev_1"],
                            )
                        ],
                        "causal_wording_flagged": True,
                    },
                ],
            )
            metrics, records = (
                json.loads((eval_dir / "metrics.json").read_text()),
                [
                    json.loads(line)
                    for line in (eval_dir / "results.jsonl").read_text().splitlines()
                    if line.strip()
                ],
            )
            disclosure = collect_c6_disclosure(records)
            self.assertEqual(disclosure["flagged_count"], 2)
            self.assertEqual(disclosure["known_violation_tasks"], ["task_001"])
            self.assertEqual(disclosure["boundary_review_tasks"], ["task_003"])
            self.assertEqual(
                {item["task_id"]: item["classification"] for item in disclosure["items"]},
                {
                    "task_001": "known_violation",
                    "task_003": "vocabulary_boundary_needs_review",
                },
            )
            report = render_report(eval_dir)
            self.assertIn("已知违规", report)
            self.assertIn("词表边界需人工判定", report)
            self.assertIn("固定词表非穷尽", report)


class SamplingM1Test(unittest.TestCase):
    def test_sample_is_deterministic_and_stratified(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 17 eligible + 3 pure-unsupported partial tasks excluded.
            specs = _six_plus_ten_plus_one_specs()
            for index in range(3):
                specs.append(
                    {
                        "task_id": f"task_unsupported_{index}",
                        "status": "partial",
                        "verdict": "insufficient",
                        "claims": [
                            _claim(
                                "c1",
                                "unsupported",
                                gap_category="evidence_insufficient",
                            )
                        ],
                    }
                )
            eval_dir = _make_eval_dir(Path(tmp), specs)
            out = eval_dir / "annotations" / "sheet.jsonl"
            first = sample_annotations(eval_dir, n=10, seed=42, out=out)
            second = sample_annotations(eval_dir, n=10, seed=42, out=out)
            self.assertEqual(first["selected_task_ids"], second["selected_task_ids"])
            self.assertEqual(first["quotas"], {"mixed": 1, "refuted": 6, "supported": 3})
            self.assertEqual(first["selected_count"], 10)
            self.assertEqual(len(set(first["selected_task_ids"])), 10)
            self.assertEqual(
                first["eligible_count"], 17
            )
            self.assertTrue(all(not tid.startswith("task_unsupported") for tid in first["selected_task_ids"]))
            self.assertTrue(out.exists())
            lines = [line for line in out.read_text().splitlines() if line.strip()]
            self.assertEqual(len(lines), first["pairs_count"])
            row = json.loads(lines[0])
            self.assertIsNone(row["label"])
            self.assertIn("claim_text", row)
            other_seed = sample_annotations(eval_dir, n=10, seed=43)
            self.assertNotEqual(
                first["selected_task_ids"], other_seed["selected_task_ids"]
            )

    def test_sample_force_includes_causal_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            specs = _six_plus_ten_plus_one_specs()
            # Add causal flag to 3 existing eligible tasks.
            flagged = {"task_supported_0", "task_refuted_0", "task_mixed_0"}
            for spec in specs:
                if spec["task_id"] in flagged:
                    spec["causal_wording_flagged"] = True
                    spec["claims"] = [
                        _claim(
                            "c1",
                            "supported",
                            text="久坐会显著增加全因死亡率",
                            refs=["ev_1"],
                        )
                    ]
            eval_dir = _make_eval_dir(Path(tmp), specs)
            result = sample_annotations(eval_dir, n=10, seed=42)
            self.assertEqual(len(result["forced_causal_task_ids"]), 3)
            for tid in result["forced_causal_task_ids"]:
                self.assertIn(tid, result["selected_task_ids"])
            self.assertEqual(result["selected_count"], 10)
            # If forced > n, deterministic hash picks first n.
            small = sample_annotations(eval_dir, n=2, seed=42)
            self.assertEqual(small["selected_count"], 2)
            self.assertEqual(len(small["forced_causal_task_ids"]), 2)
            self.assertTrue(
                set(small["selected_task_ids"]) <= flagged
            )


class AnnotationsM1Test(unittest.TestCase):
    def _annotations_for(self, eval_dir: Path, specs: list[dict]) -> Path:
        path = eval_dir.parent / f"{eval_dir.name}-annotations.jsonl"
        rows = []
        for spec in specs:
            rows.append(
                {
                    "schema_version": "0.3.0",
                    "eval_id": eval_dir.name,
                    "task_id": spec["task_id"],
                    "claim_id": spec.get("claim_id", "c1"),
                    "evidence_ref": spec.get("evidence_ref", "ev_1"),
                    "claim_status": spec.get("claim_status", "supported"),
                    "label": spec["label"],
                    "note": "test",
                    "labeler": spec.get("labeler", "owner"),
                    "labeled_at": "2026-12-18",
                    "role": spec.get("role", "primary"),
                }
            )
        path.write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
            encoding="utf-8",
        )
        return path

    def test_annotations_validation_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            eval_dir = _make_eval_dir(Path(tmp), _six_plus_ten_plus_one_specs())
            valid = self._annotations_for(
                eval_dir,
                [
                    {
                        "task_id": "task_supported_0",
                        "label": "support",
                    }
                ],
            )
            rows = load_annotations([valid], eval_dir)
            self.assertEqual(len(rows), 1)

            bad_label = self._annotations_for(
                eval_dir,
                [{"task_id": "task_supported_0", "label": "bad"}],
            )
            with self.assertRaises(AnnotationError):
                load_annotations([bad_label], eval_dir)

            unknown_ref = self._annotations_for(
                eval_dir,
                [
                    {
                        "task_id": "task_supported_0",
                        "label": "support",
                        "evidence_ref": "ev_2",
                    }
                ],
            )
            with self.assertRaises(AnnotationError):
                load_annotations([unknown_ref], eval_dir)

            unknown_task = self._annotations_for(
                eval_dir,
                [{"task_id": "task_nope", "label": "support"}],
            )
            with self.assertRaises(AnnotationError):
                load_annotations([unknown_task], eval_dir)

            wrong_eval = eval_dir.parent / "wrong-eval.jsonl"
            row = json.loads(
                valid.read_text(encoding="utf-8").splitlines()[0]
            )
            row["eval_id"] = "other_eval_id"
            wrong_eval.write_text(json.dumps(row), encoding="utf-8")
            with self.assertRaises(AnnotationError):
                load_annotations([wrong_eval], eval_dir)

    def test_semantic_metrics_math(self):
        rows = [
            {"task_id": "t1", "claim_id": "c1", "evidence_ref": "ev_1", "role": "primary", "label": label}
            for label in [
                "support",
                "support",
                "support",
                "support",
                "support",
                "partial",
                "partial",
                "unsupported",
                "wrong_status",
                "wrong_status",
            ]
        ]
        metrics = compute_semantic_metrics(rows)
        self.assertEqual(metrics["semantic_support_status"], "measured")
        self.assertEqual(metrics["semantic_support_rate"], 0.5)
        self.assertEqual(metrics["semantic_support_pairs"], 10)
        self.assertEqual(metrics["semantic_support_tasks"], 1)
        self.assertEqual(metrics["semantic_support_partial_rate"], 0.2)
        self.assertEqual(metrics["semantic_support_wrong_status_rate"], 0.2)
        self.assertIsNone(metrics["semantic_support_agreement"])
        self.assertEqual(
            compute_semantic_metrics([])["semantic_support_status"], "not_measured"
        )
        review_rows = [
            {"task_id": "t1", "claim_id": "c1", "evidence_ref": "ev_1", "role": "review", "label": "support"},
            {"task_id": "t1", "claim_id": "c2", "evidence_ref": "ev_1", "role": "review", "label": "partial"},
        ]
        primary_rows = [
            {"task_id": "t1", "claim_id": "c1", "evidence_ref": "ev_1", "role": "primary", "label": "support"},
            {"task_id": "t1", "claim_id": "c2", "evidence_ref": "ev_1", "role": "primary", "label": "support"},
        ]
        metrics = compute_semantic_metrics(primary_rows + review_rows)
        self.assertEqual(metrics["semantic_support_agreement"], 0.5)

    def test_annotations_reject_evidence_context_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            eval_dir = _make_eval_dir(Path(tmp), _six_plus_ten_plus_one_specs())
            path = eval_dir.parent / "context-annotations.jsonl"
            base_row = {
                "schema_version": "0.3.0",
                "eval_id": eval_dir.name,
                "task_id": "task_supported_0",
                "claim_id": "c1",
                "evidence_ref": "ev_1",
                "claim_status": "supported",
                "label": "support",
                "note": "narrow annotation",
                "labeler": "owner",
                "labeled_at": "2026-12-18",
                "role": "primary",
            }
            for extra in (
                "claim_text",
                "evidence_uri",
                "evidence_title",
                "evidence_excerpt",
                "excerpt_hint",
            ):
                row = dict(base_row)
                row[extra] = "context payload"
                path.write_text(
                    json.dumps(row, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                with self.assertRaises(AnnotationError):
                    load_annotations([path], eval_dir)
            path.write_text(
                json.dumps(base_row, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            rows = load_annotations([path], eval_dir)
            self.assertEqual(rows[0]["note"], "narrow annotation")

    def test_report_with_annotations_rewrites_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            eval_dir = _make_eval_dir(Path(tmp), _six_plus_ten_plus_one_specs())
            annotations = self._annotations_for(
                eval_dir,
                [
                    {"task_id": "task_supported_0", "label": "support"},
                    {"task_id": "task_refuted_0", "label": "support", "claim_status": "conflicting"},
                ],
            )
            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = cli_main(
                    [
                        "eval",
                        "report",
                        str(eval_dir),
                        "--annotations",
                        str(annotations),
                    ]
                )
            self.assertEqual(code, 0, stderr.getvalue())
            metrics = json.loads((eval_dir / "metrics.json").read_text())
            report_json = json.loads((eval_dir / "report.json").read_text())
            report_md = (eval_dir / "report.md").read_text()
            self.assertEqual(metrics["semantic_support_status"], "measured")
            self.assertEqual(metrics["semantic_support_rate"], 1.0)
            self.assertEqual(report_json["semantic_support_rate"], 1.0)
            self.assertIn("人工抽检", report_md)
            self.assertIn("100.0%", report_md)
            self.assertTrue(metrics["annotations_file"])

    def test_report_notes_and_conclusion_semantic_measured_vs_not_measured(self):
        with tempfile.TemporaryDirectory() as tmp:
            eval_dir = _make_eval_dir(Path(tmp), _six_plus_ten_plus_one_specs())
            with contextlib.redirect_stdout(
                io.StringIO()
            ), contextlib.redirect_stderr(io.StringIO()):
                code = cli_main(["eval", "report", str(eval_dir)])
            self.assertEqual(code, 0)
            report_json = json.loads((eval_dir / "report.json").read_text())
            report_md = (eval_dir / "report.md").read_text()
            self.assertEqual(report_json["semantic_support_status"], "not_measured")
            self.assertEqual(
                report_json["notes"]["semantic_support_rate"],
                "未测（需人工抽检）",
            )
            self.assertIn("semantic_support_rate 未测（需人工抽检）", report_md)

            annotations = self._annotations_for(
                eval_dir,
                [
                    {"task_id": "task_supported_0", "label": "support"},
                    {"task_id": "task_supported_1", "label": "partial"},
                ],
            )
            with contextlib.redirect_stdout(
                io.StringIO()
            ), contextlib.redirect_stderr(io.StringIO()):
                code = cli_main(
                    [
                        "eval",
                        "report",
                        str(eval_dir),
                        "--annotations",
                        str(annotations),
                    ]
                )
            self.assertEqual(code, 0)
            metrics = json.loads((eval_dir / "metrics.json").read_text())
            report_json = json.loads((eval_dir / "report.json").read_text())
            report_md = (eval_dir / "report.md").read_text()
            summary = build_eval_summary(eval_dir)
            self.assertEqual(metrics["semantic_support_status"], "measured")
            self.assertEqual(metrics["semantic_support_rate"], 0.5)
            note = report_json["notes"]["semantic_support_rate"]
            self.assertNotIn("未测", note)
            self.assertEqual(
                note,
                "人工抽检：support/引用对（1/2，目标 ≥70%）；未达 ≥70% 目标",
            )
            self.assertIn("| semantic_support_rate | 50.0% | ≥ 70%；未达目标 |", report_md)
            self.assertIn(
                "semantic_support_rate=50.0%（严格口径 support/引用对；目标 ≥70%；未达 ≥70% 目标）",
                report_md,
            )
            self.assertIn(
                "semantic_support_rate=50.0%（2 引用对）未达 ≥70% 目标，不能宣称语义支持达标。",
                report_md,
            )
            self.assertNotIn("未测（需人工抽检）", report_md)
            self.assertEqual(summary["metrics"]["semantic_support_status"], "measured")
            self.assertEqual(summary["metrics"]["semantic_support_rate"], 0.5)
            self.assertTrue(
                any(
                    note in summary_note and "未达 ≥70% 目标" in summary_note
                    for summary_note in summary["notes"]
                ),
                summary["notes"],
            )

        with tempfile.TemporaryDirectory() as tmp:
            eval_dir = _make_eval_dir(
                Path(tmp),
                [
                    {
                        "task_id": "task_supported_0",
                        "status": "ok",
                        "verdict": "supported",
                        "claims": [
                            _claim("c1", "supported", refs=["ev_1"])
                        ],
                    }
                ],
            )
            annotations = self._annotations_for(
                eval_dir,
                [{"task_id": "task_supported_0", "label": "support"}],
            )
            with contextlib.redirect_stdout(
                io.StringIO()
            ), contextlib.redirect_stderr(io.StringIO()):
                code = cli_main(
                    [
                        "eval",
                        "report",
                        str(eval_dir),
                        "--annotations",
                        str(annotations),
                    ]
                )
            self.assertEqual(code, 0)
            report_json = json.loads((eval_dir / "report.json").read_text())
            report_md = (eval_dir / "report.md").read_text()
            self.assertIn(
                "达到 ≥70% 目标", report_json["notes"]["semantic_support_rate"]
            )
            self.assertIn(
                "semantic_support_rate=100.0%（1 引用对）达到 ≥70% 目标。",
                report_md,
            )
            self.assertNotIn("未达 ≥70% 目标", report_md)

    def test_summary_schema_and_redaction(self):
        with tempfile.TemporaryDirectory() as tmp:
            eval_dir = _make_eval_dir(
                Path(tmp),
                [
                    {
                        "task_id": "task_supported_0",
                        "status": "ok",
                        "verdict": "supported",
                        "claims": [
                            _claim(
                                "c1",
                                "supported",
                                text="正常主张",
                                refs=["ev_1"],
                            )
                        ],
                    },
                    {
                        "task_id": "task_partial_0",
                        "status": "partial",
                        "verdict": "insufficient",
                        "claims": [
                            _claim(
                                "c1",
                                "unsupported",
                                gap_category="evidence_insufficient",
                            )
                        ],
                    },
                ],
                data_source="mock",
            )
            summary_path = eval_dir.parent / "summary.json"
            metrics_path = eval_dir / "metrics.json"
            stored_metrics = json.loads(metrics_path.read_text())
            stored_metrics["retention"] = {
                "raw_retention_days": 14,
                "disabled": False,
                "candidate_files": 2,
                "auto_purged_files": 1,
                "auto_purged_bytes": 128,
                "warnings": ["root missing /Users/secret/path"],
            }
            metrics_path.write_text(
                json.dumps(stored_metrics, ensure_ascii=False, indent=2)
                + "\n",
                encoding="utf-8",
            )
            target = write_eval_summary(eval_dir, out=summary_path)
            summary = json.loads(target.read_text())
            Validator(
                json.loads(
                    (ROOT / "schemas/eval-summary.schema.json").read_text()
                )
            ).validate(summary)
            text = target.read_text()
            self.assertNotIn("/Users/", text)
            self.assertNotIn("tvly-", text)
            self.assertNotIn("TAVILY_API_KEY", text)
            self.assertNotIn("excerpt", text)
            self.assertEqual(summary["decision_rule_version"], "0.3.0")
            self.assertEqual(summary["tasks"], 2)
            self.assertIn("verdict_distribution", summary["metrics"])
            self.assertIn("split_metrics", summary["metrics"])
            self.assertEqual(
                len(summary["task_summaries"]), 2
            )
            self.assertEqual(
                summary["metrics"]["causal_wording_violation_count"], 0
            )
            retention = summary["metrics"]["retention"]
            self.assertEqual(retention["raw_retention_days"], 14)
            self.assertEqual(retention["candidate_files"], 2)
            self.assertEqual(retention["auto_purged_files"], 1)
            self.assertEqual(retention["auto_purged_bytes"], 128)
            self.assertEqual(
                retention["warnings"], ["root missing [LOCAL_PATH]"]
            )

    def test_legacy_records_report_marks_legacy_semantics(self):
        records = [
            {
                "task_id": "task_old",
                "split": "dev",
                "status": "ok",
                "conclusion_status": "ok",
                "expected_intent_type": "verify",
                "intent_type": "verify",
                "routing_hit": True,
                "citation_coverage": 1.0,
                "elapsed_s": 1.0,
                "replay_material": False,
            }
        ]
        metrics = compute_metrics(
            records,
            meta={
                "data_source": "real",
                "model": {"name": "fake-model"},
                "retrieval": {"provider": "tavily", "kind": "cloud"},
            },
        )
        self.assertEqual(metrics["decision_rule_version"], "legacy")
        self.assertEqual(metrics["verdict_distribution"]["unknown"], 1)
        self.assertEqual(metrics["decision_sufficiency_rate_ok_only"], 1.0)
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
            self.assertIn("decision_rule_version=legacy", report)
            self.assertIn("旧产物未记录", report)
            self.assertIn("决策语义版本：legacy", report)

    def test_cli_sample_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            eval_dir = _make_eval_dir(Path(tmp), _six_plus_ten_plus_one_specs())
            sheet = eval_dir / "annotations" / "sheet.jsonl"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = cli_main(
                    [
                        "eval",
                        "sample",
                        str(eval_dir),
                        "--n",
                        "10",
                        "--seed",
                        "42",
                        "--out",
                        str(sheet),
                        "--json",
                    ]
                )
            self.assertEqual(code, 0)
            manifest = json.loads(stdout.getvalue())
            self.assertEqual(manifest["selected_count"], 10)
            self.assertTrue(sheet.exists())
            summary_out = eval_dir.parent / "summary.json"
            with contextlib.redirect_stdout(io.StringIO()):
                code = cli_main(
                    [
                        "eval",
                        "summary",
                        str(eval_dir),
                        "--out",
                        str(summary_out),
                    ]
                )
            self.assertEqual(code, 0)
            self.assertTrue(summary_out.exists())
            self.assertIn("semantic_support_status", summary_out.read_text())


if __name__ == "__main__":
    unittest.main()
