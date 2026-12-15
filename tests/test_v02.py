import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from test_pipeline import EmptyProvider, FakeLLM

from intentcompiler.cache import CachedProvider, ProviderCache
from intentcompiler.canonical import canonical_hash, file_hash, text_hash
from intentcompiler.config import ROOT, Config
from intentcompiler.eval import (
    classify_failures,
    compute_metrics,
    load_tasks,
    render_report,
    run_tasks,
)
from intentcompiler.manifest import read_manifest
from intentcompiler.pipeline.verify import RunOptions, VerifyPipeline
from intentcompiler.providers import MockProvider, ProviderError
from intentcompiler.replay import (
    ReplayError,
    RunBundle,
    diff_runs,
    load_run,
    replay_full,
    replay_offline,
    replay_verify,
)
from intentcompiler.routing import load_methods


def run_pipeline(tmp: str, provider=None):
    config = Config(model="fake-model", runs_dir=Path(tmp) / "runs")
    pipeline = VerifyPipeline(
        FakeLLM(),
        provider or MockProvider(ROOT / "fixtures/mock"),
        config=config,
        methods=load_methods(),
    )
    result = pipeline.run(
        "核实睡眠不足是否会显著增加阿尔茨海默病风险",
        RunOptions(max_cloud_calls=6, max_sources=4),
    )
    return result


class CanonicalTest(unittest.TestCase):
    def test_canonical_hash_ignores_key_order(self):
        self.assertEqual(
            canonical_hash({"b": 1, "a": [2, 3]}),
            canonical_hash({"a": [2, 3], "b": 1}),
        )

    def test_file_hash_matches_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.txt"
            path.write_text("hello", encoding="utf-8")
            self.assertEqual(file_hash(path), text_hash("hello"))


class CacheTest(unittest.TestCase):
    def test_record_then_replay_without_live_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = ProviderCache(Path(tmp) / "cache", mode="record")
            provider = CachedProvider(MockProvider(ROOT / "fixtures/mock"), cache)
            first = provider.search("sleep deprivation Alzheimer risk")
            self.assertTrue(first)

            replay = CachedProvider(
                MockProvider(ROOT / "fixtures/mock"),
                ProviderCache(Path(tmp) / "cache", mode="replay"),
            )
            second = replay.search("sleep deprivation Alzheimer risk")
            self.assertEqual([item.url for item in first], [item.url for item in second])

    def test_replay_miss_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = ProviderCache(Path(tmp) / "cache", mode="replay")
            provider = CachedProvider(MockProvider(ROOT / "fixtures/mock"), cache)
            with self.assertRaises(ProviderError):
                provider.search("never recorded query")

    def test_key_depends_on_provider_identity(self):
        cache = ProviderCache(ROOT / "runs", mode="record")

        class A:
            name = "alpha"
            kind = "mock"

        class B:
            name = "beta"
            kind = "mock"

        self.assertNotEqual(
            cache.key("web.search", {"q": "x"}, A()),
            cache.key("web.search", {"q": "x"}, B()),
        )


class RunArtifactTest(unittest.TestCase):
    def test_run_writes_manifest_models_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_pipeline(tmp)
            manifest = read_manifest(result.run_dir)
            self.assertEqual(manifest["schema_version"], "0.2.0")
            self.assertEqual(manifest["status"], "partial")
            self.assertTrue((result.run_dir / "model_outputs/03_verify.json").exists())
            self.assertTrue((result.run_dir / "cache/search").exists())
            self.assertGreaterEqual(manifest["cache"]["search_entries"], 1)
            self.assertTrue(manifest["replay"]["offline_capable"])

    def test_load_run_without_manifest_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ReplayError):
                load_run(Path(tmp))

    def test_manifest_records_budget_and_audit_run_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_pipeline(tmp)
            manifest = read_manifest(result.run_dir)
            self.assertEqual(manifest["budget"]["max_sources"], 4)
            self.assertEqual(
                result.conclusion["audit"]["run_id"], result.run_dir.name
            )
            self.assertEqual(
                manifest["replay"]["semantic_version"], "0.2.0"
            )

    def test_no_manifest_flag_skips_run_json(self):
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
                RunOptions(
                    max_cloud_calls=6, max_sources=4, write_manifest=False
                ),
            )
            self.assertFalse((result.run_dir / "run.json").exists())
            with self.assertRaises(ReplayError):
                load_run(result.run_dir)


class ConclusionCalibrationTest(unittest.TestCase):
    def test_all_unsupported_caps_overall_confidence(self):
        from intentcompiler.conclusion import assemble_conclusion

        intent = {"intent_id": "int_test", "raw_intent": "x"}
        evidence = [{"evidence_id": "ev_1", "trust": "high", "ttl_s": 3600}]
        pack = {"evidence_pack_id": "ep_test", "coverage": {"missing": []}}
        draft = {
            "conclusion": "证据不足。",
            "claims": [
                {
                    "text": "x",
                    "status": "unsupported",
                    "confidence": 0.1,
                    "evidence_refs": [],
                    "gap_reason": "无相关证据",
                }
            ],
            "overall_confidence": 0.8,
            "confidence_basis": "测试",
            "gaps": [],
        }
        conclusion = assemble_conclusion(
            intent,
            draft,
            evidence,
            pack,
            model_name="fake-model",
            redactions_applied=False,
            method_cards=[],
            run_id="run_test",
        )
        self.assertEqual(conclusion["confidence"]["overall"], 0.3)


class OllamaFallbackTest(unittest.TestCase):
    def test_truncated_schema_output_retries_in_json_mode(self):
        from intentcompiler.llm import OllamaClient

        client = OllamaClient("http://127.0.0.1:11434", "fake-model")
        payloads = []

        def fake_post(payload):
            payloads.append(payload)
            if len(payloads) == 1:
                return {
                    "message": {"content": '{"a": 1'},
                    "done_reason": "length",
                    "prompt_eval_count": 10,
                    "eval_count": 2048,
                }
            return {
                "message": {"content": '{"a": 1}'},
                "done_reason": "stop",
                "prompt_eval_count": 10,
                "eval_count": 8,
            }

        schema = {
            "type": "object",
            "properties": {"a": {"type": "integer"}},
            "required": ["a"],
        }
        with mock.patch.object(client, "_post", side_effect=fake_post):
            result = client.json_call(
                system="s", user="u", schema=schema, call_name="test"
            )
        self.assertEqual(result, {"a": 1})
        self.assertEqual(payloads[0]["format"], schema)
        self.assertEqual(payloads[1]["format"], "json")
        self.assertEqual(client.last_meta["format"], "json")

    def test_repair_prompt_includes_schema_required_fields(self):
        from intentcompiler.llm import OllamaClient

        client = OllamaClient("http://127.0.0.1:11434", "fake-model")
        payloads = []

        def fake_post(payload):
            payloads.append(payload)
            content = '{"a": 1}' if len(payloads) == 1 else '{"a": 1, "b": 2}'
            return {
                "message": {"content": content},
                "done_reason": "stop",
                "prompt_eval_count": 10,
                "eval_count": 8,
            }

        def validate(obj):
            if "b" not in obj:
                raise ValueError("missing required property 'b'")

        schema = {
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
        }
        with mock.patch.object(client, "_post", side_effect=fake_post):
            result = client.json_call(
                system="s", user="u", schema=schema, validate=validate
            )
        self.assertEqual(result, {"a": 1, "b": 2})
        repair = payloads[1]["messages"][-1]["content"]
        self.assertIn('"required"', repair)
        self.assertIn('"b"', repair)


class ReplayTest(unittest.TestCase):
    def test_offline_replay_has_no_material_diff(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_pipeline(tmp)
            bundle = load_run(result.run_dir)
            replayed = replay_offline(bundle)
            self.assertFalse(replayed["degraded"])
            target = load_run(Path(replayed["run_dir"]))
            diff = diff_runs(bundle, target)
            self.assertFalse(diff["material"])
            self.assertFalse(diff["summary"]["status_changed"])

    def test_offline_degrades_without_verify_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_pipeline(tmp)
            for path in (result.run_dir / "model_outputs").glob("03_verify.json"):
                path.unlink()
            bundle = load_run(result.run_dir, check_hashes=False)
            replayed = replay_offline(bundle)
            self.assertTrue(replayed["degraded"])

    def test_verify_and_full_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_pipeline(tmp)
            bundle = load_run(result.run_dir)
            verify = replay_verify(bundle, FakeLLM())
            self.assertEqual(verify["conclusion"]["status"], "partial")
            self.assertEqual(verify["manifest"]["replay"]["replay_mode"], "verify")

            full = replay_full(
                bundle, FakeLLM(), MockProvider(ROOT / "fixtures/mock")
            )
            self.assertEqual(full["conclusion"]["status"], "partial")
            self.assertTrue(full["manifest"]["replay"]["offline_capable"])

    def test_replay_refuses_to_overwrite_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_pipeline(tmp)
            bundle = load_run(result.run_dir)
            with self.assertRaises(ReplayError):
                replay_offline(bundle, out=result.run_dir)
            self.assertTrue((result.run_dir / "conclusion.json").exists())
            with self.assertRaises(ReplayError):
                replay_offline(bundle, out=result.run_dir.parent)

    def test_blocked_run_replays_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_pipeline(tmp, EmptyProvider(ROOT / "fixtures/mock"))
            bundle = load_run(result.run_dir)
            replayed = replay_offline(bundle)
            self.assertTrue(replayed["degraded"])
            self.assertEqual(replayed["conclusion"]["status"], "blocked")

    def test_full_replay_cache_miss_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_pipeline(tmp)
            for path in (result.run_dir / "cache/search").glob("*.json"):
                path.unlink()
            bundle = load_run(result.run_dir)
            with self.assertRaises(ProviderError):
                replay_full(bundle, FakeLLM(), MockProvider(ROOT / "fixtures/mock"))


class DiffTest(unittest.TestCase):
    def _bundle(self, status: str, confidence: float, created_at: str) -> RunBundle:
        return RunBundle(
            run_dir=Path("."),
            manifest={"run_id": "run_test", "replay": {"replay_mode": "offline"}},
            intent={"intent_id": "int_1", "normalized_goal": "g", "raw_intent": "g"},
            evidence={"items": []},
            conclusion={
                "schema_version": "0.1.0",
                "conclusion_id": "con_1",
                "intent_id": "int_1",
                "created_at": created_at,
                "status": status,
                "conclusion": "c",
                "claims": [
                    {
                        "claim_id": "c1",
                        "text": "claim text",
                        "status": "supported",
                        "confidence": confidence,
                        "evidence_refs": [],
                    }
                ],
                "confidence": {"overall": confidence, "basis": "b", "calibration": "weak"},
                "freshness": {"as_of": created_at, "ttl_s": 1, "stale": False, "note": "n"},
                "gaps": [],
                "options": [
                    {
                        "label": "l",
                        "description": "d",
                        "action": "a",
                        "risk": "low",
                        "requires_approval": False,
                    }
                ],
                "appeal": {"channel": "c", "instructions": "i", "deadline_days": 30},
                "audit": {
                    "trace_id": "trc_1",
                    "evidence_pack_id": "evp_1",
                    "method_cards": [],
                    "models": [{"role": "planner", "name": "m"}],
                    "redactions_applied": False,
                    "replayable": True,
                },
                "value_judgment_deferred": True,
            },
            model_outputs=[],
        )

    def test_status_change_is_material(self):
        base = self._bundle("ok", 0.9, "2026-01-01T00:00:00Z")
        target = self._bundle("partial", 0.9, "2026-01-02T00:00:00Z")
        diff = diff_runs(base, target)
        self.assertTrue(diff["material"])
        self.assertTrue(diff["summary"]["status_changed"])

    def test_timestamps_are_ignored(self):
        base = self._bundle("ok", 0.9, "2026-01-01T00:00:00Z")
        target = self._bundle("ok", 0.9, "2026-02-01T00:00:00Z")
        diff = diff_runs(base, target)
        self.assertFalse(diff["material"])
        self.assertEqual(diff["changes"], [])


class EvalMetricsTest(unittest.TestCase):
    def test_metrics_on_fixed_records(self):
        records = [
            {
                "status": "ok",
                "intent_type": "verify",
                "expected_intent_type": "verify",
                "routing_hit": True,
                "citation_coverage": 1.0,
                "decision_score": 3,
                "cost_usd": 0.01,
                "elapsed_s": 2.0,
                "low_trust_downgrade": False,
                "replay_material": False,
            },
            {
                "status": "error",
                "intent_type": None,
                "expected_intent_type": "verify",
                "routing_hit": False,
                "citation_coverage": 0.0,
                "decision_score": 0,
                "cost_usd": 0.0,
                "elapsed_s": 0.0,
                "low_trust_downgrade": False,
                "replay_material": None,
            },
        ]
        metrics = compute_metrics(records)
        self.assertEqual(metrics["tasks"], 2)
        self.assertEqual(metrics["errors"], 1)
        self.assertEqual(metrics["intent_type_accuracy"], 1.0)
        self.assertEqual(metrics["offline_replay_pass_rate"], 1.0)

    def test_metrics_on_empty_records(self):
        metrics = compute_metrics([])
        self.assertEqual(metrics["tasks"], 0)
        self.assertEqual(metrics["offline_replay_pass_rate"], 0.0)


class EvalFailureClassTest(unittest.TestCase):
    def _record(self, **overrides):
        record = {
            "status": "partial",
            "intent_type": "verify",
            "expected_intent_type": "verify",
            "routing_hit": True,
            "conclusion_status": "partial",
            "citation_coverage": 1.0,
            "low_trust_downgrade": False,
            "replay_material": False,
            "verify_status_match_rate": None,
            "verify_confidence_delta": None,
        }
        record.update(overrides)
        return record

    def test_error_short_circuits(self):
        self.assertEqual(
            classify_failures(self._record(status="error")), ["error"]
        )

    def test_composite_failures(self):
        kinds = classify_failures(
            self._record(
                intent_type="monitor",
                routing_hit=False,
                conclusion_status="blocked",
                citation_coverage=0.5,
                low_trust_downgrade=True,
                replay_material=True,
                verify_status_match_rate=0.5,
                verify_confidence_delta=0.2,
            )
        )
        self.assertEqual(
            kinds,
            [
                "intent_type_mismatch",
                "routing_miss",
                "blocked",
                "citation_gap",
                "low_trust_downgrade",
                "offline_replay_diff",
                "verify_status_changed",
                "verify_confidence_drift",
            ],
        )

    def test_clarification_is_not_routing_or_citation_failure(self):
        kinds = classify_failures(
            self._record(
                status="needs_clarification",
                routing_hit=False,
                conclusion_status=None,
                citation_coverage=0.0,
            )
        )
        self.assertEqual(kinds, ["clarification_blocked"])

    def test_blocked_reasons_are_split(self):
        kinds = classify_failures(
            self._record(
                conclusion_status="blocked",
                gaps=["未检索到结果", "来源不可用：https://example.com"],
            )
        )
        self.assertIn("blocked", kinds)
        self.assertIn("retrieval_empty", kinds)
        self.assertIn("fetch_failed", kinds)

    def test_clean_partial_has_no_extra_failures(self):
        self.assertEqual(classify_failures(self._record()), ["partial"])


class EvalRunTest(unittest.TestCase):
    def _task(self):
        return {
            "task_id": "task_001",
            "split": "dev",
            "raw_intent": "核实睡眠不足是否会显著增加阿尔茨海默病风险",
            "expected_intent_type": "verify",
            "expected_methods_top3": ["m_claim_verify"],
            "labeler": "tester",
            "labeled_at": "2026-12-14",
        }

    def test_verify_replay_metrics_and_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tasks_file = tmp_path / "tasks.jsonl"
            tasks_file.write_text(
                json.dumps(self._task(), ensure_ascii=False) + "\n", "utf-8"
            )
            config = Config(model="fake-model", runs_dir=tmp_path / "runs")
            summary = run_tasks(
                load_tasks(tasks_file),
                llm=FakeLLM(),
                provider=MockProvider(ROOT / "fixtures/mock"),
                config=config,
                options=RunOptions(max_cloud_calls=6, max_sources=4),
                runs_dir=tmp_path / "eval",
                replay_mode="verify",
            )
            metrics = summary["metrics"]
            self.assertEqual(metrics["verify_replay_runs"], 1)
            self.assertEqual(metrics["verify_status_match_rate"], 1.0)
            self.assertEqual(metrics["verify_confidence_delta_mean"], 0.0)
            run_dir = Path(summary["records"][0]["run_dir"])
            outputs = sorted((run_dir / "replay_verify/model_outputs").glob("*.json"))
            self.assertEqual([path.name for path in outputs], ["01_verify.json"])
            manifest = read_manifest(run_dir / "replay_verify")
            self.assertTrue(manifest["replay"]["offline_capable"])
            report = render_report(tmp_path / "eval")
            self.assertIn("verify 状态一致率", report)
            self.assertIn("失败分类", report)

    def test_batch_run_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            task = {
                "task_id": "task_001",
                "split": "dev",
                "raw_intent": "核实睡眠不足是否会显著增加阿尔茨海默病风险",
                "expected_intent_type": "verify",
                "expected_methods_top3": ["m_claim_verify"],
                "labeler": "tester",
                "labeled_at": "2026-12-14",
            }
            tasks_file = tmp_path / "tasks.jsonl"
            tasks_file.write_text(json.dumps(task, ensure_ascii=False) + "\n", "utf-8")
            tasks = load_tasks(tasks_file)
            config = Config(model="fake-model", runs_dir=tmp_path / "runs")
            summary = run_tasks(
                tasks,
                llm=FakeLLM(),
                provider=MockProvider(ROOT / "fixtures/mock"),
                config=config,
                options=RunOptions(max_cloud_calls=6, max_sources=4),
                runs_dir=tmp_path / "eval",
            )
            self.assertEqual(summary["completed"], 1)
            self.assertTrue((tmp_path / "eval" / "metrics.json").exists())
            self.assertTrue((tmp_path / "eval" / "results.jsonl").exists())
            report = render_report(tmp_path / "eval")
            self.assertIn("# Eval Report", report)
            self.assertIn("离线回放通过率", report)

    def test_eval_run_cli_accepts_provider_flag(self):
        from intentcompiler import cli

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            task = {
                "task_id": "task_001",
                "split": "dev",
                "raw_intent": "核实睡眠不足是否会显著增加阿尔茨海默病风险",
                "expected_intent_type": "verify",
                "expected_methods_top3": ["m_claim_verify"],
                "labeler": "tester",
                "labeled_at": "2026-12-14",
            }
            tasks_file = tmp_path / "tasks.jsonl"
            tasks_file.write_text(json.dumps(task, ensure_ascii=False) + "\n", "utf-8")
            eval_dir = tmp_path / "eval"
            eval_dir.mkdir()
            summary = {
                "runs_dir": eval_dir,
                "completed": 1,
                "total": 1,
                "errors": 0,
                "metrics": {},
            }
            with (
                mock.patch("intentcompiler.eval.run_tasks", return_value=summary),
                mock.patch("intentcompiler.cli._llm", return_value=FakeLLM()),
                mock.patch(
                    "intentcompiler.cli.make_provider",
                    return_value=MockProvider(ROOT / "fixtures/mock"),
                ),
            ):
                code = cli.main(
                    [
                        "eval",
                        "run",
                        str(tasks_file),
                        "--provider",
                        "mock",
                        "--runs-dir",
                        str(eval_dir),
                        "--yes",
                    ]
                )
            self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
