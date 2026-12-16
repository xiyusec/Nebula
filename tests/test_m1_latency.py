import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from test_pipeline import FakeLLM

from intentcompiler.config import ROOT, Config
from intentcompiler.llm import LLMError, OllamaClient
from intentcompiler.manifest import read_manifest
from intentcompiler.pipeline.verify import RunOptions, VerifyPipeline
from intentcompiler.providers import MockProvider, ProviderError, TavilyProvider
from intentcompiler.replay import load_run, replay_offline, replay_verify
from intentcompiler.routing import load_methods
from intentcompiler.schema import Validator


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class SlowProvider(MockProvider):
    def __init__(self, fixtures_dir, clock: FakeClock, advances):
        super().__init__(fixtures_dir)
        self.clock = clock
        self.advances = dict(advances)
        self.search_calls = 0
        self.extract_calls = 0

    def search(self, query, max_results=5):
        results = super().search(query, max_results=max_results)
        self.search_calls += 1
        self.clock.advance(self.advances.get("search", 0.0))
        return results

    def extract(self, urls, titles=None):
        pages = super().extract(urls, titles)
        self.extract_calls += 1
        self.clock.advance(self.advances.get("extract", 0.0))
        return pages


class LatencyBudgetTest(unittest.TestCase):
    def _run(self, tmp, provider, *, soft=90, max_latency=120):
        config = Config(
            model="fake-model", runs_dir=Path(tmp) / "runs", verify_num_predict=768
        )
        pipeline = VerifyPipeline(
            FakeLLM(), provider, config=config, methods=load_methods()
        )
        return pipeline.run(
            "核实睡眠不足是否会显著增加阿尔茨海默病风险",
            RunOptions(
                max_cloud_calls=6,
                max_sources=4,
                soft_latency_s=soft,
                max_latency_s=max_latency,
            ),
        )

    def test_soft_budget_stops_new_fetch_but_completes(self):
        clock = FakeClock()
        provider = SlowProvider(ROOT / "fixtures/mock", clock, {"extract": 95.0})
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch(
                "intentcompiler.pipeline.verify.time.monotonic",
                side_effect=clock,
            ):
                result = self._run(tmp, provider, soft=90, max_latency=120)
            self.assertEqual(provider.extract_calls, 1)
            self.assertIn(result.status, {"ok", "partial"})
            self.assertIsNotNone(result.conclusion)
            Validator(
                json.loads(
                    (ROOT / "schemas/conclusion-card.schema.json").read_text()
                )
            ).validate(result.conclusion)
            traces = [
                json.loads(line)
                for line in (result.run_dir / "trace.jsonl").read_text().splitlines()
            ]
            self.assertTrue(
                any(
                    event["event"] == "latency_soft_budget_stop"
                    for event in traces
                )
            )
            self.assertTrue(
                any(p.name.endswith("_verify.json") for p in (result.run_dir / "model_outputs").glob("*.json"))
            )

    def test_hard_budget_returns_degraded_conclusion_not_error(self):
        clock = FakeClock()
        provider = SlowProvider(
            ROOT / "fixtures/mock",
            clock,
            {"search": 25.0, "extract": 55.0},
        )
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch(
                "intentcompiler.pipeline.verify.time.monotonic",
                side_effect=clock,
            ):
                result = self._run(tmp, provider, soft=90, max_latency=120)
            self.assertEqual(result.status, "partial")
            conclusion = result.conclusion
            self.assertTrue(conclusion["audit"]["degraded"])
            self.assertEqual(
                conclusion["audit"]["degradation_reason"], "latency_budget"
            )
            self.assertFalse(conclusion["decision"]["sufficient"])
            self.assertEqual(conclusion["decision"]["verdict"], "insufficient")
            self.assertEqual(
                conclusion["partial_categories"], ["evidence_insufficient"]
            )
            self.assertTrue(
                any("超出延迟预算（120 秒）" in gap for gap in conclusion["gaps"])
            )
            Validator(
                json.loads(
                    (ROOT / "schemas/conclusion-card.schema.json").read_text()
                )
            ).validate(conclusion)
            manifest = read_manifest(result.run_dir)
            self.assertEqual(manifest["status"], "partial")
            self.assertEqual(manifest["budget"]["soft_latency_s"], 90)
            self.assertEqual(manifest["budget"]["max_latency_s"], 120)

    def test_hard_budget_empty_evidence_blocked_degraded(self):
        clock = FakeClock()
        provider = SlowProvider(
            ROOT / "fixtures/mock",
            clock,
            {"search": 130.0},
        )
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch(
                "intentcompiler.pipeline.verify.time.monotonic",
                side_effect=clock,
            ):
                result = self._run(tmp, provider, soft=90, max_latency=120)
            self.assertEqual(result.status, "blocked")
            conclusion = result.conclusion
            self.assertTrue(conclusion["audit"]["degraded"])
            self.assertEqual(
                conclusion["audit"]["degradation_reason"], "latency_budget"
            )
            self.assertFalse(conclusion["decision"]["sufficient"])
            self.assertEqual(conclusion["decision"]["verdict"], "blocked")
            self.assertTrue(
                any("超出延迟预算（120 秒）" in gap for gap in conclusion["gaps"])
            )

    def test_verify_uses_768_tokens_others_2048(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self._run(
                tmp,
                MockProvider(ROOT / "fixtures/mock"),
                soft=90,
                max_latency=120,
            )
            config = Config(model="fake-model", verify_num_predict=768)
            outputs = [
                json.loads(path.read_text(encoding="utf-8"))
                for path in sorted(
                    (result.run_dir / "model_outputs").glob("*.json")
                )
            ]
            by_call = {item["call"]: item for item in outputs}
            self.assertEqual(by_call["verify"]["request"]["num_predict"], 768)
            self.assertEqual(by_call["intent"]["request"]["num_predict"], 2048)
            self.assertEqual(by_call["queries"]["request"]["num_predict"], 2048)
            self.assertEqual(config.verify_num_predict, 768)

    def test_model_output_records_effective_num_predict(self):
        client = OllamaClient("http://127.0.0.1:1", "fake-model", num_predict=2048)
        captured = []

        def fake_post(payload):
            captured.append(payload)
            return {
                "message": {"content": json.dumps({"ok": True})},
                "prompt_eval_count": 1,
                "eval_count": 1,
            }

        with mock.patch.object(client, "_post", side_effect=fake_post):
            client.json_call(system="s", user="u", schema={"type": "object"}, max_tokens=768)
            client.json_call(system="s", user="u", schema={"type": "object"})
        self.assertEqual(captured[0]["options"]["num_predict"], 768)
        self.assertEqual(captured[1]["options"]["num_predict"], 2048)

    def test_replay_verify_prompt_date_stable(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self._run(
                tmp,
                MockProvider(ROOT / "fixtures/mock"),
                soft=90,
                max_latency=120,
            )
            bundle = load_run(result.run_dir)
            original_verify = next(
                json.loads(path.read_text(encoding="utf-8"))
                for path in sorted(
                    (result.run_dir / "model_outputs").glob("*.json")
                )
                if json.loads(path.read_text(encoding="utf-8"))["call"] == "verify"
            )
            replayed = replay_verify(bundle, FakeLLM())
            replay_verify_output = json.loads(
                (Path(replayed["run_dir"]) / "model_outputs/01_verify.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(
                replay_verify_output["prompt_hash"],
                original_verify["prompt_hash"],
            )
            self.assertEqual(
                replay_verify_output["request"]["num_predict"], 768
            )

    def test_manifest_budget_latency_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self._run(
                tmp,
                MockProvider(ROOT / "fixtures/mock"),
                soft=90,
                max_latency=120,
            )
            manifest = read_manifest(result.run_dir)
            self.assertEqual(manifest["decision_rule_version"], "0.3.0")
            self.assertEqual(manifest["budget"]["soft_latency_s"], 90)
            self.assertEqual(manifest["budget"]["max_latency_s"], 120)
            Validator(
                json.loads(
                    (ROOT / "schemas/run-manifest.schema.json").read_text()
                )
            ).validate(manifest)

    def test_provider_and_llm_timeouts_are_classified(self):
        provider = TavilyProvider("tvly-unit-test-fake")
        with mock.patch(
            "intentcompiler.providers.urllib.request.urlopen",
            side_effect=TimeoutError("read timed out"),
        ):
            with self.assertRaises(ProviderError):
                provider.search("q")
            with self.assertRaises(ProviderError):
                provider._fetch_fallback("https://example.com/x")
        client = OllamaClient("http://127.0.0.1:1", "fake-model")
        with mock.patch(
            "intentcompiler.llm.urllib.request.urlopen",
            side_effect=TimeoutError("read timed out"),
        ):
            with self.assertRaises(LLMError):
                client._post({"model": "fake"})

    def test_legacy_degraded_replay_normalizes_old_conclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self._run(
                tmp,
                MockProvider(ROOT / "fixtures/mock"),
                soft=90,
                max_latency=120,
            )
            run_dir = result.run_dir
            for path in (run_dir / "model_outputs").glob("*_verify.json"):
                path.unlink()
            old_conclusion = json.loads(
                (run_dir / "conclusion.json").read_text(encoding="utf-8")
            )
            old_conclusion["status"] = "partial"
            old_conclusion.pop("partial_categories", None)
            old_conclusion.pop("decision", None)
            old_conclusion.pop("advisories", None)
            old_conclusion["claims"] = [
                {
                    "claim_id": "c1",
                    "text": "旧版证据不足主张",
                    "status": "unsupported",
                    "confidence": 0.1,
                    "evidence_refs": [],
                    "gap_reason": "旧版缺口说明",
                }
            ]
            old_conclusion["gaps"] = ["旧版缺口说明"]
            (run_dir / "conclusion.json").write_text(
                json.dumps(old_conclusion, ensure_ascii=False), encoding="utf-8"
            )
            bundle = load_run(run_dir, check_hashes=False)
            replayed = replay_offline(bundle)
            self.assertTrue(replayed["degraded"])
            conclusion = json.loads(
                (Path(replayed["run_dir"]) / "conclusion.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(conclusion["claims"][0]["gap_category"], "unknown")
            self.assertEqual(
                conclusion["partial_categories"], ["unknown"]
            )
            Validator(
                json.loads(
                    (ROOT / "schemas/conclusion-card.schema.json").read_text()
                )
            ).validate(conclusion)


if __name__ == "__main__":
    unittest.main()
