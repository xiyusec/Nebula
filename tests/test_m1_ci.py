import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from intentcompiler.config import ROOT


def _load_validate_module():
    path = ROOT / "scripts/validate.py"
    spec = importlib.util.spec_from_file_location(
        "nebula_validate_ci", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _valid_summary() -> dict:
    return {
        "schema_version": "0.3.0",
        "eval_id": "20261218T000000Z",
        "created_at": "2026-12-18T00:00:00Z",
        "decision_rule_version": "0.3.0",
        "data_source": "real",
        "model": {"name": "fake-model"},
        "retrieval": {"provider": "tavily", "kind": "cloud"},
        "code": {"git_commit": "abc123", "dirty": False},
        "tasks": 1,
        "completed": 1,
        "errors": 0,
        "metrics": {
            "decision_sufficiency_rate": 1.0,
            "decision_sufficiency_rate_ok_only": 1.0,
            "partial_rate": 0.0,
            "partial_breakdown": {},
            "verdict_distribution": {"supported": 1},
            "citation_coverage": 1.0,
            "semantic_support_rate": None,
            "semantic_support_status": "not_measured",
            "low_trust_downgrade_rate": 0.0,
            "p50_latency_s": 1.0,
            "p95_latency_s": 1.0,
            "degraded_rate": 0.0,
            "total_credits": 0.0,
            "avg_cost_usd": 0.0,
            "failure_counts": {},
            "split_metrics": {},
            "retention": {
                "raw_retention_days": 14,
                "disabled": False,
                "candidate_files": 0,
                "auto_purged_files": 0,
                "auto_purged_bytes": 0,
                "warnings": [],
            },
        },
        "task_summaries": [],
        "annotations": None,
        "notes": [],
    }


class CIM1Test(unittest.TestCase):
    def test_ci_workflow_has_test_and_validate(self):
        workflow = (
            ROOT / ".github/workflows/ci.yml"
        ).read_text(encoding="utf-8")
        self.assertIn("pull_request", workflow)
        self.assertIn("push", workflow)
        self.assertIn("permissions:", workflow)
        self.assertIn("contents: read", workflow)
        self.assertIn("make test", workflow)
        self.assertIn("make validate", workflow)
        self.assertIn('python-version: "3.12"', workflow)
        self.assertIn("timeout-minutes: 10", workflow)
        self.assertNotIn("secrets.", workflow)
        self.assertNotIn("TAVILY_API_KEY", workflow)
        self.assertNotIn("tvly-", workflow)

    def test_validate_rejects_bad_summary_schema(self):
        module = _load_validate_module()
        schemas = {
            "eval-summary": json.loads(
                (ROOT / "schemas/eval-summary.schema.json").read_text()
            ),
            "semantic-annotation": json.loads(
                (ROOT / "schemas/semantic-annotation.schema.json").read_text()
            ),
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reports = root / "reports/eval-summaries"
            reports.mkdir(parents=True)
            module.CHECKS = 0
            module.ERRORS.clear()
            module._check_artifact_checks(root, schemas)
            self.assertEqual(module.ERRORS, [])

            good = reports / "good.json"
            good.write_text(
                json.dumps(_valid_summary(), ensure_ascii=False),
                encoding="utf-8",
            )
            module.CHECKS = 0
            module.ERRORS.clear()
            module._check_artifact_checks(root, schemas)
            self.assertEqual(module.ERRORS, [])

            bad = reports / "bad.json"
            bad_data = _valid_summary()
            del bad_data["metrics"]["verdict_distribution"]
            bad.write_text(
                json.dumps(bad_data, ensure_ascii=False), encoding="utf-8"
            )
            module.CHECKS = 0
            module.ERRORS.clear()
            module._check_artifact_checks(root, schemas)
            self.assertTrue(
                any("bad.json" in err for err in module.ERRORS),
                module.ERRORS,
            )
            bad.unlink()

    def test_validate_rejects_secret_like_summary(self):
        module = _load_validate_module()
        schemas = {
            "eval-summary": json.loads(
                (ROOT / "schemas/eval-summary.schema.json").read_text()
            ),
            "semantic-annotation": json.loads(
                (ROOT / "schemas/semantic-annotation.schema.json").read_text()
            ),
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reports = root / "reports/eval-summaries"
            reports.mkdir(parents=True)
            secret = _valid_summary()
            secret["notes"] = ["contains tvly-fake-secret-abc"]
            (reports / "secret.json").write_text(
                json.dumps(secret, ensure_ascii=False), encoding="utf-8"
            )
            module.CHECKS = 0
            module.ERRORS.clear()
            module._check_artifact_checks(root, schemas)
            self.assertTrue(
                any(
                    "secret.json" in err and "forbidden" in err
                    for err in module.ERRORS
                ),
                module.ERRORS,
            )

            other = _valid_summary()
            other["eval_id"] = "abs-path"
            other["notes"] = ["/Users/someone/secret"]
            # eval_id only needs minLength; notes are strings; forbidden path check
            (reports / "secret.json").write_text(
                json.dumps(other, ensure_ascii=False), encoding="utf-8"
            )
            module.CHECKS = 0
            module.ERRORS.clear()
            module._check_artifact_checks(root, schemas)
            self.assertTrue(
                any("forbidden" in err for err in module.ERRORS),
                module.ERRORS,
            )

    def test_validate_accepts_valid_annotation_file(self):
        module = _load_validate_module()
        schemas = {
            "eval-summary": json.loads(
                (ROOT / "schemas/eval-summary.schema.json").read_text()
            ),
            "semantic-annotation": json.loads(
                (ROOT / "schemas/semantic-annotation.schema.json").read_text()
            ),
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            annotations = root / "eval/annotations"
            annotations.mkdir(parents=True)
            row = {
                "schema_version": "0.3.0",
                "eval_id": "20261218T000000Z",
                "task_id": "task_001",
                "claim_id": "c1",
                "evidence_ref": "ev_1",
                "claim_status": "supported",
                "label": "support",
                "note": "ok",
                "labeler": "owner",
                "labeled_at": "2026-12-18",
                "role": "primary",
            }
            (annotations / "20261218T000000Z.jsonl").write_text(
                json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            module.CHECKS = 0
            module.ERRORS.clear()
            module._check_artifact_checks(root, schemas)
            self.assertEqual(module.ERRORS, [])
            row["label"] = "bad"
            (annotations / "20261218T000000Z.jsonl").write_text(
                json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            module.CHECKS = 0
            module.ERRORS.clear()
            module._check_artifact_checks(root, schemas)
            self.assertTrue(module.ERRORS)

    def test_validate_rejects_sensitive_annotation_content(self):
        module = _load_validate_module()
        schemas = {
            "eval-summary": json.loads(
                (ROOT / "schemas/eval-summary.schema.json").read_text()
            ),
            "semantic-annotation": json.loads(
                (ROOT / "schemas/semantic-annotation.schema.json").read_text()
            ),
        }
        base = {
            "schema_version": "0.3.0",
            "eval_id": "20261218T000000Z",
            "task_id": "task_001",
            "claim_id": "c1",
            "evidence_ref": "ev_1",
            "claim_status": "supported",
            "label": "support",
            "note": "ok",
            "labeler": "owner",
            "labeled_at": "2026-12-18",
            "role": "primary",
        }
        cases = [
            ({**base, "note": "see https://example.org/source"}, "URL"),
            ({**base, "note": "key tvly-fake-secret-abc"}, "secret"),
            ({**base, "note": "path /Users/someone/file.txt"}, "local absolute path"),
            ({**base, "claim_text": "主张全文"}, "context"),
            ({**base, "note": "see raw/ev_1.txt"}, "raw"),
            (
                {**base, "labeler": "x" * 1900, "note": "长" * 500},
                "too long",
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            annotations = root / "eval/annotations"
            annotations.mkdir(parents=True)
            path = annotations / "20261218T000000Z.jsonl"
            for row, marker in cases:
                path.write_text(
                    json.dumps(row, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                module.CHECKS = 0
                module.ERRORS.clear()
                module._check_artifact_checks(root, schemas)
                self.assertTrue(
                    any(marker.lower() in err.lower() for err in module.ERRORS),
                    (marker, module.ERRORS),
                )

    def test_validate_rejects_other_local_absolute_paths(self):
        module = _load_validate_module()
        schemas = {
            "eval-summary": json.loads(
                (ROOT / "schemas/eval-summary.schema.json").read_text()
            ),
            "semantic-annotation": json.loads(
                (ROOT / "schemas/semantic-annotation.schema.json").read_text()
            ),
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reports = root / "reports/eval-summaries"
            reports.mkdir(parents=True)
            for bad_path in ["/home/alice/file", "/tmp/cache/x", "/private/var/x", "C:\\\\Users\\\\alice"]:
                summary = _valid_summary()
                summary["notes"] = [f"see {bad_path}"]
                (reports / "summary.json").write_text(
                    json.dumps(summary, ensure_ascii=False), encoding="utf-8"
                )
                module.CHECKS = 0
                module.ERRORS.clear()
                module._check_artifact_checks(root, schemas)
                self.assertTrue(
                    any(
                        "local absolute path" in err
                        for err in module.ERRORS
                    ),
                    (bad_path, module.ERRORS),
                )
            annotations = root / "eval/annotations"
            annotations.mkdir(parents=True)
            row = {
                "schema_version": "0.3.0",
                "eval_id": "20261218T000000Z",
                "task_id": "task_001",
                "claim_id": "c1",
                "evidence_ref": "ev_1",
                "claim_status": "supported",
                "label": "support",
                "note": "path /private/var/x",
                "labeler": "owner",
                "labeled_at": "2026-12-18",
                "role": "primary",
            }
            (annotations / "20261218T000000Z.jsonl").write_text(
                json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            module.CHECKS = 0
            module.ERRORS.clear()
            module._check_artifact_checks(root, schemas)
            self.assertTrue(
                any("local absolute path" in err for err in module.ERRORS),
                module.ERRORS,
            )


if __name__ == "__main__":
    unittest.main()
