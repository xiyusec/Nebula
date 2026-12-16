import hashlib
import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from intentcompiler.config import ROOT
from intentcompiler.schema import Validator, load_jsonl


def _load_validate_module():
    path = ROOT / "scripts/validate.py"
    spec = importlib.util.spec_from_file_location("nebula_validate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class EvalTasksM1Test(unittest.TestCase):
    def setUp(self):
        self.strata = json.loads(
            (ROOT / "eval/tasks/strata.json").read_text(encoding="utf-8")
        )
        self.dev_tasks = [
            task for _ln, task in load_jsonl(ROOT / "eval/tasks/dev.jsonl")
        ]
        self.holdout_tasks = [
            task for _ln, task in load_jsonl(ROOT / "eval/tasks/holdout.jsonl")
        ]
        self.task_schema = json.loads(
            (ROOT / "schemas/eval-task.schema.json").read_text(encoding="utf-8")
        )
        self.strata_schema = json.loads(
            (ROOT / "schemas/eval-strata.schema.json").read_text(
                encoding="utf-8"
            )
        )

    def test_dev_sha256_guard(self):
        actual = hashlib.sha256(
            (ROOT / "eval/tasks/dev.jsonl").read_bytes()
        ).hexdigest()
        self.assertEqual(self.strata["dev_sha256"], actual)
        self.assertEqual(
            actual,
            "7569b0b985cd3a6bb6421d24400072f12eaa0ef9e684d3aba19c45a34ceb36bd",
        )
        self.assertEqual(len(self.dev_tasks), 20)
        Validator(self.strata_schema).validate(self.strata)

    def test_holdout_stratified_counts(self):
        self.assertEqual(len(self.holdout_tasks), 12)
        validator = Validator(self.task_schema)
        for task in self.holdout_tasks:
            validator.validate(task)
            self.assertEqual(task["split"], "holdout")
            self.assertIn("stratum", task)
            self.assertIn("topic_domain", task)
            self.assertEqual(task["labeler"], "xy")
            self.assertEqual(task["labeled_at"], "2026-12-16")
            self.assertIn("owner 已确认标签", task["notes"])
            for draft_word in ("待owner确认", "待 owner 确认", "草稿"):
                self.assertNotIn(draft_word, task["notes"])
        strata_counts = {}
        domain_counts = {}
        for task in self.holdout_tasks:
            strata_counts[task["stratum"]] = (
                strata_counts.get(task["stratum"], 0) + 1
            )
            domain_counts[task["topic_domain"]] = (
                domain_counts.get(task["topic_domain"], 0) + 1
            )
        self.assertEqual(
            strata_counts,
            {"supported": 3, "refuted": 3, "insufficient": 3, "mixed": 3},
        )
        self.assertEqual(len(domain_counts), 6)
        self.assertEqual(set(domain_counts.values()), {2})
        dev_intents = {task["raw_intent"] for task in self.dev_tasks}
        holdout_intents = {task["raw_intent"] for task in self.holdout_tasks}
        self.assertFalse(dev_intents & holdout_intents)
        all_ids = [task["task_id"] for task in self.dev_tasks + self.holdout_tasks]
        self.assertEqual(len(all_ids), len(set(all_ids)))

    def test_holdout_owner_confirmed_guardrail_mismatches(self):
        mismatches = {
            "task_h01_health_supported": ("supported", "refuted"),
            "task_h02_health_insufficient": ("insufficient", "mixed"),
            "task_h07_env_mixed": ("mixed", "refuted"),
            "task_h10_econ_mixed": ("mixed", "refuted"),
            "task_h12_daily_insufficient": ("insufficient", "refuted"),
        }
        tasks = {task["task_id"]: task for task in self.holdout_tasks}
        for task_id, (stratum, actual) in mismatches.items():
            task = tasks[task_id]
            self.assertEqual(task["stratum"], stratum, task_id)
            self.assertIn("非阻断 guardrail", task["notes"], task_id)
            self.assertIn(f"{stratum}→{actual}", task["notes"], task_id)
        for task_id, task in tasks.items():
            if task_id not in mismatches:
                self.assertNotIn("非阻断 guardrail", task["notes"], task_id)

    def test_strata_map_covers_all_tasks(self):
        all_tasks = {
            task["task_id"]: task
            for task in self.dev_tasks + self.holdout_tasks
        }
        self.assertEqual(set(self.strata["tasks"]), set(all_tasks))
        self.assertEqual(len(self.strata["tasks"]), 32)
        for task_id, entry in self.strata["tasks"].items():
            task = all_tasks[task_id]
            self.assertEqual(entry["split"], task["split"], task_id)
            if task["split"] == "holdout":
                self.assertEqual(entry["stratum"], task["stratum"], task_id)
                self.assertEqual(
                    entry["topic_domain"], task["topic_domain"], task_id
                )

    def _run_guards(self, root: Path):
        module = _load_validate_module()
        module.CHECKS = 0
        module.ERRORS.clear()
        schemas = {
            "eval-strata": json.loads(
                (root / "schemas/eval-strata.schema.json").read_text()
                if (root / "schemas/eval-strata.schema.json").exists()
                else (ROOT / "schemas/eval-strata.schema.json").read_text()
            )
        }
        module._check_task_guards(root, schemas)
        return list(module.ERRORS)

    def test_validate_detects_modified_dev(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(ROOT / "eval/tasks", root / "eval/tasks")
            self.assertEqual(self._run_guards(root), [])
            dev_path = root / "eval/tasks/dev.jsonl"
            dev_path.write_text(
                dev_path.read_text(encoding="utf-8") + "\n", encoding="utf-8"
            )
            errors = self._run_guards(root)
            self.assertTrue(any("sha256" in err for err in errors), errors)

    def test_validate_detects_modified_holdout_and_strata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(ROOT / "eval/tasks", root / "eval/tasks")
            holdout_path = root / "eval/tasks/holdout.jsonl"
            lines = holdout_path.read_text(encoding="utf-8").splitlines()
            tampered = json.loads(lines[0])
            tampered["stratum"] = "refuted"
            lines[0] = json.dumps(tampered, ensure_ascii=False)
            holdout_path.write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )
            errors = self._run_guards(root)
            self.assertTrue(any("holdout" in err for err in errors), errors)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(ROOT / "eval/tasks", root / "eval/tasks")
            strata_path = root / "eval/tasks/strata.json"
            strata = json.loads(strata_path.read_text(encoding="utf-8"))
            strata["tasks"].pop("task_001")
            strata_path.write_text(
                json.dumps(strata, ensure_ascii=False), encoding="utf-8"
            )
            errors = self._run_guards(root)
            self.assertTrue(any("strata" in err for err in errors), errors)


if __name__ == "__main__":
    unittest.main()
