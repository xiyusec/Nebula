import contextlib
import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from test_pipeline import FakeLLM

from intentcompiler.cli import main as cli_main
from intentcompiler.config import ROOT, Config
from intentcompiler.eval import run_tasks
from intentcompiler.pipeline.verify import RunOptions, VerifyPipeline
from intentcompiler.providers import MockProvider
from intentcompiler.replay import diff_runs, load_run, replay_offline
from intentcompiler.retention import auto_purge, cleanup_roots, purge
from intentcompiler.routing import load_methods


def _make_run(
    root: Path,
    name: str,
    *,
    raw_specs: list[tuple[str, float, int]] | None = None,
    cache_specs: list[tuple[str, str, float]] | None = None,
    now_base: float | None = None,
) -> Path:
    base_time = time.time() if now_base is None else now_base
    run = root / f"run_{name}"
    (run / "raw").mkdir(parents=True, exist_ok=True)
    for filename, age_days, size in raw_specs or []:
        path = run / "raw" / filename
        path.write_bytes(b"x" * size)
        mtime = base_time - age_days * 86400
        os.utime(path, (mtime, mtime))
    for kind, filename, age_days in cache_specs or []:
        folder = run / "cache" / kind
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / filename
        path.write_text("{}", encoding="utf-8")
        mtime = base_time - age_days * 86400
        os.utime(path, (mtime, mtime))
    for core in (
        "run.json",
        "intent.json",
        "evidence.json",
        "conclusion.json",
        "report.md",
        "trace.jsonl",
    ):
        (run / core).write_text("{}", encoding="utf-8")
    (run / "model_outputs").mkdir(exist_ok=True)
    (run / "model_outputs" / "01_intent.json").write_text("{}", encoding="utf-8")
    return run


class RetentionTest(unittest.TestCase):
    def test_cleanup_roots_isolate_external_runs_from_repo_evals(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            fake_repo = base / "repo"
            old_run = _make_run(
                fake_repo / "evals",
                "old",
                raw_specs=[("ev_1.txt", 20, 100)],
            )
            old_raw = old_run / "raw" / "ev_1.txt"
            external = base / "external_runs"
            external.mkdir()
            self.assertEqual(cleanup_roots([external], fake_repo), [external])
            auto_purge(cleanup_roots([external], fake_repo), 14)
            self.assertTrue(old_raw.exists())

            inside = fake_repo / "runs"
            inside.mkdir()
            roots = cleanup_roots([inside], fake_repo)
            self.assertIn(fake_repo / "evals", roots)
            auto_purge(roots, 14)
            self.assertFalse(old_raw.exists())

    def test_run_and_run_tasks_cleanup_roots_isolated_from_real_evals(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            retired = {"raw_retention_days": 14, "disabled": False, "candidate_files": 0, "auto_purged_files": 0, "auto_purged_bytes": 0, "warnings": []}
            captured = []
            def fake_auto(roots, days):
                captured.append(([Path(r) for r in roots], days))
                return retired

            runs_dir = tmp_path / "runs"
            config = Config(
                model="fake-model",
                runs_dir=runs_dir,
                raw_retention_days=14,
                verify_num_predict=768,
            )
            with mock.patch("intentcompiler.pipeline.verify.auto_purge", side_effect=fake_auto):
                pipeline = VerifyPipeline(
                    FakeLLM(),
                    MockProvider(ROOT / "fixtures/mock"),
                    config=config,
                    methods=load_methods(),
                )
                pipeline.run(
                    "核实睡眠不足是否会显著增加阿尔茨海默病风险",
                    RunOptions(max_cloud_calls=6, max_sources=4),
                )
            self.assertEqual(len(captured), 1)
            self.assertEqual(
                [p.resolve() for p in captured[0][0]], [runs_dir.resolve()]
            )
            self.assertNotIn((ROOT / "evals").resolve(), [p.resolve() for p in captured[0][0]])

            captured.clear()
            task = {
                "task_id": "task_clean",
                "split": "dev",
                "raw_intent": "核实睡眠不足是否会显著增加阿尔茨海默病风险",
                "expected_intent_type": "verify",
                "expected_methods_top3": ["m_claim_verify"],
                "labeler": "tester",
                "labeled_at": "2026-12-16",
            }
            eval_dir = tmp_path / "eval_clean"
            with mock.patch("intentcompiler.eval.auto_purge", side_effect=fake_auto):
                summary = run_tasks(
                    [task],
                    llm=FakeLLM(),
                    provider=MockProvider(ROOT / "fixtures/mock"),
                    config=Config(
                        model="fake-model",
                        runs_dir=tmp_path / "runs2",
                        raw_retention_days=14,
                        verify_num_predict=768,
                    ),
                    options=RunOptions(max_cloud_calls=6, max_sources=4),
                    runs_dir=eval_dir,
                )
            self.assertEqual(summary["completed"], 1)
            self.assertEqual(len(captured), 1)
            self.assertEqual(
                [p.resolve() for p in captured[0][0]], [eval_dir.resolve()]
            )
            self.assertNotIn((ROOT / "evals").resolve(), [p.resolve() for p in captured[0][0]])

    def test_cleanup_dry_run_no_delete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = _make_run(
                root,
                "old",
                raw_specs=[("ev_1.txt", 20, 100)],
                now_base=1_800_000_000,
            )
            result = purge(
                [root], raw_older_than_days=14, apply=False, now=1_800_000_000
            )
            self.assertTrue(result["dry_run"])
            self.assertEqual(result["raw"]["candidates"], 1)
            self.assertEqual(result["raw"]["candidate_bytes"], 100)
            self.assertEqual(result["raw"]["files_deleted"], 0)
            self.assertEqual(result["raw"]["bytes_freed"], 0)
            self.assertTrue((run / "raw" / "ev_1.txt").exists())

    def test_cleanup_apply_only_expired_raw(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old_run = _make_run(
                root,
                "old",
                raw_specs=[("ev_1.txt", 20, 100), ("ev_2.txt", 1, 50)],
                now_base=1_800_000_000,
            )
            result = purge(
                [root], raw_older_than_days=14, apply=True, now=1_800_000_000
            )
            self.assertEqual(result["raw"]["files_deleted"], 1)
            self.assertEqual(result["raw"]["bytes_freed"], 100)
            self.assertFalse((old_run / "raw" / "ev_1.txt").exists())
            self.assertTrue((old_run / "raw" / "ev_2.txt").exists())
            for core in (
                "run.json",
                "intent.json",
                "evidence.json",
                "conclusion.json",
                "report.md",
                "trace.jsonl",
            ):
                self.assertTrue((old_run / core).exists())
            self.assertTrue(
                (old_run / "model_outputs" / "01_intent.json").exists()
            )

    def test_cleanup_mtime_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            now = 1_800_000_000
            _make_run(
                root,
                "boundary",
                raw_specs=[
                    ("ev_exact.txt", 14.0, 10),
                    ("ev_over.txt", 14.0 + 1 / 86400, 10),
                ],
                now_base=now,
            )
            result = purge(
                [root], raw_older_than_days=14, apply=True, now=now
            )
            self.assertEqual(result["raw"]["candidates"], 1)
            run = root / "run_boundary" / "raw"
            self.assertTrue((run / "ev_exact.txt").exists())
            self.assertFalse((run / "ev_over.txt").exists())

    def test_cleanup_include_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = _make_run(
                root,
                "cache",
                raw_specs=[],
                cache_specs=[
                    ("search", "old.json", 40),
                    ("extract", "old.json", 40),
                    ("search", "new.json", 1),
                ],
                now_base=1_800_000_000,
            )
            without = purge(
                [root],
                raw_older_than_days=14,
                include_cache=False,
                apply=True,
                now=1_800_000_000,
            )
            self.assertEqual(without["cache"]["candidates"], 0)
            self.assertTrue((run / "cache/search/old.json").exists())
            with_cache = purge(
                [root],
                raw_older_than_days=14,
                include_cache=True,
                cache_older_than_days=30,
                apply=True,
                now=1_800_000_000,
            )
            self.assertEqual(with_cache["cache"]["candidates"], 2)
            self.assertEqual(with_cache["cache"]["files_deleted"], 2)
            self.assertFalse((run / "cache/search/old.json").exists())
            self.assertFalse((run / "cache/extract/old.json").exists())
            self.assertTrue((run / "cache/search/new.json").exists())

    def test_cleanup_symlink_and_outside_root_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "root"
            outside = base / "outside"
            outside.mkdir()
            outside_file = outside / "secret.txt"
            outside_file.write_text("keep", encoding="utf-8")
            os.utime(outside_file, (1_700_000_000, 1_700_000_000))
            run = _make_run(root, "safe", raw_specs=[])
            os.symlink(outside_file, run / "raw" / "ev_link.txt")
            outside_run = outside / "run_outside"
            (outside_run / "raw").mkdir(parents=True)
            outside_raw = outside_run / "raw" / "ev_1.txt"
            outside_raw.write_text("keep", encoding="utf-8")
            os.utime(outside_raw, (1_700_000_000, 1_700_000_000))
            os.symlink(outside_run, root / "run_link")
            result = purge(
                [root],
                raw_older_than_days=14,
                apply=True,
                now=1_800_000_000,
            )
            self.assertEqual(result["raw"]["candidates"], 0)
            self.assertEqual(result["raw"]["files_deleted"], 0)
            self.assertTrue(outside_file.exists())
            self.assertTrue(outside_raw.exists())
            self.assertTrue((run / "raw" / "ev_link.txt").is_symlink())

    def test_auto_purge_before_run_and_disable_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            runs_dir = tmp_path / "runs"
            old_run = _make_run(
                runs_dir,
                "old",
                raw_specs=[("ev_1.txt", 20, 100)],
            )
            old_raw = old_run / "raw" / "ev_1.txt"
            config = Config(
                model="fake-model",
                runs_dir=runs_dir,
                raw_retention_days=14,
                verify_num_predict=768,
            )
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
            self.assertFalse(old_raw.exists())
            self.assertTrue((old_run / "run.json").exists())
            self.assertGreaterEqual(result.retention["auto_purged_files"], 1)

            # Disable auto cleanup with retention=0; old raw must stay.
            old_raw_2 = old_run / "raw" / "ev_2.txt"
            old_raw_2.write_bytes(b"y" * 10)
            os.utime(old_raw_2, (1_700_000_000, 1_700_000_000))
            config_zero = Config(
                model="fake-model",
                runs_dir=runs_dir,
                raw_retention_days=0,
                verify_num_predict=768,
            )
            pipeline_zero = VerifyPipeline(
                FakeLLM(),
                MockProvider(ROOT / "fixtures/mock"),
                config=config_zero,
                methods=load_methods(),
            )
            result_zero = pipeline_zero.run(
                "核实睡眠不足是否会显著增加阿尔茨海默病风险",
                RunOptions(max_cloud_calls=6, max_sources=4),
            )
            self.assertTrue(old_raw_2.exists())
            self.assertTrue(result_zero.retention["disabled"])
            self.assertEqual(result_zero.retention["auto_purged_files"], 0)

    def test_replay_offline_after_raw_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            config = Config(
                model="fake-model",
                runs_dir=tmp_path / "runs",
                raw_retention_days=0,
                verify_num_predict=768,
            )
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
            for path in (result.run_dir / "raw").glob("*.txt"):
                path.unlink()
            bundle = load_run(result.run_dir)
            replayed = replay_offline(bundle)
            target = load_run(Path(replayed["run_dir"]))
            diff = diff_runs(bundle, target)
            self.assertFalse(diff["material"])

    def test_cli_cleanup_dry_run_apply_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_run(
                root,
                "cli",
                raw_specs=[("ev_1.txt", 20, 30)],
            )
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = cli_main(
                    [
                        "cleanup",
                        "--root",
                        str(root),
                        "--raw-older-than-days",
                        "14",
                        "--json",
                    ]
                )
            self.assertEqual(code, 0)
            data = json.loads(stdout.getvalue())
            self.assertTrue(data["dry_run"])
            self.assertEqual(data["raw"]["candidates"], 1)
            self.assertTrue((root / "run_cli/raw/ev_1.txt").exists())
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = cli_main(
                    [
                        "cleanup",
                        "--root",
                        str(root),
                        "--raw-older-than-days",
                        "14",
                        "--apply",
                        "--json",
                    ]
                )
            self.assertEqual(code, 0)
            data = json.loads(stdout.getvalue())
            self.assertEqual(data["raw"]["files_deleted"], 1)
            self.assertFalse((root / "run_cli/raw/ev_1.txt").exists())

            bad_root = root / "not-a-dir"
            bad_root.write_text("file", encoding="utf-8")
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                code = cli_main(["cleanup", "--root", str(bad_root)])
            self.assertEqual(code, 1)
            self.assertIn("不是目录", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
