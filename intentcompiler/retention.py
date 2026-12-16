"""Retention policy and safe cleanup for raw page text and provider cache (C9)."""

from __future__ import annotations

import os
import time
from pathlib import Path

CORE_FILES = {
    "run.json",
    "intent.json",
    "evidence.json",
    "conclusion.json",
    "report.md",
    "trace.jsonl",
}


def discover_runs(roots) -> tuple[list[Path], list[str]]:
    """Find run_* directories under roots without following symlinks."""
    runs: list[Path] = []
    warnings: list[str] = []
    seen: set[Path] = set()
    for raw_root in roots:
        root = Path(raw_root).expanduser()
        if not root.exists():
            warnings.append(f"root 不存在，已跳过：{root}")
            continue
        if root.is_symlink():
            warnings.append(f"跳过 symlink root：{root}")
            continue
        if not root.is_dir():
            warnings.append(f"root 不是目录，已跳过：{root}")
            continue
        for dirpath, dirnames, _filenames in os.walk(
            root, topdown=True, followlinks=False
        ):
            current = Path(dirpath)
            dirnames[:] = [
                name
                for name in dirnames
                if not (current / name).is_symlink()
            ]
            if current.name.startswith("run_") and current != root:
                resolved = current.resolve()
                if resolved not in seen and resolved.is_relative_to(
                    root.resolve()
                ):
                    seen.add(resolved)
                    runs.append(current)
                dirnames[:] = []
    return runs, warnings


def cleanup_roots(primary_roots, repo_root: Path) -> list[Path]:
    """Return cleanup roots, adding repo evals only for in-repo runs dirs.

    Tests and custom external runs directories must not touch the real
    repository evals/ raw artifacts.
    """
    roots = [Path(primary).expanduser() for primary in primary_roots]
    try:
        repo_resolved = Path(repo_root).expanduser().resolve()
        in_repo = any(
            Path(primary).expanduser().resolve().is_relative_to(repo_resolved)
            for primary in primary_roots
        )
    except OSError:
        in_repo = False
    if in_repo:
        evals_root = Path(repo_root).expanduser() / "evals"
        resolved = {root.resolve() for root in roots}
        if evals_root.resolve() not in resolved:
            roots.append(evals_root)
    return roots


def _iter_target_files(
    run_dir: Path, subdir: str, patterns: tuple[str, ...]
) -> list[Path]:
    folder = run_dir / subdir
    if not folder.exists() or folder.is_symlink() or not folder.is_dir():
        return []
    files: list[Path] = []
    for name in sorted(os.listdir(folder)):
        path = folder / name
        if path.is_symlink() or not path.is_file():
            continue
        if not any(path.match(pattern) for pattern in patterns):
            continue
        files.append(path)
    return files


def purge(
    roots,
    *,
    raw_older_than_days: int = 14,
    include_cache: bool = False,
    cache_older_than_days: int = 30,
    apply: bool = False,
    now: float | None = None,
) -> dict:
    """Purge expired raw text files (and optionally cache) under run dirs."""
    now_ts = time.time() if now is None else float(now)
    roots = [Path(root).expanduser() for root in roots]
    runs, warnings = discover_runs(roots)
    errors: list[str] = []

    def collect(subdir: str, patterns: tuple[str, ...], days: int):
        candidates: list[tuple[Path, int]] = []
        if days <= 0:
            return candidates
        for run_dir in runs:
            try:
                resolved_run = run_dir.resolve()
            except OSError as exc:
                warnings.append(f"无法解析 run 目录：{run_dir} ({exc})")
                continue
            for path in _iter_target_files(run_dir, subdir, patterns):
                try:
                    resolved = path.resolve()
                    if not resolved.is_relative_to(resolved_run):
                        warnings.append(f"跳过越界路径：{path}")
                        continue
                    stat = path.lstat()
                    if path.is_symlink():
                        continue
                    age = now_ts - stat.st_mtime
                    if age > days * 86400:
                        candidates.append((path, stat.st_size))
                except OSError as exc:
                    warnings.append(f"无法读取文件元数据：{path} ({exc})")
        return candidates

    raw_candidates = collect("raw", ("*.txt",), raw_older_than_days)
    cache_candidates = (
        collect("cache/search", ("*.json",), cache_older_than_days)
        + collect("cache/extract", ("*.json",), cache_older_than_days)
        if include_cache
        else []
    )

    def execute(candidates: list[tuple[Path, int]]):
        deleted = 0
        bytes_freed = 0
        for path, size in candidates:
            if not apply:
                continue
            try:
                if path.is_symlink() or not path.is_file():
                    warnings.append(f"跳过非普通文件：{path}")
                    continue
                if path.name in CORE_FILES or path.suffix not in {".txt", ".json"}:
                    warnings.append(f"拒绝删除核心/非目标文件：{path}")
                    continue
                path.unlink()
                deleted += 1
                bytes_freed += size
            except OSError as exc:
                errors.append(f"删除失败 {path}: {exc}")
        return deleted, bytes_freed

    raw_deleted, raw_bytes = execute(raw_candidates)
    cache_deleted, cache_bytes = execute(cache_candidates)
    return {
        "dry_run": not apply,
        "roots": [str(root) for root in roots],
        "runs_scanned": len(runs),
        "raw": {
            "older_than_days": raw_older_than_days,
            "candidates": len(raw_candidates),
            "candidate_bytes": sum(size for _, size in raw_candidates),
            "files_deleted": raw_deleted,
            "bytes_freed": raw_bytes,
        },
        "cache": {
            "older_than_days": cache_older_than_days,
            "included": include_cache,
            "candidates": len(cache_candidates),
            "candidate_bytes": sum(size for _, size in cache_candidates),
            "files_deleted": cache_deleted,
            "bytes_freed": cache_bytes,
        },
        "errors": errors,
        "warnings": warnings,
    }


def auto_purge(
    roots,
    retention_days: int,
    *,
    now: float | None = None,
) -> dict:
    """Automatic raw cleanup invoked before run/eval run; 0 disables."""
    if int(retention_days) <= 0:
        return {
            "raw_retention_days": int(retention_days),
            "disabled": True,
            "candidate_files": 0,
            "auto_purged_files": 0,
            "auto_purged_bytes": 0,
            "warnings": [],
        }
    result = purge(
        roots,
        raw_older_than_days=int(retention_days),
        include_cache=False,
        apply=True,
        now=now,
    )
    return {
        "raw_retention_days": int(retention_days),
        "disabled": False,
        "candidate_files": result["raw"]["candidates"],
        "auto_purged_files": result["raw"]["files_deleted"],
        "auto_purged_bytes": result["raw"]["bytes_freed"],
        "warnings": result["warnings"] + result["errors"],
    }
