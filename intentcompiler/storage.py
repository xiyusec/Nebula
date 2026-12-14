"""Run artifact storage and append-only trace."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


class RunStore:
    def __init__(self, runs_dir: Path, intent_id: str):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        self.dir = runs_dir / f"run_{stamp}_{intent_id}"
        self.dir.mkdir(parents=True, exist_ok=False)
        (self.dir / "raw").mkdir()
        self.trace_path = self.dir / "trace.jsonl"

    @classmethod
    def open(cls, path: Path, *, reset: bool = False) -> "RunStore":
        """Open an existing run directory (used by replay)."""
        path = Path(path)
        if reset and path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "raw").mkdir(exist_ok=True)
        store = cls.__new__(cls)
        store.dir = path
        store.trace_path = path / "trace.jsonl"
        return store

    def write_json(self, name: str, value: dict) -> Path:
        path = self.dir / name
        path.write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return path

    def write_text(self, name: str, text: str) -> Path:
        path = self.dir / name
        path.write_text(text, encoding="utf-8")
        return path

    def write_raw(self, evidence_id: str, content: str) -> str:
        relative = f"raw/{evidence_id}.txt"
        (self.dir / relative).write_text(content, encoding="utf-8")
        return relative

    def trace(self, event: str, **data) -> None:
        record = {"ts": utc_now(), "event": event, **data}
        with self.trace_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
