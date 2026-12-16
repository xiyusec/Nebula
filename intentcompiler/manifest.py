"""Run manifest and model-output recording for v0.2 replay."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path

from .canonical import canonical_hash, file_hash, text_hash
from .conclusion import DECISION_RULE_VERSION
from .config import ROOT, Config
from .prompts import (
    INTENT_DECODE_SCHEMA,
    INTENT_SYSTEM,
    QUERY_SCHEMA,
    QUERY_SYSTEM,
    VERIFY_SCHEMA,
    VERIFY_SYSTEM,
)
from .storage import utc_now

SCHEMA_VERSION = "0.2.0"
SEMANTIC_VERSION = "0.2.0"

CARD_SCHEMAS = {
    "intent": "intent-card",
    "evidence": "evidence-pack",
    "conclusion": "conclusion-card",
    "method": "method-card",
}

PROMPT_SPECS = [
    ("intent", INTENT_SYSTEM, INTENT_DECODE_SCHEMA),
    ("query", QUERY_SYSTEM, QUERY_SCHEMA),
    ("verify", VERIFY_SYSTEM, VERIFY_SCHEMA),
]


def prompt_entries() -> list[dict]:
    return [
        {
            "name": name,
            "system_hash": text_hash(system),
            "decode_schema_hash": canonical_hash(schema),
        }
        for name, system, schema in PROMPT_SPECS
    ]


def schema_hashes() -> dict:
    return {
        name: file_hash(ROOT / "schemas" / f"{filename}.schema.json")
        for name, filename in CARD_SCHEMAS.items()
    }


def git_info() -> dict:
    try:
        commit = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if commit.returncode != 0:
            return {"git_commit": None, "dirty": None}
        status = subprocess.run(
            ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        return {
            "git_commit": commit.stdout.strip() or None,
            "dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
        }
    except (OSError, subprocess.SubprocessError):
        return {"git_commit": None, "dirty": None}


def method_cards_with_hashes(
    methods_by_id: dict[str, dict], refs: list[dict]
) -> list[dict]:
    result = []
    seen = set()
    for ref in refs:
        method_id = ref.get("method_id")
        if not method_id or method_id in seen:
            continue
        card = methods_by_id.get(method_id)
        if not card:
            continue
        seen.add(method_id)
        result.append(
            {
                "method_id": method_id,
                "version": ref.get("version") or card.get("version"),
                "card_hash": canonical_hash(card),
            }
        )
    return result


def build_manifest(
    *,
    run_id: str,
    intent_id: str,
    status: str,
    mode: str,
    created_at: str,
    completed_at: str | None,
    config: Config,
    llm,
    provider,
    method_cards: list[dict] | None,
    routing: dict | None,
    labels: dict | None,
    budget: dict,
    cache_stats: dict,
    artifacts: dict[str, Path],
    usage: dict | None = None,
    replay: dict | None = None,
    argv: list[str] | None = None,
    cwd: str | None = None,
) -> dict:
    digest = None
    ollama_version = None
    if llm is not None:
        try:
            digest = llm.model_digest()
        except Exception:
            digest = None
        try:
            ollama_version = llm.version()
        except Exception:
            ollama_version = None

    model_entry = {
        "name": config.model,
        "digest": digest,
        "num_ctx": config.num_ctx,
        "temperature": config.temperature,
        "seed": config.seed,
    }
    artifact_entries = {}
    for name, path in artifacts.items():
        path = Path(path)
        if path.exists():
            artifact_entries[name] = {
                "path": path.name,
                "sha256": file_hash(path),
            }

    replay_entry = {
        "offline_capable": bool(replay and replay.get("offline_capable")),
        "semantic_version": SEMANTIC_VERSION,
    }
    if replay:
        for key in ("replay_of", "replay_mode"):
            if replay.get(key):
                replay_entry[key] = replay[key]

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "decision_rule_version": DECISION_RULE_VERSION,
        "run_id": run_id,
        "intent_id": intent_id,
        "created_at": created_at,
        "completed_at": completed_at,
        "status": status,
        "mode": mode,
        "command": {
            "argv": list(argv if argv is not None else sys.argv),
            "cwd": cwd or str(Path.cwd()),
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "code": git_info(),
            "ollama": {
                "host": config.ollama_host,
                "version": ollama_version,
            },
            "seed": config.seed,
        },
        "models": [
            {"role": "planner", **model_entry},
            {"role": "verifier", **model_entry},
        ],
        "provider": {
            "name": getattr(provider, "name", "unknown"),
            "kind": getattr(provider, "kind", "unknown"),
            "endpoint": getattr(provider, "endpoint", None),
        },
        "methods": method_cards or [],
        "prompts": prompt_entries(),
        "schemas": schema_hashes(),
        "budget": budget,
        "artifacts": artifact_entries,
        "cache": cache_stats,
        "replay": replay_entry,
    }
    if routing is not None:
        manifest["routing"] = routing
    if labels:
        manifest["labels"] = labels
    if usage is not None:
        manifest["usage"] = usage
    return manifest


def write_manifest(run_dir: Path, manifest: dict) -> Path:
    path = Path(run_dir) / "run.json"
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def read_manifest(run_dir: Path) -> dict:
    path = Path(run_dir) / "run.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} 不存在。该运行可能由 v0.1 产生，缺少回放所需的运行清单。"
        )
    return json.loads(path.read_text(encoding="utf-8"))


class ModelRecorder:
    """Buffer model calls and flush them into model_outputs/."""

    def __init__(
        self,
        *,
        model: str,
        model_digest: str | None = None,
        request_options: dict | None = None,
    ):
        self.model = model
        self.model_digest = model_digest
        self.request_options = request_options or {}
        self.records: list[dict] = []

    def add(
        self,
        *,
        call: str,
        system: str,
        user: str,
        schema: dict,
        parsed: dict,
        raw: str | None = None,
        latency_ms: int = 0,
        token_counts: dict | None = None,
        request_overrides: dict | None = None,
    ) -> None:
        request = dict(self.request_options)
        request.update(request_overrides or {})
        self.records.append(
            {
                "schema_version": SCHEMA_VERSION,
                "call": call,
                "model": self.model,
                "model_digest": self.model_digest,
                "prompt_hash": canonical_hash({"system": system, "user": user}),
                "decode_schema_hash": canonical_hash(schema),
                "request": request,
                "raw": raw,
                "parsed": parsed,
                "latency_ms": max(0, int(latency_ms)),
                "token_counts": token_counts,
                "created_at": utc_now(),
            }
        )

    def flush(self, directory: Path) -> list[Path]:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        written = []
        for index, record in enumerate(self.records, 1):
            path = directory / f"{index:02d}_{record['call']}.json"
            path.write_text(
                json.dumps(record, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            written.append(path)
        return written
