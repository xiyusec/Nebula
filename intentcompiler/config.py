"""Runtime configuration. Precedence: CLI overrides > environment > defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass
class Config:
    ollama_host: str = "http://127.0.0.1:11434"
    model: str = "qwen3.5:4b"
    think: bool = False
    temperature: float = 0.0
    num_ctx: int = 16384
    num_predict: int = 2048
    seed: int = 42
    request_timeout: int = 180
    provider: str = "tavily"
    tavily_api_key: str | None = None
    runs_dir: Path = field(default_factory=lambda: ROOT / "runs")
    max_sources: int = 4

    @classmethod
    def from_env(cls, **overrides) -> "Config":
        values = {
            "ollama_host": os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"),
            "model": os.environ.get("IC_MODEL", "qwen3.5:4b"),
            "think": _env_bool("IC_THINK", False),
            "temperature": _env_float("IC_TEMPERATURE", 0.0),
            "num_ctx": _env_int("IC_NUM_CTX", 16384),
            "num_predict": _env_int("IC_NUM_PREDICT", 2048),
            "seed": _env_int("IC_SEED", 42),
            "request_timeout": _env_int("IC_REQUEST_TIMEOUT", 180),
            "provider": os.environ.get("IC_PROVIDER", "tavily"),
            "tavily_api_key": os.environ.get("TAVILY_API_KEY"),
            "runs_dir": Path(os.environ.get("IC_RUNS_DIR", str(ROOT / "runs"))),
            "max_sources": _env_int("IC_MAX_SOURCES", 4),
        }
        for key, value in overrides.items():
            if value is not None:
                values[key] = value
        if isinstance(values["runs_dir"], str):
            values["runs_dir"] = Path(values["runs_dir"]).expanduser()
        return cls(**values)
