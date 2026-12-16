"""Runtime configuration.

Precedence: CLI overrides > process environment > repo-root .env > defaults.
The .env file is optional; `IC_ENV_FILE` can point to an alternate file.
Secret values are only read into memory and are never logged.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE_NAME = ".env"
_ENV_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def env_file_path() -> Path:
    """Return the configured .env path (defaults to repo root .env)."""
    raw = os.environ.get("IC_ENV_FILE")
    if raw:
        return Path(raw).expanduser()
    return ROOT / ENV_FILE_NAME


def _parse_env_value(raw: str) -> str:
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        quote = value[0]
        value = value[1:-1]
        if quote == '"':
            value = value.replace("\\n", "\n").replace('\\"', '"')
        return value
    if " #" in value:
        value = value.split(" #", 1)[0].rstrip()
    return value


def load_env_file(path: Path | None = None) -> dict[str, str]:
    """Read simple KEY=VALUE lines from a .env file without mutating os.environ."""
    target = Path(path).expanduser() if path is not None else env_file_path()
    values: dict[str, str] = {}
    try:
        text = target.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError):
        return values
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, raw_value = line.split("=", 1)
        key = key.strip()
        if not _ENV_KEY.fullmatch(key):
            continue
        values[key] = _parse_env_value(raw_value)
    return values


def _raw_env(name: str, env_file: dict[str, str]) -> str | None:
    if name in os.environ:
        return os.environ[name]
    if name in env_file:
        return env_file[name]
    return None


def _env_bool(name: str, default: bool, env_file: dict[str, str] | None = None) -> bool:
    raw = _raw_env(name, env_file or {})
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int, env_file: dict[str, str] | None = None) -> int:
    raw = _raw_env(name, env_file or {})
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float, env_file: dict[str, str] | None = None) -> float:
    raw = _raw_env(name, env_file or {})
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
    verify_num_predict: int = 768
    soft_latency_s: int = 90
    max_latency_s: int = 120
    raw_retention_days: int = 14
    cache_retention_days: int = 30

    @classmethod
    def from_env(cls, **overrides) -> "Config":
        env_file = load_env_file()

        def get(name: str, default: str | None = None) -> str | None:
            value = _raw_env(name, env_file)
            return default if value is None else value

        api_key = get("TAVILY_API_KEY")
        if api_key is not None:
            api_key = api_key.strip() or None
        values = {
            "ollama_host": get("OLLAMA_HOST", "http://127.0.0.1:11434"),
            "model": get("IC_MODEL", "qwen3.5:4b"),
            "think": _env_bool("IC_THINK", False, env_file),
            "temperature": _env_float("IC_TEMPERATURE", 0.0, env_file),
            "num_ctx": _env_int("IC_NUM_CTX", 16384, env_file),
            "num_predict": _env_int("IC_NUM_PREDICT", 2048, env_file),
            "seed": _env_int("IC_SEED", 42, env_file),
            "request_timeout": _env_int("IC_REQUEST_TIMEOUT", 180, env_file),
            "provider": get("IC_PROVIDER", "tavily"),
            "tavily_api_key": api_key,
            "runs_dir": Path(get("IC_RUNS_DIR", str(ROOT / "runs"))),
            "max_sources": _env_int("IC_MAX_SOURCES", 4, env_file),
            "verify_num_predict": _env_int("IC_VERIFY_NUM_PREDICT", 768, env_file),
            "soft_latency_s": _env_int("IC_SOFT_LATENCY_S", 90, env_file),
            "max_latency_s": _env_int("IC_MAX_LATENCY_S", 120, env_file),
            "raw_retention_days": _env_int("IC_RAW_RETENTION_DAYS", 14, env_file),
            "cache_retention_days": _env_int("IC_CACHE_RETENTION_DAYS", 30, env_file),
        }
        for key, value in overrides.items():
            if value is not None:
                values[key] = value
        if isinstance(values["runs_dir"], str):
            values["runs_dir"] = Path(values["runs_dir"]).expanduser()
        return cls(**values)
