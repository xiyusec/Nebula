"""Provider response cache for offline replay.

Cache keys include the provider identity, capability and request params.
Entries are intentionally self-contained so a run directory can be moved
to another machine and replayed without the original API key.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from .canonical import canonical_hash
from .providers import Page, ProviderError, SearchResult
from .storage import utc_now

SCHEMA_VERSION = "0.2.0"


class CacheMissError(ProviderError):
    """Raised when replay mode has no cached response for a request."""


class ProviderCache:
    def __init__(self, root: Path, *, mode: str = "record"):
        self.root = Path(root)
        self.mode = mode
        self.hits = 0
        self.misses = 0

    def key(self, capability: str, params: dict, provider) -> str:
        return canonical_hash(
            {
                "provider": {
                    "name": getattr(provider, "name", "unknown"),
                    "kind": getattr(provider, "kind", "unknown"),
                },
                "capability": capability,
                "params": params,
            }
        )

    def _path(self, kind: str, key: str) -> Path:
        return self.root / kind / f"{key.removeprefix('sha256:')}.json"

    def get(self, kind: str, key: str) -> dict | None:
        path = self._path(kind, key)
        if not path.exists():
            self.misses += 1
            return None
        self.hits += 1
        return json.loads(path.read_text(encoding="utf-8"))

    def put(self, kind: str, key: str, entry: dict) -> None:
        path = self._path(kind, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(entry, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def stats(self) -> dict:
        def count(kind: str) -> int:
            folder = self.root / kind
            return len(list(folder.glob("*.json"))) if folder.exists() else 0

        return {
            "dir": "cache",
            "search_entries": count("search"),
            "extract_entries": count("extract"),
            "hits": self.hits,
            "misses": self.misses,
        }


class CachedProvider:
    """Wrap a provider and read/write per-run cache entries."""

    def __init__(self, provider, cache: ProviderCache, *, mode: str | None = None):
        self.provider = provider
        self.cache = cache
        self.mode = mode or cache.mode
        self.name = provider.name
        self.kind = provider.kind
        self.cost_per_search = provider.cost_per_search
        self.cost_per_extract = provider.cost_per_extract
        self.credits_per_search = getattr(provider, "credits_per_search", 0.0)
        self.credits_per_extract = getattr(provider, "credits_per_extract", 0.0)
        self.endpoint = getattr(provider, "endpoint", None)
        self.last_usage: dict | None = None

    def _fallback_usage(self, kind: str) -> dict:
        if self.kind == "mock":
            return {"credits": 0.0, "source": "mock_zero", "raw_usage": None}
        default = (
            self.credits_per_search if kind == "search" else self.credits_per_extract
        )
        return {
            "credits": round(float(default), 6),
            "source": "estimated_from_calls",
            "raw_usage": None,
            "note": "缓存条目未记录 usage，按调用次数估算",
        }

    # -- search ------------------------------------------------------------
    def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        params = {"query": query, "max_results": max_results}
        key = self.cache.key("web.search", params, self.provider)
        if self.mode in {"replay", "auto"}:
            entry = self.cache.get("search", key)
            if entry is not None:
                self.last_usage = entry.get("usage") or self._fallback_usage("search")
                return [
                    SearchResult(**item)
                    for item in entry.get("response", {}).get("results", [])
                ]
            if self.mode == "replay":
                raise CacheMissError(
                    f"缓存未命中（search）：{query}。"
                    "请用 record 模式重新录制，或检查 cache/search。"
                )

        started = utc_now()
        if self.mode == "record":
            self.cache.misses += 1
        self.last_usage = None
        hits = self.provider.search(query, max_results=max_results)
        self.last_usage = getattr(self.provider, "last_usage", None)
        if self.mode in {"record", "auto"}:
            self.cache.put(
                "search",
                key,
                {
                    "schema_version": SCHEMA_VERSION,
                    "kind": "search",
                    "request_hash": key,
                    "request": params,
                    "provider": {
                        "name": self.provider.name,
                        "kind": self.provider.kind,
                    },
                    "response": {
                        "results": [
                            {
                                **asdict(item),
                            }
                            for item in hits
                        ]
                    },
                    "fetched_at": started,
                    "cost_usd": self.cost_per_search,
                    "latency_ms": 0,
                    "usage": self.last_usage,
                },
            )
        return hits

    # -- extract -----------------------------------------------------------
    def extract(
        self, urls: list[str], titles: dict[str, str] | None = None
    ) -> list[Page]:
        titles = titles or {}
        params = {"urls": list(urls), "titles": titles}
        key = self.cache.key("web.fetch", params, self.provider)
        if self.mode in {"replay", "auto"}:
            entry = self.cache.get("extract", key)
            if entry is not None:
                self.last_usage = entry.get("usage") or self._fallback_usage("extract")
                return [Page(**item) for item in entry.get("response", {}).get("pages", [])]
            if self.mode == "replay":
                raise CacheMissError(
                    f"缓存未命中（extract）：{', '.join(urls)}。"
                    "请用 record 模式重新录制，或检查 cache/extract。"
                )

        started = utc_now()
        if self.mode == "record":
            self.cache.misses += 1
        self.last_usage = None
        pages = self.provider.extract(urls, titles)
        self.last_usage = getattr(self.provider, "last_usage", None)
        if self.mode in {"record", "auto"}:
            self.cache.put(
                "extract",
                key,
                {
                    "schema_version": SCHEMA_VERSION,
                    "kind": "extract",
                    "request_hash": key,
                    "request": params,
                    "provider": {
                        "name": self.provider.name,
                        "kind": self.provider.kind,
                    },
                    "response": {"pages": [asdict(item) for item in pages]},
                    "fetched_at": started,
                    "cost_usd": self.cost_per_extract,
                    "latency_ms": 0,
                    "usage": self.last_usage,
                },
            )
        return pages
