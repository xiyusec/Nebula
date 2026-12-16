"""Search / fetch providers. Tavily is the default cloud provider."""

from __future__ import annotations

import json
import re
import http.client
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html import unescape
from pathlib import Path
from urllib.parse import urlparse


class ProviderError(Exception):
    code = "provider_error"

    def __init__(self, message: str, *, code: str | None = None):
        super().__init__(message)
        if code:
            self.code = code


class MissingApiKeyError(ProviderError):
    code = "missing_tavily_api_key"


@dataclass
class SearchResult:
    title: str
    url: str
    content: str
    score: float = 0.0
    published_at: str | None = None


@dataclass
class Page:
    url: str
    title: str
    content: str
    published_at: str | None = None


def normalize_date(value: str | None) -> str | None:
    if not value:
        return None
    value = value.strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return f"{value}T00:00:00Z"
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return (
            parsed.astimezone(timezone.utc)
            .isoformat(timespec="seconds")
            .replace("+00:00", "Z")
        )
    except ValueError:
        pass
    try:
        parsed = parsedate_to_datetime(value)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return (
            parsed.astimezone(timezone.utc)
            .isoformat(timespec="seconds")
            .replace("+00:00", "Z")
        )
    except (TypeError, ValueError):
        return None


def html_to_text(html: str) -> str:
    html = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", html)
    html = re.sub(r"(?s)<[^>]+>", " ", html)
    text = unescape(html).replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip()


class TavilyProvider:
    name = "tavily"
    kind = "cloud"
    cost_per_search = 0.004
    cost_per_extract = 0.001
    # Fallback credit estimates when Tavily does not return usage.credits.
    credits_per_search = 1.0
    credits_per_extract = 1.0
    endpoint = "https://api.tavily.com"

    def __init__(self, api_key: str | None, *, timeout: int = 30):
        if not api_key or not str(api_key).strip():
            raise MissingApiKeyError(
                "缺少 TAVILY_API_KEY：未在环境变量或仓库根 .env 中找到。"
                "请写入仓库根 .env、export TAVILY_API_KEY=...，"
                "或加 `--provider mock` 使用离线样例。"
            )
        self.api_key = api_key
        self.timeout = timeout
        self.last_usage: dict | None = None

    def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        self.last_usage = None
        data = self._post(
            "/search",
            {
                "query": query,
                "max_results": max_results,
                "search_depth": "basic",
                "include_raw_content": False,
            },
        )
        self.last_usage = self._parse_usage(data, self.credits_per_search)
        results = []
        for item in data.get("results", []):
            url = item.get("url") or ""
            if not url:
                continue
            results.append(
                SearchResult(
                    title=item.get("title") or url,
                    url=url,
                    content=item.get("content") or "",
                    score=float(item.get("score") or 0.0),
                    published_at=normalize_date(item.get("published_date")),
                )
            )
        return results

    def extract(
        self, urls: list[str], titles: dict[str, str] | None = None
    ) -> list[Page]:
        titles = titles or {}
        self.last_usage = None
        pages: list[Page] = []
        data = self._post("/extract", {"urls": urls})
        self.last_usage = self._parse_usage(data, self.credits_per_extract)

        by_url = {
            item.get("url"): item.get("raw_content") or ""
            for item in data.get("results", [])
        }
        for url in urls:
            content = by_url.get(url) or ""
            if not content.strip():
                try:
                    content = self._fetch_fallback(url)
                except ProviderError:
                    continue
            pages.append(
                Page(
                    url=url,
                    title=titles.get(url) or url,
                    content=content,
                )
            )
        return pages

    def _post(self, path: str, payload: dict) -> dict:
        payload = {**payload, "api_key": self.api_key}
        request = urllib.request.Request(
            f"{self.endpoint}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            if self.api_key:
                body = body.replace(str(self.api_key), "***")
            raise ProviderError(f"Tavily HTTP {exc.code}: {body[:500]}") from exc
        except urllib.error.URLError as exc:
            raise ProviderError(f"Tavily 连接失败: {exc.reason}") from exc
        except (TimeoutError, OSError, http.client.HTTPException) as exc:
            raise ProviderError(f"Tavily 请求超时或网络错误: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise ProviderError(f"Tavily 返回了非 JSON 内容: {exc}") from exc

    @staticmethod
    def _parse_usage(data: dict, fallback_credits: float) -> dict:
        usage = data.get("usage") if isinstance(data, dict) else None
        candidates = []
        if isinstance(usage, dict):
            candidates.extend([usage.get("credits"), usage.get("total_credits")])
        if isinstance(data, dict):
            candidates.append(data.get("credits"))
        for value in candidates:
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return {
                    "credits": round(float(value), 6),
                    "source": "provider_reported",
                    "raw_usage": usage if isinstance(usage, dict) else None,
                }
        return {
            "credits": round(float(fallback_credits), 6),
            "source": "estimated_from_calls",
            "raw_usage": usage if isinstance(usage, dict) else None,
            "note": "Tavily 响应未返回 usage.credits，按调用次数估算：search=1 / extract=1 credit",
        }

    def _fetch_fallback(self, url: str) -> str:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"}:
            raise ProviderError(f"不支持的 URL: {url}")
        request = urllib.request.Request(
            url,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                    "AppleWebKit/537.36 IntentCompiler/0.1"
                )
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                content_type = resp.headers.get_content_type()
                if content_type not in {"text/html", "text/plain"}:
                    raise ProviderError(f"不支持的内容类型: {content_type}")
                raw = resp.read(2_000_000)
                charset = resp.headers.get_content_charset() or "utf-8"
        except urllib.error.URLError as exc:
            raise ProviderError(f"抓取失败 {url}: {exc.reason}") from exc
        except (TimeoutError, OSError, http.client.HTTPException) as exc:
            raise ProviderError(f"抓取失败 {url}: {exc}") from exc
        text = raw.decode(charset, errors="replace")
        return html_to_text(text) if content_type == "text/html" else text.strip()


class MockProvider:
    """Offline provider for demos and tests. Reads fixtures/mock/index.json."""

    name = "mock"
    kind = "mock"
    cost_per_search = 0.0
    cost_per_extract = 0.0
    credits_per_search = 0.0
    credits_per_extract = 0.0

    def __init__(self, fixtures_dir: Path):
        self.fixtures_dir = fixtures_dir
        self.last_usage: dict | None = None
        index_path = fixtures_dir / "index.json"
        if not index_path.exists():
            raise ProviderError(f"缺少离线样例: {index_path}")
        data = json.loads(index_path.read_text(encoding="utf-8"))
        self.results = [
            SearchResult(
                title=item["title"],
                url=item["url"],
                content=item.get("content", ""),
                score=float(item.get("score") or 0.0),
                published_at=normalize_date(item.get("published_at")),
            )
            for item in data.get("results", [])
        ]
        self.pages = data.get("pages", {})
        self._by_url = {result.url: result for result in self.results}

    def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        self.last_usage = {
            "credits": 0.0,
            "source": "mock_zero",
            "raw_usage": None,
        }
        return self.results[:max_results]

    def extract(
        self, urls: list[str], titles: dict[str, str] | None = None
    ) -> list[Page]:
        self.last_usage = {
            "credits": 0.0,
            "source": "mock_zero",
            "raw_usage": None,
        }
        titles = titles or {}
        pages = []
        for url in urls:
            filename = self.pages.get(url)
            if not filename:
                continue
            path = self.fixtures_dir / "pages" / filename
            if not path.exists():
                continue
            content = path.read_text(encoding="utf-8").strip()
            pages.append(
                Page(
                    url=url,
                    title=titles.get(url) or self._by_url.get(url, SearchResult(url, url, "")).title,
                    content=content,
                    published_at=self._by_url.get(url, SearchResult(url, url, "")).published_at,
                )
            )
        return pages


def make_provider(name: str, api_key: str | None, fixtures_dir: Path):
    if name == "mock":
        return MockProvider(fixtures_dir)
    if name == "tavily":
        return TavilyProvider(api_key)
    raise ProviderError(f"未知 provider: {name}（可选 tavily / mock）")
