"""v0.1 verification vertical: intent -> search/fetch -> evidence -> conclusion."""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

from ..cache import CacheMissError, CachedProvider, ProviderCache
from ..conclusion import (
    assemble_conclusion,
    blocked_conclusion,
    degraded_conclusion,
    render_report,
)
from ..config import ROOT, Config
from ..llm import LLMError, OllamaClient
from ..manifest import (
    ModelRecorder,
    build_manifest,
    method_cards_with_hashes,
    write_manifest,
)
from ..policy import PolicyEngine, PolicyError
from ..prompts import (
    INTENT_DECODE_SCHEMA,
    INTENT_SYSTEM,
    QUERY_SCHEMA,
    QUERY_SYSTEM,
    VERIFY_SCHEMA,
    VERIFY_SYSTEM,
    intent_user,
    query_user,
    verify_user,
)
from ..providers import Page, ProviderError, SearchResult
from ..retention import auto_purge, cleanup_roots
from ..routing import RouteCandidate, load_methods, route
from ..schema import SchemaError, Validator
from ..storage import RunStore, utc_now

ROUTABLE = {"trial", "active"}
HIGH_TRUST = (
    "pubmed",
    "ncbi",
    "nature.com",
    "science.org",
    "who.int",
    "cdc.gov",
    "cochrane",
    ".gov",
    ".edu",
)
LOW_TRUST = (
    "example.com",
    "example",
    "medium.com",
    "blogspot",
    "wordpress",
    "weixin",
    "toutiao",
    "zhihu",
    "reddit",
)
# 小模型偶发把"一次性核验"误判为 monitor。这里做一个保守纠正：
# 只有出现明确核验线索、且没有任何持续跟踪线索时才改判为 verify。
ONE_SHOT_VERIFY_CUES = (
    "是否",
    "真的吗",
    "真假",
    "核实",
    "验证",
    "靠谱",
    "可靠吗",
    "有没有证据",
    "成立吗",
    "吗？",
    "？",
    "?",
)
RECURRING_CUES = (
    "每天",
    "每周",
    "每月",
    "持续",
    "定时",
    "监控",
    "跟踪",
    "长期",
    "一旦",
    "变化时",
)


class PipelineError(Exception):
    pass


@dataclass
class RunOptions:
    local_only: bool = False
    max_cloud_calls: int = 6
    max_cost_usd: float = 0.05
    soft_latency_s: int = 90
    max_latency_s: int = 120
    max_sources: int = 4
    approve: Callable[[dict], bool] | None = None
    cache_mode: str = "record"
    labels: dict | None = None
    write_manifest: bool = True


@dataclass
class PipelineResult:
    status: str
    intent: dict
    conclusion: dict | None
    evidence: dict | None
    run_dir: Path
    questions: list[str] = field(default_factory=list)
    retention: dict | None = None


class ToolRecorder:
    def __init__(self) -> None:
        self.items: list[dict] = []
        self._n = 0

    def add(
        self,
        capability: str,
        params: dict,
        status: str,
        latency_ms: int,
        cost_usd: float,
        error: str | None = None,
        credits: float | None = None,
        credits_source: str | None = None,
    ) -> None:
        self._n += 1
        record = {
            "call_id": f"call_{self._n}",
            "capability": capability,
            "params_redacted": params,
            "status": status,
            "latency_ms": max(0, int(latency_ms)),
            "cost_usd": round(float(cost_usd), 6),
        }
        if credits is not None:
            record["credits"] = round(float(credits), 6)
        if credits_source:
            record["credits_source"] = credits_source
        if error:
            record["error"] = error[:500]
        self.items.append(record)


def summarize_usage(tool_calls: list[dict] | None, provider_kind: str) -> dict:
    """Aggregate search/extract call counts and credits for a run manifest."""
    calls = list(tool_calls or [])
    search_calls = sum(
        1 for item in calls if item.get("capability") == "web.search"
    )
    extract_calls = sum(
        1 for item in calls if item.get("capability") == "web.fetch"
    )
    credits = round(
        sum(float(item.get("credits") or 0.0) for item in calls), 6
    )
    sources = {
        item.get("credits_source")
        for item in calls
        if item.get("credits_source")
    }
    billed_sources = sources - {"not_billed"}
    if provider_kind == "mock":
        source = "mock_zero"
    elif not billed_sources:
        source = "not_billed"
    elif billed_sources == {"provider_reported"}:
        source = "provider_reported"
    elif "provider_reported" in billed_sources:
        source = "mixed"
    else:
        source = "estimated_from_calls"
    note = {
        "mock_zero": "mock 检索不消耗 credits",
        "provider_reported": "按 Provider 返回的 usage/credits 统计",
        "mixed": "部分调用按 Provider 返回的 usage/credits，其余按调用次数估算",
        "estimated_from_calls": "Provider 未返回 usage/credits，按调用次数估算：search=1 / extract=1 credit",
        "not_billed": "未发起检索/抓取调用",
    }[source]
    return {
        "search_calls": search_calls,
        "extract_calls": extract_calls,
        "credits": credits,
        "credits_source": source,
        "credits_note": note,
    }


SCHEMA_FILES = {
    "intent": "intent-card",
    "evidence": "evidence-pack",
    "conclusion": "conclusion-card",
    "method": "method-card",
    "run-manifest": "run-manifest",
}


def _schema(name: str) -> dict:
    filename = SCHEMA_FILES.get(name, name)
    return json.loads(
        (ROOT / "schemas" / f"{filename}.schema.json").read_text(encoding="utf-8")
    )


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _host(url: str) -> str:
    return urlparse(url).netloc.lower()


def _trust(url: str) -> str:
    host = _host(url)
    if any(token in host for token in HIGH_TRUST):
        return "high"
    if any(token in host for token in LOW_TRUST):
        return "low"
    return "medium"


def _ttl(trust: str) -> int:
    return {"high": 90 * 86400, "medium": 30 * 86400, "low": 86400}[trust]


def coerce_intent_type(raw_intent: str, intent_type: str) -> tuple[str, str | None]:
    """Correct obvious monitor/verify confusion from a small planner model."""
    if intent_type != "monitor":
        return intent_type, None
    text = raw_intent.lower()
    recurring = any(cue in text for cue in RECURRING_CUES)
    verifiable = any(cue in text for cue in ONE_SHOT_VERIFY_CUES)
    if verifiable and not recurring:
        return "verify", "monitor→verify：出现一次性核验线索，且无持续跟踪线索"
    return intent_type, None


def _unique(values: list[str], limit: int) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        value = value.strip()
        if value and value not in seen:
            seen.add(value)
            result.append(value)
        if len(result) >= limit:
            break
    return result


class VerifyPipeline:
    def __init__(
        self,
        llm: OllamaClient,
        provider,
        *,
        config: Config | None = None,
        methods: list[dict] | None = None,
    ):
        self.llm = llm
        self.provider = provider
        self.config = config or Config.from_env()
        self.methods = methods if methods is not None else load_methods()
        self.method_by_id = {item["method_id"]: item for item in self.methods}
        self._recorder: ModelRecorder | None = None

    # -- entrypoint --------------------------------------------------------
    def run(self, raw_intent: str, options: RunOptions | None = None) -> PipelineResult:
        options = options or RunOptions()
        if not raw_intent.strip():
            raise PipelineError("意图不能为空")

        self.last_retention = auto_purge(
            cleanup_roots([self.config.runs_dir], ROOT),
            self.config.raw_retention_days,
        )
        started = time.monotonic()
        deadline = started + options.max_latency_s
        soft_deadline = started + options.soft_latency_s

        digest = None
        if hasattr(self.llm, "model_digest"):
            try:
                digest = self.llm.model_digest()
            except Exception:
                digest = None
        recorder = ModelRecorder(
            model=self.config.model,
            model_digest=digest,
            request_options={
                "temperature": self.config.temperature,
                "seed": self.config.seed,
                "num_ctx": self.config.num_ctx,
                "num_predict": self.config.num_predict,
                "think": self.config.think,
            },
        )
        self._recorder = recorder

        intent, type_correction = self._compile_intent(raw_intent, options)
        store = RunStore(self.config.runs_dir, intent["intent_id"])
        result = self._execute(
            intent,
            options,
            store,
            deadline,
            recorder,
            started,
            soft_deadline=soft_deadline,
            type_correction=type_correction,
        )
        result.retention = self.last_retention
        return result

    def _execute(
        self,
        intent: dict,
        options: RunOptions,
        store: RunStore,
        deadline: float,
        recorder: ModelRecorder,
        started: float,
        *,
        soft_deadline: float | None = None,
        type_correction: str | None = None,
        replay: dict | None = None,
        cache_root: Path | None = None,
        run_id: str | None = None,
    ) -> PipelineResult:
        if soft_deadline is None:
            soft_deadline = started + options.soft_latency_s
        store.write_json("intent.json", intent)
        store.trace(
            "intent",
            goal=intent["normalized_goal"],
            intent_type=intent["intent_type"],
            clarification_needed=intent["clarification_needed"],
            type_correction=type_correction,
        )

        policy: PolicyEngine | None = None
        routes: list[RouteCandidate] = []
        conclusion: dict | None = None
        cache: ProviderCache | None = None
        tools: ToolRecorder | None = None
        effective_run_id = run_id or store.dir.name
        try:
            if intent["clarification_needed"]:
                questions = [
                    item["question"]
                    for item in intent.get("ambiguities", [])
                ]
                store.trace("clarification", questions=questions)
                self._flush_models(store, recorder)
                self._write_manifest(
                    store,
                    intent,
                    "needs_clarification",
                    self.provider,
                    routes,
                    None,
                    options,
                    recorder,
                    started,
                    replay=replay,
                    policy=None,
                    cache=None,
                    tools=None,
                    run_id=effective_run_id,
                )
                return PipelineResult(
                    "needs_clarification", intent, None, None, store.dir, questions
                )

            if intent["intent_type"] != "verify":
                raise PipelineError(
                    "v0.1 只实现了核验（verify）垂直链路，"
                    f"当前意图类型为 {intent['intent_type']}。"
                    "请改写成可核验的陈述，或等待后续版本接入其他方法。"
                )

            routes = route(intent, self.methods)
            store.trace(
                "route",
                candidates=[
                    {"method_id": item.method_id, "score": item.score}
                    for item in routes
                ],
            )
            if not routes:
                raise PipelineError("没有可路由的 trial/active 方法卡")

            primary = routes[0]
            if self._needs_approval(primary.method):
                if options.approve is None or not options.approve(primary.method):
                    raise PolicyError(
                        f"方法 {primary.method_id} 风险为 "
                        f"{primary.method['metrics']['risk_level']}，未获批准"
                    )

            cache = ProviderCache(
                cache_root or (store.dir / "cache"),
                mode=options.cache_mode,
            )
            provider = CachedProvider(self.provider, cache, mode=options.cache_mode)
            policy = PolicyEngine(intent, provider.kind)
            policy.preflight()
            if policy.budget.remaining_calls < 2:
                raise PolicyError("至少需要 2 次云端调用：1 次搜索 + 1 次抓取")

            claim = intent["normalized_goal"]
            tools = ToolRecorder()
            queries = self._generate_queries(
                intent, claim, policy, options, store
            )
            results = self._search(
                queries,
                policy,
                tools,
                store,
                deadline,
                provider,
                soft_deadline=soft_deadline,
            )
            evidence_items, evidence_pack = self._fetch_and_pack(
                results,
                intent,
                policy,
                tools,
                store,
                options,
                deadline,
                provider,
                soft_deadline=soft_deadline,
            )
            store.write_json("evidence.json", evidence_pack)

            remaining = deadline - time.monotonic()
            hard_skip = remaining < 20 or time.monotonic() >= deadline
            if not evidence_items:
                if hard_skip:
                    store.trace(
                        "latency_budget_degraded",
                        stage="blocked",
                        remaining_s=round(remaining, 3),
                    )
                    conclusion = degraded_conclusion(
                        intent,
                        evidence_items,
                        evidence_pack,
                        model_name=self.config.model,
                        redactions_applied=policy.redactions_applied,
                        method_cards=self._audited_methods(include_claim=False),
                        latency_budget_s=options.max_latency_s,
                        run_id=effective_run_id,
                        replay=replay,
                    )
                else:
                    conclusion = self._blocked_conclusion(
                        intent,
                        evidence_pack,
                        policy,
                        store,
                        run_id=effective_run_id,
                        replay=replay,
                    )
            else:
                if hard_skip:
                    store.trace(
                        "latency_budget_degraded",
                        stage="verify",
                        remaining_s=round(remaining, 3),
                    )
                    conclusion = degraded_conclusion(
                        intent,
                        evidence_items,
                        evidence_pack,
                        model_name=self.config.model,
                        redactions_applied=policy.redactions_applied,
                        method_cards=self._audited_methods(),
                        latency_budget_s=options.max_latency_s,
                        run_id=effective_run_id,
                        replay=replay,
                    )
                else:
                    draft = self._verify(claim, evidence_items, deadline, store)
                    conclusion = self._assemble_conclusion(
                        intent,
                        draft,
                        evidence_items,
                        evidence_pack,
                        policy,
                        store,
                        run_id=effective_run_id,
                        replay=replay,
                    )

            self._validate(conclusion, "conclusion", "结论卡")
            store.write_json("conclusion.json", conclusion)
            store.write_text(
                "report.md",
                self._report(
                    intent,
                    conclusion,
                    evidence_items,
                    routes,
                    evidence_pack["tool_calls"],
                ),
            )
            store.trace(
                "conclusion",
                status=conclusion["status"],
                claims=len(conclusion["claims"]),
                confidence=conclusion["confidence"]["overall"],
            )
            self._flush_models(store, recorder)
            self._write_manifest(
                store,
                intent,
                conclusion["status"],
                self.provider,
                routes,
                conclusion,
                options,
                recorder,
                started,
                replay=replay,
                policy=policy,
                cache=cache,
                tools=tools,
                run_id=effective_run_id,
            )
            return PipelineResult(
                conclusion["status"],
                intent,
                conclusion,
                evidence_pack,
                store.dir,
            )
        except Exception as exc:
            store.trace("error", type=type(exc).__name__, message=str(exc)[:500])
            self._flush_models(store, recorder)
            try:
                setattr(exc, "run_dir", store.dir)
            except (AttributeError, TypeError):
                pass
            try:
                self._write_manifest(
                    store,
                    intent,
                    "error",
                    self.provider,
                    routes,
                    None,
                    options,
                    recorder,
                    started,
                    replay=replay,
                    policy=policy,
                    cache=cache,
                    tools=tools,
                    run_id=effective_run_id,
                )
            except Exception:
                pass
            raise

    def _flush_models(self, store: RunStore, recorder: ModelRecorder) -> None:
        if recorder.records:
            recorder.flush(store.dir / "model_outputs")

    def _write_manifest(
        self,
        store: RunStore,
        intent: dict,
        status: str,
        provider,
        routes: list[RouteCandidate],
        conclusion: dict | None,
        options: RunOptions,
        recorder: ModelRecorder,
        started: float,
        *,
        replay: dict | None = None,
        policy: PolicyEngine | None = None,
        cache: ProviderCache | None = None,
        tools: ToolRecorder | None = None,
        run_id: str | None = None,
    ) -> None:
        if not options.write_manifest:
            return
        refs = conclusion["audit"]["method_cards"] if conclusion else []
        method_cards = method_cards_with_hashes(self.method_by_id, refs)
        routing = None
        if routes:
            routing = {
                "primary": routes[0].method_id,
                "candidates": [
                    {"method_id": item.method_id, "score": item.score}
                    for item in routes
                ],
            }
        budget = {
            "max_calls": options.max_cloud_calls,
            "max_cost_usd": options.max_cost_usd,
            "max_sources": options.max_sources,
            "soft_latency_s": int(options.soft_latency_s),
            "max_latency_s": int(options.max_latency_s),
            "used_calls": policy.budget.calls if policy else 0,
            "used_cost_usd": round(policy.budget.cost_usd, 6) if policy else 0.0,
            "elapsed_s": round(time.monotonic() - started, 3),
        }
        cache_stats = cache.stats() if cache else {
            "dir": "cache",
            "search_entries": 0,
            "extract_entries": 0,
            "hits": 0,
            "misses": 0,
        }
        artifacts = {}
        for stem, filename in [
            ("intent", "intent.json"),
            ("evidence", "evidence.json"),
            ("conclusion", "conclusion.json"),
            ("report", "report.md"),
            ("trace", "trace.jsonl"),
        ]:
            path = store.dir / filename
            if path.exists():
                artifacts[stem] = path
        offline_capable = any(
            record.get("call") == "verify" for record in recorder.records
        )
        replay_entry = dict(replay or {})
        replay_entry["offline_capable"] = offline_capable
        manifest = build_manifest(
            run_id=run_id or store.dir.name,
            intent_id=intent["intent_id"],
            status=status,
            mode="replay"
            if replay_entry.get("replay_mode")
            else ("mock" if provider.kind == "mock" else "live"),
            created_at=intent.get("created_at"),
            completed_at=utc_now(),
            config=self.config,
            llm=self.llm,
            provider=provider,
            method_cards=method_cards,
            routing=routing,
            labels=options.labels,
            budget=budget,
            cache_stats=cache_stats,
            artifacts=artifacts,
            usage=summarize_usage(
                tools.items if tools else None,
                provider.kind if hasattr(provider, "kind") else self.provider.kind,
            ),
            replay=replay_entry,
        )
        self._validate(manifest, "run-manifest", "运行清单")
        write_manifest(store.dir, manifest)

    # -- intent ------------------------------------------------------------
    def _json_call(self, call_name: str, **kwargs) -> dict:
        started = time.monotonic()
        result = self.llm.json_call(call_name=call_name, **kwargs)
        elapsed = int((time.monotonic() - started) * 1000)
        if self._recorder is not None:
            max_tokens = kwargs.get("max_tokens")
            self._recorder.add(
                call=call_name,
                system=kwargs["system"],
                user=kwargs["user"],
                schema=kwargs["schema"],
                parsed=result,
                raw=getattr(self.llm, "last_raw", None),
                latency_ms=elapsed,
                token_counts=getattr(self.llm, "last_meta", None),
                request_overrides=(
                    {"num_predict": int(max_tokens)}
                    if max_tokens is not None
                    else None
                ),
            )
        return result

    def _compile_intent(
        self, raw_intent: str, options: RunOptions
    ) -> tuple[dict, str | None]:
        today = datetime.now(timezone.utc).date().isoformat()
        routable = [
            item for item in self.methods if item.get("status") in ROUTABLE
        ]
        try:
            decoded = self._json_call(
                "intent",
                system=INTENT_SYSTEM,
                user=intent_user(
                    raw_intent,
                    routable,
                    today=today,
                    local_only=options.local_only,
                    max_cloud_calls=options.max_cloud_calls,
                    max_cost_usd=options.max_cost_usd,
                ),
                schema=INTENT_DECODE_SCHEMA,
                validate=lambda obj: Validator(INTENT_DECODE_SCHEMA).validate(obj),
            )
        except LLMError as exc:
            message = str(exc)
            hint = ""
            if "ollama serve" not in message.lower():
                hint = (
                    "\n请确认 `ollama serve` 正在运行，且已执行 "
                    f"`ollama pull {self.config.model}`。"
                )
            raise PipelineError(f"意图编译失败：{message}{hint}") from exc

        candidate_methods = []
        for ref in decoded.get("candidate_methods", []):
            method = self.method_by_id.get(ref["method_id"])
            if method and method.get("status") in ROUTABLE:
                candidate_methods.append(
                    {
                        "method_id": ref["method_id"],
                        "version": method["version"],
                        "score": round(_clamp(float(ref["score"])), 2),
                        "reason": str(ref.get("reason") or "")[:300],
                    }
                )

        ambiguities = []
        for item in decoded.get("ambiguities", []):
            ambiguities.append(
                {
                    "question": str(item["question"]).strip()[:300],
                    "options": [
                        str(option)[:120] for option in item.get("options", [])
                    ][:6],
                    "blocking": bool(item["blocking"]),
                }
            )

        clarification = bool(decoded["clarification_needed"]) or any(
            item["blocking"] for item in ambiguities
        )
        if clarification and not ambiguities:
            ambiguities = [
                {
                    "question": "请补充任务对象、范围或允许使用的来源。",
                    "options": [],
                    "blocking": True,
                }
            ]

        suffix = datetime.now(timezone.utc).strftime("%Y%m%d") + "_" + secrets.token_hex(3)
        intent_type, type_correction = coerce_intent_type(
            raw_intent, decoded["intent_type"]
        )
        intent = {
            "schema_version": "0.1.0",
            "intent_id": f"int_{suffix}",
            "created_at": utc_now(),
            "raw_intent": raw_intent.strip()[:4000],
            "normalized_goal": str(decoded["normalized_goal"]).strip()[:500],
            "intent_type": intent_type,
            "entities": decoded.get("entities", [])[:32],
            "constraints": {
                "budget": {
                    "max_cloud_calls": options.max_cloud_calls,
                    "max_cost_usd": options.max_cost_usd,
                    "max_latency_s": options.max_latency_s,
                },
                "privacy": {
                    "sensitivity": "internal",
                    "local_only": options.local_only,
                    "redact_before_cloud": True,
                },
                "forbidden": ["生成无证据支持的事实", "未经批准的外部写入"],
            },
            "success_criteria": (
                decoded.get("success_criteria")
                or ["结论带证据引用", "区分相关性与因果性"]
            )[:10],
            "ambiguities": ambiguities[:10],
            "candidate_methods": candidate_methods[:10],
            "clarification_needed": clarification,
            "routing_confidence": round(
                _clamp(float(decoded.get("routing_confidence", 0.5))), 2
            ),
        }
        self._validate(intent, "intent", "意图卡")
        return intent, type_correction

    @staticmethod
    def _needs_approval(method: dict) -> bool:
        return (
            method.get("metrics", {}).get("risk_level") == "high"
            or bool(method.get("permissions", {}).get("writes_external"))
        )

    # -- search / fetch ----------------------------------------------------
    def _generate_queries(
        self,
        intent: dict,
        claim: str,
        policy: PolicyEngine,
        options: RunOptions,
        store: RunStore,
    ) -> list[str]:
        # Reserve at least one call for fetching.
        max_queries = max(1, min(3, policy.budget.remaining_calls - 1))
        try:
            decoded = self._json_call(
                "queries",
                system=QUERY_SYSTEM,
                user=query_user(claim, intent.get("entities", []), claim),
                schema=QUERY_SCHEMA,
                validate=lambda obj: Validator(QUERY_SCHEMA).validate(obj),
                retries=1,
            )
            queries = [
                item.strip()[:120]
                for item in decoded["queries"]
                if item.strip()
            ]
        except LLMError:
            queries = [claim]
        if not queries:
            queries = [claim]
        queries = _unique(queries, max_queries)
        store.trace("query_plan", queries=queries)
        return queries

    def _search(
        self,
        queries: list[str],
        policy: PolicyEngine,
        recorder: ToolRecorder,
        store: RunStore,
        deadline: float,
        provider,
        *,
        soft_deadline: float | None = None,
    ) -> list[SearchResult]:
        results: list[SearchResult] = []
        seen: set[str] = set()
        for query in queries:
            now = time.monotonic()
            if soft_deadline is not None and now >= soft_deadline:
                store.trace("latency_soft_budget_stop", stage="search")
                break
            if now > deadline:
                store.trace("latency_hard_budget_stop", stage="search")
                break
            if policy.budget.remaining_calls < 1:
                break
            safe_query = policy.sanitize(query)
            try:
                policy.budget.spend(1, provider.cost_per_search)
            except PolicyError as exc:
                store.trace("budget_stop", stage="search", error=str(exc))
                break

            started = time.monotonic()
            status = "ok"
            error = None
            try:
                hits = provider.search(safe_query, max_results=5)
            except CacheMissError:
                raise
            except ProviderError as exc:
                hits = []
                status = "error"
                error = str(exc)
            elapsed = int((time.monotonic() - started) * 1000)
            usage = getattr(provider, "last_usage", None) or {}
            if status == "error":
                credits = 0.0
                credits_source = (
                    "mock_zero"
                    if getattr(provider, "kind", None) == "mock"
                    else "not_billed"
                )
            else:
                credits = float(usage.get("credits") or 0.0)
                credits_source = usage.get("source") or (
                    "mock_zero"
                    if getattr(provider, "kind", None) == "mock"
                    else "estimated_from_calls"
                )
            recorder.add(
                "web.search",
                {"query": safe_query},
                status,
                elapsed,
                provider.cost_per_search,
                error,
                credits=credits,
                credits_source=credits_source,
            )
            store.trace(
                "search",
                query=safe_query,
                status=status,
                results=len(hits),
                error=error,
            )
            for hit in hits:
                if hit.url not in seen:
                    seen.add(hit.url)
                    results.append(hit)
            if status == "error":
                break
        return results

    def _select_sources(
        self, results: list[SearchResult], limit: int
    ) -> list[SearchResult]:
        ordered = sorted(results, key=lambda item: (-item.score, item.url))
        selected: list[SearchResult] = []
        hosts: set[str] = set()
        for item in ordered:
            host = _host(item.url)
            if host in hosts:
                continue
            hosts.add(host)
            selected.append(item)
            if len(selected) >= limit:
                return selected
        for item in ordered:
            if item not in selected:
                selected.append(item)
                if len(selected) >= limit:
                    break
        return selected[:limit]

    def _fetch_and_pack(
        self,
        results: list[SearchResult],
        intent: dict,
        policy: PolicyEngine,
        recorder: ToolRecorder,
        store: RunStore,
        options: RunOptions,
        deadline: float,
        provider,
        *,
        soft_deadline: float | None = None,
    ) -> tuple[list[dict], dict]:
        fetch_limit = min(options.max_sources, policy.budget.remaining_calls)
        selected = self._select_sources(results, fetch_limit) if fetch_limit else []
        evidence: list[dict] = []
        missing: list[str] = ["未检索到结果"] if not results else []

        for result in selected:
            now = time.monotonic()
            if soft_deadline is not None and now >= soft_deadline:
                store.trace("latency_soft_budget_stop", stage="fetch")
                break
            if now > deadline:
                store.trace("latency_hard_budget_stop", stage="fetch")
                break
            if policy.budget.remaining_calls < 1:
                missing.append(result.url)
                continue
            try:
                policy.budget.spend(1, provider.cost_per_extract)
            except PolicyError:
                missing.append(result.url)
                break

            started = time.monotonic()
            status = "ok"
            error = None
            page: Page | None = None
            try:
                pages = provider.extract([result.url], {result.url: result.title})
                page = pages[0] if pages else None
                if page is None or not page.content.strip():
                    status = "partial"
                    error = "未提取到正文"
            except CacheMissError:
                raise
            except ProviderError as exc:
                status = "error"
                error = str(exc)
            elapsed = int((time.monotonic() - started) * 1000)
            usage = getattr(provider, "last_usage", None) or {}
            if status == "error":
                credits = 0.0
                credits_source = (
                    "mock_zero"
                    if getattr(provider, "kind", None) == "mock"
                    else "not_billed"
                )
            else:
                credits = float(usage.get("credits") or 0.0)
                credits_source = usage.get("source") or (
                    "mock_zero"
                    if getattr(provider, "kind", None) == "mock"
                    else "estimated_from_calls"
                )
            recorder.add(
                "web.fetch",
                {"url": result.url},
                status,
                elapsed,
                provider.cost_per_extract,
                error,
                credits=credits,
                credits_source=credits_source,
            )
            store.trace(
                "fetch",
                url=result.url,
                status=status,
                chars=len(page.content) if page else 0,
                error=error,
            )
            if page is None or not page.content.strip():
                missing.append(result.url)
                continue

            trust = _trust(result.url)
            evidence_id = f"ev_{len(evidence) + 1}"
            content = page.content.strip()
            item = {
                "evidence_id": evidence_id,
                "source_type": "web",
                "uri": result.url,
                "title": (page.title or result.title)[:300],
                "retrieved_at": utc_now(),
                "content_hash": "sha256:" + hashlib.sha256(content.encode()).hexdigest(),
                "excerpt": re.sub(r"\s+", " ", content)[:1200],
                "full_ref": store.write_raw(evidence_id, content),
                "retrieved_by": f"web.fetch#{recorder.items[-1]['call_id']}",
                "trust": trust,
                "ttl_s": _ttl(trust),
                "conflicts_with": [],
                "notes": "自动抓取，未人工复核",
            }
            published = result.published_at or page.published_at
            if published:
                item["published_at"] = published
            evidence.append(item)

        pack = {
            "schema_version": "0.1.0",
            "evidence_pack_id": "evp_" + intent["intent_id"][4:],
            "intent_id": intent["intent_id"],
            "created_at": utc_now(),
            "items": evidence,
            "tool_calls": recorder.items,
            "redactions": policy.redactions,
            "coverage": {
                "requested": len(selected),
                "returned": len(evidence),
                "missing": _unique(missing, 10),
            },
            "notes": "v0.1 自动抓取证据包；原文保存在 raw/ 下。",
        }
        self._validate(pack, "evidence", "证据包")
        return evidence, pack

    # -- verification ------------------------------------------------------
    def _verify(
        self,
        claim: str,
        evidence: list[dict],
        deadline: float,
        store: RunStore,
    ) -> dict:
        self._check_deadline(deadline)
        as_of = datetime.now(timezone.utc).date().isoformat()
        try:
            draft = self._json_call(
                "verify",
                system=VERIFY_SYSTEM,
                user=verify_user(claim, evidence, as_of=as_of),
                schema=VERIFY_SCHEMA,
                validate=lambda obj: Validator(VERIFY_SCHEMA).validate(obj),
                max_tokens=self.config.verify_num_predict,
            )
        except LLMError as exc:
            raise PipelineError(f"核验失败：{exc}") from exc
        store.trace("verify", claims=len(draft.get("claims", [])))
        return draft

    def _assemble_conclusion(
        self,
        intent: dict,
        draft: dict,
        evidence: list[dict],
        evidence_pack: dict,
        policy: PolicyEngine,
        store: RunStore,
        *,
        run_id: str | None = None,
        replay: dict | None = None,
    ) -> dict:
        conclusion = assemble_conclusion(
            intent,
            draft,
            evidence,
            evidence_pack,
            model_name=self.config.model,
            redactions_applied=policy.redactions_applied,
            method_cards=self._audited_methods(),
            run_id=run_id,
            replay=replay,
        )
        store.trace(
            "assemble_conclusion",
            status=conclusion["status"],
            gaps=len(conclusion["gaps"]),
        )
        return conclusion

    def _blocked_conclusion(
        self,
        intent: dict,
        evidence_pack: dict,
        policy: PolicyEngine,
        store: RunStore,
        *,
        run_id: str | None = None,
        replay: dict | None = None,
    ) -> dict:
        conclusion = blocked_conclusion(
            intent,
            evidence_pack,
            model_name=self.config.model,
            redactions_applied=policy.redactions_applied,
            method_cards=self._audited_methods(include_claim=False),
            run_id=run_id,
            replay=replay,
        )
        store.trace("blocked", gaps=conclusion["gaps"])
        return conclusion

    def _audited_methods(self, include_claim: bool = True) -> list[dict]:
        ids = ["m_search_expand", "m_web_search", "m_web_fetch"]
        if include_claim:
            ids.insert(0, "m_claim_verify")
        cards = []
        for method_id in ids:
            method = self.method_by_id.get(method_id)
            if method:
                cards.append(
                    {"method_id": method_id, "version": method["version"]}
                )
        return cards

    # -- helpers -----------------------------------------------------------
    def _validate(self, value: dict, schema_name: str, label: str) -> None:
        try:
            Validator(_schema(schema_name)).validate(value)
        except SchemaError as exc:
            raise PipelineError(f"{label}未通过 Schema 校验：{exc}") from exc

    @staticmethod
    def _check_deadline(deadline: float) -> None:
        if time.monotonic() > deadline:
            raise PipelineError("已超出意图设定的延迟预算")

    def _report(
        self,
        intent: dict,
        conclusion: dict,
        evidence: list[dict],
        routes: list[RouteCandidate],
        tool_calls: list[dict] | None = None,
    ) -> str:
        return render_report(
            intent,
            conclusion,
            evidence,
            primary_method=routes[0].method_id if routes else None,
            tool_calls=tool_calls,
        )
