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

from ..config import ROOT, Config
from ..llm import LLMError, OllamaClient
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
    max_latency_s: int = 600
    max_sources: int = 4
    approve: Callable[[dict], bool] | None = None


@dataclass
class PipelineResult:
    status: str
    intent: dict
    conclusion: dict | None
    evidence: dict | None
    run_dir: Path
    questions: list[str] = field(default_factory=list)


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
        if error:
            record["error"] = error[:500]
        self.items.append(record)


SCHEMA_FILES = {
    "intent": "intent-card",
    "evidence": "evidence-pack",
    "conclusion": "conclusion-card",
    "method": "method-card",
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

    # -- entrypoint --------------------------------------------------------
    def run(self, raw_intent: str, options: RunOptions | None = None) -> PipelineResult:
        options = options or RunOptions()
        if not raw_intent.strip():
            raise PipelineError("意图不能为空")

        started = time.monotonic()
        deadline = started + options.max_latency_s

        intent, type_correction = self._compile_intent(raw_intent, options)
        store = RunStore(self.config.runs_dir, intent["intent_id"])
        store.write_json("intent.json", intent)
        store.trace(
            "intent",
            goal=intent["normalized_goal"],
            intent_type=intent["intent_type"],
            clarification_needed=intent["clarification_needed"],
            type_correction=type_correction,
        )

        try:
            if intent["clarification_needed"]:
                questions = [
                    item["question"]
                    for item in intent.get("ambiguities", [])
                ]
                store.trace("clarification", questions=questions)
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

            policy = PolicyEngine(intent, self.provider.kind)
            policy.preflight()
            if policy.budget.remaining_calls < 2:
                raise PolicyError("至少需要 2 次云端调用：1 次搜索 + 1 次抓取")

            recorder = ToolRecorder()
            claim = intent["normalized_goal"]
            queries = self._generate_queries(
                intent, claim, policy, options, store
            )
            results = self._search(
                queries, policy, recorder, store, deadline
            )
            evidence_items, evidence_pack = self._fetch_and_pack(
                results, intent, policy, recorder, store, options, deadline
            )
            store.write_json("evidence.json", evidence_pack)

            if not evidence_items:
                conclusion = self._blocked_conclusion(
                    intent, evidence_pack, policy, store
                )
            else:
                draft = self._verify(claim, evidence_items, deadline, store)
                conclusion = self._assemble_conclusion(
                    intent, draft, evidence_items, evidence_pack, policy, store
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
            return PipelineResult(
                conclusion["status"],
                intent,
                conclusion,
                evidence_pack,
                store.dir,
            )
        except Exception as exc:
            store.trace("error", type=type(exc).__name__, message=str(exc)[:500])
            raise

    # -- intent ------------------------------------------------------------
    def _compile_intent(
        self, raw_intent: str, options: RunOptions
    ) -> tuple[dict, str | None]:
        today = datetime.now(timezone.utc).date().isoformat()
        routable = [
            item for item in self.methods if item.get("status") in ROUTABLE
        ]
        try:
            decoded = self.llm.json_call(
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
            decoded = self.llm.json_call(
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
    ) -> list[SearchResult]:
        results: list[SearchResult] = []
        seen: set[str] = set()
        for query in queries:
            self._check_deadline(deadline)
            if policy.budget.remaining_calls < 1:
                break
            safe_query = policy.sanitize(query)
            try:
                policy.budget.spend(1, self.provider.cost_per_search)
            except PolicyError as exc:
                store.trace("budget_stop", stage="search", error=str(exc))
                break

            started = time.monotonic()
            status = "ok"
            error = None
            try:
                hits = self.provider.search(safe_query, max_results=5)
            except ProviderError as exc:
                hits = []
                status = "error"
                error = str(exc)
            elapsed = int((time.monotonic() - started) * 1000)
            recorder.add(
                "web.search",
                {"query": safe_query},
                status,
                elapsed,
                self.provider.cost_per_search,
                error,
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
    ) -> tuple[list[dict], dict]:
        fetch_limit = min(options.max_sources, policy.budget.remaining_calls)
        selected = self._select_sources(results, fetch_limit) if fetch_limit else []
        evidence: list[dict] = []
        missing: list[str] = ["未检索到结果"] if not results else []

        for result in selected:
            self._check_deadline(deadline)
            if policy.budget.remaining_calls < 1:
                missing.append(result.url)
                continue
            try:
                policy.budget.spend(1, self.provider.cost_per_extract)
            except PolicyError:
                missing.append(result.url)
                break

            started = time.monotonic()
            status = "ok"
            error = None
            page: Page | None = None
            try:
                pages = self.provider.extract([result.url], {result.url: result.title})
                page = pages[0] if pages else None
                if page is None or not page.content.strip():
                    status = "partial"
                    error = "未提取到正文"
            except ProviderError as exc:
                status = "error"
                error = str(exc)
            elapsed = int((time.monotonic() - started) * 1000)
            recorder.add(
                "web.fetch",
                {"url": result.url},
                status,
                elapsed,
                self.provider.cost_per_extract,
                error,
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
        try:
            draft = self.llm.json_call(
                system=VERIFY_SYSTEM,
                user=verify_user(claim, evidence, as_of=utc_now()),
                schema=VERIFY_SCHEMA,
                validate=lambda obj: Validator(VERIFY_SCHEMA).validate(obj),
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
    ) -> dict:
        valid_ids = {item["evidence_id"] for item in evidence}
        trust_by_id = {item["evidence_id"]: item["trust"] for item in evidence}
        low_trust_only: list[str] = []
        claims = []
        seen_text: set[str] = set()
        for raw in draft.get("claims", [])[:6]:
            text = str(raw.get("text", "")).strip()[:1000]
            if not text or text in seen_text:
                continue
            seen_text.add(text)

            status = raw.get("status", "unsupported")
            confidence = _clamp(float(raw.get("confidence", 0.0)))
            refs = [
                ref
                for ref in raw.get("evidence_refs", [])
                if ref in valid_ids
            ]
            gap = str(raw.get("gap_reason") or "").strip()[:500]

            if status in {"supported", "conflicting"} and not refs:
                status = "unsupported"
                gap = gap or "模型未给出有效证据引用"
                confidence = min(confidence, 0.3)
            if status == "unsupported":
                refs = []
                gap = gap or "现有证据不足"
            elif refs and all(trust_by_id[ref] == "low" for ref in refs):
                confidence = min(confidence, 0.45)
                low_trust_only.append(text[:40])

            claim = {
                "claim_id": f"c{len(claims) + 1}",
                "text": text,
                "status": status,
                "confidence": round(confidence, 2),
                "evidence_refs": refs,
            }
            if status == "unsupported":
                claim["gap_reason"] = gap
            claims.append(claim)

        if not claims:
            claims = [
                {
                    "claim_id": "c1",
                    "text": "未能从证据中形成可核验的陈述。",
                    "status": "unsupported",
                    "confidence": 0.0,
                    "evidence_refs": [],
                    "gap_reason": "模型未产出可核验主张",
                }
            ]

        gaps = [str(item).strip()[:300] for item in draft.get("gaps", []) if str(item).strip()]
        for claim in claims:
            if claim["status"] == "unsupported":
                gaps.append(claim["gap_reason"])
        for url in evidence_pack["coverage"]["missing"]:
            gaps.append(f"来源不可用：{url}")
        if len(evidence) < 2:
            gaps.append(f"仅获取到 {len(evidence)} 条证据，交叉验证不足")
        if low_trust_only:
            gaps.append(
                "以下主张仅由低可信来源支持，置信度已下调："
                + "；".join(low_trust_only[:3])
            )
        gaps = _unique(gaps, 10)

        if any(claim["status"] != "supported" for claim in claims) or gaps:
            status = "partial"
        else:
            status = "ok"

        overall = _clamp(float(draft.get("overall_confidence", 0.5)))
        if any(claim["status"] == "unsupported" for claim in claims):
            overall = min(overall, 0.6)
        basis = str(draft.get("confidence_basis") or "").strip()[:500]
        if not basis:
            basis = "基于证据数量、来源可信度与一致性；未做统计校准"

        conclusion_text = str(draft.get("conclusion") or "").strip()[:4000]
        if not conclusion_text:
            supported = [
                claim["text"] for claim in claims if claim["status"] == "supported"
            ]
            conclusion_text = "；".join(supported) or "证据不足，未能形成结论。"

        ttl = min(item["ttl_s"] for item in evidence)
        suffix = intent["intent_id"][4:]

        conclusion = {
            "schema_version": "0.1.0",
            "conclusion_id": f"con_{suffix}",
            "intent_id": intent["intent_id"],
            "created_at": utc_now(),
            "status": status,
            "conclusion": conclusion_text,
            "claims": claims,
            "confidence": {
                "overall": round(overall, 2),
                "basis": basis,
                "calibration": "weak",
            },
            "freshness": {
                "as_of": utc_now(),
                "ttl_s": int(ttl),
                "stale": False,
                "note": f"TTL 取 {len(evidence)} 条证据的最小值；v0.1 不自动重新抓取。",
            },
            "gaps": gaps,
            "options": self._options(status, gaps),
            "appeal": {
                "channel": "本地审计日志 + 人工复核队列",
                "instructions": (
                    "若结论与你的判断不符，用 audit.trace_id 打开证据包，"
                    "标记具体 claim_id 并附反例来源；系统生成复核任务，不直接改写原结论。"
                ),
                "deadline_days": 30,
            },
            "audit": {
                "trace_id": f"trc_{suffix}",
                "evidence_pack_id": evidence_pack["evidence_pack_id"],
                "method_cards": self._audited_methods(),
                "models": [
                    {"role": "planner", "name": self.config.model},
                    {"role": "verifier", "name": self.config.model},
                ],
                "redactions_applied": policy.redactions_applied,
                "replayable": True,
            },
            "value_judgment_deferred": True,
        }
        store.trace("assemble_conclusion", status=status, gaps=len(gaps))
        return conclusion

    def _blocked_conclusion(
        self,
        intent: dict,
        evidence_pack: dict,
        policy: PolicyEngine,
        store: RunStore,
    ) -> dict:
        suffix = intent["intent_id"][4:]
        gaps = _unique(
            [
                "未获得可用于核验的正文",
                *[
                    f"来源不可用：{url}"
                    for url in evidence_pack["coverage"]["missing"]
                ],
            ],
            10,
        )
        conclusion = {
            "schema_version": "0.1.0",
            "conclusion_id": f"con_{suffix}",
            "intent_id": intent["intent_id"],
            "created_at": utc_now(),
            "status": "blocked",
            "conclusion": "没有获得可用证据，无法形成可审计的结论。请缩小问题范围或提供具体来源后重试。",
            "claims": [
                {
                    "claim_id": "c1",
                    "text": "当前证据不足，无法判断该主张是否成立。",
                    "status": "unsupported",
                    "confidence": 0.0,
                    "evidence_refs": [],
                    "gap_reason": "未获取到可引用的正文证据",
                }
            ],
            "confidence": {
                "overall": 0.0,
                "basis": "无可用证据",
                "calibration": "uncalibrated",
            },
            "freshness": {
                "as_of": utc_now(),
                "ttl_s": 0,
                "stale": False,
                "note": "无证据可计算 TTL",
            },
            "gaps": gaps,
            "options": self._options("blocked", gaps),
            "appeal": {
                "channel": "本地审计日志 + 人工复核队列",
                "instructions": "打开 evidence.json 查看抓取失败原因；补充来源后重新运行。",
                "deadline_days": 30,
            },
            "audit": {
                "trace_id": f"trc_{suffix}",
                "evidence_pack_id": evidence_pack["evidence_pack_id"],
                "method_cards": self._audited_methods(include_claim=False),
                "models": [
                    {"role": "planner", "name": self.config.model},
                    {"role": "verifier", "name": self.config.model},
                ],
                "redactions_applied": policy.redactions_applied,
                "replayable": True,
            },
            "value_judgment_deferred": True,
        }
        store.trace("blocked", gaps=gaps)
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

    @staticmethod
    def _options(status: str, gaps: list[str]) -> list[dict]:
        if status == "blocked":
            return [
                {
                    "label": "缩小问题范围",
                    "description": "把主张改成更具体、可检索的陈述后重试。",
                    "action": "改写意图并重新运行 run 命令。",
                    "risk": "low",
                    "requires_approval": False,
                },
                {
                    "label": "提供具体来源",
                    "description": "给出至少一个可公开访问的 URL 或文献编号。",
                    "action": "附加 URL 后重新核验。",
                    "risk": "low",
                    "requires_approval": False,
                },
            ]

        options = [
            {
                "label": "查看原始证据",
                "description": "打开证据包与 raw/ 原文，逐条核对引用。",
                "action": "读取本次 run 目录下的 evidence.json 与 raw/*.txt。",
                "risk": "low",
                "requires_approval": False,
            }
        ]
        if status == "partial":
            options.insert(
                0,
                {
                    "label": "继续查证缺口",
                    "description": (
                        "针对未解决项追加检索；当前缺口："
                        + "；".join(gaps[:2])
                    ),
                    "action": "扩大检索式或补充来源后重新运行同一意图。",
                    "cost_estimate": "约 0.01-0.03 美元 / 1-3 分钟",
                    "risk": "low",
                    "requires_approval": False,
                },
            )
            options.insert(
                1,
                {
                    "label": "采用谨慎表述",
                    "description": "只使用已支持的主张，并在文本中标注不确定性。",
                    "action": "调用 m_draft + m_citation，生成带引用的段落。",
                    "risk": "low",
                    "requires_approval": False,
                },
            )
        elif status == "ok":
            options.insert(
                0,
                {
                    "label": "采用结论并引用来源",
                    "description": "按结论卡中的主张与引用生成可发布文本。",
                    "action": "调用 m_draft + m_citation。",
                    "risk": "low",
                    "requires_approval": False,
                },
            )
        return options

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
        lines = [
            "# 结论卡",
            "",
            f"- 意图：{intent['raw_intent']}",
            f"- 状态：**{conclusion['status']}**",
            f"- 置信度：{conclusion['confidence']['overall']:.2f}",
            f"- 路由首选：{routes[0].method_id if routes else '无'}",
            "",
            "## 结论",
            "",
            conclusion["conclusion"],
            "",
            "## 主张",
            "",
        ]
        for claim in conclusion["claims"]:
            refs = ", ".join(claim["evidence_refs"]) or "无"
            line = (
                f"- `{claim['claim_id']}` [{claim['status']} "
                f"{claim['confidence']:.2f}] {claim['text']}（证据：{refs}）"
            )
            if claim.get("gap_reason"):
                line += f" — 缺口：{claim['gap_reason']}"
            lines.append(line)

        lines.extend(["", "## 证据", ""])
        for item in evidence:
            lines.append(
                f"- `{item['evidence_id']}` [{item['trust']}] "
                f"{item.get('title') or item['uri']} — {item['uri']}"
            )

        if conclusion.get("gaps"):
            lines.extend(["", "## 缺口", ""])
            lines.extend(f"- {gap}" for gap in conclusion["gaps"])

        lines.extend(["", "## 可执行选项", ""])
        for option in conclusion["options"]:
            lines.append(
                f"- **{option['label']}**（风险 {option['risk']}）："
                f"{option['description']} → {option['action']}"
            )

        tool_calls = tool_calls or []
        lines.extend(["", "## 成本与延迟（工具层，不含模型推理）", ""])
        if tool_calls:
            total_cost = sum(float(item.get("cost_usd", 0.0)) for item in tool_calls)
            total_latency = sum(int(item.get("latency_ms", 0)) for item in tool_calls)
            lines.append(
                f"- 合计 {len(tool_calls)} 次调用，成本 ${total_cost:.4f}，"
                f"耗时 {total_latency / 1000:.2f}s"
            )
            for item in tool_calls:
                lines.append(
                    f"- `{item['call_id']}` {item['capability']} "
                    f"[{item['status']}] {item['latency_ms']}ms "
                    f"${item['cost_usd']:.4f}"
                )
        else:
            lines.append("- 无工具调用")

        lines.extend(
            [
                "",
                "## 审计",
                "",
                f"- trace: `{conclusion['audit']['trace_id']}`",
                f"- evidence pack: `{conclusion['audit']['evidence_pack_id']}`",
                "- 方法卡："
                + ", ".join(
                    f"{ref['method_id']}@{ref['version']}"
                    for ref in conclusion["audit"]["method_cards"]
                ),
                "- 说明：v0.1 执行的是核验垂直链路；方法卡用于路由与审计。",
                "",
            ]
        )
        return "\n".join(lines)
