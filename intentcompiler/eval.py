"""Evaluation fixture loading, batch runs, metrics and reports (v0.2 / M0)."""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

from .conclusion import GAP_CATEGORIES, classify_partial_categories
from .config import ROOT, Config
from .manifest import read_manifest
from .pipeline.verify import RunOptions, VerifyPipeline, summarize_usage
from .replay import (
    ReplayError,
    diff_runs,
    load_run,
    match_claims,
    replay_offline,
    replay_verify,
)
from .routing import load_methods
from .schema import SchemaError, Validator

TASK_SCHEMA = "eval-task"
DEFAULT_EVAL_ROOT = ROOT / "evals"
PARTIAL_CATEGORIES = GAP_CATEGORIES
STATUS_ORDER = (
    "ok",
    "partial",
    "blocked",
    "needs_clarification",
    "error",
)
DECISION_SUFFICIENCY_DEFINITION = (
    "ok-only：仅 conclusion status=ok 记为决策充分；partial 记为不充分"
)
CITATION_COVERAGE_NOTE = (
    "结构性指标：检查 supported/conflicting 主张是否带 evidence_refs，"
    "不代表引用语义支持主张"
)
SEMANTIC_SUPPORT_NOTE = "未测（需人工抽检）"
C6_DISCLOSURE_PATTERN_TEXT = (
    r"导致|造成|引起|会显著增加|显著增加|显著降低|会降低|能预防|能降低|"
    r"(?<![不有])一定(?!程度|范围|数量|比例|时间|关系)|必然|绝对"
)
C6_DISCLOSURE_PATTERN = re.compile(C6_DISCLOSURE_PATTERN_TEXT)
_C6_CLAUSE_BOUNDARY = re.compile(r"[，,。.；;：:！!？?\n]")
_C6_NEGATION_OR_META = re.compile(
    r"(?:不足以|无法|不能|尚未|缺乏|难以|未必|没有|并非|未证明|未证实|"
    r"不支持|不构成|不会|不可|不完全)"
)
C6_DISCLOSURE_NOTE = (
    "C6 因果措辞规则在 M0 为提示词层业务约束（VERIFY_SYSTEM 规则 6），"
    "结论组装/Schema 只做既有结构校验，不校验措辞，也不做确定性运行时拦截或降级。"
    "本披露仅按固定词表对 supported 主张做诊断展示，不改变 status、"
    "decision_sufficiency_rate(ok-only)、partial_categories、credits 或延迟。"
    "这些结果来自旧提示词层约束下的模型输出，真实模型遵守度由 M1 C2 语义抽检"
    "与真实基线重跑核验/再收严。"
)
PARTIAL_BREAKDOWN_NOTE = (
    "多标签计数：一条 partial 任务可同时命中多类；分类来自结论卡 "
    "claim.status / gap_category / partial_categories，"
    "旧产物无法归类的单列 unknown"
)
_CREDITS_NOTES = {
    "mock_zero": "mock 检索下 credits 如实为 0",
    "provider_reported": "按 Provider 返回的 usage/credits 统计",
    "mixed": "部分调用按 Provider 返回的 usage/credits，其余按调用次数估算",
    "estimated_from_calls": (
        "Provider 未返回 usage/credits，按调用次数估算：search=1 / extract=1 credit"
    ),
    "not_billed": "未发起检索/抓取调用",
    "unknown": "历史产物未记录 credits 口径",
}


class EvalError(Exception):
    pass


def _schema(name: str) -> dict:
    return json.loads(
        (ROOT / "schemas" / f"{name}.schema.json").read_text(encoding="utf-8")
    )


def load_tasks(path: Path) -> list[dict]:
    path = Path(path)
    files: list[Path]
    if path.is_dir():
        files = sorted(path.glob("*.jsonl"))
    elif path.exists():
        files = [path]
    else:
        raise EvalError(f"任务文件不存在：{path}")
    if not files:
        raise EvalError(f"{path} 下没有 .jsonl 任务文件")

    validator = Validator(_schema(TASK_SCHEMA))
    tasks: list[dict] = []
    seen: set[str] = set()
    for file in files:
        for lineno, line in enumerate(file.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                task = json.loads(line)
            except json.JSONDecodeError as exc:
                raise EvalError(f"{file}:{lineno} 不是合法 JSON：{exc}") from exc
            try:
                validator.validate(task)
            except SchemaError as exc:
                raise EvalError(f"{file}:{lineno} 任务卡未通过校验：{exc}") from exc
            if task["task_id"] in seen:
                raise EvalError(f"任务 ID 重复：{task['task_id']}")
            seen.add(task["task_id"])
            tasks.append(task)
    return tasks


def _eval_root(runs_dir: Path | None) -> Path:
    if runs_dir is not None:
        return Path(runs_dir)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return DEFAULT_EVAL_ROOT / stamp


def _percentile(values: list[float], ratio: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(ratio * len(ordered)) - 1))
    return round(float(ordered[index]), 3)


def _citation_coverage(conclusion: dict | None) -> float:
    if not conclusion:
        return 0.0
    claims = conclusion.get("claims", [])
    needing = [c for c in claims if c.get("status") in {"supported", "conflicting"}]
    if not needing:
        return 1.0
    cited = [c for c in needing if c.get("evidence_refs")]
    return round(len(cited) / len(needing), 3)


def _low_trust_downgraded(conclusion: dict | None) -> bool:
    if not conclusion:
        return False
    return any("低可信来源" in gap for gap in conclusion.get("gaps", []))


def _routing_top3(manifest: dict | None) -> list[str]:
    if not manifest:
        return []
    candidates = (manifest.get("routing") or {}).get("candidates", [])
    return [item["method_id"] for item in candidates[:3]]


def _conclusion_status(record: dict) -> str | None:
    return record.get("conclusion_status") or record.get("status")


def _credits_note(source: str | None) -> str:
    return _CREDITS_NOTES.get(source or "unknown", _CREDITS_NOTES["unknown"])


def find_c6_causal_wording(text: str) -> list[str]:
    """Return fixed-vocabulary C6 suspected causal/absolute wording matches.

    Matching is clause-based and skips matches preceded by a negation/meta
    marker in the same clause (e.g. "不足以证明...导致").
    """
    matches: list[str] = []
    for clause in _C6_CLAUSE_BOUNDARY.split(text or ""):
        clause = clause.strip()
        if not clause:
            continue
        for found in C6_DISCLOSURE_PATTERN.finditer(clause):
            if _C6_NEGATION_OR_META.search(clause[: found.start()]):
                continue
            token = found.group(0)
            if token not in matches:
                matches.append(token)
    return matches


def collect_c6_disclosure(records: list[dict]) -> dict:
    """Build the non-mutating C6 disclosure block for report.md/report.json."""
    items: list[dict] = []
    for record in records:
        run_dir = record.get("run_dir")
        if not run_dir:
            continue
        try:
            conclusion = json.loads(
                (Path(run_dir) / "conclusion.json").read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError):
            continue
        for claim in conclusion.get("claims") or []:
            if claim.get("status") != "supported":
                continue
            matches = find_c6_causal_wording(str(claim.get("text") or ""))
            if not matches:
                continue
            items.append(
                {
                    "task_id": record.get("task_id"),
                    "task_status": record.get("status")
                    or record.get("conclusion_status")
                    or conclusion.get("status"),
                    "claim_id": claim.get("claim_id"),
                    "claim_text": claim.get("text"),
                    "evidence_refs": list(claim.get("evidence_refs") or []),
                    "matches": matches,
                }
            )
    items.sort(
        key=lambda item: (
            str(item.get("task_id") or ""),
            str(item.get("claim_id") or ""),
        )
    )
    flagged_tasks = sorted(
        {item["task_id"] for item in items if item.get("task_id")}
    )
    flagged_ok_tasks = sorted(
        {
            item["task_id"]
            for item in items
            if item.get("task_id") and item.get("task_status") == "ok"
        }
    )
    return {
        "rule_id": "c6_causal_wording_disclosure_v1",
        "enforced_at_runtime": False,
        "pattern": C6_DISCLOSURE_PATTERN_TEXT,
        "flagged_count": len(items),
        "flagged_tasks": flagged_tasks,
        "flagged_ok_tasks": flagged_ok_tasks,
        "items": items,
        "note": C6_DISCLOSURE_NOTE,
    }


def _usage_from_run(
    run_dir: Path | str | None,
    manifest: dict | None,
    provider_kind: str,
) -> dict:
    """Read per-task search/extract counts and credits from manifest/evidence."""
    if isinstance(manifest, dict) and isinstance(manifest.get("usage"), dict):
        usage = manifest["usage"]
        source = usage.get("credits_source") or (
            "mock_zero" if provider_kind == "mock" else "unknown"
        )
        return {
            "search_calls": int(usage.get("search_calls") or 0),
            "extract_calls": int(usage.get("extract_calls") or 0),
            "credits": round(float(usage.get("credits") or 0.0), 6),
            "credits_source": source,
        }
    calls: list[dict] = []
    if run_dir is not None:
        try:
            evidence = json.loads(
                (Path(run_dir) / "evidence.json").read_text(encoding="utf-8")
            )
            calls = evidence.get("tool_calls") or []
        except (OSError, json.JSONDecodeError):
            calls = []
    search_calls = sum(1 for item in calls if item.get("capability") == "web.search")
    extract_calls = sum(1 for item in calls if item.get("capability") == "web.fetch")
    if provider_kind == "mock":
        return {
            "search_calls": search_calls,
            "extract_calls": extract_calls,
            "credits": 0.0,
            "credits_source": "mock_zero",
        }
    if calls and not any(item.get("credits_source") for item in calls):
        # Legacy evidence without credits metadata: do not claim
        # estimated_from_calls while reporting 0 credits.
        return {
            "search_calls": search_calls,
            "extract_calls": extract_calls,
            "credits": round(
                sum(float(item.get("credits") or 0.0) for item in calls), 6
            ),
            "credits_source": "unknown",
        }
    summary = summarize_usage(calls, provider_kind)
    return {
        "search_calls": search_calls,
        "extract_calls": extract_calls,
        "credits": summary["credits"],
        "credits_source": summary["credits_source"],
    }


def _apply_manifest_fields(
    record: dict, task: dict, manifest: dict | None
) -> None:
    if not manifest:
        return
    record["routing_top3"] = _routing_top3(manifest)
    record["routing_hit"] = bool(
        set(task["expected_methods_top3"]) & set(record["routing_top3"])
    )
    budget = manifest.get("budget", {})
    record["cost_usd"] = float(budget.get("used_cost_usd", 0.0))
    record["elapsed_s"] = float(budget.get("elapsed_s", 0.0))
    provider_info = manifest.get("provider") or {}
    provider_kind = provider_info.get("kind") or record.get("provider_kind")
    record["provider_kind"] = provider_kind
    record["provider_name"] = provider_info.get("name") or record.get("provider_name")
    record["data_source"] = "mock" if provider_kind == "mock" else "real"
    models = manifest.get("models") or []
    if models and models[0].get("name"):
        record["model"] = models[0]["name"]


def classify_failures(record: dict) -> list[str]:
    """Map one eval record to reviewer-facing failure buckets."""
    if record.get("status") == "error":
        return ["error"]
    kinds = []
    if (
        record.get("intent_type")
        and record["intent_type"] != record.get("expected_intent_type")
    ):
        kinds.append("intent_type_mismatch")
    run_status = record.get("status")
    if run_status == "needs_clarification":
        kinds.append("clarification_blocked")
    if not record.get("routing_hit") and run_status != "needs_clarification":
        kinds.append("routing_miss")
    status = record.get("conclusion_status")
    if status == "blocked":
        kinds.append("blocked")
        gaps_text = " ".join(record.get("gaps", []))
        if "未检索到结果" in gaps_text:
            kinds.append("retrieval_empty")
        if "来源不可用" in gaps_text:
            kinds.append("fetch_failed")
    elif status == "partial":
        kinds.append("partial")
    if record.get("conclusion_status") and (
        float(record.get("citation_coverage") or 0.0) < 1.0
    ):
        kinds.append("citation_gap")
    if record.get("low_trust_downgrade"):
        kinds.append("low_trust_downgrade")
    if record.get("replay_material"):
        kinds.append("offline_replay_diff")
    if record.get("verify_status_match_rate") is not None and (
        float(record["verify_status_match_rate"]) < 1.0
    ):
        kinds.append("verify_status_changed")
    if record.get("verify_confidence_delta") is not None and (
        float(record["verify_confidence_delta"]) > 0.05
    ):
        kinds.append("verify_confidence_drift")
    return kinds


def _run_one(
    task: dict,
    *,
    llm,
    provider,
    config: Config,
    options: RunOptions,
    replay_mode: str = "offline",
) -> dict:
    provider_kind = getattr(provider, "kind", "unknown")
    record = {
        "task_id": task["task_id"],
        "split": task["split"],
        "raw_intent": task["raw_intent"],
        "expected_intent_type": task["expected_intent_type"],
        "expected_methods_top3": task["expected_methods_top3"],
        "status": "error",
        "error": None,
        "run_dir": None,
        "intent_type": None,
        "routing_top3": [],
        "routing_hit": False,
        "conclusion_status": None,
        "partial_categories": [],
        "citation_coverage": 0.0,
        "decision_score": 0,
        "cost_usd": 0.0,
        "elapsed_s": 0.0,
        "search_calls": 0,
        "extract_calls": 0,
        "credits": 0.0,
        "credits_source": (
            "mock_zero" if provider_kind == "mock" else "unknown"
        ),
        "low_trust_downgrade": False,
        "replay_material": None,
        "replay_degraded": None,
        "verify_status_match_rate": None,
        "verify_confidence_delta": None,
        "verify_matched_claims": 0,
        "gaps": [],
        "failure_kinds": [],
        "data_source": "mock" if provider_kind == "mock" else "real",
        "model": config.model,
        "provider_name": getattr(provider, "name", "unknown"),
        "provider_kind": provider_kind,
    }
    pipeline = VerifyPipeline(llm, provider, config=config, methods=load_methods())
    try:
        result = pipeline.run(task["raw_intent"], options)
    except Exception as exc:  # keep the batch going; record the failure
        record["error"] = f"{type(exc).__name__}: {exc}"
        exc_run_dir = getattr(exc, "run_dir", None)
        if exc_run_dir is not None:
            record["run_dir"] = str(exc_run_dir)
            manifest = None
            try:
                manifest = read_manifest(Path(exc_run_dir))
            except (FileNotFoundError, OSError, json.JSONDecodeError):
                manifest = None
            _apply_manifest_fields(record, task, manifest)
            record.update(
                _usage_from_run(
                    Path(exc_run_dir), manifest, record["provider_kind"]
                )
            )
        record["failure_kinds"] = classify_failures(record)
        return record

    record["status"] = result.status
    record["run_dir"] = str(result.run_dir)
    if result.intent:
        record["intent_type"] = result.intent.get("intent_type")
    if result.conclusion:
        conclusion_status = result.conclusion["status"]
        record["conclusion_status"] = conclusion_status
        record["citation_coverage"] = _citation_coverage(result.conclusion)
        record["low_trust_downgrade"] = _low_trust_downgraded(result.conclusion)
        record["gaps"] = list(result.conclusion.get("gaps", []))
        if conclusion_status == "partial":
            categories = result.conclusion.get("partial_categories")
            if not categories:
                categories = classify_partial_categories(result.conclusion)
            record["partial_categories"] = list(categories)
        # Deprecated legacy field: align with ok-only decision sufficiency.
        score = 3 if conclusion_status == "ok" else 0
        record["decision_score"] = score

    manifest = None
    try:
        manifest = read_manifest(result.run_dir)
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        manifest = None
    _apply_manifest_fields(record, task, manifest)
    record.update(
        _usage_from_run(result.run_dir, manifest, record["provider_kind"])
    )

    base = None
    if result.status in {"ok", "partial", "blocked"}:
        try:
            base = load_run(result.run_dir)
            replay = replay_offline(base)
            target = load_run(Path(replay["run_dir"]))
            diff = diff_runs(base, target)
            record["replay_material"] = bool(diff["material"])
            record["replay_degraded"] = bool(replay.get("degraded"))
        except (ReplayError, OSError, json.JSONDecodeError) as exc:
            record["replay_material"] = True
            record["error"] = record["error"] or f"replay: {exc}"

    if replay_mode == "verify" and result.conclusion is not None:
        try:
            if base is None:
                base = load_run(result.run_dir)
            verify = replay_verify(
                base, llm, out=result.run_dir / "replay_verify"
            )
            target = load_run(Path(verify["run_dir"]))
            pairs, _, _ = match_claims(
                base.conclusion.get("claims", []),
                (target.conclusion or {}).get("claims", []),
            )
            if pairs:
                matches = sum(
                    1
                    for left, right in pairs
                    if left.get("status") == right.get("status")
                )
                deltas = [
                    abs(
                        float(left.get("confidence", 0.0))
                        - float(right.get("confidence", 0.0))
                    )
                    for left, right in pairs
                ]
                record["verify_status_match_rate"] = round(
                    matches / len(pairs), 3
                )
                record["verify_confidence_delta"] = round(
                    sum(deltas) / len(deltas), 3
                )
                record["verify_matched_claims"] = len(pairs)
            else:
                record["verify_status_match_rate"] = 0.0
        except (ReplayError, OSError, json.JSONDecodeError) as exc:
            record["error"] = record["error"] or f"verify replay: {exc}"

    record["failure_kinds"] = classify_failures(record)
    return record


def _resolve_meta(meta: dict | None, records: list[dict]) -> dict:
    resolved = dict(meta or {})
    if not isinstance(resolved.get("model"), dict):
        raw_model = resolved.get("model")
        if not raw_model:
            raw_model = next(
                (r.get("model") for r in records if r.get("model")), None
            )
        resolved["model"] = (
            raw_model if isinstance(raw_model, dict) else {"name": raw_model or "unknown"}
        )
    if not isinstance(resolved.get("retrieval"), dict):
        retrieval = dict(resolved.get("retrieval") or {})
        if not retrieval.get("provider"):
            retrieval["provider"] = next(
                (r.get("provider_name") for r in records if r.get("provider_name")),
                "unknown",
            )
        if not retrieval.get("kind"):
            retrieval["kind"] = next(
                (r.get("provider_kind") for r in records if r.get("provider_kind")),
                "unknown",
            )
        resolved["retrieval"] = retrieval
    if resolved.get("data_source") not in {"mock", "real"}:
        sources = {
            r.get("data_source")
            for r in records
            if r.get("data_source") in {"mock", "real"}
        }
        resolved["data_source"] = next(iter(sources)) if len(sources) == 1 else "unknown"
    return resolved


def _build_sections(metrics: dict) -> dict:
    return {
        "pipeline": {
            "data_source": metrics["data_source"],
            "intent_type_accuracy": metrics["intent_type_accuracy"],
            "routing_top3_hit_rate": metrics["routing_top3_hit_rate"],
            "offline_replay_pass_rate": metrics["offline_replay_pass_rate"],
            "offline_replay_runs": metrics["offline_replay_runs"],
            "verify_replay_runs": metrics["verify_replay_runs"],
            "verify_status_match_rate": metrics["verify_status_match_rate"],
            "verify_confidence_delta_mean": metrics["verify_confidence_delta_mean"],
        },
        "quality": {
            "data_source": metrics["data_source"],
            "model": metrics["model"],
            "retrieval": metrics["retrieval"],
            "decision_sufficiency_rate": metrics["decision_sufficiency_rate"],
            "decision_sufficiency_rate_ok_only": metrics[
                "decision_sufficiency_rate_ok_only"
            ],
            "decision_sufficiency_definition": metrics[
                "decision_sufficiency_definition"
            ],
            "partial_rate": metrics["partial_rate"],
            "blocked_rate": metrics["blocked_rate"],
            "status_distribution": metrics["status_distribution"],
            "partial_breakdown": metrics["partial_breakdown"],
            "partial_breakdown_rates": metrics["partial_breakdown_rates"],
            "partial_breakdown_note": PARTIAL_BREAKDOWN_NOTE,
            "citation_coverage": metrics["citation_coverage"],
            "citation_coverage_kind": metrics["citation_coverage_kind"],
            "citation_coverage_note": metrics["citation_coverage_note"],
            "semantic_support_rate": metrics["semantic_support_rate"],
            "semantic_support_status": metrics["semantic_support_status"],
            "semantic_support_note": metrics["semantic_support_note"],
            "low_trust_downgrade_rate": metrics["low_trust_downgrade_rate"],
        },
        "cost_latency": {
            "data_source": metrics["data_source"],
            "avg_cost_usd": metrics["avg_cost_usd"],
            "total_credits": metrics["total_credits"],
            "avg_credits_per_task": metrics["avg_credits_per_task"],
            "credits_source": metrics["credits_source"],
            "credits_note": metrics["credits_note"],
            "avg_search_calls": metrics["avg_search_calls"],
            "avg_extract_calls": metrics["avg_extract_calls"],
            "p50_latency_s": metrics["p50_latency_s"],
            "p95_latency_s": metrics["p95_latency_s"],
        },
    }


def compute_metrics(records: list[dict], meta: dict | None = None) -> dict:
    total = len(records)
    resolved_meta = _resolve_meta(meta, records)
    data_source = resolved_meta["data_source"]
    base = {
        "tasks": total,
        "completed": 0,
        "errors": 0,
        "error_rate": 0.0,
        "intent_type_accuracy": 0.0,
        "routing_top3_hit_rate": 0.0,
        "citation_coverage": 0.0,
        "decision_sufficiency_rate": 0.0,
        "decision_sufficiency_rate_ok_only": 0.0,
        "decision_sufficiency_definition": DECISION_SUFFICIENCY_DEFINITION,
        "blocked_rate": 0.0,
        "partial_rate": 0.0,
        "partial_breakdown": {item: 0 for item in PARTIAL_CATEGORIES},
        "partial_breakdown_rates": {item: 0.0 for item in PARTIAL_CATEGORIES},
        "status_distribution": {item: 0 for item in STATUS_ORDER},
        "avg_cost_usd": 0.0,
        "total_credits": 0.0,
        "avg_credits_per_task": 0.0,
        "credits_source": "mock_zero" if data_source == "mock" else "unknown",
        "credits_note": _credits_note(
            "mock_zero" if data_source == "mock" else "unknown"
        ),
        "avg_search_calls": 0.0,
        "avg_extract_calls": 0.0,
        "p50_latency_s": 0.0,
        "p95_latency_s": 0.0,
        "low_trust_downgrade_rate": 0.0,
        "offline_replay_pass_rate": 0.0,
        "offline_replay_runs": 0,
        "verify_replay_runs": 0,
        "verify_status_match_rate": 0.0,
        "verify_confidence_delta_mean": 0.0,
        "failure_counts": {},
        "semantic_support_rate": None,
        "semantic_support_status": "not_measured",
        "semantic_support_note": SEMANTIC_SUPPORT_NOTE,
        "citation_coverage_kind": "structural",
        "citation_coverage_note": CITATION_COVERAGE_NOTE,
        "data_source": data_source,
        "model": resolved_meta["model"],
        "retrieval": resolved_meta["retrieval"],
    }
    if total == 0:
        base["sections"] = _build_sections(base)
        return base

    completed = [r for r in records if r.get("status") != "error"]
    errors = total - len(completed)

    type_correct = [
        r for r in completed if r.get("intent_type") == r.get("expected_intent_type")
    ]
    routing = [r for r in completed if r.get("routing_hit")]
    replay_runs = [
        r for r in completed if r.get("replay_material") is not None
    ]
    replay_pass = [r for r in replay_runs if not r.get("replay_material")]
    latencies = [float(r.get("elapsed_s") or 0.0) for r in completed]
    verify_runs = [
        r for r in completed if r.get("verify_status_match_rate") is not None
    ]
    verify_deltas = [
        float(r["verify_confidence_delta"])
        for r in verify_runs
        if r.get("verify_confidence_delta") is not None
    ]
    failure_counts: dict[str, int] = {}
    for r in records:
        for kind in r.get("failure_kinds", []):
            failure_counts[kind] = failure_counts.get(kind, 0) + 1

    status_distribution = {item: 0 for item in STATUS_ORDER}
    for r in records:
        status = r.get("status") or "error"
        status_distribution[status] = status_distribution.get(status, 0) + 1

    ok_count = sum(
        1 for r in completed if _conclusion_status(r) == "ok"
    )
    partial_records = [
        r for r in completed if _conclusion_status(r) == "partial"
    ]
    partial_breakdown = {item: 0 for item in PARTIAL_CATEGORIES}
    for r in partial_records:
        categories = r.get("partial_categories") or ["unknown"]
        for category in sorted(set(categories)):
            key = category if category in partial_breakdown else "unknown"
            partial_breakdown[key] += 1
    partial_count = len(partial_records)
    partial_breakdown_rates = {
        item: round(partial_breakdown[item] / max(1, partial_count), 3)
        for item in PARTIAL_CATEGORIES
    }

    total_credits = round(
        sum(float(r.get("credits") or 0.0) for r in completed), 6
    )
    credit_sources = {
        r.get("credits_source")
        for r in completed
        if r.get("credits_source")
    }
    billed_sources = credit_sources - {"not_billed"}
    if data_source == "mock":
        credits_source = "mock_zero"
        total_credits = 0.0
    elif billed_sources == {"provider_reported"}:
        credits_source = "provider_reported"
    elif "provider_reported" in billed_sources:
        credits_source = "mixed"
    elif "estimated_from_calls" in billed_sources:
        credits_source = "estimated_from_calls"
    elif credit_sources == {"not_billed"}:
        credits_source = "not_billed"
    else:
        credits_source = "unknown"

    base.update(
        {
            "completed": len(completed),
            "errors": errors,
            "error_rate": round(errors / total, 3),
            "intent_type_accuracy": round(
                len(type_correct) / max(1, len(completed)), 3
            ),
            "routing_top3_hit_rate": round(
                len(routing) / max(1, len(completed)), 3
            ),
            "citation_coverage": round(
                sum(float(r.get("citation_coverage") or 0.0) for r in completed)
                / max(1, len(completed)),
                3,
            ),
            "decision_sufficiency_rate": round(
                ok_count / max(1, len(completed)), 3
            ),
            "decision_sufficiency_rate_ok_only": round(
                ok_count / max(1, len(completed)), 3
            ),
            "blocked_rate": round(
                sum(
                    1
                    for r in completed
                    if _conclusion_status(r) == "blocked"
                )
                / max(1, len(completed)),
                3,
            ),
            "partial_rate": round(partial_count / max(1, len(completed)), 3),
            "partial_breakdown": partial_breakdown,
            "partial_breakdown_rates": partial_breakdown_rates,
            "status_distribution": status_distribution,
            "avg_cost_usd": round(
                sum(float(r.get("cost_usd") or 0.0) for r in completed)
                / max(1, len(completed)),
                6,
            ),
            "total_credits": total_credits,
            "avg_credits_per_task": round(
                total_credits / max(1, len(completed)), 6
            ),
            "credits_source": credits_source,
            "credits_note": _credits_note(credits_source),
            "avg_search_calls": round(
                sum(int(r.get("search_calls") or 0) for r in completed)
                / max(1, len(completed)),
                3,
            ),
            "avg_extract_calls": round(
                sum(int(r.get("extract_calls") or 0) for r in completed)
                / max(1, len(completed)),
                3,
            ),
            "p50_latency_s": _percentile(latencies, 0.5),
            "p95_latency_s": _percentile(latencies, 0.95),
            "low_trust_downgrade_rate": round(
                sum(1 for r in completed if r.get("low_trust_downgrade"))
                / max(1, len(completed)),
                3,
            ),
            "offline_replay_pass_rate": round(
                len(replay_pass) / max(1, len(replay_runs)), 3
            ),
            "offline_replay_runs": len(replay_runs),
            "verify_replay_runs": len(verify_runs),
            "verify_status_match_rate": round(
                sum(float(r["verify_status_match_rate"]) for r in verify_runs)
                / max(1, len(verify_runs)),
                3,
            ),
            "verify_confidence_delta_mean": round(
                sum(verify_deltas) / len(verify_deltas), 3
            )
            if verify_deltas
            else 0.0,
            "failure_counts": dict(sorted(failure_counts.items())),
        }
    )
    base["sections"] = _build_sections(base)
    return base


def build_report_artifact(
    metrics: dict, c6_disclosure: dict | None = None
) -> dict:
    """Structured JSON report artifact with pipeline/quality/cost sections."""
    data_source = metrics.get("data_source")
    notes = {
        "decision_sufficiency_rate": DECISION_SUFFICIENCY_DEFINITION,
        "partial_breakdown": PARTIAL_BREAKDOWN_NOTE,
        "citation_coverage": CITATION_COVERAGE_NOTE,
        "semantic_support_rate": SEMANTIC_SUPPORT_NOTE,
        "credits": metrics.get("credits_note"),
        "decision_score": (
            "已弃用：仅 ok 记 3，其余记 0；决策充分率以 "
            "decision_sufficiency_rate_ok_only 为准"
        ),
    }
    if data_source == "mock":
        notes["data_source_warning"] = (
            "mock 运行：离线样例检索，不是真实 Tavily 基线；"
            "质量指标仅用于验证评测链路，不得作为真实基线或达标依据。"
        )
    artifact = {
        "schema_version": "0.3.0",
        "data_source": data_source,
        "model": metrics.get("model"),
        "retrieval": metrics.get("retrieval"),
        "status_distribution": metrics.get("status_distribution"),
        "partial_breakdown": metrics.get("partial_breakdown"),
        "partial_breakdown_rates": metrics.get("partial_breakdown_rates"),
        "failure_counts": metrics.get("failure_counts"),
        "sections": metrics.get("sections"),
        "notes": notes,
    }
    if c6_disclosure is not None:
        artifact["c6_disclosure"] = c6_disclosure
    return artifact


def run_tasks(
    tasks: list[dict],
    *,
    llm,
    provider,
    config: Config,
    options: RunOptions,
    runs_dir: Path | None = None,
    replay_mode: str = "offline",
) -> dict:
    root = _eval_root(runs_dir)
    root.mkdir(parents=True, exist_ok=True)
    config = Config.from_env(
        model=config.model,
        runs_dir=root / "runs",
        provider=config.provider,
        tavily_api_key=config.tavily_api_key,
        max_sources=config.max_sources,
        seed=config.seed,
        ollama_host=config.ollama_host,
        think=config.think,
        temperature=config.temperature,
        num_ctx=config.num_ctx,
        num_predict=config.num_predict,
        request_timeout=config.request_timeout,
    )
    data_source = "mock" if getattr(provider, "kind", None) == "mock" else "real"
    meta = {
        "data_source": data_source,
        "model": {
            "name": config.model,
            "temperature": config.temperature,
            "seed": config.seed,
            "think": config.think,
            "num_ctx": config.num_ctx,
            "num_predict": config.num_predict,
        },
        "retrieval": {
            "provider": getattr(provider, "name", "unknown"),
            "kind": getattr(provider, "kind", "unknown"),
            "cache_mode": options.cache_mode,
            "max_sources": options.max_sources,
            "replay_mode": replay_mode,
            "max_cloud_calls": options.max_cloud_calls,
            "max_cost_usd": options.max_cost_usd,
        },
    }

    records = [
        _run_one(
            task,
            llm=llm,
            provider=provider,
            config=config,
            options=options,
            replay_mode=replay_mode,
        )
        for task in tasks
    ]
    metrics = compute_metrics(records, meta=meta)

    (root / "results.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )
    (root / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (root / "report.json").write_text(
        json.dumps(
            build_report_artifact(
                metrics, collect_c6_disclosure(records)
            ),
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (root / "report.md").write_text(render_report(root), encoding="utf-8")
    return {
        "runs_dir": root,
        "total": metrics["tasks"],
        "completed": metrics["completed"],
        "errors": metrics["errors"],
        "metrics": metrics,
        "records": records,
    }


def _load_results(runs_dir: Path) -> tuple[dict, list[dict]]:
    metrics_path = runs_dir / "metrics.json"
    results_path = runs_dir / "results.jsonl"
    if not metrics_path.exists():
        raise EvalError(f"缺少 {metrics_path}；请先运行 eval run")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    records = []
    if results_path.exists():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    return metrics, records


def _infer_meta_from_metrics(metrics: dict, records: list[dict]) -> dict:
    meta: dict = {}
    if isinstance(metrics.get("model"), dict):
        meta["model"] = metrics["model"]
    if isinstance(metrics.get("retrieval"), dict):
        meta["retrieval"] = dict(metrics["retrieval"])
    if metrics.get("data_source") in {"mock", "real"}:
        meta["data_source"] = metrics["data_source"]
    if (
        meta.get("data_source") in {"mock", "real"}
        and isinstance(meta.get("model"), dict)
        and isinstance(meta.get("retrieval"), dict)
    ):
        return meta
    for record in records:
        run_dir = record.get("run_dir")
        if not run_dir:
            continue
        try:
            manifest = read_manifest(Path(run_dir))
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            continue
        provider = manifest.get("provider") or {}
        kind = provider.get("kind")
        models = manifest.get("models") or []
        if not isinstance(meta.get("model"), dict):
            if models:
                meta["model"] = {"name": models[0].get("name", "unknown")}
            elif record.get("model"):
                meta["model"] = {"name": record["model"]}
        if not isinstance(meta.get("retrieval"), dict):
            meta["retrieval"] = {
                "provider": provider.get("name", "unknown"),
                "kind": kind or "unknown",
            }
        if meta.get("data_source") not in {"mock", "real"} and kind:
            meta["data_source"] = "mock" if kind == "mock" else "real"
        if (
            meta.get("data_source") in {"mock", "real"}
            and isinstance(meta.get("model"), dict)
            and isinstance(meta.get("retrieval"), dict)
        ):
            break
    return meta


def _effective_metrics(metrics: dict, records: list[dict]) -> dict:
    meta = _infer_meta_from_metrics(metrics, records)
    if records:
        return compute_metrics(records, meta=meta)
    derived = compute_metrics([], meta=meta)
    merged = dict(derived)
    for key, value in metrics.items():
        if key in {
            "decision_sufficiency_rate",
            "decision_sufficiency_rate_ok_only",
            "sections",
        }:
            continue
        if value is not None:
            merged[key] = value
    merged["decision_sufficiency_rate"] = (
        metrics.get("decision_sufficiency_rate_ok_only", 0.0) or 0.0
    )
    merged["decision_sufficiency_rate_ok_only"] = merged[
        "decision_sufficiency_rate"
    ]
    merged["semantic_support_rate"] = None
    merged["semantic_support_status"] = "not_measured"
    merged["semantic_support_note"] = SEMANTIC_SUPPORT_NOTE
    merged["citation_coverage_kind"] = "structural"
    merged["citation_coverage_note"] = CITATION_COVERAGE_NOTE
    merged["sections"] = _build_sections(merged)
    return merged


def write_report_json(runs_dir: Path) -> Path:
    runs_dir = Path(runs_dir)
    metrics, records = _load_results(runs_dir)
    effective = _effective_metrics(metrics, records)
    path = runs_dir / "report.json"
    path.write_text(
        json.dumps(
            build_report_artifact(
                effective, collect_c6_disclosure(records)
            ),
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def _pct(value) -> str:
    if value is None:
        return "n/a"
    return f"{float(value) * 100:.1f}%"


def render_cli_summary(metrics: dict) -> str:
    """Compact partitioned summary for `eval run` CLI output."""
    metrics = metrics or {}
    data_source = metrics.get("data_source", "unknown")
    model = metrics.get("model") or {}
    retrieval = metrics.get("retrieval") or {}
    model_name = model.get("name", "unknown") if isinstance(model, dict) else str(model)
    retrieval_name = (
        retrieval.get("provider", "unknown")
        if isinstance(retrieval, dict)
        else str(retrieval)
    )
    retrieval_kind = (
        retrieval.get("kind", "unknown") if isinstance(retrieval, dict) else "unknown"
    )
    lines = [
        f"数据来源：{data_source}（模型={model_name}，检索={retrieval_name}/{retrieval_kind}）",
    ]
    if data_source == "mock":
        lines.append(
            "⚠️ mock 运行：离线样例检索，不是真实 Tavily 基线；质量指标仅用于验证评测链路。"
        )
    ok_rate = metrics.get("decision_sufficiency_rate", 0.0)
    partial_rate = metrics.get("partial_rate", 0.0)
    breakdown = metrics.get("partial_breakdown") or {}
    status_dist = metrics.get("status_distribution") or {}
    status_text = "/".join(
        f"{key}={status_dist.get(key, 0)}" for key in STATUS_ORDER
    )
    semantic = metrics.get("semantic_support_rate")
    semantic_text = SEMANTIC_SUPPORT_NOTE if semantic is None else _pct(semantic)
    lines.extend(
        [
            (
                "[链路指标] "
                f"意图类型准确率={_pct(metrics.get('intent_type_accuracy', 0.0))}；"
                f"路由 top-3 命中率={_pct(metrics.get('routing_top3_hit_rate', 0.0))}；"
                f"离线回放通过率={_pct(metrics.get('offline_replay_pass_rate', 0.0))}；"
                f"verify 状态一致率="
                + (
                    _pct(metrics.get("verify_status_match_rate", 0.0))
                    if metrics.get("verify_replay_runs")
                    else "未运行"
                )
                + "；verify 置信度差均值="
                + (
                    f"{float(metrics.get('verify_confidence_delta_mean', 0.0)):.3f}"
                    if metrics.get("verify_replay_runs")
                    else "未运行"
                )
            ),
            (
                f"[质量指标 | data_source={data_source}] "
                f"决策充分率(ok-only)={_pct(ok_rate)}；"
                f"partial 率={_pct(partial_rate)}；"
                f"状态分布={status_text}；"
                "partial 构成="
                + "，".join(
                    f"{category}={breakdown.get(category, 0)}"
                    for category in PARTIAL_CATEGORIES
                )
                + "；"
                f"引用覆盖率={_pct(metrics.get('citation_coverage', 0.0))}（结构性指标）；"
                f"semantic_support_rate={semantic_text}"
            ),
            (
                "[成本与延迟] "
                f"平均成本=${float(metrics.get('avg_cost_usd', 0.0)):.4f}/任务；"
                f"平均 credits={float(metrics.get('avg_credits_per_task', 0.0)):.3f}/任务"
                f"（总 {float(metrics.get('total_credits', 0.0)):.3f}，"
                f"口径={metrics.get('credits_source', 'unknown')}）；"
                f"延迟 P50/P95={metrics.get('p50_latency_s', 0.0)}s/"
                f"{metrics.get('p95_latency_s', 0.0)}s；"
                f"平均 search/extract="
                f"{metrics.get('avg_search_calls', 0.0)}/"
                f"{metrics.get('avg_extract_calls', 0.0)}"
            ),
        ]
    )
    return "\n".join(lines)


def render_report(runs_dir: Path) -> str:
    runs_dir = Path(runs_dir)
    metrics, records = _load_results(runs_dir)
    metrics = _effective_metrics(metrics, records)

    data_source = metrics.get("data_source", "unknown")
    model = metrics.get("model") or {}
    retrieval = metrics.get("retrieval") or {}
    model_name = model.get("name", "unknown") if isinstance(model, dict) else str(model)
    retrieval_name = (
        retrieval.get("provider", "unknown")
        if isinstance(retrieval, dict)
        else str(retrieval)
    )
    retrieval_kind = (
        retrieval.get("kind", "unknown") if isinstance(retrieval, dict) else "unknown"
    )
    config_bits = [f"模型：{model_name}", f"检索：{retrieval_name}（{retrieval_kind}）"]
    if isinstance(retrieval, dict) and retrieval.get("cache_mode"):
        config_bits.append(f"cache_mode={retrieval['cache_mode']}")
    if isinstance(retrieval, dict) and retrieval.get("replay_mode"):
        config_bits.append(f"replay_mode={retrieval['replay_mode']}")
    config_line = "；".join(config_bits)

    lines = [f"# Eval Report · {runs_dir.name}", ""]
    if data_source == "mock":
        lines.extend(
            [
                "> **⚠️ 数据来源：mock（离线样例检索，非真实基线）**",
                ">",
                f"> {config_line}",
                "> 本报告的质量指标仅用于验证评测链路，不能被解读为真实 Tavily 检索质量或 v0.3 达标结论。",
                "",
            ]
        )
    elif data_source == "real":
        lines.extend(
            [
                "> 数据来源：real（真实检索）",
                ">",
                f"> {config_line}",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "> 数据来源：unknown（历史产物未记录 data_source，可能是旧版评测产物）",
                ">",
                f"> {config_line}",
                "",
            ]
        )

    lines.extend(
        [
            "## 概览",
            "",
            f"- 任务数：{metrics['tasks']}",
            f"- 完成：{metrics['completed']}",
            f"- 错误：{metrics['errors']}",
            "",
            "## 链路指标（pipeline）",
            "",
            "链路指标反映流程与回放稳定性，不衡量结论质量。",
            "",
            "| 指标 | 数值 | 目标 |",
            "| --- | --- | --- |",
            f"| 意图类型准确率 | {_pct(metrics.get('intent_type_accuracy'))} | ≥ 85% |",
            f"| 路由 top-3 命中率 | {_pct(metrics.get('routing_top3_hit_rate'))} | ≥ 80% |",
            f"| 离线回放通过率 | {_pct(metrics.get('offline_replay_pass_rate'))} | ≥ 95% |",
        ]
    )
    if metrics.get("verify_replay_runs"):
        lines.extend(
            [
                f"| verify 状态一致率 | {_pct(metrics.get('verify_status_match_rate'))} | ≥ 90% |",
                f"| verify 置信度差均值 | {float(metrics.get('verify_confidence_delta_mean', 0.0)):.3f} | ≤ 0.05 |",
            ]
        )
    else:
        lines.append("| verify 回放 | 未运行（`--replay-mode verify`） | - |")

    status_dist = metrics.get("status_distribution") or {}
    status_text = " / ".join(
        f"{key}={status_dist.get(key, 0)}" for key in STATUS_ORDER
    )
    semantic = metrics.get("semantic_support_rate")
    semantic_text = SEMANTIC_SUPPORT_NOTE if semantic is None else _pct(semantic)
    breakdown = metrics.get("partial_breakdown") or {}
    breakdown_rates = metrics.get("partial_breakdown_rates") or {}
    lines.extend(
        [
            "",
            f"## 质量指标（quality）· data_source = {data_source}",
            "",
            f"- {config_line}",
            f"- 决策充分率口径：{DECISION_SUFFICIENCY_DEFINITION}",
            f"- 引用覆盖率口径：{CITATION_COVERAGE_NOTE}",
            "",
            "| 指标 | 数值 | 目标 / 口径 |",
            "| --- | --- | --- |",
            f"| 决策充分率（ok-only） | {_pct(metrics.get('decision_sufficiency_rate'))} | ≥ 70%；partial 记为不充分 |",
            f"| partial 率 | {_pct(metrics.get('partial_rate'))} | 基线 |",
            f"| blocked 率 | {_pct(metrics.get('blocked_rate'))} | 基线 |",
            f"| 结论状态分布 | {status_text} | 基线（ok/partial/blocked/needs_clarification/error） |",
            f"| 引用覆盖率（结构性指标） | {_pct(metrics.get('citation_coverage'))} | 100%；仅检查 evidence_refs 是否存在，不代表语义支持 |",
            f"| semantic_support_rate | {semantic_text} | ≥ 70%；未做人工抽检前不伪造数字 |",
            f"| 低可信降权率 | {_pct(metrics.get('low_trust_downgrade_rate'))} | 基线 |",
            "",
            "### partial 构成",
            "",
            "多标签计数：一条任务可同时命中多类；分类来自结论卡 `claim.status` / "
            "`gap_category` / `partial_categories`，旧产物无法归类的单列 `unknown`。",
            "",
            "| 类别 | 含义 | 任务数 | 占 partial 比例 |",
            "| --- | --- | --- | --- |",
        ]
    )
    category_labels = {
        "evidence_irrelevant": "证据无关",
        "evidence_insufficient": "证据不足",
        "unresolved_conflict": "冲突未解",
        "unknown": "未知（无法归类）",
    }
    for category in PARTIAL_CATEGORIES:
        lines.append(
            f"| `{category}` | {category_labels[category]} | "
            f"{breakdown.get(category, 0)} | "
            f"{_pct(breakdown_rates.get(category, 0.0))} |"
        )

    credits_source = metrics.get("credits_source", "unknown")
    credits_note = metrics.get("credits_note") or _credits_note(credits_source)
    lines.extend(
        [
            "",
            "### 成本与延迟",
            "",
            "| 指标 | 数值 | 说明 |",
            "| --- | --- | --- |",
            f"| 平均单任务成本 | ${float(metrics.get('avg_cost_usd', 0.0)):.4f} | 工具层估算（美元），不含本地模型成本 |",
            f"| 平均单任务 credits | {float(metrics.get('avg_credits_per_task', 0.0)):.3f}（总 {float(metrics.get('total_credits', 0.0)):.3f}） | 口径：{credits_source} — {credits_note} |",
            f"| 延迟 P50 / P95 | {metrics.get('p50_latency_s', 0.0)}s / {metrics.get('p95_latency_s', 0.0)}s | 墙钟时间 |",
            f"| 平均 search / extract 调用 | {metrics.get('avg_search_calls', 0.0)} / {metrics.get('avg_extract_calls', 0.0)} | 每条任务 |",
            "",
            "## 分项",
            "",
        ]
    )

    confusion: dict[str, dict[str, int]] = {}
    for r in records:
        if r.get("status") == "error":
            continue
        row = confusion.setdefault(r.get("expected_intent_type", "unknown"), {})
        actual = r.get("intent_type") or "unknown"
        row[actual] = row.get(actual, 0) + 1
    lines.append("### 意图类型混淆（期望 → 实际）")
    lines.append("")
    for expected, row in sorted(confusion.items()):
        detail = "，".join(f"{actual}:{count}" for actual, count in sorted(row.items()))
        lines.append(f"- {expected}: {detail}")

    lines.extend(["", "### 失败分类", ""])
    by_kind: dict[str, list[str]] = {}
    for r in records:
        kinds = r.get("failure_kinds")
        if kinds is None:
            kinds = classify_failures(r)
        for kind in kinds:
            by_kind.setdefault(kind, []).append(r.get("task_id", "unknown"))
    if not by_kind:
        lines.append("- 无")
    else:
        for kind, task_ids in sorted(by_kind.items()):
            shown = "、".join(task_ids[:8])
            if len(task_ids) > 8:
                shown += f" 等 {len(task_ids)} 条"
            lines.append(f"- `{kind}`：{shown}")

    lines.extend(["", "### 路由命中", ""])
    missed = [
        r
        for r in records
        if r.get("status") != "error" and not r.get("routing_hit")
    ]
    if not missed:
        lines.append("- 全部命中")
    else:
        for r in missed:
            lines.append(
                f"- `{r['task_id']}` 期望 {r.get('expected_methods_top3', [])}，"
                f"实际 top-3 {r.get('routing_top3', [])}"
            )

    failures = [
        r for r in records if r.get("status") == "error" or r.get("error")
    ]
    lines.extend(["", "## 失败案例", ""])
    if not failures:
        lines.append("- 无")
    else:
        for r in failures:
            lines.append(f"- `{r['task_id']}`：{r.get('error') or r.get('status')}")

    replay_runs = [
        r for r in records if r.get("replay_material") is not None
    ]
    unstable = [r for r in replay_runs if r.get("replay_material")]
    lines.extend(["", "## 回放稳定性", ""])
    lines.append(
        f"- 可回放运行 {len(replay_runs)} 条；"
        f"存在实质差异 {len(unstable)} 条。"
    )
    for r in unstable:
        lines.append(f"- `{r['task_id']}`：离线回放与原始结论存在实质差异")

    disclosure = collect_c6_disclosure(records)
    lines.extend(
        [
            "",
            "## C6 因果措辞披露（提示词层约束 · M0 未做运行时降级）",
            "",
            f"- {C6_DISCLOSURE_NOTE}",
            f"- 固定词表：`{C6_DISCLOSURE_PATTERN_TEXT}`",
        ]
    )
    if disclosure["items"]:
        task_text = "、".join(
            f"`{task_id}`" for task_id in disclosure["flagged_tasks"]
        )
        ok_task_text = (
            "、".join(f"`{task_id}`" for task_id in disclosure["flagged_ok_tasks"])
            or "无"
        )
        lines.append(
            f"- 命中 `supported` 主张 {disclosure['flagged_count']} 条，"
            f"涉及任务：{task_text}；"
            f"其中 `status=ok` 的任务：{ok_task_text}。"
        )
        lines.append(
            f"- 注意：当前 ok-only={_pct(metrics.get('decision_sufficiency_rate'))}"
            "（按原始 status 统计，包含上述 `status=ok` 的违规样本）；"
            "M0 未做运行时降级，这些样本未被剔除或改写。"
        )
        for item in disclosure["items"]:
            refs = "、".join(item.get("evidence_refs") or []) or "无"
            lines.append(
                f"- `{item['task_id']}` [{item['task_status']}] "
                f"`{item['claim_id']}`「{item['claim_text']}」"
                f"（refs: {refs}；命中词：{'、'.join(item['matches'])}）"
            )
    else:
        lines.append(
            "- 未发现 `supported` 主张命中固定词表；这不能视为模型已保证遵守 C6"
            "（M0 无确定性运行时校验）。"
        )

    lines.extend(["", "## 结论", ""])
    if (
        float(metrics.get("intent_type_accuracy") or 0.0) >= 0.85
        and float(metrics.get("routing_top3_hit_rate") or 0.0) >= 0.8
    ):
        lines.append("- v0.2 意图与路由指标达到目标。")
    else:
        lines.append("- v0.2 意图或路由指标未达目标，需要调整提示词或任务集。")
    if float(metrics.get("offline_replay_pass_rate") or 0.0) >= 0.95:
        lines.append("- 离线回放稳定性达到 ≥95% 目标。")
    else:
        lines.append("- 离线回放稳定性未达 ≥95% 目标。")
    if metrics.get("verify_replay_runs"):
        if (
            float(metrics.get("verify_status_match_rate") or 0.0) >= 0.9
            and float(metrics.get("verify_confidence_delta_mean") or 0.0) <= 0.05
        ):
            lines.append("- verify 回放达到状态一致率与置信度差目标。")
        else:
            lines.append("- verify 回放未达目标，需检查模型稳定性或提示词。")
    ok_rate = float(metrics.get("decision_sufficiency_rate") or 0.0)
    partial_rate = float(metrics.get("partial_rate") or 0.0)
    if data_source == "mock":
        lines.append(
            f"- ⚠️ 本轮数据来源为 mock：decision_sufficiency_rate(ok-only)={_pct(ok_rate)}，"
            f"partial_rate={_pct(partial_rate)}；仅用于 smoke/链路验证，"
            "不得作为真实基线或达标依据。"
        )
    elif data_source == "real":
        if ok_rate >= 0.7:
            lines.append(
                f"- 真实检索下决策充分率（ok-only）达到 ≥70% 目标（{_pct(ok_rate)}）。"
            )
        else:
            lines.append(
                f"- 真实检索下决策充分率（ok-only）未达 ≥70% 目标（{_pct(ok_rate)}）。"
            )
    else:
        lines.append(
            f"- 数据来源未知，无法判断决策充分率是否达标"
            f"（ok-only={_pct(ok_rate)}，partial_rate={_pct(partial_rate)}）。"
        )
    if semantic is None:
        lines.append(
            "- semantic_support_rate 未测（需人工抽检），不能据此给出语义支持达标结论。"
        )
    if metrics.get("errors"):
        lines.append(f"- 有 {metrics['errors']} 条任务报错，需逐条排查。")
    if data_source == "real":
        advice = (
            "- v0.3 建议：基于本轮真实基线瓶颈（见 partial 构成）与人工语义抽检结果，"
            "确定 v0.3 M1 改进项。"
        )
    else:
        advice = (
            "- v0.3 建议：先完成真实 Tavily 基线与人工语义抽检，再考虑扩大垂直链路。"
        )
    lines.extend([advice, ""])
    return "\n".join(lines)
