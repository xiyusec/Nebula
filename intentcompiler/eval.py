"""Evaluation fixture loading, batch runs, metrics and reports (v0.2 / M0)."""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

from .conclusion import (
    DECISION_RULE_VERSION,
    GAP_CATEGORIES,
    classify_partial_categories,
)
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
from .retention import auto_purge, cleanup_roots
from .schema import SchemaError, Validator
from .storage import utc_now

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
    "ok-only：ok = 全部主张可决策（supported/conflicting）且无阻断缺口；"
    "partial/blocked/needs_clarification/error 记为不充分"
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
    r"(?:不足以|无法|不能|尚未|缺乏|难以|未必|没有|并非|不是|并不是|"
    r"并未|并无|未证明|未证实|不支持|不构成|不会|不可|不完全|不一定)"
)
C6_KNOWN_VIOLATION_TASKS = {"task_001", "task_007", "task_015"}
C6_DISCLOSURE_NOTE = (
    "C6 因果措辞规则在 M0/M1 D6=A 为提示词层业务约束（VERIFY_SYSTEM 规则 6），"
    "结论组装/Schema 只做既有结构校验，不校验措辞，也不做确定性运行时拦截或降级。"
    "本披露仅按固定词表对 supported 主张做诊断展示，不改变 status、"
    "decision_sufficiency_rate(ok-only)、partial_categories、credits 或延迟。"
    "固定词表非穷尽（如“能延长”未覆盖），披露计数为下界，需人工/C2 抽检覆盖；"
    "已知违规（M0 基线的 task_001/task_007/task_015）与词表边界需人工判定项分开标注。"
    "真实模型遵守度由 C2 语义抽检（强制纳入被标记且带引用任务）与真实基线重跑核验/再收严。"
)
PARTIAL_BREAKDOWN_NOTE = (
    "多标签计数：一条 partial 任务可同时命中多类；仅来自 unsupported 主张的 "
    "gap_category / partial_categories；conflicting 表示证据反驳（可决策），"
    "不再计入 unresolved_conflict；unresolved_conflict 仅表示证据内部冲突无法判定；"
    "旧产物无法归类的单列 unknown"
)
VERDICT_ORDER = (
    "supported",
    "refuted",
    "mixed",
    "insufficient",
    "unresolved_conflict",
    "evidence_irrelevant",
    "low_trust_only",
    "undetermined",
    "blocked",
    "unknown",
)
SEMANTIC_FIELDS = (
    "semantic_support_rate",
    "semantic_support_status",
    "semantic_support_note",
    "semantic_support_pairs",
    "semantic_support_tasks",
    "semantic_support_partial_rate",
    "semantic_support_wrong_status_rate",
    "semantic_support_agreement",
    "annotations_file",
)


def _semantic_defaults() -> dict:
    return {
        "semantic_support_rate": None,
        "semantic_support_status": "not_measured",
        "semantic_support_note": SEMANTIC_SUPPORT_NOTE,
        "semantic_support_pairs": 0,
        "semantic_support_tasks": 0,
        "semantic_support_partial_rate": None,
        "semantic_support_wrong_status_rate": None,
        "semantic_support_agreement": None,
        "annotations_file": None,
    }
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


def _low_trust_downgraded(
    conclusion: dict | None, decision: dict | None = None
) -> bool:
    if not conclusion:
        return False
    if isinstance(decision, dict) and isinstance(
        decision.get("low_trust_downgraded"), bool
    ):
        return bool(decision["low_trust_downgraded"])
    for claim in conclusion.get("claims") or []:
        adjustment = claim.get("confidence_adjustment")
        if isinstance(adjustment, dict) and adjustment.get("reason") == "low_trust_only":
            return True
    return any("低可信来源" in gap for gap in conclusion.get("gaps", []))


def _semantic_target_status(metrics: dict) -> str | None:
    if metrics.get("semantic_support_status") != "measured":
        return None
    rate = metrics.get("semantic_support_rate")
    if rate is None:
        return None
    return "达到 ≥70% 目标" if float(rate) >= 0.7 else "未达 ≥70% 目标"


def semantic_support_report_note(metrics: dict) -> str:
    """Unified semantic_support_rate note for report.json/report.md/summary."""
    if metrics.get("semantic_support_status") != "measured":
        return SEMANTIC_SUPPORT_NOTE
    note = metrics.get("semantic_support_note") or (
        "已由人工标注计算：support/引用对"
    )
    status = _semantic_target_status(metrics)
    return f"{note}；{status}" if status else note


def _record_low_trust_downgraded(record: dict) -> bool:
    if isinstance(record.get("low_trust_downgraded"), bool):
        return bool(record["low_trust_downgraded"])
    if isinstance(record.get("low_trust_downgrade"), bool):
        return bool(record["low_trust_downgrade"])
    return any("低可信来源" in str(gap) for gap in record.get("gaps", []))


def _causal_wording_flagged(conclusion: dict | None) -> bool:
    if not conclusion:
        return False
    for claim in conclusion.get("claims") or []:
        if claim.get("status") != "supported":
            continue
        if find_c6_causal_wording(str(claim.get("text") or "")):
            return True
    return False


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
            prefix = clause[: found.start()]
            if prefix and prefix[-1] in "不未无非":
                continue
            if _C6_NEGATION_OR_META.search(prefix):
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
                    "classification": (
                        "known_violation"
                        if record.get("task_id") in C6_KNOWN_VIOLATION_TASKS
                        else "vocabulary_boundary_needs_review"
                    ),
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
    known_tasks = sorted(
        {
            item["task_id"]
            for item in items
            if item.get("classification") == "known_violation"
        }
    )
    boundary_tasks = sorted(
        {
            item["task_id"]
            for item in items
            if item.get("classification") == "vocabulary_boundary_needs_review"
        }
    )
    return {
        "rule_id": "c6_causal_wording_disclosure_v1",
        "enforced_at_runtime": False,
        "pattern": C6_DISCLOSURE_PATTERN_TEXT,
        "flagged_count": len(items),
        "flagged_tasks": flagged_tasks,
        "flagged_ok_tasks": flagged_ok_tasks,
        "known_violation_tasks": known_tasks,
        "boundary_review_tasks": boundary_tasks,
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
    if record.get("degraded"):
        kinds.append("latency_budget_exceeded")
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
        "decision_verdict": None,
        "decision_sufficient": None,
        "advisories": [],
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
        "low_trust_downgraded": False,
        "degraded": False,
        "causal_wording_flagged": False,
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
        decision = result.conclusion.get("decision") or {}
        if isinstance(decision, dict):
            record["decision_verdict"] = decision.get("verdict")
            record["decision_sufficient"] = decision.get("sufficient")
        record["advisories"] = list(result.conclusion.get("advisories") or [])
        low_trust = _low_trust_downgraded(result.conclusion, decision)
        record["low_trust_downgrade"] = low_trust
        record["low_trust_downgraded"] = low_trust
        record["degraded"] = bool(
            (result.conclusion.get("audit") or {}).get("degraded")
        )
        record["causal_wording_flagged"] = _causal_wording_flagged(
            result.conclusion
        )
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
            "decision_rule_version": metrics.get("decision_rule_version"),
            "decision_sufficiency_rate": metrics["decision_sufficiency_rate"],
            "decision_sufficiency_rate_ok_only": metrics[
                "decision_sufficiency_rate_ok_only"
            ],
            "decision_sufficiency_definition": metrics[
                "decision_sufficiency_definition"
            ],
            "verdict_distribution": metrics.get("verdict_distribution"),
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
            "semantic_support_pairs": metrics.get("semantic_support_pairs"),
            "semantic_support_tasks": metrics.get("semantic_support_tasks"),
            "semantic_support_partial_rate": metrics.get(
                "semantic_support_partial_rate"
            ),
            "semantic_support_wrong_status_rate": metrics.get(
                "semantic_support_wrong_status_rate"
            ),
            "semantic_support_agreement": metrics.get(
                "semantic_support_agreement"
            ),
            "low_trust_downgrade_rate": metrics["low_trust_downgrade_rate"],
            "causal_wording_violation_count": metrics.get(
                "causal_wording_violation_count"
            ),
            "causal_wording_flagged_tasks": metrics.get(
                "causal_wording_flagged_tasks"
            ),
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
            "degraded_rate": metrics.get("degraded_rate"),
            "latency_soft_budget_s": metrics.get("latency_soft_budget_s"),
            "latency_hard_budget_s": metrics.get("latency_hard_budget_s"),
            "latency_over_hard_budget_count": metrics.get(
                "latency_over_hard_budget_count"
            ),
        },
    }


def _apply_semantic_fields(target: dict, semantic: dict | None) -> None:
    target.update(_semantic_defaults())
    if semantic:
        for key in SEMANTIC_FIELDS:
            if key in semantic:
                target[key] = semantic[key]


def compute_metrics(
    records: list[dict],
    meta: dict | None = None,
    semantic: dict | None = None,
) -> dict:
    total = len(records)
    resolved_meta = _resolve_meta(meta, records)
    data_source = resolved_meta["data_source"]
    soft_budget = resolved_meta.get("latency_soft_budget_s", 90)
    hard_budget = resolved_meta.get("latency_hard_budget_s", 120)
    has_decision_fields = any(
        "decision_verdict" in record or "decision_sufficient" in record
        for record in records
    )
    rule_version = (
        DECISION_RULE_VERSION
        if not records or has_decision_fields
        else "legacy"
    )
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
        "decision_rule_version": rule_version,
        "verdict_distribution": {item: 0 for item in VERDICT_ORDER},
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
        "degraded_rate": 0.0,
        "latency_soft_budget_s": soft_budget,
        "latency_hard_budget_s": hard_budget,
        "latency_over_hard_budget_count": 0,
        "causal_wording_violation_count": 0,
        "causal_wording_flagged_tasks": [],
        "split_metrics": {},
        "retention": resolved_meta.get("retention"),
        "offline_replay_pass_rate": 0.0,
        "offline_replay_runs": 0,
        "verify_replay_runs": 0,
        "verify_status_match_rate": 0.0,
        "verify_confidence_delta_mean": 0.0,
        "failure_counts": {},
        "citation_coverage_kind": "structural",
        "citation_coverage_note": CITATION_COVERAGE_NOTE,
        "data_source": data_source,
        "model": resolved_meta["model"],
        "retrieval": resolved_meta["retrieval"],
    }
    _apply_semantic_fields(base, semantic)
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

    verdict_distribution = {item: 0 for item in VERDICT_ORDER}
    for r in records:
        verdict = r.get("decision_verdict") or "unknown"
        if verdict not in verdict_distribution:
            verdict = "unknown"
        verdict_distribution[verdict] += 1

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
            "verdict_distribution": verdict_distribution,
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
                sum(1 for r in completed if _record_low_trust_downgraded(r))
                / max(1, len(completed)),
                3,
            ),
            "degraded_rate": round(
                sum(1 for r in completed if r.get("degraded"))
                / max(1, len(completed)),
                3,
            ),
            "latency_over_hard_budget_count": sum(
                1
                for r in completed
                if float(r.get("elapsed_s") or 0.0) > float(hard_budget or 0)
            ),
            "causal_wording_violation_count": sum(
                1 for r in completed if r.get("causal_wording_flagged")
            ),
            "causal_wording_flagged_tasks": sorted(
                {
                    r.get("task_id")
                    for r in completed
                    if r.get("causal_wording_flagged") and r.get("task_id")
                }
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
    split_groups: dict[str, list[dict]] = {}
    for r in records:
        split = str(r.get("split") or "unknown")
        split_groups.setdefault(split, []).append(r)
    semantic_by_split = (semantic or {}).get("by_split") or {}
    split_metrics: dict[str, dict] = {}
    for split, group in sorted(split_groups.items()):
        split_completed = [r for r in group if r.get("status") != "error"]
        split_ok = sum(
            1 for r in split_completed if _conclusion_status(r) == "ok"
        )
        split_partial = sum(
            1 for r in split_completed if _conclusion_status(r) == "partial"
        )
        split_verdict = {item: 0 for item in VERDICT_ORDER}
        for r in group:
            verdict = r.get("decision_verdict") or "unknown"
            if verdict not in split_verdict:
                verdict = "unknown"
            split_verdict[verdict] += 1
        split_semantic = semantic_by_split.get(split) or {}
        split_metrics[split] = {
            "tasks": len(group),
            "completed": len(split_completed),
            "errors": len(group) - len(split_completed),
            "decision_sufficiency_rate": round(
                split_ok / max(1, len(split_completed)), 3
            ),
            "partial_rate": round(
                split_partial / max(1, len(split_completed)), 3
            ),
            "verdict_distribution": split_verdict,
            "semantic_support_rate": split_semantic.get(
                "semantic_support_rate"
            ),
        }
    base["split_metrics"] = split_metrics
    _apply_semantic_fields(base, semantic)
    base["sections"] = _build_sections(base)
    return base


def build_report_artifact(
    metrics: dict, c6_disclosure: dict | None = None
) -> dict:
    """Structured JSON report artifact with pipeline/quality/cost sections."""
    data_source = metrics.get("data_source")
    notes = {
        "decision_sufficiency_rate": DECISION_SUFFICIENCY_DEFINITION,
        "decision_semantics": (
            (
                "旧产物未记录 decision/verdict 字段（decision_rule_version=legacy）；"
                "verdict 分布中的 unknown 表示未记录。"
            )
            if metrics.get("decision_rule_version") == "legacy"
            else ""
        )
        + (
            "decision.rule_version=0.3.0：supported=支持；conflicting=证据反驳（可决策）；"
            "unsupported=不可决策；ok 当且仅当全部主张可决策且无阻断缺口；"
            "partial_categories 的 unresolved_conflict 仅表示证据内部冲突。"
        ),
        "partial_breakdown": PARTIAL_BREAKDOWN_NOTE,
        "citation_coverage": CITATION_COVERAGE_NOTE,
        "semantic_support_rate": semantic_support_report_note(metrics),
        "credits": metrics.get("credits_note"),
        "causal_wording_diagnostic": (
            "causal_wording_flagged 仅诊断 supported 主张的疑似因果/绝对措辞，"
            "不改变 status/verdict/ok-only；固定词表非穷尽，计数为下界"
            "（如“能延长”未覆盖），C2 抽检覆盖。"
        ),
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
        "decision_rule_version": metrics.get("decision_rule_version"),
        "decision_sufficiency_definition": metrics.get(
            "decision_sufficiency_definition"
        ),
        "verdict_distribution": metrics.get("verdict_distribution"),
        "status_distribution": metrics.get("status_distribution"),
        "partial_breakdown": metrics.get("partial_breakdown"),
        "partial_breakdown_rates": metrics.get("partial_breakdown_rates"),
        "failure_counts": metrics.get("failure_counts"),
        "semantic_support_rate": metrics.get("semantic_support_rate"),
        "semantic_support_status": metrics.get("semantic_support_status"),
        "semantic_support_note": metrics.get("semantic_support_note"),
        "semantic_support_pairs": metrics.get("semantic_support_pairs"),
        "semantic_support_tasks": metrics.get("semantic_support_tasks"),
        "semantic_support_partial_rate": metrics.get(
            "semantic_support_partial_rate"
        ),
        "semantic_support_wrong_status_rate": metrics.get(
            "semantic_support_wrong_status_rate"
        ),
        "semantic_support_agreement": metrics.get("semantic_support_agreement"),
        "annotations_file": metrics.get("annotations_file"),
        "low_trust_downgrade_rate": metrics.get("low_trust_downgrade_rate"),
        "causal_wording_violation_count": metrics.get(
            "causal_wording_violation_count"
        ),
        "causal_wording_flagged_tasks": metrics.get(
            "causal_wording_flagged_tasks"
        ),
        "degraded_rate": metrics.get("degraded_rate"),
        "latency_soft_budget_s": metrics.get("latency_soft_budget_s"),
        "latency_hard_budget_s": metrics.get("latency_hard_budget_s"),
        "latency_over_hard_budget_count": metrics.get(
            "latency_over_hard_budget_count"
        ),
        "split_metrics": metrics.get("split_metrics"),
        "retention": metrics.get("retention"),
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
    retention_stats = auto_purge(
        cleanup_roots([root], ROOT),
        config.raw_retention_days,
    )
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
        verify_num_predict=config.verify_num_predict,
        soft_latency_s=config.soft_latency_s,
        max_latency_s=config.max_latency_s,
        raw_retention_days=0,
        cache_retention_days=config.cache_retention_days,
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
        "latency_soft_budget_s": getattr(options, "soft_latency_s", 90),
        "latency_hard_budget_s": getattr(options, "max_latency_s", 120),
        "retention": retention_stats,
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
        "retention": retention_stats,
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
    for key in (
        "latency_soft_budget_s",
        "latency_hard_budget_s",
        "retention",
    ):
        if metrics.get(key) is not None:
            meta[key] = metrics[key]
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


def _semantic_from_metrics(metrics: dict) -> dict | None:
    if metrics.get("semantic_support_status") != "measured":
        return None
    semantic = {key: metrics.get(key) for key in SEMANTIC_FIELDS}
    by_split = {}
    for split, item in (metrics.get("split_metrics") or {}).items():
        if isinstance(item, dict) and item.get("semantic_support_rate") is not None:
            by_split[split] = {
                "semantic_support_rate": item["semantic_support_rate"]
            }
    if by_split:
        semantic["by_split"] = by_split
    return semantic


def _effective_metrics(
    metrics: dict,
    records: list[dict],
    semantic: dict | None = None,
) -> dict:
    meta = _infer_meta_from_metrics(metrics, records)
    if meta.get("retention") is None and metrics.get("retention") is not None:
        meta["retention"] = metrics["retention"]
    chosen_semantic = (
        semantic if semantic is not None else _semantic_from_metrics(metrics)
    )
    if records:
        return compute_metrics(records, meta=meta, semantic=chosen_semantic)
    derived = compute_metrics([], meta=meta, semantic=chosen_semantic)
    merged = dict(derived)
    for key, value in metrics.items():
        if key in {
            "decision_sufficiency_rate",
            "decision_sufficiency_rate_ok_only",
            "sections",
        } or key in SEMANTIC_FIELDS:
            continue
        if value is not None:
            merged[key] = value
    merged["decision_sufficiency_rate"] = (
        metrics.get("decision_sufficiency_rate_ok_only", 0.0) or 0.0
    )
    merged["decision_sufficiency_rate_ok_only"] = merged[
        "decision_sufficiency_rate"
    ]
    _apply_semantic_fields(merged, chosen_semantic)
    merged["citation_coverage_kind"] = "structural"
    merged["citation_coverage_note"] = CITATION_COVERAGE_NOTE
    merged["sections"] = _build_sections(merged)
    return merged


def write_report_json(
    runs_dir: Path, semantic: dict | None = None
) -> Path:
    runs_dir = Path(runs_dir)
    metrics, records = _load_results(runs_dir)
    effective = _effective_metrics(metrics, records, semantic=semantic)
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


def _safe_annotation_path(path) -> str:
    p = Path(path)
    try:
        return str(p.resolve().relative_to(ROOT))
    except (OSError, ValueError):
        return p.name


def _sanitize_retention_for_summary(retention) -> dict | None:
    """Keep retention stats while redacting any local path/secret in warnings."""
    if not isinstance(retention, dict):
        return None
    result = {}
    for key in (
        "raw_retention_days",
        "disabled",
        "candidate_files",
        "auto_purged_files",
        "auto_purged_bytes",
    ):
        if key in retention:
            result[key] = retention[key]
    warnings = retention.get("warnings")
    if isinstance(warnings, list):
        sanitized = []
        for item in warnings:
            text = str(item)
            text = re.sub(
                r"tvly-[A-Za-z0-9_-]{6,}", "[REDACTED_KEY]", text
            )
            text = re.sub(
                r"TAVILY_API_KEY\s*=\s*\S+",
                "TAVILY_API_KEY=[REDACTED]",
                text,
            )
            text = re.sub(
                r"(?:[A-Za-z]:)?(?:/Users/|/home/|/private/|/tmp/|/var/folders/)[^\s\"']*",
                "[LOCAL_PATH]",
                text,
            )
            sanitized.append(text)
        result["warnings"] = sanitized
    return result


def apply_annotations(runs_dir: Path, annotation_paths) -> tuple[dict, list[dict]]:
    """Load annotations, recompute metrics.json/report.json/report.md fields."""
    from .annotations import compute_semantic_metrics, load_annotations

    runs_dir = Path(runs_dir)
    paths = (
        [annotation_paths]
        if isinstance(annotation_paths, (str, Path))
        else list(annotation_paths or [])
    )
    rows = load_annotations(paths, runs_dir)
    semantic = compute_semantic_metrics(rows, eval_dir=runs_dir)
    semantic["annotations_file"] = ", ".join(
        _safe_annotation_path(path) for path in paths
    )
    metrics, records = _load_results(runs_dir)
    effective = _effective_metrics(metrics, records, semantic=semantic)
    (runs_dir / "metrics.json").write_text(
        json.dumps(effective, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return semantic, rows


def build_eval_summary(
    runs_dir: Path, annotation_paths=None
) -> dict:
    """Build a redacted, schema-valid eval summary for repository storage."""
    from .annotations import compute_semantic_metrics, load_annotations
    from .manifest import git_info

    runs_dir = Path(runs_dir)
    metrics, records = _load_results(runs_dir)
    paths = []
    if annotation_paths:
        paths = (
            [annotation_paths]
            if isinstance(annotation_paths, (str, Path))
            else list(annotation_paths)
        )
    rows: list[dict] = []
    semantic: dict | None = None
    if paths:
        rows = load_annotations(paths, runs_dir)
        semantic = compute_semantic_metrics(rows, eval_dir=runs_dir)
        semantic["annotations_file"] = ", ".join(
            _safe_annotation_path(path) for path in paths
        )
    effective = _effective_metrics(metrics, records, semantic=semantic)

    task_summaries = []
    for record in sorted(
        records, key=lambda item: str(item.get("task_id") or "")
    ):
        confidence_overall = None
        run_dir = record.get("run_dir")
        if run_dir:
            try:
                conclusion = json.loads(
                    (Path(run_dir) / "conclusion.json").read_text(
                        encoding="utf-8"
                    )
                )
                confidence_overall = (
                    (conclusion.get("confidence") or {}).get("overall")
                )
            except (OSError, json.JSONDecodeError):
                confidence_overall = None
        task_summaries.append(
            {
                "task_id": str(record.get("task_id") or ""),
                "split": str(record.get("split") or "unknown"),
                "status": str(record.get("status") or "error"),
                "conclusion_status": record.get("conclusion_status"),
                "decision_verdict": record.get("decision_verdict"),
                "partial_categories": list(
                    record.get("partial_categories") or []
                ),
                "citation_coverage": float(
                    record.get("citation_coverage") or 0.0
                ),
                "confidence_overall": confidence_overall,
                "elapsed_s": float(record.get("elapsed_s") or 0.0),
                "credits": float(record.get("credits") or 0.0),
                "failure_kinds": list(record.get("failure_kinds") or []),
            }
        )

    annotations_summary = None
    if rows:
        semantic_rows = compute_semantic_metrics(rows, eval_dir=runs_dir)
        annotations_summary = {
            "task_ids": semantic_rows.get("task_ids", []),
            "pairs": semantic_rows.get("semantic_support_pairs", 0),
            "primary_pairs": len(
                [row for row in rows if row.get("role") == "primary"]
            ),
            "review_pairs": len(
                [row for row in rows if row.get("role") == "review"]
            ),
            "semantic_support_rate": semantic_rows.get("semantic_support_rate"),
            "partial_rate": semantic_rows.get("semantic_support_partial_rate"),
            "wrong_status_rate": semantic_rows.get(
                "semantic_support_wrong_status_rate"
            ),
            "agreement": semantic_rows.get("semantic_support_agreement"),
            "labelers": sorted({row.get("labeler") for row in rows}),
            "roles": sorted({row.get("role") for row in rows}),
            "files": [_safe_annotation_path(path) for path in paths],
        }
    elif effective.get("semantic_support_status") == "measured":
        annotations_summary = {
            "task_ids": [],
            "pairs": effective.get("semantic_support_pairs", 0),
            "semantic_support_rate": effective.get("semantic_support_rate"),
            "partial_rate": effective.get("semantic_support_partial_rate"),
            "wrong_status_rate": effective.get(
                "semantic_support_wrong_status_rate"
            ),
            "agreement": effective.get("semantic_support_agreement"),
            "files": [
                str(effective.get("annotations_file") or "")
            ],
        }

    notes = [
        f"decision_rule_version={effective.get('decision_rule_version', DECISION_RULE_VERSION)}："
        "supported=支持；conflicting=证据反驳（可决策）；"
        "unsupported=不可决策；ok 当且仅当全部主张可决策且无阻断缺口。",
        (
            (
                "semantic_support_rate："
                + semantic_support_report_note(effective)
                + "。"
            )
            if effective.get("semantic_support_status") == "measured"
            else "semantic_support_rate 未测（需人工抽检）；未标注前不伪造数值。"
        ),
        "C6 D6=A：causal_wording_flagged 仅诊断 supported 主张的疑似因果/绝对措辞，"
        "不改变 status/verdict；固定词表非穷尽，计数为下界。",
        "holdout guardrail 非阻断（D4）：目标 ok-only ≥30% 或与 dev 差距 ≤20pp。",
    ]
    if effective.get("data_source") == "mock":
        notes.append(
            "mock 运行：离线样例检索，不得作为真实基线或达标依据。"
        )
    summary = {
        "schema_version": "0.3.0",
        "eval_id": runs_dir.name,
        "created_at": utc_now(),
        "decision_rule_version": effective.get(
            "decision_rule_version", DECISION_RULE_VERSION
        ),
        "data_source": effective.get("data_source", "unknown"),
        "model": effective.get("model") or {},
        "retrieval": effective.get("retrieval") or {},
        "code": git_info(),
        "tasks": int(effective.get("tasks", len(records))),
        "completed": int(effective.get("completed", 0)),
        "errors": int(effective.get("errors", 0)),
        "metrics": {
            "decision_rule_version": effective.get(
                "decision_rule_version", DECISION_RULE_VERSION
            ),
            "decision_sufficiency_rate": float(
                effective.get("decision_sufficiency_rate") or 0.0
            ),
            "decision_sufficiency_rate_ok_only": float(
                effective.get("decision_sufficiency_rate_ok_only") or 0.0
            ),
            "decision_sufficiency_definition": effective.get(
                "decision_sufficiency_definition"
            ),
            "partial_rate": float(effective.get("partial_rate") or 0.0),
            "partial_breakdown": effective.get("partial_breakdown") or {},
            "partial_breakdown_rates": effective.get(
                "partial_breakdown_rates"
            )
            or {},
            "verdict_distribution": effective.get("verdict_distribution") or {},
            "citation_coverage": float(
                effective.get("citation_coverage") or 0.0
            ),
            "citation_coverage_kind": effective.get(
                "citation_coverage_kind", "structural"
            ),
            "semantic_support_rate": effective.get("semantic_support_rate"),
            "semantic_support_status": effective.get(
                "semantic_support_status", "not_measured"
            ),
            "semantic_support_note": effective.get(
                "semantic_support_note", SEMANTIC_SUPPORT_NOTE
            ),
            "semantic_support_pairs": int(
                effective.get("semantic_support_pairs") or 0
            ),
            "semantic_support_tasks": int(
                effective.get("semantic_support_tasks") or 0
            ),
            "semantic_support_partial_rate": effective.get(
                "semantic_support_partial_rate"
            ),
            "semantic_support_wrong_status_rate": effective.get(
                "semantic_support_wrong_status_rate"
            ),
            "semantic_support_agreement": effective.get(
                "semantic_support_agreement"
            ),
            "low_trust_downgrade_rate": float(
                effective.get("low_trust_downgrade_rate") or 0.0
            ),
            "p50_latency_s": float(effective.get("p50_latency_s") or 0.0),
            "p95_latency_s": float(effective.get("p95_latency_s") or 0.0),
            "degraded_rate": float(effective.get("degraded_rate") or 0.0),
            "latency_soft_budget_s": int(
                effective.get("latency_soft_budget_s") or 90
            ),
            "latency_hard_budget_s": int(
                effective.get("latency_hard_budget_s") or 120
            ),
            "latency_over_hard_budget_count": int(
                effective.get("latency_over_hard_budget_count") or 0
            ),
            "total_credits": float(effective.get("total_credits") or 0.0),
            "avg_credits_per_task": float(
                effective.get("avg_credits_per_task") or 0.0
            ),
            "avg_cost_usd": float(effective.get("avg_cost_usd") or 0.0),
            "credits_source": str(
                effective.get("credits_source") or "unknown"
            ),
            "failure_counts": effective.get("failure_counts") or {},
            "split_metrics": effective.get("split_metrics") or {},
            "causal_wording_violation_count": int(
                effective.get("causal_wording_violation_count") or 0
            ),
            "causal_wording_flagged_tasks": list(
                effective.get("causal_wording_flagged_tasks") or []
            ),
            "retention": _sanitize_retention_for_summary(
                effective.get("retention")
            ),
        },
        "task_summaries": task_summaries,
        "annotations": annotations_summary,
        "notes": notes,
    }
    Validator(_schema("eval-summary")).validate(summary)
    return summary


def write_eval_summary(
    runs_dir: Path,
    annotation_paths=None,
    out: Path | None = None,
) -> Path:
    runs_dir = Path(runs_dir)
    summary = build_eval_summary(runs_dir, annotation_paths)
    target = (
        Path(out)
        if out is not None
        else ROOT / "reports" / "eval-summaries" / f"{runs_dir.name}.json"
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return target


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
                f"决策语义版本={metrics.get('decision_rule_version', DECISION_RULE_VERSION)}；"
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
                "[终点语义] "
                "verdict 分布="
                + "，".join(
                    f"{key}={(metrics.get('verdict_distribution') or {}).get(key, 0)}"
                    for key in VERDICT_ORDER
                )
                + f"；低可信降权率={_pct(metrics.get('low_trust_downgrade_rate', 0.0))}；"
                f"causal_wording_violation_count={metrics.get('causal_wording_violation_count', 0)}；"
                f"degraded_rate={_pct(metrics.get('degraded_rate', 0.0))}"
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
                f"{metrics.get('avg_extract_calls', 0.0)}；"
                f"延迟预算(soft/hard)={metrics.get('latency_soft_budget_s', 90)}s/"
                f"{metrics.get('latency_hard_budget_s', 120)}s"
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
    semantic_target = "≥ 70%；未做人工抽检前不伪造数字"
    if semantic is not None:
        semantic_target = (
            "≥ 70%；达到目标"
            if float(semantic) >= 0.7
            else "≥ 70%；未达目标"
        )
    breakdown = metrics.get("partial_breakdown") or {}
    breakdown_rates = metrics.get("partial_breakdown_rates") or {}
    lines.extend(
        [
            "",
            f"## 质量指标（quality）· data_source = {data_source}",
            "",
            f"- {config_line}",
            f"- 决策语义版本：{metrics.get('decision_rule_version', DECISION_RULE_VERSION)}",
            *(
                [
                    "- 注意：旧产物未记录 `decision`/`decision_verdict` 字段"
                    "（`decision_rule_version=legacy`）；verdict 分布中的 `unknown` 表示未记录，"
                    "不代表全部无法判定。"
                ]
                if metrics.get("decision_rule_version") == "legacy"
                else []
            ),
            f"- 决策充分率口径：{DECISION_SUFFICIENCY_DEFINITION}",
            f"- 引用覆盖率口径：{CITATION_COVERAGE_NOTE}",
            "",
            "| 指标 | 数值 | 目标 / 口径 |",
            "| --- | --- | --- |",
            f"| 决策充分率（ok-only） | {_pct(metrics.get('decision_sufficiency_rate'))} | M1 ≥ 40%；长期 ≥ 70%；partial 记为不充分 |",
            f"| partial 率 | {_pct(metrics.get('partial_rate'))} | 基线 |",
            f"| blocked 率 | {_pct(metrics.get('blocked_rate'))} | 基线 |",
            f"| 结论状态分布 | {status_text} | 基线（ok/partial/blocked/needs_clarification/error） |",
            f"| 引用覆盖率（结构性指标） | {_pct(metrics.get('citation_coverage'))} | 100%；仅检查 evidence_refs 是否存在，不代表语义支持 |",
            f"| semantic_support_rate | {semantic_text} | {semantic_target} |",
            f"| 低可信降权率 | {_pct(metrics.get('low_trust_downgrade_rate'))} | 基线 |",
            "",
            "### partial 构成",
            "",
            "多标签计数：一条任务可同时命中多类；仅来自 `unsupported` 主张的 "
            "`gap_category` / `partial_categories`；`conflicting` 表示证据反驳（可决策），"
            "不再计入 `unresolved_conflict`；`unresolved_conflict` 仅表示证据内部冲突无法判定。",
            "",
            "| 类别 | 含义 | 任务数 | 占 partial 比例 |",
            "| --- | --- | --- | --- |",
        ]
    )
    category_labels = {
        "evidence_irrelevant": "证据无关",
        "evidence_insufficient": "证据不足",
        "unresolved_conflict": "证据内部冲突未解",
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
        ]
    )

    verdicts = metrics.get("verdict_distribution") or {}
    lines.extend(
        [
            "",
            "### 终点语义 / verdict 分布",
            "",
            "- 口径：`supported`=证据支持；`conflicting`=证据反驳（可决策的否定结论）；"
            "`unsupported`=不可决策。`ok` 当且仅当全部主张可决策且无阻断缺口；"
            "模型草稿 caveat、来源缺失、`<2` 证据仅为非阻断 `advisories`；"
            "低可信仅来源为阻断项。",
            "- verdict 分布："
            + "，".join(f"{key}={verdicts.get(key, 0)}" for key in VERDICT_ORDER),
            "",
            "### 分层结果（split_metrics）",
            "",
            "| split | 任务数 | 完成 | 错误 | 决策充分率(ok-only) | partial 率 | semantic_support_rate |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    split_metrics = metrics.get("split_metrics") or {}
    if split_metrics:
        for split, item in sorted(split_metrics.items()):
            split_semantic = item.get("semantic_support_rate")
            lines.append(
                f"| `{split}` | {item.get('tasks', 0)} | {item.get('completed', 0)} | "
                f"{item.get('errors', 0)} | {_pct(item.get('decision_sufficiency_rate'))} | "
                f"{_pct(item.get('partial_rate'))} | "
                f"{SEMANTIC_SUPPORT_NOTE if split_semantic is None else _pct(split_semantic)} |"
            )
        lines.append(
            "- holdout guardrail（非阻断，D4）：目标 ok-only ≥30% 或与 dev 差距 ≤20pp；"
            "单次报告仅展示各 split 指标，跨运行比较见验收摘要/交付说明。"
        )
    else:
        lines.append("| `unknown` | - | - | - | - | - | - |")

    lines.extend(
        [
            "",
            "### 人工抽检（semantic_support_rate）",
            "",
        ]
    )
    if metrics.get("semantic_support_status") == "measured":
        semantic_status = _semantic_target_status(metrics) or "状态未知"
        lines.extend(
            [
                f"- semantic_support_rate={_pct(semantic)}（严格口径 support/引用对；目标 ≥70%；{semantic_status}）",
                f"- 引用对={metrics.get('semantic_support_pairs')}；"
                f"任务数={metrics.get('semantic_support_tasks')}；"
                f"partial 比例={metrics.get('semantic_support_partial_rate')}；"
                f"wrong_status 比例={metrics.get('semantic_support_wrong_status_rate')}；"
                f"盲复核一致率={metrics.get('semantic_support_agreement')}",
                f"- 标注文件：`{metrics.get('annotations_file') or '未记录'}`",
            ]
        )
    else:
        lines.extend(
            [
                f"- semantic_support_rate：{SEMANTIC_SUPPORT_NOTE}（status={metrics.get('semantic_support_status')}）",
                "- 抽检命令：`python3 -m intentcompiler eval sample <eval_dir> --n 10 --seed 42 --out <sheet.jsonl>`；"
                "标注完成后用 `eval report <eval_dir> --annotations <file>` 回写指标；未标注前不伪造数值。",
            ]
        )

    lines.extend(
        [
            "",
            "### 延迟预算与降级",
            "",
            f"- 延迟预算（D2）：soft={metrics.get('latency_soft_budget_s', 90)}s / "
            f"hard={metrics.get('latency_hard_budget_s', 120)}s",
            f"- 延迟 P50 / P95：{metrics.get('p50_latency_s', 0.0)}s / {metrics.get('p95_latency_s', 0.0)}s",
            f"- degraded_rate={_pct(metrics.get('degraded_rate', 0.0))}；"
            f"超硬预算任务数={metrics.get('latency_over_hard_budget_count', 0)}",
            "",
            "### 保留期清理",
            "",
        ]
    )
    retention = metrics.get("retention")
    if isinstance(retention, dict):
        lines.append(
            f"- raw_retention_days={retention.get('raw_retention_days', retention.get('retention_days'))}；"
            f"auto_purged_files={retention.get('auto_purged_files', retention.get('deleted_files', 0))}；"
            f"auto_purged_bytes={retention.get('auto_purged_bytes', retention.get('bytes_freed', 0))}；"
            f"warnings={len(retention.get('warnings') or [])}"
        )
    else:
        lines.append("- 未记录（旧产物或未启用自动清理统计）。")

    lines.extend(["", "## 分项", ""])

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
            "## C6 因果措辞披露（提示词层约束 · 仅诊断不改 status）",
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
        known_text = "、".join(
            f"`{t}`" for t in disclosure.get("known_violation_tasks", [])
        ) or "无"
        boundary_text = "、".join(
            f"`{t}`" for t in disclosure.get("boundary_review_tasks", [])
        ) or "无"
        lines.append(
            f"- 命中 `supported` 主张 {disclosure['flagged_count']} 条，"
            f"涉及任务：{task_text}；"
            f"其中 `status=ok` 的任务：{ok_task_text}。"
        )
        lines.append(
            f"- 已知违规（M0 基线/明确规则违反，需优先 C2 抽检）：{known_text}；"
            f"词表边界需人工判定：{boundary_text}（固定词表非穷尽，计数为下界）。"
        )
        lines.append(
            f"- 注意：当前 ok-only={_pct(metrics.get('decision_sufficiency_rate'))}"
            "（按原始 status 统计，包含上述 `status=ok` 的违规样本）；"
            "M1 D6=A 未做运行时降级，这些样本未被剔除或改写。"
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
            "（固定词表非穷尽，且 M1 D6=A 无确定性运行时校验）。"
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
        if ok_rate >= 0.4:
            lines.append(
                f"- 真实检索下决策充分率（ok-only）达到 M1 ≥40% 成功标准（{_pct(ok_rate)}；长期目标 ≥70%）。"
            )
        else:
            lines.append(
                f"- 真实检索下决策充分率（ok-only）未达 M1 ≥40% 成功标准（{_pct(ok_rate)}）。"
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
    elif float(semantic) >= 0.7:
        lines.append(
            f"- semantic_support_rate={_pct(semantic)}"
            f"（{metrics.get('semantic_support_pairs', 0)} 引用对）达到 ≥70% 目标。"
        )
    else:
        lines.append(
            f"- semantic_support_rate={_pct(semantic)}"
            f"（{metrics.get('semantic_support_pairs', 0)} 引用对）"
            "未达 ≥70% 目标，不能宣称语义支持达标。"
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
