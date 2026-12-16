"""Conclusion assembly rules shared by live runs and replay."""

from __future__ import annotations

import re

from .storage import utc_now

GAP_CATEGORIES = (
    "evidence_irrelevant",
    "evidence_insufficient",
    "unresolved_conflict",
    "unknown",
)
DECISION_RULE_VERSION = "0.3.0"
LOW_TRUST_CONFIDENCE_CAP = 0.45
_PLACEHOLDER_GAPS = {
    "",
    "无",
    "无。",
    "none",
    "n/a",
    "na",
    "null",
    "no_gap",
    "no_gaps",
    "missing",
}
_EVIDENCE_ID_RE = re.compile(r"^ev_[a-z0-9_]+$")
_TEXT_NORMALIZE_RE = re.compile(
    r"[\s\"'“”‘’「」『』，。！？；：,.!?;:（）()【】\[\]]+"
)

_VERDICT_FALLBACK_TEXT = {
    "supported": "证据支持该主张。",
    "refuted": "证据反驳该主张，该主张不成立。",
    "mixed": "证据部分支持、部分反驳该主张。",
    "insufficient": "证据不足，无法形成可决策结论。",
    "unresolved_conflict": "证据相互冲突，无法判定。",
    "evidence_irrelevant": "证据与主张无关，无法判定。",
    "low_trust_only": "仅有低可信来源支持，不足以形成可决策结论。",
    "undetermined": "证据不足，无法形成可决策结论。",
    "blocked": "证据不足，无法形成可决策结论。",
}


def _normalize_text(text: str) -> str:
    return _TEXT_NORMALIZE_RE.sub("", str(text or "")).lower()


def clean_advisory_gaps(values) -> list[str]:
    """Drop placeholder/dirty draft gaps and dedupe (truncate 300, max 10)."""
    result: list[str] = []
    seen: set[str] = set()
    for raw in values or []:
        text = str(raw).strip()
        if not text or text.lower() in _PLACEHOLDER_GAPS:
            continue
        if text in GAP_CATEGORIES:
            continue
        if _EVIDENCE_ID_RE.fullmatch(text):
            continue
        text = text[:300]
        if text in seen:
            continue
        seen.add(text)
        result.append(text)
        if len(result) >= 10:
            break
    return result


def classify_partial_categories(conclusion: dict) -> list[str]:
    """Derive partial categories from structured claim/conclusion fields.

    - unsupported claim -> its gap_category (or unknown when absent)
    - partial caused only by low-trust blocking -> evidence_insufficient
    """
    if conclusion.get("status") != "partial":
        return []
    categories: set[str] = set()
    for claim in conclusion.get("claims", []):
        if claim.get("status") == "unsupported":
            category = claim.get("gap_category")
            categories.add(
                category if category in GAP_CATEGORIES else "unknown"
            )
    if not categories:
        categories.add("evidence_insufficient")
    return [item for item in GAP_CATEGORIES if item in categories]


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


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


def build_options(status: str, gaps: list[str]) -> list[dict]:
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


def assemble_conclusion(
    intent: dict,
    draft: dict,
    evidence: list[dict],
    evidence_pack: dict,
    *,
    model_name: str,
    redactions_applied: bool,
    method_cards: list[dict],
    run_id: str | None = None,
    replay: dict | None = None,
    degraded: bool = False,
    degradation_reason: str | None = None,
) -> dict:
    valid_ids = {item["evidence_id"] for item in evidence}
    trust_by_id = {item["evidence_id"]: item["trust"] for item in evidence}
    low_trust_only: list[str] = []
    low_trust_claim_ids: list[str] = []
    claims = []
    seen_text: set[str] = set()
    for raw in draft.get("claims", [])[:6]:
        text = str(raw.get("text", "")).strip()[:1000]
        if not text or text in seen_text:
            continue
        seen_text.add(text)

        status = str(raw.get("status", "unsupported"))
        if status not in {"supported", "conflicting", "unsupported"}:
            status = "unsupported"
        confidence = _clamp(float(raw.get("confidence", 0.0)))
        original_confidence = round(confidence, 2)
        refs = [ref for ref in raw.get("evidence_refs", []) if ref in valid_ids]
        gap = str(raw.get("gap_reason") or "").strip()[:500]
        gap_category = str(raw.get("gap_category") or "").strip()
        confidence_adjustment: dict | None = None

        if status in {"supported", "conflicting"} and not refs:
            status = "unsupported"
            gap = gap or "模型未给出有效证据引用"
            confidence = min(confidence, 0.3)
        if status == "unsupported":
            refs = []
            gap = gap or "现有证据不足"
            if gap_category not in GAP_CATEGORIES:
                gap_category = "unknown"
        elif refs and all(trust_by_id[ref] == "low" for ref in refs):
            confidence = min(confidence, LOW_TRUST_CONFIDENCE_CAP)
            confidence_adjustment = {
                "reason": "low_trust_only",
                "cap": LOW_TRUST_CONFIDENCE_CAP,
                "original": original_confidence,
            }
            low_trust_only.append(text[:40])
            low_trust_claim_ids.append(f"c{len(claims) + 1}")

        claim = {
            "claim_id": f"c{len(claims) + 1}",
            "text": text,
            "status": status,
            "confidence": round(confidence, 2),
            "evidence_refs": refs,
        }
        if status == "unsupported":
            claim["gap_reason"] = gap
            claim["gap_category"] = gap_category
        if confidence_adjustment is not None:
            claim["confidence_adjustment"] = confidence_adjustment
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
                "gap_category": "unknown",
            }
        ]

    blocking_claim_ids = [
        claim["claim_id"]
        for claim in claims
        if claim["status"] == "unsupported" or claim.get("confidence_adjustment")
    ]
    gaps: list[str] = []
    for claim in claims:
        if claim["status"] == "unsupported":
            gaps.append(claim["gap_reason"])
    if low_trust_only:
        gaps.append(
            "以下主张仅由低可信来源支持，置信度已下调："
            + "；".join(low_trust_only[:3])
        )
    gaps = _unique(gaps, 10)

    advisories = clean_advisory_gaps(draft.get("gaps", []))
    for url in (evidence_pack.get("coverage") or {}).get("missing", []):
        advisories.append(f"来源不可用：{url}")
    if len(evidence) < 2:
        advisories.append(f"仅获取到 {len(evidence)} 条证据，交叉验证不足")
    advisories = _unique(advisories, 10)

    if any(claim["status"] == "unsupported" for claim in claims) or low_trust_only:
        status = "partial"
    else:
        status = "ok"

    if status == "ok":
        has_supported = any(claim["status"] == "supported" for claim in claims)
        has_conflicting = any(
            claim["status"] == "conflicting" for claim in claims
        )
        if has_supported and has_conflicting:
            verdict = "mixed"
        elif has_conflicting:
            verdict = "refuted"
        else:
            verdict = "supported"
    else:
        unsupported_categories = {
            claim.get("gap_category")
            for claim in claims
            if claim["status"] == "unsupported"
        }
        if "unresolved_conflict" in unsupported_categories:
            verdict = "unresolved_conflict"
        elif low_trust_only and not any(
            claim["status"] == "unsupported" for claim in claims
        ):
            verdict = "low_trust_only"
        elif "evidence_insufficient" in unsupported_categories:
            verdict = "insufficient"
        elif "evidence_irrelevant" in unsupported_categories:
            verdict = "evidence_irrelevant"
        else:
            verdict = "undetermined"
    decision = {
        "sufficient": status == "ok",
        "verdict": verdict,
        "rule_version": DECISION_RULE_VERSION,
        "blocking_claim_ids": blocking_claim_ids,
        "low_trust_downgraded": bool(low_trust_only),
    }

    overall = _clamp(float(draft.get("overall_confidence", 0.5)))
    if any(claim["status"] == "unsupported" for claim in claims):
        overall = min(overall, 0.6)
    if all(claim["status"] == "unsupported" for claim in claims):
        overall = min(overall, 0.3)
    basis = str(draft.get("confidence_basis") or "").strip()[:500]
    if not basis:
        basis = "基于证据数量、来源可信度与一致性；未做统计校准"

    conclusion_text = str(draft.get("conclusion") or "").strip()[:4000]
    if not conclusion_text:
        conclusion_text = _VERDICT_FALLBACK_TEXT.get(
            verdict, "证据不足，未能形成结论。"
        )
    elif any(
        claim["status"] == "conflicting"
        and _normalize_text(conclusion_text) == _normalize_text(claim["text"])
        for claim in claims
    ):
        conclusion_text = "证据与主张冲突，该主张不成立。"

    ttl = min(item["ttl_s"] for item in evidence)
    suffix = intent["intent_id"][4:]

    audit = {
        "trace_id": f"trc_{suffix}",
        "evidence_pack_id": evidence_pack["evidence_pack_id"],
        "method_cards": method_cards,
        "models": [
            {"role": "planner", "name": model_name},
            {"role": "verifier", "name": model_name},
        ],
        "redactions_applied": redactions_applied,
        "replayable": True,
    }
    if run_id:
        audit["run_id"] = run_id
    if replay:
        if replay.get("replay_of"):
            audit["replay_of"] = replay["replay_of"]
        if replay.get("replay_mode"):
            audit["replay_mode"] = replay["replay_mode"]
    if degraded:
        audit["degraded"] = True
        if degradation_reason:
            audit["degradation_reason"] = degradation_reason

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
        "advisories": advisories,
        "decision": decision,
        "options": build_options(status, gaps),
        "appeal": {
            "channel": "本地审计日志 + 人工复核队列",
            "instructions": (
                "若结论与你的判断不符，用 audit.trace_id 打开证据包，"
                "标记具体 claim_id 并附反例来源；系统生成复核任务，不直接改写原结论。"
            ),
            "deadline_days": 30,
        },
        "audit": audit,
        "value_judgment_deferred": True,
    }
    if status == "partial":
        conclusion["partial_categories"] = classify_partial_categories(conclusion)
    return conclusion


def blocked_conclusion(
    intent: dict,
    evidence_pack: dict,
    *,
    model_name: str,
    redactions_applied: bool,
    method_cards: list[dict],
    run_id: str | None = None,
    replay: dict | None = None,
    degraded: bool = False,
    degradation_reason: str | None = None,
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
    audit = {
        "trace_id": f"trc_{suffix}",
        "evidence_pack_id": evidence_pack["evidence_pack_id"],
        "method_cards": method_cards,
        "models": [
            {"role": "planner", "name": model_name},
            {"role": "verifier", "name": model_name},
        ],
        "redactions_applied": redactions_applied,
        "replayable": True,
    }
    if run_id:
        audit["run_id"] = run_id
    if replay:
        if replay.get("replay_of"):
            audit["replay_of"] = replay["replay_of"]
        if replay.get("replay_mode"):
            audit["replay_mode"] = replay["replay_mode"]
    if degraded:
        audit["degraded"] = True
        if degradation_reason:
            audit["degradation_reason"] = degradation_reason

    return {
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
                "gap_category": "evidence_insufficient",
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
        "advisories": [],
        "decision": {
            "sufficient": False,
            "verdict": "blocked",
            "rule_version": DECISION_RULE_VERSION,
            "blocking_claim_ids": ["c1"],
            "low_trust_downgraded": False,
        },
        "options": build_options("blocked", gaps),
        "appeal": {
            "channel": "本地审计日志 + 人工复核队列",
            "instructions": "打开 evidence.json 查看抓取失败原因；补充来源后重新运行。",
            "deadline_days": 30,
        },
        "audit": audit,
        "value_judgment_deferred": True,
    }


def degraded_conclusion(
    intent: dict,
    evidence: list[dict],
    evidence_pack: dict,
    *,
    model_name: str,
    redactions_applied: bool,
    method_cards: list[dict],
    latency_budget_s: int | float,
    run_id: str | None = None,
    replay: dict | None = None,
) -> dict:
    """Build a structured latency-budget degraded card (never an error)."""
    gap_text = f"超出延迟预算（{int(latency_budget_s)} 秒），未完成核验"
    if not evidence:
        conclusion = blocked_conclusion(
            intent,
            evidence_pack,
            model_name=model_name,
            redactions_applied=redactions_applied,
            method_cards=method_cards,
            run_id=run_id,
            replay=replay,
            degraded=True,
            degradation_reason="latency_budget",
        )
        gaps = _unique([gap_text, *conclusion.get("gaps", [])], 10)
        conclusion["gaps"] = gaps
        conclusion["options"] = build_options("blocked", gaps)
        return conclusion

    suffix = intent["intent_id"][4:]
    claim_text = str(intent.get("normalized_goal") or intent.get("raw_intent") or "待核验主张")[:1000]
    advisories = []
    for url in (evidence_pack.get("coverage") or {}).get("missing", []):
        advisories.append(f"来源不可用：{url}")
    if len(evidence) < 2:
        advisories.append(f"仅获取到 {len(evidence)} 条证据，交叉验证不足")
    advisories = _unique(advisories, 10)
    audit = {
        "trace_id": f"trc_{suffix}",
        "evidence_pack_id": evidence_pack["evidence_pack_id"],
        "method_cards": method_cards,
        "models": [
            {"role": "planner", "name": model_name},
            {"role": "verifier", "name": model_name},
        ],
        "redactions_applied": redactions_applied,
        "replayable": True,
        "degraded": True,
        "degradation_reason": "latency_budget",
    }
    if run_id:
        audit["run_id"] = run_id
    if replay:
        if replay.get("replay_of"):
            audit["replay_of"] = replay["replay_of"]
        if replay.get("replay_mode"):
            audit["replay_mode"] = replay["replay_mode"]
    ttl = min(item["ttl_s"] for item in evidence)
    gaps = [gap_text]
    claims = [
        {
            "claim_id": "c1",
            "text": claim_text,
            "status": "unsupported",
            "confidence": 0.0,
            "evidence_refs": [],
            "gap_reason": gap_text,
            "gap_category": "evidence_insufficient",
        }
    ]
    return {
        "schema_version": "0.1.0",
        "conclusion_id": f"con_{suffix}",
        "intent_id": intent["intent_id"],
        "created_at": utc_now(),
        "status": "partial",
        "conclusion": "超出延迟预算，未完成核验；请稍后重试或缩小检索范围。",
        "claims": claims,
        "confidence": {
            "overall": 0.0,
            "basis": "因延迟预算降级，未完成核验",
            "calibration": "uncalibrated",
        },
        "freshness": {
            "as_of": utc_now(),
            "ttl_s": int(ttl),
            "stale": False,
            "note": f"TTL 取 {len(evidence)} 条证据的最小值；v0.1 不自动重新抓取。",
        },
        "gaps": gaps,
        "advisories": advisories,
        "decision": {
            "sufficient": False,
            "verdict": "insufficient",
            "rule_version": DECISION_RULE_VERSION,
            "blocking_claim_ids": ["c1"],
            "low_trust_downgraded": False,
        },
        "partial_categories": ["evidence_insufficient"],
        "options": build_options("partial", gaps),
        "appeal": {
            "channel": "本地审计日志 + 人工复核队列",
            "instructions": (
                "若结论与你的判断不符，用 audit.trace_id 打开证据包，"
                "标记具体 claim_id 并附反例来源；系统生成复核任务，不直接改写原结论。"
            ),
            "deadline_days": 30,
        },
        "audit": audit,
        "value_judgment_deferred": True,
    }


def render_report(
    intent: dict,
    conclusion: dict,
    evidence: list[dict],
    *,
    primary_method: str | None = None,
    tool_calls: list[dict] | None = None,
) -> str:
    lines = [
        "# 结论卡",
        "",
        f"- 意图：{intent['raw_intent']}",
        f"- 状态：**{conclusion['status']}**",
        *(
            [
                f"- 判定：**{conclusion['decision']['verdict']}**"
                f"（sufficient={str(conclusion['decision']['sufficient']).lower()}，"
                f"rule={conclusion['decision']['rule_version']}）"
            ]
            if conclusion.get("decision")
            else []
        ),
        f"- 置信度：{conclusion['confidence']['overall']:.2f}",
        f"- 路由首选：{primary_method or '无'}",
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

    if conclusion.get("advisories"):
        lines.extend(["", "## 非阻断提示", ""])
        lines.extend(f"- {item}" for item in conclusion["advisories"])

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
