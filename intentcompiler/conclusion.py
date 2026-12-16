"""Conclusion assembly rules shared by live runs and replay."""

from __future__ import annotations

from .storage import utc_now

GAP_CATEGORIES = (
    "evidence_irrelevant",
    "evidence_insufficient",
    "unresolved_conflict",
    "unknown",
)


def classify_partial_categories(conclusion: dict) -> list[str]:
    """Derive partial categories from structured claim/conclusion fields.

    - conflicting claim -> unresolved_conflict
    - unsupported claim -> its gap_category (or unknown when absent)
    - partial caused only by gaps (all claims supported) -> evidence_insufficient
    """
    if conclusion.get("status") != "partial":
        return []
    categories: set[str] = set()
    for claim in conclusion.get("claims", []):
        status = claim.get("status")
        if status == "conflicting":
            categories.add("unresolved_conflict")
        elif status == "unsupported":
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
        refs = [ref for ref in raw.get("evidence_refs", []) if ref in valid_ids]
        gap = str(raw.get("gap_reason") or "").strip()[:500]
        gap_category = str(raw.get("gap_category") or "").strip()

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
            claim["gap_category"] = gap_category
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

    gaps = [
        str(item).strip()[:300]
        for item in draft.get("gaps", [])
        if str(item).strip()
    ]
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
    if all(claim["status"] == "unsupported" for claim in claims):
        overall = min(overall, 0.3)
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
        "options": build_options("blocked", gaps),
        "appeal": {
            "channel": "本地审计日志 + 人工复核队列",
            "instructions": "打开 evidence.json 查看抓取失败原因；补充来源后重新运行。",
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
