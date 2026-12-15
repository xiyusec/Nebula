"""Method-card loading and deterministic routing for the v0.1 stack."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .config import ROOT

ROUTABLE_STATUSES = {"trial", "active"}

# v0.1 只实现了核验链路；verify 意图必须有确定性的主方法兜底，
# 不能因为模型候选漏选而落到通用检索方法。
INTENT_PRIMARY_METHOD = {"verify": "m_claim_verify"}
PRIMARY_METHOD_BOOST = 0.5

DOMAIN_AFFINITY: dict[str, dict[str, float]] = {
    "retrieve": {"web": 0.35, "search": 0.35, "local_files": 0.3},
    "verify": {"verification": 0.55, "web": 0.3, "search": 0.3},
    "summarize": {"local_files": 0.4, "web": 0.3, "writing": 0.2},
    "write": {"writing": 0.55, "verification": 0.25},
    "analyze_code": {"code": 0.7},
    "organize": {"personal_info": 0.5, "local_files": 0.4},
    "compare": {"verification": 0.5, "search": 0.2},
    "monitor": {"web": 0.3, "search": 0.2},
    "clarify": {"meta": 0.6},
}

DOMAIN_KEYWORDS: dict[str, list[str]] = {
    "verification": ["核实", "验证", "真假", "可靠", "证据", "是否", "风险", "来源", "冲突"],
    "web": ["网页", "文章", "链接", "url", "网站", "页面"],
    "search": ["搜索", "检索", "查找", "资料"],
    "writing": ["写", "草稿", "大纲", "段落", "文章", "润色"],
    "local_files": ["文件", "目录", "文档", "笔记", "本地", "文件夹"],
    "personal_info": ["整理", "归类", "归档", "个人"],
    "code": ["代码", "函数", "仓库", "测试", "diff", "bug", "报错", "编译"],
    "translation": ["翻译", "英文", "中文", "术语"],
    "privacy": ["隐私", "脱敏", "敏感"],
    "meta": ["澄清", "方法卡", "审计", "自检"],
}


@dataclass
class RouteCandidate:
    method: dict
    score: float
    reasons: list[str] = field(default_factory=list)

    @property
    def method_id(self) -> str:
        return self.method["method_id"]


def load_methods(methods_dir: Path | None = None) -> list[dict]:
    methods_dir = methods_dir or (ROOT / "methods/seed")
    cards: list[dict] = []
    for path in sorted(methods_dir.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                cards.append(json.loads(line))
    return cards


def route(intent: dict, methods: list[dict], top_k: int = 3) -> list[RouteCandidate]:
    intent_type = intent["intent_type"]
    affinity = DOMAIN_AFFINITY.get(intent_type, {})
    text = " ".join(
        [
            intent.get("raw_intent", ""),
            intent.get("normalized_goal", ""),
            " ".join(
                f"{entity.get('name', '')} {entity.get('value', '')}"
                for entity in intent.get("entities", [])
            ),
        ]
    ).lower()

    candidate_ids = {
        ref["method_id"]: float(ref.get("score") or 0.0)
        for ref in intent.get("candidate_methods", [])
    }

    scored: list[RouteCandidate] = []
    for method in methods:
        if method.get("status") not in ROUTABLE_STATUSES:
            continue

        score = affinity.get(method.get("domain", ""), 0.0)
        reasons: list[str] = []
        if score > 0:
            reasons.append(f"领域匹配 {method['domain']}")

        hits = [
            keyword
            for keyword in DOMAIN_KEYWORDS.get(method.get("domain", ""), [])
            if keyword in text
        ]
        if hits:
            score += min(0.18, 0.06 * len(hits))
            reasons.append("关键词 " + "/".join(hits[:3]))

        if method["method_id"] in candidate_ids:
            score += 0.2 + 0.1 * candidate_ids[method["method_id"]]
            reasons.append("模型候选")

        if method.get("status") == "trial":
            score += 0.02

        primary = INTENT_PRIMARY_METHOD.get(intent_type)
        if primary and method["method_id"] == primary:
            score += PRIMARY_METHOD_BOOST
            reasons.append("意图主方法")

        if score > 0:
            scored.append(RouteCandidate(method, round(score, 4), reasons))

    scored.sort(key=lambda item: (-item.score, item.method_id))
    return scored[:top_k]
