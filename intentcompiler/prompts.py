"""Prompts and compact decode schemas passed to Ollama structured outputs."""

from __future__ import annotations

INTENT_DECODE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "normalized_goal": {"type": "string", "minLength": 1},
        "intent_type": {
            "type": "string",
            "enum": [
                "retrieve",
                "verify",
                "summarize",
                "write",
                "analyze_code",
                "organize",
                "compare",
                "monitor",
                "clarify",
            ],
        },
        "entities": {
            "type": "array",
            "maxItems": 16,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "name": {"type": "string", "minLength": 1},
                    "type": {
                        "type": "string",
                        "enum": [
                            "person",
                            "file",
                            "directory",
                            "url",
                            "topic",
                            "time",
                            "organization",
                            "code_symbol",
                            "other",
                        ],
                    },
                    "value": {"type": "string", "minLength": 1},
                    "resolved": {"type": "boolean"},
                },
                "required": ["name", "type", "value"],
            },
        },
        "success_criteria": {
            "type": "array",
            "minItems": 1,
            "maxItems": 8,
            "items": {"type": "string", "minLength": 1},
        },
        "ambiguities": {
            "type": "array",
            "maxItems": 3,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "question": {"type": "string", "minLength": 1},
                    "options": {"type": "array", "items": {"type": "string"}},
                    "blocking": {"type": "boolean"},
                },
                "required": ["question", "blocking"],
            },
        },
        "candidate_methods": {
            "type": "array",
            "maxItems": 3,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "method_id": {"type": "string"},
                    "score": {"type": "number"},
                    "reason": {"type": "string"},
                },
                "required": ["method_id", "score"],
            },
        },
        "clarification_needed": {"type": "boolean"},
        "routing_confidence": {"type": "number"},
    },
    "required": [
        "normalized_goal",
        "intent_type",
        "entities",
        "success_criteria",
        "ambiguities",
        "candidate_methods",
        "clarification_needed",
        "routing_confidence",
    ],
}

QUERY_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "queries": {
            "type": "array",
            "minItems": 1,
            "maxItems": 3,
            "items": {"type": "string", "minLength": 1},
        }
    },
    "required": ["queries"],
}

VERIFY_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "conclusion": {"type": "string"},
        "claims": {
            "type": "array",
            "minItems": 1,
            "maxItems": 6,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "text": {"type": "string", "minLength": 1},
                    "status": {
                        "type": "string",
                        "enum": ["supported", "conflicting", "unsupported"],
                    },
                    "confidence": {"type": "number"},
                    "evidence_refs": {
                        "type": "array",
                        "items": {"type": "string", "pattern": "^ev_[a-z0-9_]+$"},
                    },
                    "gap_reason": {"type": "string"},
                },
                "required": ["text", "status", "confidence", "evidence_refs"],
            },
        },
        "overall_confidence": {"type": "number"},
        "confidence_basis": {"type": "string"},
        "gaps": {
            "type": "array",
            "maxItems": 8,
            "items": {"type": "string"},
        },
    },
    "required": [
        "conclusion",
        "claims",
        "overall_confidence",
        "confidence_basis",
        "gaps",
    ],
}

INTENT_SYSTEM = """你是 IntentCompiler 的规划脑。你的任务是把用户意图编译成结构化字段，不做事实回答。
规则：
1. 只做意图理解、实体抽取与路由；不引入用户没说过的实体，不生成事实性结论。
2. normalized_goal 写成一句待核验的陈述或明确目标，例如“睡眠不足会显著增加阿尔茨海默病风险”；不要写“验证……是否成立”，不要以“帮我”开头。
3. intent_type 必须按定义选择，不要凭字面猜测：
   - verify：一次性判断某个具体主张、说法或数字是否成立、是否可靠。出现“是否 / 真的吗 / 核实 / 靠谱吗 / 有没有证据 / 风险是否增加”时优先选 verify。
   - retrieve：只查找资料、原文或文件，不要求判定真假。
   - summarize：压缩已有材料。
   - write：生成或改写文本。
   - analyze_code：代码、仓库、报错、测试相关。
   - organize：整理或归类文件、笔记。
   - compare：比较两个以上对象。
   - monitor：需要持续跟踪未来变化（例如“每周监控价格”）；一次性核验不算 monitor。
   - clarify：意图本身无法归类且必须追问。
   例：“睡眠不足会显著增加阿尔茨海默病风险” → verify。
4. 实体只抽用户明确提到的；不确定能否解析时 resolved=false。实体类型：人物 person、文件 file、目录 directory、链接 url、主题/概念/疾病/研究议题 topic、时间 time、机构 organization、代码符号 code_symbol、其他 other。不要把主题标成 directory。
5. success_criteria 写可验收的条件，不写空话。
6. 只有当歧义会改变路由、授权或验收时才追问；最多 3 个问题，blocking 表示不回答就不能继续。
7. candidate_methods 只能从“可用方法”清单中选择，最多 3 个，按相关性给 0-1 分；不确定就少选或留空。
8. 只输出 JSON，不要 Markdown，不要解释。"""

QUERY_SYSTEM = """你是检索词编译器。把待核验目标转成 1-3 条适合搜索引擎的查询词。
要求：
- 保留关键实体与限定词；中文目标可给一条英文查询。
- 不加个人身份、邮箱、电话、地址等隐私信息。
- 不把待核验主张改写成结论，不添加用户没有提供的事实。
- 每条查询不超过 80 个字符。
只输出 JSON。"""

VERIFY_SYSTEM = """你是 IntentCompiler 的核验器。你只能使用 <evidence> 中给出的证据，不得使用外部知识。
任务：把待核验主张拆成 2-6 条原子陈述，逐条判定：
- supported：至少一条证据直接支持该陈述。
- conflicting：证据之间，或证据与主张之间存在实质冲突。
- unsupported：证据不足，无法判断。
硬规则：
1. supported 或 conflicting 的每一条都必须给出 evidence_refs，格式如 ev_1；引用必须真实存在于证据清单。
2. 没有可用证据时必须标 unsupported，并在 gap_reason 中说明缺什么。
3. 区分“相关”与“因果”：观察性证据不能写成因果结论。
4. 结论只总结证据能支持的内容；不确定就说不确定。
5. 只输出 JSON，不要 Markdown，不要解释。"""


def method_lines(methods: list[dict]) -> str:
    lines = []
    for method in methods:
        summary = method.get("summary", "").replace("\n", " ")[:90]
        lines.append(
            f"- {method['method_id']} | {method['domain']} | {method['title']}：{summary}"
        )
    return "\n".join(lines)


def intent_user(
    raw_intent: str,
    methods: list[dict],
    *,
    today: str,
    local_only: bool,
    max_cloud_calls: int,
    max_cost_usd: float,
) -> str:
    return f"""当前日期：{today}
用户原始意图：
{raw_intent}

已固定的约束（不要改写，只用于理解）：
- local_only={str(local_only).lower()}
- max_cloud_calls={max_cloud_calls}
- max_cost_usd={max_cost_usd}

可用方法：
{method_lines(methods)}

请输出意图卡字段 JSON。"""


def query_user(goal: str, entities: list[dict], claim: str) -> str:
    entity_text = "；".join(
        f"{item.get('name')}={item.get('value')}" for item in entities
    )
    return f"""待核验目标：{goal}
待核验主张：{claim}
关键实体：{entity_text or '无'}
请生成 1-3 条检索词。"""


def verify_user(claim: str, evidence: list[dict], *, as_of: str) -> str:
    blocks = []
    for item in evidence:
        blocks.append(
            "\n".join(
                [
                    f"[{item['evidence_id']}] {item.get('title') or item['uri']}",
                    f"URL: {item['uri']}",
                    f"发布: {item.get('published_at') or '未知'} | 可信度: {item['trust']}",
                    f"内容: {item['excerpt'][:1800]}",
                ]
            )
        )
    evidence_text = "\n\n".join(blocks) if blocks else "（没有可用证据）"
    return f"""当前日期：{as_of}
待核验主张：{claim}

<evidence>
{evidence_text}
</evidence>

请按 Schema 输出核验结果 JSON。"""
