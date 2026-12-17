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
                    # Model output is sanitized in assemble_conclusion; keep the
                    # decode schema permissive so empty/unknown values do not
                    # fail an otherwise valid verify response.
                    "gap_category": {"type": "string"},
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
6. 只有当歧义会改变路由、授权或验收时才追问；最多 3 个问题，blocking 表示不回答就不能继续。核验类（verify）中，缺少数值、地区、时间范围或具体型号通常不构成 blocking：先按主张的常见含义核验，并把假设写进 success_criteria，不要因为细节不全就停下来追问。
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
任务：判断待核验主张是否成立。
硬规则：
1. 默认只输出 1 条陈述，即待核验主张本身；只有主张里存在明确的并列、条件或分句结构时，才拆成多条。禁止把证据里的其他主题写成新陈述。
2. 每条陈述必须能追溯到待核验主张；证据与主张无关时，只输出一条 unsupported。
3. supported 或 conflicting 的每一条都必须给出 evidence_refs，格式如 ev_1；引用必须真实存在于证据清单。conflicting 仅用于引用证据方向明确反驳该主张（证据与主张相反）；引用证据方向与主张一致、但仅能支持“相关”、不足以支持因果/绝对措辞时（例如观察性证据不足以证明因果），不得判 conflicting，应判 unsupported 且 gap_category=evidence_insufficient，并在 gap_reason 中写明缺什么（如缺少干预试验/机制研究证据）；所有 unsupported 主张都必须填写 gap_reason，不能只在顶层 gaps 说明。
4. 没有可用证据时必须标 unsupported，并在 gap_reason 中说明缺什么；同时填写 gap_category：
   - evidence_irrelevant：检索到的证据与待核验主张无关；
   - evidence_insufficient：证据与主张相关但不足以支持/反驳；
   - unresolved_conflict：证据相互冲突且无法判定；
   - 无法判断时填 unknown。
5. unsupported 的 confidence 不超过 0.3；confidence 表示证据强度，不是主张为真的主观概率。
6. 观察性证据只能支持“相关”，不能支持“因果”。主张使用“导致 / 会显著增加 / 一定 / 必然”等因果或绝对措辞时，除非证据来自干预试验或机制研究，否则禁止标 supported；若引用证据方向与主张一致但不足以支持因果/绝对措辞，按规则 3 标 unsupported 且 gap_category=evidence_insufficient（仅在证据方向明确反驳主张时标 conflicting）。
7. 结论只总结证据能支持的内容；不确定就说不确定。
8. 只输出 JSON，不要 Markdown，不要解释。"""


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
