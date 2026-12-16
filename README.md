# IntentCompiler · XiyuAgent

意图编译器：把一句话意图编译成**可审计的能力调用链**，返回带证据、时效、置信度、可执行选项与申诉入口的结论卡。

> 小模型做脑，方法卡做记忆，云端做外援，验证器做守门人，人类做价值判断。

## 当前状态

v0.1 已打通**核验垂直链路**：

```text
意图 → 意图卡 → 规则路由 → 预算/隐私闸门
     → Tavily 搜索 + 抓取（或离线样例）
     → 证据包 → Ollama 核验 → 结论卡
     → runs/<trace>/ 下的完整审计产物
```

- 推理：Ollama，默认 `qwen3.5:4b`，16k 上下文，JSON Schema 约束解码
- 搜索/抓取：Tavily（一个 Key 覆盖 search + extract）
- UI：CLI
- 其他意图类型暂未接入执行器；`run` 只接受 `verify` 类任务

## 快速开始

### 1. 启动 Ollama

```bash
ollama serve                 # 如果还没作为后台服务运行
ollama pull qwen3.5:4b       # 24GB 内存可跑；也可换 qwen3.5:8b 等
```

### 2. 配置搜索

推荐把 Key 写入仓库根 `.env`（已被 `.gitignore` 忽略；命令启动时自动读取，不会打印或写入报告/产物）：

```bash
echo 'TAVILY_API_KEY=tvly-...' >> .env   # https://tavily.com 申请，有免费额度
```

环境变量仍然兼容且优先级高于 `.env`；也可以用 `IC_ENV_FILE` 指向其他文件：

```bash
export TAVILY_API_KEY=tvly-...
IC_ENV_FILE=/path/to/.env python3 -m intentcompiler eval run eval/tasks/dev.jsonl
```

缺少 Key 时，真实 provider（未加 `--provider mock`）会以错误码 `missing_tavily_api_key` 退出，不会创建评测产物或回退成 mock 基线。

没有 Key 时可以用离线样例验证链路（LLM 仍然需要 Ollama）：

```bash
python3 -m intentcompiler run "睡眠不足会显著增加阿尔茨海默病风险" --provider mock
```

### 3. 自检与运行

```bash
python3 -m intentcompiler doctor
python3 -m intentcompiler run "睡眠不足会显著增加阿尔茨海默病风险"
python3 -m intentcompiler run "睡眠不足会显著增加阿尔茨海默病风险" --json
```

常用参数：

```text
--provider tavily|mock     搜索/抓取来源
--model qwen3.5:4b         覆盖模型
--local-only               禁止云端调用（只能配合 mock）
--max-cloud-calls 6        云端调用次数上限
--max-cost 0.05            云端成本上限（美元）
--max-sources 4            最多抓取几个来源
--yes                      高风险方法自动批准
--json                     只输出结论卡 JSON
```

## 为什么选 Tavily

- 一个 Key 同时提供 `search` 和 `extract`，适合先跑通链路。
- 返回结构简单，按 credits 计费，免费额度够 MVP 评测。
- Provider 在 `intentcompiler/providers.py` 后面可替换；能力注册表不绑死厂商。后续换 Brave/Serper/自建抓取时，只需要实现 `search` / `extract` 两个方法。

## 运行产物

每次运行生成一个目录：

```text
runs/run_20261211T093000123456Z_int_20261211_ab12cd/
├── intent.json        # 小模型编译出的意图卡
├── evidence.json      # 证据包 + 工具调用账本 + 覆盖缺口
├── conclusion.json    # 结论卡（已过 Schema 与引用检查）
├── report.md          # 人读版报告
├── trace.jsonl        # 追加式执行轨迹
└── raw/               # 抓取到的原文，按 ev_*.txt 保存
```

## 目录

```text
.
├── intentcompiler/
│   ├── cli.py                 # CLI：doctor / methods / run / replay / eval
│   ├── config.py              # 环境变量与默认配置
│   ├── llm.py                 # Ollama + JSON Schema 约束解码
│   ├── providers.py           # Tavily / 离线 mock
│   ├── routing.py             # 方法卡加载与规则路由
│   ├── policy.py              # 预算、隐私、审批闸门
│   ├── redact.py              # 云端前 PII 脱敏
│   ├── prompts.py             # 提示词与解码 Schema
│   ├── schema.py              # 零依赖 JSON Schema 子集校验器
│   ├── storage.py             # run 目录与 trace
│   ├── canonical.py           # 规范化 JSON 与文件哈希
│   ├── manifest.py            # run.json 与模型输出记录
│   ├── cache.py               # Provider 响应缓存 + CachedProvider
│   ├── replay.py              # offline/verify/full 回放与 diff
│   ├── eval.py                # 任务加载、批量运行、指标、报告
│   ├── conclusion.py          # 共享结论组装与报告渲染
│   └── pipeline/verify.py     # 核验垂直链路
├── schemas/                   # 4 张契约卡 + 3 张 v0.2 运行 Schema
├── methods/seed/              # 30 张种子方法卡（JSONL）
├── capabilities/registry.json # 30 个能力
├── fixtures/mock/             # 离线搜索/抓取样例
├── examples/                  # 意图→证据→结论、清单、评测任务、diff 示例
├── eval/tasks/                # 20 条 dev 评测任务（脱敏）
├── tests/                     # 路由、预算、脱敏、端到端、回放、评测
├── scripts/validate.py        # 契约与治理校验
├── docs/agent-definition-card.md
└── runs/                      # 运行产物（gitignore）
```

## 契约与治理

| 卡 | 谁产出 | 核心不变量 |
| --- | --- | --- |
| 意图卡 | 规划脑 | 只含意图/约束/候选方法，不含事实 |
| 证据包 | 工具层 | 每条证据有来源、哈希、时间、TTL |
| 结论卡 | 验证器 + 小模型 | supported/conflicting 主张必须引用存在的证据 |
| 方法卡 | 人 / 提案器 | 有适用边界、失败案例、版本与审批状态 |

已写入校验器的规则：

- `active` 方法必须有沙盒记录、非 bootstrap、人工评审通过。
- 种子卡禁止外部写；当前 28 张 `trial`、2 张 `candidate`，没有 `active`。
- 方法步骤使用的能力必须注册，且出现在 `required_capabilities` 中。
- 结论证据引用、冲突引用、方法版本必须解析到真实对象。
- `partial / blocked / needs_clarification` 必须列出缺口。
- 结论审计至少记录一个模型；脱敏动作必须留痕。

## 种子方法卡

共 30 张，覆盖 local_files 5、personal_info 1、web 2、search 3、verification 6、writing 3、translation 1、code 5、privacy 1、meta 3。

种子文件是一行一张卡的 JSONL；`python3 scripts/validate.py --split` 可导出每卡一个 JSON。

## 测试

```bash
python3 -m unittest discover -s tests -v   # 69 项，离线，不需要 Ollama/Tavily
python3 scripts/validate.py                # 54 项：契约、示例、评测任务、30 张卡、交叉引用
```

端到端测试用 `FakeLLM` 注入确定性的意图与核验结果，用 `fixtures/mock` 模拟搜索/抓取，验证：

- 路由把 `m_claim_verify` 排在 verify 类任务首位
- 预算与 `local_only` 闸门
- PII 脱敏
- 证据包/结论卡 Schema
- 引用覆盖率、冲突状态、审计产物落盘
- 无证据时返回 `blocked` 而不是编造
- `run.json`、`model_outputs/`、`cache/` 落盘
- `replay offline` 无实质差异；`replay verify/full` 使用缓存
- `diff_runs` 识别实质变化并忽略时间戳
- `eval run` / `eval report` 的指标与报告

## 已知限制

- **只实现核验链路**：写成“整理文件”“解释代码”会被拒绝，路由与方法卡已就位，执行器尚未泛化。
- **方法卡用于路由与审计**：v0.1 不是通用方法解释器，核验步骤在 `pipeline/verify.py` 中显式实现。
- **澄清不自动合并**：意图有阻塞歧义时退出并打印问题，需要用户改写后重跑。
- **规则路由**：暂用领域/关键词/模型候选打分，未上向量检索。
- **mock 只替代搜索/抓取**：LLM 仍需 Ollama；没有 `--llm mock`。
- **结论未经人工复核**：置信度是启发式，不是统计校准。

## v0.2：可回放与可评测（已实现）

v0.2 在原有核验链路之上增加了运行清单、Provider 缓存、模型输出记录、回放与评测；原有命令、产物路径与 `0.1.0` 契约保持不变。设计见 [`docs/v0.2-design.md`](docs/v0.2-design.md)。

一次 `run` 现在会额外生成：

```text
runs/<run>/
├── run.json              # 代码/模型/提示词/方法卡/Schema/Provider/预算/产物哈希
├── model_outputs/        # 01_intent.json · 02_queries.json · 03_verify.json
└── cache/                # search/ 与 extract/ 的 Provider 响应
```

回放与评测：

```bash
# 离线：不联网、不调用模型，按已记录的核验输出重新组装结论
python3 -m intentcompiler replay runs/<run> --mode offline

# 半离线：用已存证据重跑核验模型
python3 -m intentcompiler replay runs/<run> --mode verify

# 全量：从缓存重放搜索/抓取，再跑模型
python3 -m intentcompiler replay runs/<run> --mode full

# 与另一次运行比较，退出码 0=无实质差异，1=有实质差异，2=回放失败
python3 -m intentcompiler replay runs/<a> --diff runs/<b>

# 评测：任务 JSONL、批量运行、指标与 Markdown 报告
python3 -m intentcompiler eval run eval/tasks/dev.jsonl --provider mock
python3 -m intentcompiler eval report evals/<eval_id>

# 额外跑 verify 回放，计算状态一致率与置信度差（每条任务多一次模型调用）
python3 -m intentcompiler eval run eval/tasks/dev.jsonl --provider mock --replay-mode verify

# 真实检索基线（默认 provider=tavily；读取仓库根 .env 或 TAVILY_API_KEY）
python3 -m intentcompiler eval run eval/tasks/dev.jsonl --replay-mode verify
```

> `replay offline` 完全不需要模型和网络；`replay verify/full` 与 `eval` 仍需要 Ollama。`--provider mock` 只替代搜索/抓取。

`run` 新增 `--cache record|replay|live|auto`、`--seed` 与调试用 `--no-manifest`。旧 v0.1 运行目录没有 `run.json`，`replay` 会明确报错。

评测报告（`report.md` / `metrics.json` / `report.json`）分为**链路指标**（意图类型准确率、路由 top-3 命中率、离线回放通过率、verify 状态一致率与置信度差）和**质量指标**（决策充分率、partial 率与构成、结论状态分布、引用覆盖率、低可信降权率、semantic_support_rate）。质量指标均带 `data_source = real|mock` 及模型/检索配置；mock 运行在 Markdown/CLI/JSON 中都有显眼标注，不能被误读为真实基线。

口径定义：

- `decision_sufficiency_rate`（ok-only）：仅结论 `status=ok` 记为决策充分；`partial` 记为不充分。同时给出 `partial_rate` 与 `ok/partial/blocked/needs_clarification/error` 状态分布。
- `results.jsonl` 的 `decision_score` 已弃用，仅为兼容旧消费方保留（`ok=3`，其余 `=0`）；决策充分率以 `decision_sufficiency_rate`（ok-only）为准。
- `partial_breakdown`：按结论卡字段拆为 `evidence_irrelevant`（证据无关）、`evidence_insufficient`（证据不足）、`unresolved_conflict`（冲突未解），旧产物或模型未给出分类时单列 `unknown`；多标签计数。
- `citation_coverage` 保留为**结构性指标**（检查 supported/conflicting 是否带 `evidence_refs`），不代表引用语义支持主张。
- `semantic_support_rate` 在未做人工抽检前固定显示“未测（需人工抽检）”，不伪造数字。
- 成本/延迟：每条任务记录 search/extract 调用次数、credits、工具层估算成本与墙钟时间；汇总平均单任务成本、平均 credits 与 P50/P95 延迟。mock 下 credits 如实为 0；真实 Provider 返回 `usage.credits` 时按返回值统计，否则按调用次数估算（search=1 / extract=1 credit）并注明口径。
- C6 因果措辞边界（方案 A）：M0 的 C6 规则是**提示词层业务约束**（`VERIFY_SYSTEM` 规则 6），不是确定性运行时校验；结论组装/Schema 只做既有结构校验，不校验措辞，也不会拦截或降级模型输出的 `supported` 因果/绝对措辞主张；真实模型遵守度由 M1 C2 语义抽检与真实基线重跑核验。报告会附带非改变状态的 `c6_disclosure` 固定词表披露（见下“已知限制与 C6 披露”），规则全文/词表/限制见 [`docs/v0.2-design.md`](docs/v0.2-design.md) §11。

`eval/tasks/dev.jsonl` 已放 20 条脱敏 dev 任务。

2026-12-15 首轮 mock 链路验证（Ollama `qwen3.5:4b` + 20 条 dev 任务 + `--replay-mode verify`，`--provider mock` 只替代搜索/抓取，`data_source=mock`）：

| 指标 | 结果 | 目标 / 口径 |
| --- | --- | --- |
| 意图类型准确率 | 100.0% | ≥ 85% |
| 路由 top-3 命中率 | 100.0% | ≥ 80% |
| 引用覆盖率（结构性指标） | 100.0% | 100%；仅检查引用存在，不代表语义支持 |
| 决策充分率（ok-only） | 0.0% | ≥ 70%；旧实现把 partial 记 2 分并误报 100%，已修正 |
| partial 率 | 100.0% | 基线 |
| semantic_support_rate | 未测（需人工抽检） | ≥ 70% |
| P50 / P95 延迟 | 8.882s / 37.716s | 基线 |
| 离线回放通过率 | 100.0% | ≥ 95% |
| verify 状态一致率 | 100.0% | ≥ 90% |
| verify 置信度差均值 | 0.000 | ≤ 0.05 |

`mock` 检索固定为睡眠/阿尔茨海默病样例，非相关任务会得到不可决策的 `partial` 结论，因此 `partial=100%`、`decision_sufficiency_rate(ok-only)=0%`；该轮验证的是意图、路由、核验、回放与评测链路，不是真实检索基线。旧产物没有结构化 partial 分类字段，重跑或 `eval report` 时无法归类的条目计入 `unknown`。真实基线需在 Key 到位（写入仓库根 `.env` 或设置 `TAVILY_API_KEY`）后去掉 `--provider mock` 重跑，详见 [`docs/v0.2-design.md`](docs/v0.2-design.md) §11。

### 已知限制与 C6 披露

- 真实基线 20 条（`data_source=real`）的决策充分率（ok-only）为 **15.0%（3/20：task_002、task_007、task_015）**，该数字按原始结论卡 status 统计，**包含 C6 提示词层约束未拦截的违规样本**。
- 已知违反 C6 提示词层规则但被模型标为 `supported` 的主张：`task_001`「睡眠不足会显著增加阿尔茨海默病风险」（任务 `partial`）、`task_007`「久坐会显著增加全因死亡率」（任务 `ok`，计入 3/20）、`task_015`「长时间加班会降低人均产出」（任务 `ok`，计入 3/20）。
- 按报告固定诊断词表另列边界匹配：`task_002`「每天喝八杯水能预防肾结石」（`ok`）、`task_008`「接种流感疫苗能降低心肌梗死风险」（`partial`）、`task_010`「SSD剩余空间过少会导致写入寿命下降」（`partial`）；这些为疑似措辞匹配，需人工/C2 判定。
- M0 **未做运行时确定性降级**，也不改写 status/ok-only/partial 构成；`report.md` 的“C6 因果措辞披露”章节与 `report.json.c6_disclosure` 列出上述匹配但不改指标。真实模型遵守度由 M1 C2 强制抽检（被标记且带引用任务优先纳入）与真实基线重跑核验，必要时再按 owner 决策收严。

其他候选方向（通用 `MethodRunner`、FTS5 + 向量检索、`m_draft` / `m_citation` 写作链）留到 v0.3+。

配置项与设计口径见 [`docs/agent-definition-card.md`](docs/agent-definition-card.md)。
