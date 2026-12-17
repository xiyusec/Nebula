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
- 评测口径：v0.3 M1 终点语义（`decision.rule_version=0.3.0`）已实现：`conflicting` 表示证据反驳（可决策），`ok`=全部主张可决策且无阻断缺口；评估/报告/摘要/抽检/清理/CI/延迟预算见 [`docs/v0.3-m1.md`](docs/v0.3-m1.md)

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
--soft-latency 90          软延迟预算（秒；超过后不再发起新 search/extract）
--max-latency 120          硬延迟预算（秒；核验前剩余 <20s 时输出降级卡）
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
│   ├── annotations.py         # C2 语义抽检抽样、标注校验与指标
│   ├── retention.py           # raw/cache 保留期与安全清理
│   ├── conclusion.py          # 共享结论组装与报告渲染
│   └── pipeline/verify.py     # 核验垂直链路
├── schemas/                   # 契约卡 + v0.2/v0.3 运行/评测/标注/摘要 Schema
├── methods/seed/              # 30 张种子方法卡（JSONL）
├── capabilities/registry.json # 30 个能力
├── fixtures/mock/             # 离线搜索/抓取样例
├── examples/                  # 意图→证据→结论、清单、评测任务、diff 示例
├── eval/tasks/                # 冻结的 dev20 + owner 已确认 holdout12 + strata.json
├── eval/annotations/          # C2 抽样清单 + owner(primary)/tester(review) 精简标注 JSONL
├── reports/eval-summaries/    # 脱敏入库评测摘要（raw/evals 不入库）
├── .github/workflows/ci.yml   # 最小 CI：make test + make validate
├── tests/                     # 路由、预算、脱敏、端到端、回放、评测
├── scripts/validate.py        # 契约与治理校验
├── docs/agent-definition-card.md
├── docs/v0.3-m1.md            # M1 实现/验收/偏离记录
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
python3 -m unittest discover -s tests -v   # 129 项，离线，不需要 Ollama/Tavily
python3 scripts/validate.py                # 74 项：Schema、任务冻结/holdout/strata、摘要、标注、30 张卡等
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

- `decision_sufficiency_rate`（ok-only）：`ok` = 全部主张可决策（`supported`/`conflicting`）且无阻断缺口；`partial/blocked/needs_clarification/error` 记为不充分。公式仍为 `ok / 已完成任务数`；报告同时给出 `verdict_distribution` 与 `partial_rate`。
- 终点语义：`supported`=证据支持；`conflicting`=证据反驳（可决策的否定结论）；`unsupported`=不可决策。`partial_categories` 的 `unresolved_conflict` 仅表示证据内部冲突；模型草稿 caveat/来源缺失/`<2` 证据只进入 `advisories`，不再把 `ok` 误打成 `partial`。`decision` 字段带 `sufficient/verdict/rule_version/blocking_claim_ids/low_trust_downgraded`。
- `results.jsonl` 的 `decision_score` 已弃用，仅为兼容旧消费方保留（`ok=3`，其余 `=0`）；决策充分率以 `decision_sufficiency_rate`（ok-only）为准。
- `partial_breakdown`：按结论卡字段拆为 `evidence_irrelevant`（证据无关）、`evidence_insufficient`（证据不足）、`unresolved_conflict`（冲突未解），旧产物或模型未给出分类时单列 `unknown`；多标签计数。
- `citation_coverage` 保留为**结构性指标**（检查 supported/conflicting 是否带 `evidence_refs`），不代表引用语义支持主张。
- `semantic_support_rate` 在未做人工抽检前固定显示“未测（需人工抽检）”，不伪造数字。
- 成本/延迟：每条任务记录 search/extract 调用次数、credits、工具层估算成本与墙钟时间；汇总平均单任务成本、平均 credits 与 P50/P95 延迟。mock 下 credits 如实为 0；真实 Provider 返回 `usage.credits` 时按返回值统计，否则按调用次数估算（search=1 / extract=1 credit）并注明口径。
- C6 因果措辞边界（方案 A / D6=A）：C6 规则是**提示词层业务约束**（`VERIFY_SYSTEM` 规则 6），不是确定性运行时校验；结论组装/Schema 不校验措辞，也不会拦截或降级模型输出的 `supported` 因果/绝对措辞主张；真实模型遵守度由 C2 语义抽检与真实基线重跑核验。M1 在结果/报告/摘要增加只诊断不改 status/verdict 的 `causal_wording_flagged` / `causal_wording_violation_count`，并在报告中区分“已知违规”与“词表边界需人工判定”；固定词表非穷尽（计数为下界）。规则全文/词表/否定边界/限制见 [`docs/v0.2-design.md`](docs/v0.2-design.md) §11。**R2 授权例外**：owner item 6 决定的 `VERIFY_SYSTEM` 规则 3/6 最小边界澄清（conflicting 仅用于证据明确反驳；观察性证据不足因果应判 unsupported/evidence_insufficient）已实施，仅改提示词边界文案，不改契约/评测集/口径，详见 [`docs/v0.3-m1.md`](docs/v0.3-m1.md) §9。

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

## v0.3 M1：终点语义、抽检、holdout、清理、CI 与延迟（已实现）

完整设计与验收记录见 [`docs/v0.3-m1.md`](docs/v0.3-m1.md)。要点：

- **真实基线**（dev20，`evals/20261216T132801Z/`）：20/20 完成、0 error；**ok-only 75.0%（15/20）**（基线 15.0%，目标 ≥40%）；partial 25.0%（5/20 均为 evidence_insufficient）；verdict supported=4/refuted=11/insufficient=5；credits 120（6.0/任务）、成本 $0.0132/任务、P50/P95=41.812s/61.021s；verify 一致率 95.0%/置信度差 0.042；offline replay 20/20；C6 诊断 flagged tasks=`task_007`、`task_015`（只诊断）。
- **R2 重跑基线（2026-12-17/18，VERIFY_SYSTEM 规则 3/6 澄清后；新 eval_id，旧产物/旧摘要/旧 C2 记录保留不动）**：dev20 `evals/20261217T170912Z/`（摘要 `reports/eval-summaries/20261217T170912Z.json`）：20/20、0 error，**ok-only 55.0%（11/20，仍 ≥40%）**，partial 40.0%（8/20 均 evidence_insufficient）、blocked 1（task_019）、verdict supported=1/refuted=9/mixed=1/insufficient=8/blocked=1、credits 114、成本 $0.01265、P50/P95=28.653/56.152s、verify 一致率 85.0%/置信度差 0.092、C6 flagged=`task_002`；holdout12 `evals/20261217T172449Z/`（摘要 `reports/eval-summaries/20261217T172449Z.json`）：12/12、0 error，ok-only 50.0%（6/12，≥30% guardrail）、partial 50.0%、credits 71、P50/P95=41.62/60.042s、verify 91.7%/0.051、C6 flagged=`task_h01_health_supported`。**`task_001` 已由 ok/refuted 转为 partial/insufficient（claim unsupported + gap_category=evidence_insufficient，gap_reason 指出缺人类干预试验；模型输出保留 evidence_refs）**；新运行 `semantic_support_rate=null/not_measured`（未重新人工主标，不搬旧 64.0%）；旧运行 75.0%/91.7% 与 64.0% 仅作历史记录。详见 `docs/v0.3-m1.md` §9。
- **holdout guardrail**（`evals/20261216T134615Z/`，D4 非阻断）：12/12 完成、0 error；ok-only 91.7%（11/12），与 dev 差距 16.7pp ≤20pp；12 条标签已由 owner 按草稿标签确认写回（2026-12-16，`labeler="xy"`）；5 条草稿 stratum 与实际 verdict 不一致（h01/h02/h07/h10/h12）按 owner 决定保留并列为非阻断说明（不重跑、不改指标）。
- **C2 抽检（已测量，2026-12-18）**：`eval sample <eval_dir> --n 10 --seed 42 --out <sheet.jsonl>` 生成分层+强制纳入 C6 flagged 任务的工作表；`eval report <eval_dir> --annotations <file>` 回写 `semantic_support_rate` 等指标。owner 主标注（primary，`eval/annotations/20261216T132801Z.jsonl`）与测试工程师盲复核（review，`eval/annotations/20261216T132801Z.review.jsonl`）各 25 对已入库：**`semantic_support_rate=64.0%（16/25）`，未达 ≥70% 目标**；partial=16.0%（4/25）、unsupported=8.0%（2/25）、wrong_status=12.0%（3/25）；盲复核一致率 56.0%（14/25）。如实披露，不自动推翻 ok-only 75.0%（15/20）主指标；分析与改进建议见 [`docs/v0.3-m1.md`](docs/v0.3-m1.md) §7。本次 dev 抽样清单：`eval/annotations/20261216T132801Z.sample-manifest.json`（10 条任务、25 引用对；forced task_015/task_007）。
- **摘要入库**：`eval summary <eval_dir> [--annotations ...] --out reports/eval-summaries/<eval_id>.json`；dev/holdout 两份摘要已入库并通过 `validate.py` 校验（脱敏，无 raw/URL/Key/绝对路径；`metrics.retention` 含清理统计且 warnings 中的本机路径已脱敏）。
- **标注数据边界（ADR-022）**：`semantic-annotation` Schema 严格收窄为 ID/元数据 + `label`/`note`（≤500 短备注）/`labeler`/`labeled_at`/`role`，不含主张全文/URL/证据摘录；证据上下文只保留在本地 `evals/` 工作表和团队可读 Markdown 工作簿中，不入库。`validate.py` 对 `eval/annotations/*.jsonl` 与摘要执行密钥/本机绝对路径/URL/上下文域/超长行扫描并拒绝。
- **保留期清理**：`IC_RAW_RETENTION_DAYS=14`（0 关闭），`run`/`eval run` 抓取前自动清过期 `raw/*.txt`；`python3 -m intentcompiler cleanup [--root ...] [--include-cache] [--apply] [--json]` 默认 dry-run；不删核心产物；清 raw 后 `replay offline` 仍可用。
- **延迟预算（D2 owner 覆盖）**：软 90s / 硬 120s；verify 解码上限 768（其余 2048）；超软预算停止新增 search/extract，核验前剩余 <20s 输出结构化降级卡（不再变成 error）；`verify_user.as_of` 日期化以稳定 replay prompt_hash。
- **CI**：`.github/workflows/ci.yml` 在 push/PR 运行 `make test` + `make validate`（Python 3.12，无 secrets/网络模型）；`make ci` 可本地复现。
- **测试/校验**：`make test` 129 tests OK；`make validate` 74 checks / 0 errors（在 127/70 基础上新增 R2 2 项回归测试与 2 份新运行摘要校验）。

### M1 新增/变更命令速查

```bash
python3 -m intentcompiler eval sample evals/<id> --n 10 --seed 42 --out evals/<id>/annotations/sheet.jsonl
python3 -m intentcompiler eval report evals/<id> --annotations eval/annotations/<id>.jsonl
python3 -m intentcompiler eval summary evals/<id> [--annotations eval/annotations/<id>.jsonl] \
  --out reports/eval-summaries/<id>.json
python3 -m intentcompiler cleanup --dry-run --json
python3 -m intentcompiler cleanup --root <dir> --raw-older-than-days 14 --apply --json
python3 -m intentcompiler eval run eval/tasks/holdout.jsonl --replay-mode verify   # 代码冻结后只跑一次
```

其他候选方向（通用 `MethodRunner`、FTS5 + 向量检索、`m_draft` / `m_citation` 写作链）留到 v0.3+。

配置项与设计口径见 [`docs/agent-definition-card.md`](docs/agent-definition-card.md)。
