# 评测任务

`*.jsonl`，一行一条任务，字段由 `schemas/eval-task.schema.json` 约束。

当前任务集：

- `dev.jsonl`（20 条脱敏核验任务）：**逐字节冻结**，主验收与历史对比只用这 20 条；sha256 锁定在 `strata.json`，`validate.py` 会拦截任何改动。
- `holdout.jsonl`（12 条）：4 层（`supported`/`refuted`/`insufficient`/`mixed`）× 3 条、6 领域 × 2 条；主题与 dev 20 条不重复。标签已由 owner 按草稿标签确认写回（`labeler="xy"`、`labeled_at="2026-12-16"`）；5 条草稿 stratum 与实际运行 verdict 不一致（h01/h02/h07/h10/h12）按 owner 决定保留并列为非阻断 guardrail 说明。代码冻结后只跑一次，作为非阻断 guardrail；仅标签/notes 更新无需重跑。
- `strata.json`：分层 sidecar（schema 0.3.0），记录 `dev_sha256` 与 dev+holdout 每条任务的 `split`/`stratum`/`topic_domain`。

## 字段

| 字段 | 必填 | 说明 |
| --- | --- | --- |
| `task_id` | ✅ | `task_<小写字母数字下划线>`，全局唯一 |
| `split` | ✅ | `dev` / `test` / `holdout` |
| `stratum` |  | `supported` / `refuted` / `insufficient` / `mixed`（holdout 必填；dev 由 `strata.json` 映射） |
| `topic_domain` |  | `health` / `technology` / `law_policy` / `science_environment` / `economics_workplace` / `daily_life`（holdout 必填） |
| `raw_intent` | ✅ | 用户原话，保留自然的模糊与歧义 |
| `expected_intent_type` | ✅ | 目前核验链路只接受 `verify` |
| `expected_methods_top3` | ✅ | 期望进入路由 top-3 的方法 |
| `acceptable_sources` |  | 可接受来源域名，供人工抽检 |
| `must_include_claims` |  | 结论中应出现的主张要点 |
| `must_not_claim` |  | 不应出现的过度断言 |
| `reference_answer` |  | 一句话参考结论 |
| `notes` |  | 标注备注：该任务最容易错在哪 |
| `labeler` / `labeled_at` | ✅ | 标注者与日期 |

## 运行

```bash
# mock 链路验证：LLM 仍需 Ollama；Provider 用 mock 离线样例（data_source=mock，不是真实基线）
python3 -m intentcompiler eval run eval/tasks/dev.jsonl --provider mock

# 真实检索基线：默认 provider=tavily，读取仓库根 .env 或 TAVILY_API_KEY
# 缺 Key 会以 missing_tavily_api_key 错误退出，不会产出伪基线
python3 -m intentcompiler eval run eval/tasks/dev.jsonl --replay-mode verify

# holdout 仅在代码冻结后的最终验收跑一次（非阻断 guardrail）
python3 -m intentcompiler eval run eval/tasks/holdout.jsonl --replay-mode verify

# 默认写到 evals/<UTC 时间戳>/，包含 report.md / report.json / metrics.json / results.jsonl
python3 -m intentcompiler eval report evals/<eval_id>
```

`evals/` 在 `.gitignore` 中：运行产物和指标不进仓库，任务夹具进仓库。

报告分区展示链路指标与质量指标；质量指标标注 `data_source = real|mock` 及模型/检索配置。`decision_sufficiency_rate` 只把 `ok` 记为充分，`partial` 按证据无关/证据不足/冲突未解/unknown 拆分；`semantic_support_rate` 未做人工抽检前显示“未测（需人工抽检）”。

M1 终点语义（`decision.rule_version=0.3.0`）：`supported`=证据支持；`conflicting`=证据反驳（可决策的否定结论）；`unsupported`=不可决策。`ok` 当且仅当全部主张可决策且无阻断缺口；模型草稿 caveat、来源缺失、`<2` 证据写入 `advisories`，不再把 `ok` 误打成 `partial`。`partial_categories` 的 `unresolved_conflict` 仅表示证据内部冲突。报告同时展示 `verdict_distribution`、`split_metrics`、`causal_wording_violation_count`、延迟预算/降级与保留期清理信息。

## 标注原则

- 任务描述写成真实用户会说的话，不要预先写成“请核验以下主张”的模板。
- `must_include_claims` 只写证据能支持的最小表述，不写因果升级。
- `must_not_claim` 写常见的过度断言，而不是所有错误说法。
- 拿不准时写进 `notes`，不要伪造 `reference_answer`。
- 改任务后跑 `python3 scripts/validate.py`，Schema 与重复 ID 会被检查。
