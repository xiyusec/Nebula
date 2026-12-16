# 评测任务

`*.jsonl`，一行一条任务，字段由 `schemas/eval-task.schema.json` 约束。

当前只有 `dev.jsonl`（20 条脱敏核验任务）。`test` / `holdout` 等真实基线跑通后再补，避免先污染指标。

## 字段

| 字段 | 必填 | 说明 |
| --- | --- | --- |
| `task_id` | ✅ | `task_<小写字母数字下划线>`，全局唯一 |
| `split` | ✅ | `dev` / `test` / `holdout` |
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

# 默认写到 evals/<UTC 时间戳>/，包含 report.md / report.json / metrics.json / results.jsonl
python3 -m intentcompiler eval report evals/<eval_id>
```

`evals/` 在 `.gitignore` 中：运行产物和指标不进仓库，任务夹具进仓库。

报告分区展示链路指标与质量指标；质量指标标注 `data_source = real|mock` 及模型/检索配置。`decision_sufficiency_rate` 只把 `ok` 记为充分，`partial` 按证据无关/证据不足/冲突未解/unknown 拆分；`semantic_support_rate` 未做人工抽检前显示“未测（需人工抽检）”。

## 标注原则

- 任务描述写成真实用户会说的话，不要预先写成“请核验以下主张”的模板。
- `must_include_claims` 只写证据能支持的最小表述，不写因果升级。
- `must_not_claim` 写常见的过度断言，而不是所有错误说法。
- 拿不准时写进 `notes`，不要伪造 `reference_answer`。
- 改任务后跑 `python3 scripts/validate.py`，Schema 与重复 ID 会被检查。
