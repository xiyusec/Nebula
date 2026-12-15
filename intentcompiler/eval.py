"""Evaluation fixture loading, batch runs, metrics and reports (v0.2)."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

from .config import ROOT, Config
from .manifest import read_manifest
from .pipeline.verify import RunOptions, VerifyPipeline
from .replay import (
    ReplayError,
    diff_runs,
    load_run,
    match_claims,
    replay_offline,
    replay_verify,
)
from .routing import load_methods
from .schema import SchemaError, Validator

TASK_SCHEMA = "eval-task"
DEFAULT_EVAL_ROOT = ROOT / "evals"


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


def _low_trust_downgraded(conclusion: dict | None) -> bool:
    if not conclusion:
        return False
    return any("低可信来源" in gap for gap in conclusion.get("gaps", []))


def _routing_top3(manifest: dict | None) -> list[str]:
    if not manifest:
        return []
    candidates = (manifest.get("routing") or {}).get("candidates", [])
    return [item["method_id"] for item in candidates[:3]]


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
        "citation_coverage": 0.0,
        "decision_score": 0,
        "cost_usd": 0.0,
        "elapsed_s": 0.0,
        "low_trust_downgrade": False,
        "replay_material": None,
        "replay_degraded": None,
        "verify_status_match_rate": None,
        "verify_confidence_delta": None,
        "verify_matched_claims": 0,
        "gaps": [],
        "failure_kinds": [],
    }
    pipeline = VerifyPipeline(llm, provider, config=config, methods=load_methods())
    try:
        result = pipeline.run(task["raw_intent"], options)
    except Exception as exc:  # keep the batch going; record the failure
        record["error"] = f"{type(exc).__name__}: {exc}"
        return record

    record["status"] = result.status
    record["run_dir"] = str(result.run_dir)
    if result.intent:
        record["intent_type"] = result.intent.get("intent_type")
    if result.conclusion:
        record["conclusion_status"] = result.conclusion["status"]
        record["citation_coverage"] = _citation_coverage(result.conclusion)
        record["low_trust_downgrade"] = _low_trust_downgraded(result.conclusion)
        record["gaps"] = list(result.conclusion.get("gaps", []))
        score = {"ok": 3, "partial": 2, "blocked": 0}.get(result.conclusion["status"], 0)
        record["decision_score"] = score

    try:
        manifest = read_manifest(result.run_dir)
        record["routing_top3"] = _routing_top3(manifest)
        record["routing_hit"] = bool(
            set(task["expected_methods_top3"]) & set(record["routing_top3"])
        )
        record["cost_usd"] = float(manifest.get("budget", {}).get("used_cost_usd", 0.0))
        record["elapsed_s"] = float(manifest.get("budget", {}).get("elapsed_s", 0.0))
    except (FileNotFoundError, json.JSONDecodeError):
        pass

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


def compute_metrics(records: list[dict]) -> dict:
    total = len(records)
    if total == 0:
        return {
            "tasks": 0,
            "completed": 0,
            "errors": 0,
            "error_rate": 0.0,
            "intent_type_accuracy": 0.0,
            "routing_top3_hit_rate": 0.0,
            "citation_coverage": 0.0,
            "decision_sufficiency_rate": 0.0,
            "blocked_rate": 0.0,
            "partial_rate": 0.0,
            "avg_cost_usd": 0.0,
            "p50_latency_s": 0.0,
            "p95_latency_s": 0.0,
            "low_trust_downgrade_rate": 0.0,
            "offline_replay_pass_rate": 0.0,
            "offline_replay_runs": 0,
            "verify_replay_runs": 0,
            "verify_status_match_rate": 0.0,
            "verify_confidence_delta_mean": 0.0,
            "failure_counts": {},
        }
    completed = [r for r in records if r["status"] != "error"]
    errors = total - len(completed)

    type_correct = [r for r in completed if r["intent_type"] == r["expected_intent_type"]]
    routing = [r for r in completed if r["routing_hit"]]
    replay_runs = [r for r in completed if r["replay_material"] is not None]
    replay_pass = [r for r in replay_runs if not r["replay_material"]]
    latencies = [r["elapsed_s"] for r in completed]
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

    return {
        "tasks": total,
        "completed": len(completed),
        "errors": errors,
        "error_rate": round(errors / total, 3),
        "intent_type_accuracy": round(len(type_correct) / max(1, len(completed)), 3),
        "routing_top3_hit_rate": round(len(routing) / max(1, len(completed)), 3),
        "citation_coverage": round(
            sum(r["citation_coverage"] for r in completed) / max(1, len(completed)), 3
        ),
        "decision_sufficiency_rate": round(
            sum(1 for r in completed if r["decision_score"] >= 2)
            / max(1, len(completed)),
            3,
        ),
        "blocked_rate": round(
            sum(1 for r in completed if r["status"] == "blocked")
            / max(1, len(completed)),
            3,
        ),
        "partial_rate": round(
            sum(1 for r in completed if r["status"] == "partial")
            / max(1, len(completed)),
            3,
        ),
        "avg_cost_usd": round(
            sum(r["cost_usd"] for r in completed) / max(1, len(completed)), 6
        ),
        "p50_latency_s": _percentile(latencies, 0.5),
        "p95_latency_s": _percentile(latencies, 0.95),
        "low_trust_downgrade_rate": round(
            sum(1 for r in completed if r["low_trust_downgrade"])
            / max(1, len(completed)),
            3,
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
    )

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
    metrics = compute_metrics(records)

    (root / "results.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )
    (root / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "runs_dir": root,
        "total": metrics["tasks"],
        "completed": metrics["completed"],
        "errors": metrics["errors"],
        "metrics": metrics,
        "records": records,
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


def render_report(runs_dir: Path) -> str:
    runs_dir = Path(runs_dir)
    metrics, records = _load_results(runs_dir)

    def pct(value) -> str:
        return f"{float(value) * 100:.1f}%"

    lines = [
        f"# Eval Report · {runs_dir.name}",
        "",
        "## 概览",
        "",
        f"- 任务数：{metrics['tasks']}",
        f"- 完成：{metrics['completed']}",
        f"- 错误：{metrics['errors']}",
        "",
        "| 指标 | 数值 | 目标 |",
        "| --- | --- | --- |",
        f"| 意图类型准确率 | {pct(metrics['intent_type_accuracy'])} | ≥ 85% |",
        f"| 路由 top-3 命中率 | {pct(metrics['routing_top3_hit_rate'])} | ≥ 80% |",
        f"| 引用覆盖率 | {pct(metrics['citation_coverage'])} | 100% |",
        f"| 决策充分率 | {pct(metrics['decision_sufficiency_rate'])} | ≥ 70% |",
        f"| blocked 率 | {pct(metrics['blocked_rate'])} | 基线 |",
        f"| partial 率 | {pct(metrics['partial_rate'])} | 基线 |",
        f"| 平均成本 | ${metrics['avg_cost_usd']:.4f} | 基线 |",
        f"| 延迟 P50 / P95 | {metrics['p50_latency_s']}s / {metrics['p95_latency_s']}s | 基线 |",
        f"| 低可信降权率 | {pct(metrics['low_trust_downgrade_rate'])} | 基线 |",
        f"| 离线回放通过率 | {pct(metrics['offline_replay_pass_rate'])} | ≥ 95% |",
    ]
    if metrics.get("verify_replay_runs"):
        lines.extend(
            [
                f"| verify 状态一致率 | {pct(metrics['verify_status_match_rate'])} | ≥ 90% |",
                f"| verify 置信度差均值 | {metrics['verify_confidence_delta_mean']:.3f} | ≤ 0.05 |",
            ]
        )
    else:
        lines.append("| verify 回放 | 未运行（`--replay-mode verify`） | - |")
    lines.extend(["", "## 分项", ""])

    confusion: dict[str, dict[str, int]] = {}
    for r in records:
        if r["status"] == "error":
            continue
        row = confusion.setdefault(r["expected_intent_type"], {})
        row[r["intent_type"] or "unknown"] = row.get(r["intent_type"] or "unknown", 0) + 1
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
            by_kind.setdefault(kind, []).append(r["task_id"])
    if not by_kind:
        lines.append("- 无")
    else:
        for kind, task_ids in sorted(by_kind.items()):
            shown = "、".join(task_ids[:8])
            if len(task_ids) > 8:
                shown += f" 等 {len(task_ids)} 条"
            lines.append(f"- `{kind}`：{shown}")

    lines.extend(["", "### 路由命中", ""])
    missed = [r for r in records if r["status"] != "error" and not r["routing_hit"]]
    if not missed:
        lines.append("- 全部命中")
    else:
        for r in missed:
            lines.append(
                f"- `{r['task_id']}` 期望 {r['expected_methods_top3']}，"
                f"实际 top-3 {r['routing_top3']}"
            )

    failures = [r for r in records if r["status"] == "error" or r["error"]]
    lines.extend(["", "## 失败案例", ""])
    if not failures:
        lines.append("- 无")
    else:
        for r in failures:
            lines.append(f"- `{r['task_id']}`：{r['error'] or r['status']}")

    replay_runs = [r for r in records if r["replay_material"] is not None]
    unstable = [r for r in replay_runs if r["replay_material"]]
    lines.extend(["", "## 回放稳定性", ""])
    lines.append(
        f"- 可回放运行 {len(replay_runs)} 条；"
        f"存在实质差异 {len(unstable)} 条。"
    )
    for r in unstable:
        lines.append(f"- `{r['task_id']}`：离线回放与原始结论存在实质差异")

    lines.extend(["", "## 结论", ""])
    if metrics["intent_type_accuracy"] >= 0.85 and metrics["routing_top3_hit_rate"] >= 0.8:
        lines.append("- v0.2 意图与路由指标达到目标。")
    else:
        lines.append("- v0.2 意图或路由指标未达目标，需要调整提示词或任务集。")
    if metrics["offline_replay_pass_rate"] >= 0.95:
        lines.append("- 离线回放稳定性达到 ≥95% 目标。")
    else:
        lines.append("- 离线回放稳定性未达 ≥95% 目标。")
    if metrics.get("verify_replay_runs"):
        if (
            metrics["verify_status_match_rate"] >= 0.9
            and metrics["verify_confidence_delta_mean"] <= 0.05
        ):
            lines.append("- verify 回放达到状态一致率与置信度差目标。")
        else:
            lines.append("- verify 回放未达目标，需检查模型稳定性或提示词。")
    if metrics["errors"]:
        lines.append(f"- 有 {metrics['errors']} 条任务报错，需逐条排查。")
    lines.extend(
        [
            "- v0.3 建议：先补人工语义抽检与低可信来源处理，再考虑扩大垂直链路。",
            "",
        ]
    )
    return "\n".join(lines)
