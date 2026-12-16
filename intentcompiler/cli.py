"""IntentCompiler CLI (v0.1)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import ROOT, Config, env_file_path
from .llm import LLMError, OllamaClient
from .pipeline.verify import PipelineError, RunOptions, VerifyPipeline
from .policy import PolicyError
from .providers import ProviderError, make_provider
from .routing import load_methods


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="intentcompiler",
        description="把意图编译成可审计的能力调用链（v0.1 核验垂直链路）",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    doctor = sub.add_parser("doctor", help="检查 Ollama、模型与搜索 provider")
    doctor.add_argument("--model", default=None)
    doctor.add_argument("--provider", choices=["tavily", "mock"], default=None)

    methods = sub.add_parser("methods", help="列出方法卡")
    methods.add_argument(
        "--status",
        choices=["candidate", "sandbox", "trial", "active", "deprecated", "blocked"],
        default=None,
    )

    run = sub.add_parser("run", help="执行一次核验任务")
    run.add_argument("intent", help="自然语言意图")
    run.add_argument("--provider", choices=["tavily", "mock"], default=None)
    run.add_argument("--model", default=None)
    run.add_argument("--ollama-host", default=None)
    run.add_argument("--local-only", action="store_true", help="禁止任何云端调用")
    run.add_argument("--max-cloud-calls", type=int, default=6)
    run.add_argument("--max-cost", type=float, default=0.05, help="美元上限")
    run.add_argument(
        "--soft-latency", type=int, default=None, help="软延迟预算（秒，默认 90）"
    )
    run.add_argument(
        "--max-latency", type=int, default=None, help="硬延迟预算（秒，默认 120）"
    )
    run.add_argument("--max-sources", type=int, default=4)
    run.add_argument("--runs-dir", default=None)
    run.add_argument("--think", action="store_true", help="启用模型思考模式")
    run.add_argument("--yes", action="store_true", help="高风险方法自动批准")
    run.add_argument("--json", action="store_true", help="只输出结论卡 JSON")
    run.add_argument(
        "--cache",
        choices=["record", "replay", "live", "auto"],
        default="record",
        help="Provider 缓存模式（默认 record）",
    )
    run.add_argument("--seed", type=int, default=None, help="模型随机种子")
    run.add_argument("--no-manifest", action="store_true", help="调试用：不写 run.json")

    replay = sub.add_parser("replay", help="回放一次运行，并可与另一次运行比较")
    replay.add_argument("run_dir", help="运行目录")
    replay.add_argument(
        "--mode", choices=["offline", "verify", "full"], default="offline"
    )
    replay.add_argument("--diff", default=None, help="与之比较的运行目录")
    replay.add_argument("--out", default=None, help="回放输出目录（默认 <run>/replay）")
    replay.add_argument("--allow-network", action="store_true", help="full 模式允许缓存未命中时联网")
    replay.add_argument("--provider", choices=["tavily", "mock"], default=None)
    replay.add_argument("--model", default=None)
    replay.add_argument("--ollama-host", default=None)
    replay.add_argument("--json", action="store_true")

    ev = sub.add_parser("eval", help="批量评测")
    ev_sub = ev.add_subparsers(dest="eval_command", required=True)
    ev_run = ev_sub.add_parser("run", help="运行评测任务")
    ev_run.add_argument("tasks", help="任务 JSONL 文件")
    ev_run.add_argument("--provider", choices=["tavily", "mock"], default=None)
    ev_run.add_argument("--model", default=None)
    ev_run.add_argument("--ollama-host", default=None)
    ev_run.add_argument("--runs-dir", default=None)
    ev_run.add_argument("--max-cloud-calls", type=int, default=6)
    ev_run.add_argument("--max-cost", type=float, default=0.05)
    ev_run.add_argument(
        "--soft-latency", type=int, default=None, help="软延迟预算（秒，默认 90）"
    )
    ev_run.add_argument(
        "--max-latency", type=int, default=None, help="硬延迟预算（秒，默认 120）"
    )
    ev_run.add_argument("--max-sources", type=int, default=4)
    ev_run.add_argument("--cache", choices=["record", "replay", "live", "auto"], default="record")
    ev_run.add_argument("--seed", type=int, default=None)
    ev_run.add_argument(
        "--replay-mode",
        choices=["offline", "verify"],
        default="offline",
        help="每条任务是否额外跑 verify 回放（默认 offline，不额外调模型）",
    )
    ev_run.add_argument("--yes", action="store_true")

    ev_report = ev_sub.add_parser("report", help="从评测运行目录生成指标与报告")
    ev_report.add_argument("runs_dir", help="评测运行目录")
    ev_report.add_argument("--out", default=None, help="报告输出路径（默认 <runs>/report.md）")
    ev_report.add_argument(
        "--annotations",
        action="append",
        default=[],
        help="人工语义抽检标注 JSONL（可重复；带标注时重写 metrics/report）",
    )
    ev_report.add_argument("--json", action="store_true", help="先输出 metrics.json 路径")

    ev_sample = ev_sub.add_parser("sample", help="生成 C2 语义抽检抽样工作表")
    ev_sample.add_argument("runs_dir", help="评测运行目录")
    ev_sample.add_argument("--n", type=int, default=10, help="抽样任务数")
    ev_sample.add_argument("--seed", type=int, default=42, help="抽样随机种子")
    ev_sample.add_argument(
        "--out", default=None, help="工作表输出路径（默认 <runs>/annotations/sheet.jsonl）"
    )
    ev_sample.add_argument("--json", action="store_true", help="输出抽样清单 JSON")

    ev_summary = ev_sub.add_parser("summary", help="生成脱敏入库评测摘要")
    ev_summary.add_argument("runs_dir", help="评测运行目录")
    ev_summary.add_argument(
        "--annotations",
        action="append",
        default=[],
        help="语义抽检标注 JSONL（可重复）",
    )
    ev_summary.add_argument(
        "--out", default=None, help="摘要输出路径（默认 reports/eval-summaries/<eval_id>.json）"
    )

    cleanup = sub.add_parser("cleanup", help="清理过期 raw 全文（默认 dry-run）")
    cleanup.add_argument(
        "--root",
        action="append",
        default=None,
        help="清理根目录（可重复；默认 config.runs_dir 与 ROOT/evals）",
    )
    cleanup.add_argument(
        "--raw-older-than-days",
        type=int,
        default=None,
        help="raw 保留天数（默认 IC_RAW_RETENTION_DAYS 或 14）",
    )
    cleanup.add_argument(
        "--include-cache", action="store_true", help="同时清理过期 cache JSON"
    )
    cleanup.add_argument(
        "--cache-older-than-days",
        type=int,
        default=None,
        help="cache 保留天数（默认 IC_CACHE_RETENTION_DAYS 或 30）",
    )
    cleanup_group = cleanup.add_mutually_exclusive_group()
    cleanup_group.add_argument(
        "--dry-run", action="store_true", help="只统计不删除（默认）"
    )
    cleanup_group.add_argument(
        "--apply", action="store_true", help="执行删除"
    )
    cleanup.add_argument("--json", action="store_true", help="输出 JSON 统计")
    return parser


def _config_from_args(args) -> Config:
    overrides = {}
    if getattr(args, "model", None):
        overrides["model"] = args.model
    if getattr(args, "provider", None):
        overrides["provider"] = args.provider
    if getattr(args, "ollama_host", None):
        overrides["ollama_host"] = args.ollama_host
    if getattr(args, "runs_dir", None):
        overrides["runs_dir"] = Path(args.runs_dir)
    if getattr(args, "think", False):
        overrides["think"] = True
    if getattr(args, "seed", None) is not None:
        overrides["seed"] = args.seed
    if getattr(args, "soft_latency", None) is not None:
        overrides["soft_latency_s"] = args.soft_latency
    if getattr(args, "max_latency", None) is not None:
        overrides["max_latency_s"] = args.max_latency
    return Config.from_env(**overrides)


def _llm(config: Config) -> OllamaClient:
    client = OllamaClient(
        config.ollama_host,
        config.model,
        think=config.think,
        temperature=config.temperature,
        num_ctx=config.num_ctx,
        num_predict=config.num_predict,
        seed=config.seed,
        timeout=config.request_timeout,
    )
    client.verify_num_predict = config.verify_num_predict
    return client


def _print_provider_error(exc: ProviderError) -> None:
    code = getattr(exc, "code", "provider_error")
    print(f"错误[{code}]: {exc}", file=sys.stderr)


def cmd_doctor(args) -> int:
    config = _config_from_args(args)
    env_path = env_file_path()
    print(f"Ollama host : {config.ollama_host}")
    print(f"模型        : {config.model}")
    print(
        f"环境文件    : {env_path}（{'存在' if env_path.exists() else '不存在'}）"
    )

    model_ready = False
    ollama_ready = False
    try:
        models = _llm(config).list_models()
        ollama_ready = True
        print(f"Ollama      : 可连接，已安装 {len(models)} 个模型")
        if any(name == config.model for name in models):
            model_ready = True
            print("模型状态    : 已安装")
        else:
            print(f"模型状态    : 未找到，请运行 `ollama pull {config.model}`")
    except LLMError as exc:
        print(f"Ollama      : 不可用 — {exc}")

    provider_name = config.provider
    provider_ready = False
    print(f"搜索 provider: {provider_name}")
    if provider_name == "tavily":
        if config.tavily_api_key:
            provider_ready = True
            print("Tavily Key  : 已设置")
        else:
            print(
                "Tavily Key  : 未设置 — 写入仓库根 .env、"
                "export TAVILY_API_KEY=...，或使用 --provider mock"
            )
    elif provider_name == "mock":
        fixture = ROOT / "fixtures/mock/index.json"
        provider_ready = fixture.exists()
        print(f"离线样例    : {'可用' if provider_ready else '缺失'} ({fixture})")

    print(f"运行目录    : {config.runs_dir}")
    print()
    if ollama_ready and model_ready and provider_ready:
        print("状态：就绪。可以运行：")
        print(
            '  python3 -m intentcompiler run '
            '"睡眠不足是否显著增加阿尔茨海默病风险？"'
        )
        return 0

    print("下一步：")
    if not ollama_ready:
        print("  ollama serve")
    if not model_ready:
        print(f"  ollama pull {config.model}")
    if not provider_ready:
        if provider_name == "tavily":
            print(
                "  写入仓库根 .env（TAVILY_API_KEY=tvly-...）或 "
                "export TAVILY_API_KEY=tvly-...   # 或加 --provider mock 跑离线样例"
            )
        else:
            print("  检查 fixtures/mock/index.json")
    print(
        '  python3 -m intentcompiler run '
        '"睡眠不足是否显著增加阿尔茨海默病风险？" --provider mock'
    )
    return 0


def cmd_methods(args) -> int:
    cards = load_methods()
    if args.status:
        cards = [card for card in cards if card["status"] == args.status]
    print(f"{'method_id':28} {'status':10} {'domain':15} title")
    for card in cards:
        print(
            f"{card['method_id']:28} {card['status']:10} "
            f"{card['domain']:15} {card['title']}"
        )
    print(f"\n{len(cards)} 张")
    return 0


def cmd_run(args) -> int:
    config = _config_from_args(args)
    try:
        provider = make_provider(
            config.provider, config.tavily_api_key, ROOT / "fixtures/mock"
        )
    except ProviderError as exc:
        _print_provider_error(exc)
        return 1

    def approve(method: dict) -> bool:
        if args.yes:
            return True
        print(
            f"\n方法 {method['method_id']} 风险为 "
            f"{method['metrics']['risk_level']}，需要确认："
        )
        try:
            return input("继续？[y/N] ").strip().lower() in {"y", "yes"}
        except EOFError:
            return False

    pipeline = VerifyPipeline(
        _llm(config),
        provider,
        config=config,
        methods=load_methods(),
    )
    options = RunOptions(
        local_only=args.local_only,
        max_cloud_calls=args.max_cloud_calls,
        max_cost_usd=args.max_cost,
        soft_latency_s=config.soft_latency_s,
        max_latency_s=config.max_latency_s,
        max_sources=args.max_sources,
        approve=approve,
        cache_mode=args.cache,
        write_manifest=not args.no_manifest,
    )

    try:
        result = pipeline.run(args.intent, options)
    except (PipelineError, PolicyError, ProviderError, LLMError) as exc:
        if isinstance(exc, ProviderError):
            _print_provider_error(exc)
        else:
            print(f"错误: {exc}", file=sys.stderr)
        return 1

    if result.status == "needs_clarification":
        if args.json:
            print(json.dumps(result.intent, ensure_ascii=False, indent=2))
        else:
            print("需要先澄清以下问题：")
            for question in result.questions:
                print(f"- {question}")
            print(f"\n意图卡：{result.run_dir / 'intent.json'}")
        return 2

    conclusion = result.conclusion
    if args.json:
        print(json.dumps(conclusion, ensure_ascii=False, indent=2))
    else:
        assert conclusion is not None
        print("\n" + "=" * 68)
        print(f"状态：{conclusion['status']}  |  置信度：{conclusion['confidence']['overall']:.2f}")
        print("=" * 68)
        print(conclusion["conclusion"])
        print("\n主张：")
        for claim in conclusion["claims"]:
            print(
                f"  [{claim['status']} {claim['confidence']:.2f}] "
                f"{claim['text']}  ({', '.join(claim['evidence_refs']) or '无'})"
            )
        if conclusion.get("gaps"):
            print("\n缺口：")
            for gap in conclusion["gaps"]:
                print(f"  - {gap}")
        print("\n运行目录：", result.run_dir)
        print("报告：", result.run_dir / "report.md")
        retention = result.retention
        if isinstance(retention, dict):
            print(
                "raw 自动清理："
                f"保留期={retention.get('raw_retention_days')}天，"
                f"候选={retention.get('candidate_files', 0)}，"
                f"删除={retention.get('auto_purged_files', 0)}，"
                f"释放字节={retention.get('auto_purged_bytes', 0)}"
            )

    return 0 if result.status in {"ok", "partial"} else 2


def cmd_replay(args) -> int:
    from .replay import (
        ReplayError,
        diff_runs,
        load_run,
        replay_full,
        replay_offline,
        replay_verify,
        write_diff,
    )

    config = _config_from_args(args)
    run_dir = Path(args.run_dir).expanduser()
    out = Path(args.out).expanduser() if args.out else None

    try:
        bundle = load_run(run_dir)
        if args.mode == "offline":
            result = replay_offline(bundle, out=out)
        elif args.mode == "verify":
            result = replay_verify(bundle, _llm(config), out=out)
        else:
            provider = make_provider(
                config.provider, config.tavily_api_key, ROOT / "fixtures/mock"
            )
            result = replay_full(
                bundle,
                _llm(config),
                provider,
                out=out,
                allow_network=args.allow_network,
            )
    except (ReplayError, PipelineError, ProviderError, LLMError) as exc:
        if isinstance(exc, ProviderError):
            _print_provider_error(exc)
        else:
            print(f"错误: {exc}", file=sys.stderr)
        return 2

    exit_code = 0
    if args.diff:
        try:
            other = load_run(Path(args.diff).expanduser())
            replay_bundle = load_run(Path(result["run_dir"]))
            diff = diff_runs(other, replay_bundle)
            write_diff(Path(result["run_dir"]) / "diff.json", diff)
        except (ReplayError, ProviderError) as exc:
            print(f"错误: {exc}", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(diff, ensure_ascii=False, indent=2))
        else:
            summary = diff["summary"]
            print(
                f"回放：{result['run_dir']}  |  差异："
                f"{'有实质差异' if diff['material'] else '无实质差异'}"
            )
            print(
                f"状态变化={summary['status_changed']} "
                f"主张新增/删除/变化={summary['claims_added']}/"
                f"{summary['claims_removed']}/{summary['claims_changed']} "
                f"引用变化={summary['refs_changed']} "
                f"置信度差={summary['confidence_delta']}"
            )
        exit_code = 1 if diff["material"] else 0
    elif args.json:
        print(json.dumps(result["conclusion"], ensure_ascii=False, indent=2))
    else:
        conclusion = result["conclusion"]
        print(
            f"回放 {args.mode} → {result['run_dir']}  |  "
            f"状态：{conclusion['status']}  |  "
            f"置信度：{conclusion['confidence']['overall']:.2f}"
        )
        if result.get("degraded"):
            print("注意：缺少核验模型输出，已退化为校验现有结论。")
    return exit_code


def cmd_eval(args) -> int:
    from .eval import (
        EvalError,
        apply_annotations,
        load_tasks,
        render_cli_summary,
        render_report,
        run_tasks,
        write_eval_summary,
        write_report_json,
    )
    from .annotations import (
        AnnotationError,
        sample_annotations,
    )
    from .schema import SchemaError

    if args.eval_command == "report":
        runs_dir = Path(args.runs_dir).expanduser()
        annotations = getattr(args, "annotations", None) or []
        if annotations:
            try:
                apply_annotations(runs_dir, annotations)
            except (AnnotationError, EvalError) as exc:
                print(f"错误: {exc}", file=sys.stderr)
                return 1
        try:
            report = render_report(runs_dir)
        except EvalError as exc:
            print(f"错误: {exc}", file=sys.stderr)
            return 1
        out = Path(args.out).expanduser() if args.out else runs_dir / "report.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report, encoding="utf-8")
        try:
            write_report_json(runs_dir)
        except EvalError:
            pass
        if args.json:
            print(runs_dir / "metrics.json")
        else:
            print(report)
        return 0

    if args.eval_command == "sample":
        eval_dir = Path(args.runs_dir).expanduser()
        out = (
            Path(args.out).expanduser()
            if args.out
            else eval_dir / "annotations" / "sheet.jsonl"
        )
        try:
            result = sample_annotations(
                eval_dir, n=args.n, seed=args.seed, out=out
            )
        except AnnotationError as exc:
            print(f"错误: {exc}", file=sys.stderr)
            return 1
        manifest = {k: v for k, v in result.items() if k != "rows"}
        if args.json:
            print(json.dumps(manifest, ensure_ascii=False, indent=2))
        else:
            print(
                f"抽样 {manifest['selected_count']} 条任务，"
                f"引用对 {manifest['pairs_count']} 行 → {out}"
            )
            print(
                f"seed={manifest['seed']}；forced_causal="
                f"{manifest['forced_causal_task_ids']}；quotas={manifest['quotas']}"
            )
            print(f"抽样清单：{out.with_name(out.stem + '.manifest.json')}")
        return 0

    if args.eval_command == "summary":
        runs_dir = Path(args.runs_dir).expanduser()
        out = Path(args.out).expanduser() if args.out else None
        try:
            target = write_eval_summary(
                runs_dir,
                getattr(args, "annotations", None) or None,
                out,
            )
        except (EvalError, AnnotationError, SchemaError) as exc:
            print(f"错误: {exc}", file=sys.stderr)
            return 1
        print(target)
        return 0

    config = _config_from_args(args)
    try:
        provider = make_provider(
            config.provider, config.tavily_api_key, ROOT / "fixtures/mock"
        )
    except ProviderError as exc:
        _print_provider_error(exc)
        return 1

    try:
        tasks = load_tasks(Path(args.tasks).expanduser())
    except EvalError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 1

    options = RunOptions(
        max_cloud_calls=args.max_cloud_calls,
        max_cost_usd=args.max_cost,
        soft_latency_s=config.soft_latency_s,
        max_latency_s=config.max_latency_s,
        max_sources=args.max_sources,
        approve=lambda method: True,
        cache_mode=args.cache,
    )
    runs_dir = Path(args.runs_dir).expanduser() if args.runs_dir else None
    try:
        summary = run_tasks(
            tasks,
            llm=_llm(config),
            provider=provider,
            config=config,
            options=options,
            runs_dir=runs_dir,
            replay_mode=args.replay_mode,
        )
    except (EvalError, PipelineError, PolicyError, ProviderError, LLMError) as exc:
        if isinstance(exc, ProviderError):
            _print_provider_error(exc)
        else:
            print(f"错误: {exc}", file=sys.stderr)
        return 1

    metrics_path = summary["runs_dir"] / "metrics.json"
    if getattr(args, "json", False):
        print(metrics_path)
    else:
        print(
            f"完成 {summary['completed']}/{summary['total']} 条任务，"
            f"错误 {summary['errors']} 条。"
        )
        print(render_cli_summary(summary.get("metrics", {})))
        print("运行目录：", summary["runs_dir"])
        print("报告：", summary["runs_dir"] / "report.md")
        print("指标 JSON：", metrics_path)
        print("报告 JSON：", summary["runs_dir"] / "report.json")
        retention = summary.get("retention")
        if isinstance(retention, dict):
            print(
                "raw 自动清理："
                f"保留期={retention.get('raw_retention_days')}天，"
                f"候选={retention.get('candidate_files', 0)}，"
                f"删除={retention.get('auto_purged_files', 0)}，"
                f"释放字节={retention.get('auto_purged_bytes', 0)}"
            )
    return 0 if summary["completed"] else 1


def cmd_cleanup(args) -> int:
    from .retention import purge

    config = Config.from_env()
    roots = (
        [Path(root).expanduser() for root in args.root]
        if args.root
        else [config.runs_dir, ROOT / "evals"]
    )
    raw_days = (
        args.raw_older_than_days
        if args.raw_older_than_days is not None
        else config.raw_retention_days
    )
    cache_days = (
        args.cache_older_than_days
        if args.cache_older_than_days is not None
        else config.cache_retention_days
    )
    if raw_days < 0 or cache_days < 0:
        print("错误: 保留期不能为负数", file=sys.stderr)
        return 1
    for root in roots:
        if root.exists() and not root.is_dir():
            print(f"错误: root 不是目录：{root}", file=sys.stderr)
            return 1
    result = purge(
        roots,
        raw_older_than_days=raw_days,
        include_cache=args.include_cache,
        cache_older_than_days=cache_days,
        apply=bool(args.apply),
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        mode = "APPLY" if args.apply else "DRY-RUN"
        print(f"cleanup ({mode}) roots={result['roots']} runs={result['runs_scanned']}")
        raw = result["raw"]
        print(
            f"raw: candidates={raw['candidates']} "
            f"candidate_bytes={raw['candidate_bytes']} "
            f"deleted={raw['files_deleted']} bytes_freed={raw['bytes_freed']} "
            f"retention_days={raw['older_than_days']}"
        )
        cache = result["cache"]
        print(
            f"cache: included={cache['included']} candidates={cache['candidates']} "
            f"deleted={cache['files_deleted']} bytes_freed={cache['bytes_freed']} "
            f"retention_days={cache['older_than_days']}"
        )
        for warning in result["warnings"]:
            print(f"警告: {warning}")
        for error in result["errors"]:
            print(f"错误: {error}", file=sys.stderr)
    return 1 if result["errors"] else 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "doctor":
        return cmd_doctor(args)
    if args.command == "methods":
        return cmd_methods(args)
    if args.command == "run":
        return cmd_run(args)
    if args.command == "replay":
        return cmd_replay(args)
    if args.command == "eval":
        return cmd_eval(args)
    if args.command == "cleanup":
        return cmd_cleanup(args)
    parser.error("unknown command")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
