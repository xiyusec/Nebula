"""IntentCompiler CLI (v0.1)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import ROOT, Config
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
    run.add_argument("--max-latency", type=int, default=600, help="秒")
    run.add_argument("--max-sources", type=int, default=4)
    run.add_argument("--runs-dir", default=None)
    run.add_argument("--think", action="store_true", help="启用模型思考模式")
    run.add_argument("--yes", action="store_true", help="高风险方法自动批准")
    run.add_argument("--json", action="store_true", help="只输出结论卡 JSON")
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
    return Config.from_env(**overrides)


def _llm(config: Config) -> OllamaClient:
    return OllamaClient(
        config.ollama_host,
        config.model,
        think=config.think,
        temperature=config.temperature,
        num_ctx=config.num_ctx,
        num_predict=config.num_predict,
        timeout=config.request_timeout,
    )


def cmd_doctor(args) -> int:
    config = _config_from_args(args)
    print(f"Ollama host : {config.ollama_host}")
    print(f"模型        : {config.model}")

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
            print("Tavily Key  : 未设置 — export TAVILY_API_KEY=... 或使用 --provider mock")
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
            print("  export TAVILY_API_KEY=tvly-...   # 或加 --provider mock 跑离线样例")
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
        print(f"错误: {exc}", file=sys.stderr)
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
        max_latency_s=args.max_latency,
        max_sources=args.max_sources,
        approve=approve,
    )

    try:
        result = pipeline.run(args.intent, options)
    except (PipelineError, PolicyError, ProviderError, LLMError) as exc:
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

    return 0 if result.status in {"ok", "partial"} else 2


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "doctor":
        return cmd_doctor(args)
    if args.command == "methods":
        return cmd_methods(args)
    if args.command == "run":
        return cmd_run(args)
    parser.error("unknown command")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
