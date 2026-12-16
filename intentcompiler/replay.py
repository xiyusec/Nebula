"""Offline / verify / full replay and run diffing (v0.2)."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

from .canonical import file_hash
from .conclusion import (
    assemble_conclusion,
    blocked_conclusion,
    classify_partial_categories,
    render_report,
)
from .config import ROOT, Config
from .manifest import ModelRecorder, read_manifest
from .prompts import VERIFY_SCHEMA, VERIFY_SYSTEM, verify_user
from .schema import SchemaError, Validator
from .storage import RunStore, utc_now

DIFF_SCHEMA = "replay-diff"
CONFIDENCE_TOLERANCE = 0.05
TEXT_SIMILARITY = 0.8
MODES = {"offline", "verify", "full"}


class ReplayError(Exception):
    pass


@dataclass
class RunBundle:
    run_dir: Path
    manifest: dict
    intent: dict
    evidence: dict | None
    conclusion: dict | None
    model_outputs: list[dict] = field(default_factory=list)

    @property
    def old_run_id(self) -> str:
        return self.manifest["run_id"]

    def verify_output(self) -> dict | None:
        for record in reversed(self.model_outputs):
            if record.get("call") == "verify":
                return record
        return None

    def evidence_items(self) -> list[dict]:
        return list((self.evidence or {}).get("items", []))

    def method_cards(self) -> list[dict]:
        conclusion = self.conclusion or {}
        return list(conclusion.get("audit", {}).get("method_cards", []))

    def redactions_applied(self) -> bool:
        return bool((self.evidence or {}).get("redactions"))


def _read_json(path: Path, *, optional: bool = False):
    if not path.exists():
        if optional:
            return None
        raise ReplayError(f"缺少回放所需文件：{path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ReplayError(f"{path} 不是合法 JSON：{exc}") from exc


def _schema(name: str) -> dict:
    return json.loads(
        (ROOT / "schemas" / f"{name}.schema.json").read_text(encoding="utf-8")
    )


def verify_artifacts(run_dir: Path, manifest: dict) -> None:
    for name, entry in (manifest.get("artifacts") or {}).items():
        path = run_dir / entry["path"]
        if not path.exists():
            raise ReplayError(f"产物 {name} 缺失：{path}")
        digest = file_hash(path)
        if digest != entry["sha256"]:
            raise ReplayError(
                f"产物 {name} 哈希不匹配：清单 {entry['sha256']}，实际 {digest}"
            )


def load_run(run_dir: Path, *, check_hashes: bool = True) -> RunBundle:
    run_dir = Path(run_dir)
    if not run_dir.exists():
        raise ReplayError(f"运行目录不存在：{run_dir}")
    try:
        manifest = read_manifest(run_dir)
    except FileNotFoundError as exc:
        raise ReplayError(str(exc)) from exc
    if check_hashes:
        verify_artifacts(run_dir, manifest)

    outputs = []
    folder = run_dir / "model_outputs"
    if folder.exists():
        for path in sorted(folder.glob("*.json")):
            outputs.append(_read_json(path))

    return RunBundle(
        run_dir=run_dir,
        manifest=manifest,
        intent=_read_json(run_dir / "intent.json"),
        evidence=_read_json(run_dir / "evidence.json", optional=True),
        conclusion=_read_json(run_dir / "conclusion.json", optional=True),
        model_outputs=outputs,
    )


def replay_run_id(original: str, mode: str) -> str:
    return f"run_{original.removeprefix('run_')}_{mode}"


def replay_dir_for(bundle: RunBundle, out: Path | None) -> Path:
    """Resolve the replay output dir and refuse to wipe the source run."""
    target = (Path(out) if out is not None else bundle.run_dir / "replay").resolve()
    source = bundle.run_dir.resolve()
    if target == source or source.is_relative_to(target):
        raise ReplayError(
            f"回放输出目录 {target} 不能是原运行目录或其祖先目录"
        )
    return target


def _write_json(path: Path, value) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _validate(value, schema_name: str, label: str) -> None:
    try:
        Validator(_schema(schema_name)).validate(value)
    except SchemaError as exc:
        raise ReplayError(f"{label}未通过 Schema 校验：{exc}") from exc


def _primary_method(manifest: dict) -> str | None:
    routing = manifest.get("routing") or {}
    return routing.get("primary")


def _emit_replay(
    bundle: RunBundle,
    mode: str,
    conclusion: dict,
    *,
    out: Path | None = None,
    degraded: bool = False,
    extra_intent: dict | None = None,
    extra_evidence: dict | None = None,
    cache_stats: dict | None = None,
    recorder: ModelRecorder | None = None,
) -> dict:
    replay_dir = replay_dir_for(bundle, out)
    store = RunStore.open(replay_dir, reset=True)

    intent = extra_intent or bundle.intent
    evidence_pack = extra_evidence if extra_evidence is not None else bundle.evidence
    store.write_json("intent.json", intent)
    if evidence_pack is not None:
        store.write_json("evidence.json", evidence_pack)
    store.write_json("conclusion.json", conclusion)
    if recorder is not None and recorder.records:
        recorder.flush(replay_dir / "model_outputs")

    items = list((evidence_pack or {}).get("items", []))
    report = render_report(
        intent,
        conclusion,
        items,
        primary_method=_primary_method(bundle.manifest),
    )
    store.write_text("report.md", report)

    manifest = json.loads(json.dumps(bundle.manifest))
    manifest["run_id"] = replay_run_id(bundle.old_run_id, mode)
    manifest["status"] = conclusion["status"]
    manifest["mode"] = "replay"
    manifest["completed_at"] = utc_now()
    replay_entry = dict(manifest.get("replay") or {})
    if degraded:
        offline_capable = False
    elif recorder is not None:
        offline_capable = any(
            record.get("call") == "verify" for record in recorder.records
        )
    else:
        offline_capable = bool(replay_entry.get("offline_capable"))
    replay_entry.update(
        {
            "offline_capable": offline_capable,
            "semantic_version": "0.2.0",
            "replay_of": bundle.old_run_id,
            "replay_mode": mode,
        }
    )
    if degraded:
        replay_entry["degraded"] = True
    else:
        replay_entry.pop("degraded", None)
    manifest["replay"] = replay_entry
    if cache_stats is not None:
        manifest["cache"] = cache_stats
    manifest["artifacts"] = {}
    for stem, name in [
        ("intent", "intent.json"),
        ("evidence", "evidence.json"),
        ("conclusion", "conclusion.json"),
        ("report", "report.md"),
    ]:
        path = replay_dir / name
        if path.exists():
            manifest["artifacts"][stem] = {
                "path": name,
                "sha256": file_hash(path),
            }

    _validate(conclusion, "conclusion-card", "回放结论卡")
    _validate(manifest, "run-manifest", "回放运行清单")
    _write_json(replay_dir / "run.json", manifest)

    return {
        "run_dir": replay_dir,
        "conclusion": conclusion,
        "manifest": manifest,
        "degraded": degraded,
    }


def replay_offline(bundle: RunBundle, *, out: Path | None = None) -> dict:
    if bundle.conclusion is None:
        raise ReplayError("该运行没有 conclusion.json，无法离线回放")
    if bundle.evidence is None:
        raise ReplayError("该运行没有 evidence.json，无法离线回放")

    record = bundle.verify_output()
    if record is None or not isinstance(record.get("parsed"), dict):
        conclusion = normalize_legacy_conclusion(bundle.conclusion)
        audit = conclusion.setdefault("audit", {})
        audit["run_id"] = replay_run_id(bundle.old_run_id, "offline")
        audit["replay_of"] = bundle.old_run_id
        audit["replay_mode"] = "offline"
        return _emit_replay(bundle, "offline", conclusion, out=out, degraded=True)

    conclusion = assemble_conclusion(
        bundle.intent,
        record["parsed"],
        bundle.evidence_items(),
        bundle.evidence,
        model_name=_model_name(bundle),
        redactions_applied=bundle.redactions_applied(),
        method_cards=bundle.method_cards(),
        run_id=replay_run_id(bundle.old_run_id, "offline"),
        replay={"replay_of": bundle.old_run_id, "replay_mode": "offline"},
    )
    return _emit_replay(bundle, "offline", conclusion, out=out)


def normalize_legacy_conclusion(conclusion: dict) -> dict:
    """Backward-compatible normalization for pre-M1 degraded replay."""
    normalized = json.loads(json.dumps(conclusion))
    for claim in normalized.get("claims") or []:
        status = claim.get("status")
        if status == "unsupported":
            if claim.get("evidence_refs"):
                claim["evidence_refs"] = []
            if not claim.get("gap_reason"):
                claim["gap_reason"] = "旧产物未记录缺口说明"
            if claim.get("gap_category") not in {
                "evidence_irrelevant",
                "evidence_insufficient",
                "unresolved_conflict",
                "unknown",
            }:
                claim["gap_category"] = "unknown"
        elif status in {"supported", "conflicting"} and not claim.get(
            "evidence_refs"
        ):
            claim["status"] = "unsupported"
            claim["evidence_refs"] = []
            claim["gap_reason"] = claim.get("gap_reason") or "旧产物缺少有效证据引用"
            claim["gap_category"] = "unknown"
    if normalized.get("status") == "partial" and not normalized.get(
        "partial_categories"
    ):
        normalized["partial_categories"] = classify_partial_categories(
            normalized
        )
    return normalized


def _model_name(bundle: RunBundle) -> str:
    for model in bundle.manifest.get("models", []):
        if model.get("role") == "verifier" and model.get("name"):
            return model["name"]
    return bundle.manifest.get("models", [{}])[0].get("name", "unknown")


def _model_request_options(bundle: RunBundle) -> dict:
    entry = next(
        (
            item
            for item in bundle.manifest.get("models", [])
            if item.get("role") == "verifier"
        ),
        (bundle.manifest.get("models") or [{}])[0],
    )
    environment = bundle.manifest.get("environment", {})
    return {
        "temperature": float(entry.get("temperature", 0.0)),
        "seed": int(entry.get("seed", environment.get("seed", 42))),
        "num_ctx": int(entry.get("num_ctx", 16384)),
    }


def _verify_with_llm(
    bundle: RunBundle, llm, recorder: ModelRecorder | None = None
) -> dict:
    claim = bundle.intent["normalized_goal"]
    raw_created = (
        (bundle.conclusion or {}).get("created_at")
        or bundle.manifest.get("created_at")
        or utc_now()
    )
    as_of = str(raw_created)[:10]
    max_tokens = int(getattr(llm, "verify_num_predict", 768))
    user = verify_user(claim, bundle.evidence_items(), as_of=as_of)
    started = time.monotonic()
    try:
        draft = llm.json_call(
            call_name="verify",
            system=VERIFY_SYSTEM,
            user=user,
            schema=VERIFY_SCHEMA,
            validate=lambda obj: Validator(VERIFY_SCHEMA).validate(obj),
            max_tokens=max_tokens,
        )
    except Exception as exc:  # LLMError and provider-specific failures
        raise ReplayError(f"回放核验模型失败：{exc}") from exc
    if recorder is not None:
        recorder.add(
            call="verify",
            system=VERIFY_SYSTEM,
            user=user,
            schema=VERIFY_SCHEMA,
            parsed=draft,
            raw=getattr(llm, "last_raw", None),
            latency_ms=int((time.monotonic() - started) * 1000),
            token_counts=getattr(llm, "last_meta", None),
            request_overrides={"num_predict": max_tokens},
        )
    return draft


def replay_verify(bundle: RunBundle, llm, *, out: Path | None = None) -> dict:
    if bundle.evidence is None:
        raise ReplayError("该运行没有 evidence.json，无法执行 verify 回放")
    items = bundle.evidence_items()
    if not items:
        conclusion = blocked_conclusion(
            bundle.intent,
            bundle.evidence,
            model_name=_model_name(bundle),
            redactions_applied=bundle.redactions_applied(),
            method_cards=[
                card
                for card in bundle.method_cards()
                if card["method_id"] != "m_claim_verify"
            ],
            run_id=replay_run_id(bundle.old_run_id, "verify"),
            replay={"replay_of": bundle.old_run_id, "replay_mode": "verify"},
        )
        return _emit_replay(bundle, "verify", conclusion, out=out)

    verifier = next(
        (
            item
            for item in bundle.manifest.get("models", [])
            if item.get("role") == "verifier"
        ),
        (bundle.manifest.get("models") or [{}])[0],
    )
    recorder = ModelRecorder(
        model=_model_name(bundle),
        model_digest=verifier.get("digest"),
        request_options=_model_request_options(bundle),
    )
    draft = _verify_with_llm(bundle, llm, recorder)
    conclusion = assemble_conclusion(
        bundle.intent,
        draft,
        items,
        bundle.evidence,
        model_name=_model_name(bundle),
        redactions_applied=bundle.redactions_applied(),
        method_cards=bundle.method_cards(),
        run_id=replay_run_id(bundle.old_run_id, "verify"),
        replay={"replay_of": bundle.old_run_id, "replay_mode": "verify"},
    )
    return _emit_replay(
        bundle, "verify", conclusion, out=out, recorder=recorder
    )


def replay_full(
    bundle: RunBundle,
    llm,
    provider,
    *,
    out: Path | None = None,
    allow_network: bool = False,
) -> dict:
    """Replay search/fetch from the run cache, then re-run the verify step."""
    from .pipeline.verify import RunOptions, VerifyPipeline
    from .routing import load_methods

    replay_dir = replay_dir_for(bundle, out)
    store = RunStore.open(replay_dir, reset=True)

    model_entry = next(
        (
            item
            for item in bundle.manifest.get("models", [])
            if item.get("role") == "verifier"
        ),
        (bundle.manifest.get("models") or [{}])[0],
    )
    environment = bundle.manifest.get("environment", {})
    config = replace(
        Config.from_env(),
        model=_model_name(bundle),
        runs_dir=bundle.run_dir.parent,
        seed=int(model_entry.get("seed", environment.get("seed", 42))),
        num_ctx=int(model_entry.get("num_ctx", 16384)),
        temperature=float(model_entry.get("temperature", 0.0)),
    )
    pipeline = VerifyPipeline(llm, provider, config=config, methods=load_methods())
    recorder = ModelRecorder(
        model=config.model,
        model_digest=model_entry.get("digest"),
        request_options={
            "temperature": config.temperature,
            "seed": config.seed,
            "num_ctx": config.num_ctx,
            "num_predict": config.num_predict,
            "think": config.think,
        },
    )
    pipeline._recorder = recorder
    budget = bundle.manifest.get("budget", {})
    options = RunOptions(
        max_cloud_calls=max(2, int(budget.get("max_calls", 6))),
        max_cost_usd=max(0.0, float(budget.get("max_cost_usd", 0.05))),
        soft_latency_s=int(budget.get("soft_latency_s", 90)),
        max_latency_s=int(budget.get("max_latency_s", 120)),
        max_sources=int(budget.get("max_sources", 4)),
        approve=lambda method: True,
        cache_mode="auto" if allow_network else "replay",
        labels=(bundle.manifest.get("labels") or None),
    )
    replay = {"replay_of": bundle.old_run_id, "replay_mode": "full"}
    now = time.monotonic()
    result = pipeline._execute(
        bundle.intent,
        options,
        store,
        now + options.max_latency_s,
        recorder,
        now,
        soft_deadline=now + options.soft_latency_s,
        replay=replay,
        cache_root=bundle.run_dir / "cache",
        run_id=replay_run_id(bundle.old_run_id, "full"),
    )
    return {
        "run_dir": result.run_dir,
        "conclusion": result.conclusion,
        "manifest": read_manifest(result.run_dir),
        "degraded": False,
    }


# -- diff ------------------------------------------------------------------
def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[\w\u4e00-\u9fff]+", _normalize(text).lower()))


def _similarity(left: str, right: str) -> float:
    a, b = _tokens(left), _tokens(right)
    if not a or not b:
        return 1.0 if _normalize(left) == _normalize(right) else 0.0
    return len(a & b) / len(a | b)


def _match_claims(base: list[dict], target: list[dict]) -> tuple[list, list, list]:
    """Return (pairs, base_only, target_only) using id then text similarity."""
    remaining_target = {item["claim_id"]: item for item in target}
    pairs = []
    base_only = []
    for item in base:
        cid = item.get("claim_id")
        if cid in remaining_target:
            pairs.append((item, remaining_target.pop(cid)))
        else:
            base_only.append(item)

    unmatched_target = list(remaining_target.values())
    still_base = []
    for item in base_only:
        best = None
        best_score = TEXT_SIMILARITY
        for candidate in unmatched_target:
            score = _similarity(item.get("text", ""), candidate.get("text", ""))
            if score >= best_score:
                best, best_score = candidate, score
        if best is None:
            still_base.append(item)
        else:
            unmatched_target.remove(best)
            pairs.append((item, best))
    return pairs, still_base, unmatched_target


def match_claims(base: list[dict], target: list[dict]) -> tuple[list, list, list]:
    """Public wrapper for matching claims by id, then text similarity."""
    return _match_claims(base, target)


def diff_runs(
    base: RunBundle, target: RunBundle, *, material_on_text: bool = True
) -> dict:
    if base.conclusion is None or target.conclusion is None:
        raise ReplayError("两次运行都必须有 conclusion.json 才能比较")

    before = base.conclusion
    after = target.conclusion
    changes: list[dict] = []

    status_changed = before.get("status") != after.get("status")
    if status_changed:
        changes.append(
            {
                "path": "status",
                "before": before.get("status"),
                "after": after.get("status"),
                "material": True,
            }
        )

    pairs, removed, added = _match_claims(
        before.get("claims", []), after.get("claims", [])
    )
    claims_changed = 0
    refs_changed = 0
    for left, right in pairs:
        cid = right.get("claim_id") or left.get("claim_id")
        if left.get("status") != right.get("status"):
            claims_changed += 1
            changes.append(
                {
                    "path": f"claims[{cid}].status",
                    "before": left.get("status"),
                    "after": right.get("status"),
                    "material": True,
                }
            )
        if _normalize(left.get("text", "")) != _normalize(right.get("text", "")):
            claims_changed += 1
            changes.append(
                {
                    "path": f"claims[{cid}].text",
                    "before": left.get("text"),
                    "after": right.get("text"),
                    "material": material_on_text,
                }
            )
        if set(left.get("evidence_refs", [])) != set(right.get("evidence_refs", [])):
            refs_changed += 1
            changes.append(
                {
                    "path": f"claims[{cid}].evidence_refs",
                    "before": sorted(left.get("evidence_refs", [])),
                    "after": sorted(right.get("evidence_refs", [])),
                    "material": True,
                }
            )
        delta = abs(
            float(left.get("confidence", 0.0)) - float(right.get("confidence", 0.0))
        )
        if delta > CONFIDENCE_TOLERANCE:
            claims_changed += 1
            changes.append(
                {
                    "path": f"claims[{cid}].confidence",
                    "before": left.get("confidence"),
                    "after": right.get("confidence"),
                    "material": True,
                }
            )

    for item in removed:
        changes.append(
            {
                "path": f"claims[{item.get('claim_id')}]",
                "before": item.get("text"),
                "after": None,
                "material": True,
            }
        )
    for item in added:
        changes.append(
            {
                "path": f"claims[{item.get('claim_id')}]",
                "before": None,
                "after": item.get("text"),
                "material": True,
            }
        )

    base_gaps = set(before.get("gaps", []))
    target_gaps = set(after.get("gaps", []))
    gaps_added = sorted(target_gaps - base_gaps)
    gaps_removed = sorted(base_gaps - target_gaps)
    for gap in gaps_added:
        changes.append(
            {"path": "gaps", "before": None, "after": gap, "material": True}
        )
    for gap in gaps_removed:
        changes.append(
            {"path": "gaps", "before": gap, "after": None, "material": True}
        )

    confidence_delta = abs(
        float(before.get("confidence", {}).get("overall", 0.0))
        - float(after.get("confidence", {}).get("overall", 0.0))
    )
    if confidence_delta > CONFIDENCE_TOLERANCE:
        changes.append(
            {
                "path": "confidence.overall",
                "before": before.get("confidence", {}).get("overall"),
                "after": after.get("confidence", {}).get("overall"),
                "material": True,
            }
        )

    base_evidence = {
        item.get("uri"): item.get("content_hash")
        for item in base.evidence_items()
    }
    target_evidence = {
        item.get("uri"): item.get("content_hash")
        for item in target.evidence_items()
    }
    if set(base_evidence) != set(target_evidence):
        changes.append(
            {
                "path": "evidence.uri",
                "before": sorted(base_evidence),
                "after": sorted(target_evidence),
                "material": True,
            }
        )
    changed_hashes = sorted(
        uri
        for uri in set(base_evidence) & set(target_evidence)
        if base_evidence[uri] != target_evidence[uri]
    )
    if changed_hashes:
        changes.append(
            {
                "path": "evidence.content_hash",
                "before": changed_hashes,
                "after": changed_hashes,
                "material": True,
            }
        )

    base_methods = {(m["method_id"], m["version"]) for m in base.method_cards()}
    target_methods = {(m["method_id"], m["version"]) for m in target.method_cards()}
    if base_methods != target_methods:
        changes.append(
            {
                "path": "audit.method_cards",
                "before": sorted(base_methods),
                "after": sorted(target_methods),
                "material": True,
            }
        )

    mode = (target.manifest.get("replay") or {}).get("replay_mode", "offline")
    result = {
        "schema_version": "0.2.0",
        "base_run": base.old_run_id,
        "target_run": target.old_run_id,
        "mode": mode,
        "material": any(change["material"] for change in changes),
        "summary": {
            "status_changed": status_changed,
            "claims_added": len(added),
            "claims_removed": len(removed),
            "claims_changed": claims_changed,
            "refs_changed": refs_changed,
            "confidence_delta": round(confidence_delta, 4),
            "gaps_added": len(gaps_added),
            "gaps_removed": len(gaps_removed),
        },
        "changes": changes,
    }
    _validate(result, DIFF_SCHEMA, "回放差异")
    return result


def write_diff(path: Path, diff: dict) -> Path:
    path = Path(path)
    _write_json(path, diff)
    return path
