#!/usr/bin/env python3
"""Validate IntentCompiler contracts and seed method cards.

Zero required dependencies. If `jsonschema` is installed it is used;
otherwise the bundled schema_lite validator handles the keyword subset.

Usage:
    python3 scripts/validate.py
    python3 scripts/validate.py --split   # also write methods/seed/cards/*.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from intentcompiler.schema import (  # noqa: E402
    SchemaError,
    Validator as LiteValidator,
    load_json,
    load_jsonl,
)

try:
    import jsonschema
    from jsonschema import FormatChecker

    HAS_JSONSCHEMA = True
except ImportError:  # pragma: no cover - environment dependent
    HAS_JSONSCHEMA = False

CHECKS = 0
ERRORS: list[str] = []

CAPABILITY_PATTERN = re.compile(r"^[a-z][a-z0-9]*([.][a-z][a-z0-9_]*)+$")
METHOD_PATTERN = re.compile(r"^m_[a-z0-9_]+$")
SECRET_RE = re.compile(r"tvly-[A-Za-z0-9_-]{6,}|TAVILY_API_KEY")
LOCAL_PATH_RE = re.compile(
    r"/Users/|/home/|/private/|/tmp/|/var/folders/|[A-Za-z]:\\\\"
)
URL_RE = re.compile(r"https?://", re.IGNORECASE)
ANNOTATION_CONTEXT_FIELD_RE = re.compile(
    r'"(?:claim_text|evidence_uri|evidence_title|evidence_excerpt|excerpt_hint)"'
)
ANNOTATION_RAW_REF_RE = re.compile(
    r"\braw/|evidence\.excerpt|model_outputs|full_ref", re.IGNORECASE
)
MAX_ANNOTATION_LINE_LENGTH = 2000


def _sensitive_reason(text: str, *, annotations: bool = False) -> str | None:
    if SECRET_RE.search(text):
        return "secret-like token"
    if LOCAL_PATH_RE.search(text):
        return "local absolute path"
    if annotations:
        if URL_RE.search(text):
            return "URL in annotation"
        if ANNOTATION_CONTEXT_FIELD_RE.search(text):
            return "context/long-text field in annotation"
        if ANNOTATION_RAW_REF_RE.search(text):
            return "raw/excerpt reference in annotation"
    return None


def ok(message: str, *, count: bool = True) -> None:
    global CHECKS
    if count:
        CHECKS += 1
    print(f"  [ok]   {message}")


def fail(message: str, *, count: bool = True) -> None:
    global CHECKS
    if count:
        CHECKS += 1
    ERRORS.append(message)
    print(f"  [FAIL] {message}")


def check(instance, schema: dict, label: str, *, count: bool = True) -> bool:
    try:
        if HAS_JSONSCHEMA:
            validator = jsonschema.Draft202012Validator(
                schema, format_checker=FormatChecker()
            )
            errors = sorted(
                validator.iter_errors(instance), key=lambda err: list(err.path)
            )
            if errors:
                for err in errors:
                    location = "$" + "".join(f"[{part!r}]" for part in err.path)
                    fail(
                        f"{label}: {location}: {err.message}", count=count
                    )
                return False
        else:
            LiteValidator(schema).validate(instance)
        ok(label, count=count)
        return True
    except SchemaError as exc:
        fail(f"{label}: {exc}", count=count)
        return False


def _check_task_guards(root: Path, schemas: dict) -> None:
    # ---- strata / dev freeze / holdout guard -----------------------------
    strata_path = root / "eval/tasks/strata.json"
    dev_path = root / "eval/tasks/dev.jsonl"
    holdout_path = root / "eval/tasks/holdout.jsonl"
    try:
        strata = load_json(strata_path)
        check(strata, schemas["eval-strata"], "eval strata schema")
        actual_sha = hashlib.sha256(dev_path.read_bytes()).hexdigest()
        if actual_sha != strata["dev_sha256"]:
            fail(
                f"dev.jsonl sha256 mismatch: expected {strata['dev_sha256']}, got {actual_sha}"
            )
        else:
            ok("dev.jsonl sha256 locked by strata.json")
        task_rows = {}
        for path in sorted((root / "eval/tasks").glob("*.jsonl")):
            for _line_no, task in load_jsonl(path):
                task_rows[task["task_id"]] = task
        strata_tasks = strata.get("tasks", {})
        missing = sorted(set(task_rows) - set(strata_tasks))
        extra = sorted(set(strata_tasks) - set(task_rows))
        if missing:
            fail(f"strata missing task ids: {missing}")
        if extra:
            fail(f"strata has unknown task ids: {extra}")
        for task_id, task in task_rows.items():
            entry = strata_tasks.get(task_id)
            if not entry:
                continue
            if entry["split"] != task["split"]:
                fail(f"strata split mismatch for {task_id}")
            if task["split"] == "holdout":
                if task.get("stratum") != entry["stratum"]:
                    fail(f"holdout stratum mismatch for {task_id}")
                if task.get("topic_domain") != entry["topic_domain"]:
                    fail(f"holdout topic_domain mismatch for {task_id}")
        if not missing and not extra:
            ok(f"strata covers all {len(task_rows)} tasks")
        if holdout_path.exists():
            holdout_tasks = [
                task for _ln, task in load_jsonl(holdout_path)
            ]
            if len(holdout_tasks) != 12:
                fail(f"holdout must have 12 tasks, found {len(holdout_tasks)}")
            else:
                ok("holdout has 12 tasks")
            strata_counts = {}
            domain_counts = {}
            for _ln, task in load_jsonl(holdout_path):
                strata_counts[task.get("stratum")] = (
                    strata_counts.get(task.get("stratum"), 0) + 1
                )
                domain_counts[task.get("topic_domain")] = (
                    domain_counts.get(task.get("topic_domain"), 0) + 1
                )
            if set(strata_counts.values()) == {3} and len(strata_counts) == 4:
                ok("holdout strata 4 x 3")
            else:
                fail(f"holdout strata counts invalid: {strata_counts}")
            if set(domain_counts.values()) == {2} and len(domain_counts) == 6:
                ok("holdout domains 6 x 2")
            else:
                fail(f"holdout domain counts invalid: {domain_counts}")
    except (OSError, json.JSONDecodeError, SchemaError) as exc:
        fail(f"strata/holdout check failed: {exc}")


def _check_artifact_checks(root: Path, schemas: dict) -> None:
    summaries_dir = root / "reports/eval-summaries"
    if summaries_dir.is_dir():
        summary_files = sorted(summaries_dir.glob("*.json"))
        for path in summary_files:
            try:
                text = path.read_text(encoding="utf-8")
                data = json.loads(text)
            except (OSError, json.JSONDecodeError) as exc:
                fail(f"summary {path.name}: cannot load: {exc}")
                continue
            if not check(data, schemas["eval-summary"], f"summary {path.name}"):
                continue
            reason = _sensitive_reason(text)
            if reason:
                fail(
                    f"summary {path.name}: contains forbidden {reason}"
                )
            else:
                ok(f"summary {path.name}: redacted")
        if not summary_files:
            ok("reports/eval-summaries: no summary files yet")
    annotations_dir = root / "eval/annotations"
    if annotations_dir.is_dir():
        for path in sorted(annotations_dir.glob("*.jsonl")):
            try:
                records = load_jsonl(path)
            except SchemaError as exc:
                fail(str(exc))
                continue
            for line_no, row in records:
                raw_line = (
                    path.read_text(encoding="utf-8").splitlines()[line_no - 1]
                )
                if len(raw_line) > MAX_ANNOTATION_LINE_LENGTH:
                    fail(
                        f"annotation {path.name}:{line_no}: line too long "
                        f"({len(raw_line)} > {MAX_ANNOTATION_LINE_LENGTH})"
                    )
                check(
                    row,
                    schemas["semantic-annotation"],
                    f"annotation {path.name}:{line_no}",
                    count=False,
                )
                reason = _sensitive_reason(
                    raw_line, annotations=True
                )
                if reason:
                    fail(
                        f"annotation {path.name}:{line_no}: forbidden {reason}"
                    )
            ok(f"annotations {path.name}: {len(records)} row(s)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split",
        action="store_true",
        help="write each seed card to methods/seed/cards/<method_id>.json",
    )
    args = parser.parse_args()

    print(
        "validator: "
        + ("jsonschema" if HAS_JSONSCHEMA else "bundled schema_lite (no deps)")
    )

    # ---- schemas ---------------------------------------------------------
    print("\n[1/6] schemas")
    schema_paths = {
        "intent": ROOT / "schemas/intent-card.schema.json",
        "evidence": ROOT / "schemas/evidence-pack.schema.json",
        "conclusion": ROOT / "schemas/conclusion-card.schema.json",
        "method": ROOT / "schemas/method-card.schema.json",
        "run-manifest": ROOT / "schemas/run-manifest.schema.json",
        "eval-task": ROOT / "schemas/eval-task.schema.json",
        "eval-strata": ROOT / "schemas/eval-strata.schema.json",
        "semantic-annotation": ROOT / "schemas/semantic-annotation.schema.json",
        "eval-summary": ROOT / "schemas/eval-summary.schema.json",
        "replay-diff": ROOT / "schemas/replay-diff.schema.json",
    }
    schemas = {}
    for name, path in schema_paths.items():
        try:
            schemas[name] = load_json(path)
            ok(f"{name}: {path.relative_to(ROOT)}")
        except (OSError, json.JSONDecodeError) as exc:
            fail(f"{name}: cannot load {path}: {exc}")

    if len(schemas) != len(schema_paths):
        print_summary()
        return 1

    # ---- capability registry --------------------------------------------
    print("\n[2/6] capability registry")
    try:
        registry = load_json(ROOT / "capabilities/registry.json")
    except (OSError, json.JSONDecodeError) as exc:
        fail(f"cannot load registry: {exc}")
        print_summary()
        return 1

    capabilities: dict[str, dict] = {}
    required_cap_fields = {
        "capability_id",
        "kind",
        "side_effects",
        "status",
        "data_classes",
        "requires_approval",
    }
    for entry in registry.get("capabilities", []):
        missing = required_cap_fields - set(entry)
        if missing:
            fail(f"capability {entry.get('capability_id')}: missing {sorted(missing)}")
            continue
        cid = entry["capability_id"]
        if not CAPABILITY_PATTERN.fullmatch(cid):
            fail(f"capability id has invalid format: {cid!r}")
        if cid in capabilities:
            fail(f"duplicate capability: {cid}")
        capabilities[cid] = entry

    ok(f"{len(capabilities)} unique capabilities registered")

    # ---- examples --------------------------------------------------------
    print("\n[3/6] examples")
    examples = {
        "intent": ROOT / "examples/intent-card.example.json",
        "evidence": ROOT / "examples/evidence-pack.example.json",
        "conclusion": ROOT / "examples/conclusion-card.example.json",
        "run-manifest": ROOT / "examples/run-manifest.example.json",
        "eval-task": ROOT / "examples/eval-task.example.json",
        "replay-diff": ROOT / "examples/replay-diff.example.json",
    }
    loaded_examples = {}
    for name, path in examples.items():
        try:
            instance = load_json(path)
            loaded_examples[name] = instance
            check(instance, schemas[name], f"example {name}")
        except (OSError, json.JSONDecodeError) as exc:
            fail(f"example {name}: cannot load: {exc}")

    task_files = sorted((ROOT / "eval/tasks").glob("*.jsonl"))
    for path in task_files:
        try:
            records = load_jsonl(path)
        except SchemaError as exc:
            fail(f"eval tasks {path.name}: {exc}")
            continue
        for line_no, task in records:
            check(
                task,
                schemas["eval-task"],
                f"eval task {path.name}:{line_no}",
                count=False,
            )
        ok(f"eval tasks {path.name}: {len(records)} task(s)")

    _check_task_guards(ROOT, schemas)
    _check_artifact_checks(ROOT, schemas)

    # ---- seed method cards ----------------------------------------------
    print("\n[4/6] seed method cards")
    seed_dir = ROOT / "methods/seed"
    seed_files = sorted(seed_dir.glob("*.jsonl"))
    if not seed_files:
        fail(f"no *.jsonl seed files under {seed_dir}")

    cards: list[dict] = []
    card_versions: dict[str, str] = {}
    seen_ids: set[str] = set()

    for path in seed_files:
        try:
            records = load_jsonl(path)
        except SchemaError as exc:
            fail(str(exc))
            continue

        ok(f"{path.name}: {len(records)} card(s)")
        for line_no, card in records:
            label = f"{path.name}:{line_no}"
            if not check(card, schemas["method"], f"method {label}"):
                continue
            cards.append(card)

            method_id = card["method_id"]
            if method_id in seen_ids:
                fail(f"{label}: duplicate method_id {method_id}")
            seen_ids.add(method_id)
            card_versions[method_id] = card["version"]

            required_caps = set(card["required_capabilities"])
            missing_caps = sorted(required_caps - capabilities.keys())
            if missing_caps:
                fail(f"{label} ({method_id}): unknown capabilities {missing_caps}")

            for step in card["steps"]:
                cap = step["capability"]
                if cap not in capabilities:
                    fail(f"{label} ({method_id}): step {step['step_id']} unknown capability {cap}")
                if cap not in required_caps:
                    fail(
                        f"{label} ({method_id}): step {step['step_id']} uses {cap} "
                        "but it is not in required_capabilities"
                    )

            validation = card["validation"]
            if card["status"] == "active":
                if validation["bootstrap"]:
                    fail(f"{label} ({method_id}): bootstrap card cannot be active")
                if validation["sandbox_runs"] < 1:
                    fail(f"{label} ({method_id}): active card requires >= 1 sandbox run")

            if card["permissions"]["writes_external"]:
                fail(f"{label} ({method_id}): seed cards must not write externally")

            provenance = card["provenance"]
            if not provenance["author"]:
                fail(f"{label} ({method_id}): missing author")

    if len(cards) < 30:
        fail(f"expected at least 30 seed cards, found {len(cards)}")
    else:
        ok(f"{len(cards)} seed cards loaded and schema-checked")

    # ---- cross-file consistency -----------------------------------------
    print("\n[5/6] cross-file consistency")
    intent = loaded_examples.get("intent")
    evidence = loaded_examples.get("evidence")
    conclusion = loaded_examples.get("conclusion")

    if intent:
        for ref in intent.get("candidate_methods", []):
            method_id = ref["method_id"]
            if method_id not in card_versions:
                fail(f"intent candidate method not found: {method_id}")
            elif ref.get("version") and ref["version"] != card_versions[method_id]:
                fail(
                    f"intent candidate {method_id} version {ref['version']} "
                    f"!= seed version {card_versions[method_id]}"
                )
        ok("intent candidate methods resolve to seed cards")

    if evidence:
        evidence_ids = [item["evidence_id"] for item in evidence["items"]]
        if len(evidence_ids) != len(set(evidence_ids)):
            fail("evidence pack contains duplicate evidence_id values")
        for item in evidence["items"]:
            for other in item.get("conflicts_with", []):
                if other not in evidence_ids:
                    fail(f"evidence {item['evidence_id']} conflicts with unknown {other}")
        for call in evidence["tool_calls"]:
            if call["capability"] not in capabilities:
                fail(f"tool call uses unregistered capability: {call['capability']}")
        if intent and evidence["intent_id"] != intent["intent_id"]:
            fail("evidence intent_id does not match intent example")
        ok("evidence references and tool capabilities resolve")

    if conclusion:
        if intent and conclusion["intent_id"] != intent["intent_id"]:
            fail("conclusion intent_id does not match intent example")

        if evidence:
            evidence_ids = {item["evidence_id"] for item in evidence["items"]}
            if conclusion["audit"]["evidence_pack_id"] != evidence["evidence_pack_id"]:
                fail("conclusion audit.evidence_pack_id does not match evidence example")

            claim_ids = [claim["claim_id"] for claim in conclusion["claims"]]
            if len(claim_ids) != len(set(claim_ids)):
                fail("conclusion contains duplicate claim_id values")

            for claim in conclusion["claims"]:
                for ref in claim["evidence_refs"]:
                    if ref not in evidence_ids:
                        fail(f"claim {claim['claim_id']} references unknown evidence {ref}")

            for conflict in conclusion.get("conflicts", []):
                for position in conflict["positions"]:
                    if position["claim_id"] not in claim_ids:
                        fail(
                            f"conflict {conflict['topic']} references unknown claim "
                            f"{position['claim_id']}"
                        )
                    for ref in position["evidence_refs"]:
                        if ref not in evidence_ids:
                            fail(
                                f"conflict {conflict['topic']} references unknown evidence {ref}"
                            )

        for ref in conclusion["audit"]["method_cards"]:
            method_id = ref["method_id"]
            if method_id not in card_versions:
                fail(f"conclusion audit references unknown method: {method_id}")
            elif ref["version"] != card_versions[method_id]:
                fail(
                    f"conclusion audit {method_id} version {ref['version']} "
                    f"!= seed version {card_versions[method_id]}"
                )

        if conclusion["status"] in {"partial", "blocked", "needs_clarification"}:
            if not conclusion.get("gaps"):
                fail(f"conclusion status {conclusion['status']} requires non-empty gaps")

        if not conclusion["audit"]["models"]:
            fail("conclusion audit requires at least one model reference")

        ok("conclusion claims, conflicts and audit resolve")

    # ---- summary ---------------------------------------------------------
    print("\n[6/6] summary")
    print(f"  checks: {CHECKS}")
    print(f"  errors: {len(ERRORS)}")

    if args.split and not ERRORS:
        out_dir = seed_dir / "cards"
        out_dir.mkdir(parents=True, exist_ok=True)
        for card in cards:
            target = out_dir / f"{card['method_id']}.json"
            target.write_text(
                json.dumps(card, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        ok(f"split {len(cards)} cards -> {out_dir.relative_to(ROOT)}")

    print_summary()
    return 0 if not ERRORS else 1


def print_summary() -> None:
    if ERRORS:
        print("\nFAILED:")
        for err in ERRORS:
            print(f"  - {err}")
    else:
        print("\nAll contracts valid.")


if __name__ == "__main__":
    raise SystemExit(main())
