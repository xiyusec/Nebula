"""Semantic-support sampling, annotation loading and metric calculation (M1)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .config import ROOT
from .schema import SchemaError, Validator

ANNOTATION_SCHEMA = "semantic-annotation"
ANNOTATION_SCHEMA_VERSION = "0.3.0"


class AnnotationError(Exception):
    pass


def _schema(name: str) -> dict:
    return json.loads(
        (ROOT / "schemas" / f"{name}.schema.json").read_text(encoding="utf-8")
    )


def _hash_key(seed: int, task_id: str) -> str:
    return hashlib.sha256(f"{seed}:{task_id}".encode("utf-8")).hexdigest()


def _load_results(eval_dir: Path) -> list[dict]:
    eval_dir = Path(eval_dir)
    path = eval_dir / "results.jsonl"
    if not path.exists():
        raise AnnotationError(f"缺少 {path}")
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _evidence_items(run_dir: Path | None) -> list[dict]:
    if not run_dir:
        return []
    data = _load_json(Path(run_dir) / "evidence.json")
    if not isinstance(data, dict):
        return []
    return list(data.get("items") or [])


def _valid_refs(claim: dict, evidence_ids: set[str] | None) -> list[str]:
    refs = [str(ref) for ref in (claim.get("evidence_refs") or [])]
    if not refs:
        return []
    if evidence_ids:
        return [ref for ref in refs if ref in evidence_ids]
    return refs


def _is_causal_wording_supported_claim(claim: dict) -> bool:
    if claim.get("status") != "supported":
        return False
    from .eval import find_c6_causal_wording

    return bool(find_c6_causal_wording(str(claim.get("text") or "")))


def _task_view(record: dict) -> dict:
    run_dir = Path(record["run_dir"]) if record.get("run_dir") else None
    conclusion = (
        _load_json(run_dir / "conclusion.json") if run_dir else None
    ) or {}
    evidence = _evidence_items(run_dir)
    evidence_ids = {
        str(item.get("evidence_id"))
        for item in evidence
        if item.get("evidence_id")
    }
    claims = list(conclusion.get("claims") or [])
    decidable: list[tuple[dict, list[str]]] = []
    flagged_supported_with_refs = False
    for claim in claims:
        status = claim.get("status")
        refs = _valid_refs(claim, evidence_ids or None)
        if status in {"supported", "conflicting"} and refs:
            decidable.append((claim, refs))
        if (
            status == "supported"
            and refs
            and _is_causal_wording_supported_claim(claim)
        ):
            flagged_supported_with_refs = True
    flagged = bool(record.get("causal_wording_flagged")) or flagged_supported_with_refs
    decision = conclusion.get("decision") or {}
    verdict = (
        record.get("decision_verdict")
        or decision.get("verdict")
        or record.get("conclusion_status")
        or record.get("status")
        or "unknown"
    )
    return {
        "record": record,
        "task_id": record.get("task_id"),
        "split": record.get("split") or "unknown",
        "stratum": str(verdict),
        "conclusion": conclusion,
        "evidence": evidence,
        "claims": claims,
        "decidable": decidable,
        "eligible": bool(decidable),
        "causal_wording_flagged": flagged and flagged_supported_with_refs,
    }


def _allocate_quotas(sizes: dict[str, int], slots: int) -> dict[str, int]:
    """Largest-remainder allocation with min-1 per non-empty stratum."""
    strata = sorted(sizes)
    total = sum(sizes.values())
    quotas = {stratum: 0 for stratum in strata}
    if slots <= 0 or total == 0:
        return quotas
    if slots >= total:
        return dict(sizes)
    raw = {
        stratum: slots * sizes[stratum] / total
        for stratum in strata
    }
    fractions = {
        stratum: raw[stratum] - math.floor(raw[stratum])
        for stratum in strata
    }
    for stratum in strata:
        quotas[stratum] = min(sizes[stratum], int(math.floor(raw[stratum])))
    nonempty = [stratum for stratum in strata if sizes[stratum] > 0]
    if slots >= len(nonempty):
        for stratum in sorted(
            [s for s in nonempty if quotas[s] == 0],
            key=lambda s: (-fractions[s], s),
        ):
            if sum(quotas.values()) < slots:
                quotas[stratum] += 1
            else:
                donors = [
                    s
                    for s in nonempty
                    if s != stratum and quotas[s] >= 2
                ]
                if donors:
                    donor = min(donors, key=lambda s: (fractions[s], s))
                    quotas[donor] -= 1
                    quotas[stratum] += 1
    remaining = slots - sum(quotas.values())
    order = sorted(
        nonempty,
        key=lambda s: (-fractions[s], s),
    )
    while remaining > 0:
        progressed = False
        for stratum in order:
            if remaining <= 0:
                break
            if quotas[stratum] < sizes[stratum]:
                quotas[stratum] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break
    return quotas


def sample_annotations(
    eval_dir: Path,
    *,
    n: int = 10,
    seed: int = 42,
    out: Path | None = None,
) -> dict:
    """Generate a deterministic stratified sampling sheet for C2 review."""
    eval_dir = Path(eval_dir)
    records = _load_results(eval_dir)
    views = [_task_view(record) for record in records]
    eligible = [view for view in views if view["eligible"]]
    eligible_by_id = {view["task_id"]: view for view in eligible}

    forced_candidates = sorted(
        [
            view
            for view in eligible
            if view["causal_wording_flagged"]
        ],
        key=lambda view: (_hash_key(seed, view["task_id"]), view["task_id"]),
    )
    forced_views = forced_candidates[:n]
    forced_ids = {view["task_id"] for view in forced_views}
    remaining_pool = [
        view
        for view in eligible
        if view["task_id"] not in forced_ids
    ]
    slots = max(0, n - len(forced_views))
    strata_sizes: dict[str, int] = {}
    for view in remaining_pool:
        strata_sizes[view["stratum"]] = strata_sizes.get(view["stratum"], 0) + 1
    quotas = _allocate_quotas(strata_sizes, slots)
    selected_by_stratum: dict[str, list[dict]] = {}
    for stratum in sorted(strata_sizes):
        pool = sorted(
            [view for view in remaining_pool if view["stratum"] == stratum],
            key=lambda view: (_hash_key(seed, view["task_id"]), view["task_id"]),
        )
        selected_by_stratum[stratum] = pool[: quotas[stratum]]

    selected_views: list[tuple[dict, bool]] = [
        (view, True) for view in forced_views
    ]
    for stratum in sorted(selected_by_stratum):
        for view in selected_by_stratum[stratum]:
            selected_views.append((view, False))

    rows: list[dict] = []
    for view, _forced in selected_views:
        record = view["record"]
        evidence_by_id = {
            item.get("evidence_id"): item for item in view["evidence"]
        }
        for claim, refs in view["decidable"][:2]:
            for ref in refs:
                item = evidence_by_id.get(ref) or {}
                full_ref = item.get("full_ref") or f"raw/{ref}.txt"
                row = {
                    "schema_version": ANNOTATION_SCHEMA_VERSION,
                    "eval_id": eval_dir.name,
                    "task_id": view["task_id"],
                    "claim_id": claim.get("claim_id"),
                    "evidence_ref": ref,
                    "claim_status": claim.get("status"),
                    "label": None,
                    "note": "",
                    "labeler": "",
                    "labeled_at": "",
                    "role": "primary",
                    "claim_text": claim.get("text"),
                    "evidence_uri": item.get("uri"),
                    "evidence_trust": item.get("trust"),
                    "excerpt_hint": (
                        f"{full_ref}（raw 清理后查看 evidence.excerpt）"
                        if full_ref
                        else "evidence.excerpt"
                    ),
                }
                rows.append(row)

    selected_meta = [
        {
            "task_id": view["task_id"],
            "stratum": view["stratum"],
            "forced": forced,
            "split": view["split"],
        }
        for view, forced in selected_views
    ]
    manifest = {
        "eval_id": eval_dir.name,
        "n": n,
        "seed": seed,
        "eligible_count": len(eligible),
        "eligible_task_ids": sorted(eligible_by_id),
        "forced_causal_count": len(forced_candidates),
        "forced_causal_task_ids": [view["task_id"] for view in forced_views],
        "forced_causal": [view["task_id"] for view in forced_views],
        "quotas": {
            stratum: quotas[stratum] for stratum in sorted(quotas)
        },
        "selected_count": len(selected_views),
        "selected_task_ids": [view["task_id"] for view, _ in selected_views],
        "selected": selected_meta,
        "pairs_count": len(rows),
    }
    sheet_path = None
    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
            + ("\n" if rows else ""),
            encoding="utf-8",
        )
        sheet_path = str(out)
        manifest["sheet_path"] = sheet_path
        manifest_path = out.with_name(out.stem + ".manifest.json")
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return {**manifest, "rows": rows}


def load_annotations(paths, eval_dir: Path) -> list[dict]:
    """Validate and load semantic annotation JSONL files against an eval dir."""
    eval_dir = Path(eval_dir)
    if isinstance(paths, (str, Path)):
        paths = [paths]
    paths = [Path(path) for path in (paths or [])]
    if not paths:
        raise AnnotationError("未提供标注文件")
    records = _load_results(eval_dir)
    conclusions: dict[str, dict] = {}
    for record in records:
        task_id = record.get("task_id")
        run_dir = record.get("run_dir")
        if not task_id or not run_dir:
            continue
        conclusion = _load_json(Path(run_dir) / "conclusion.json")
        if isinstance(conclusion, dict):
            conclusions[task_id] = conclusion
    validator = Validator(_schema(ANNOTATION_SCHEMA))
    rows: list[dict] = []
    seen: set[tuple] = set()
    for path in paths:
        if not path.exists():
            raise AnnotationError(f"标注文件不存在：{path}")
        for line_no, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), 1
        ):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise AnnotationError(f"{path}:{line_no}: JSON 错误：{exc}") from exc
            try:
                validator.validate(row)
            except SchemaError as exc:
                raise AnnotationError(
                    f"{path}:{line_no}: 标注未通过 Schema：{exc}"
                ) from exc
            if row.get("eval_id") != eval_dir.name:
                raise AnnotationError(
                    f"{path}:{line_no}: eval_id={row.get('eval_id')!r} 与 {eval_dir.name!r} 不一致"
                )
            task_id = row.get("task_id")
            if task_id not in conclusions:
                raise AnnotationError(
                    f"{path}:{line_no}: 未知 task_id {task_id!r}"
                )
            conclusion = conclusions[task_id]
            claims = {
                claim.get("claim_id"): claim
                for claim in conclusion.get("claims") or []
            }
            claim = claims.get(row.get("claim_id"))
            if claim is None:
                raise AnnotationError(
                    f"{path}:{line_no}: 未知 claim_id {row.get('claim_id')!r}"
                )
            if row.get("claim_status") != claim.get("status"):
                raise AnnotationError(
                    f"{path}:{line_no}: claim_status 与结论卡不一致"
                )
            if row.get("evidence_ref") not in (claim.get("evidence_refs") or []):
                raise AnnotationError(
                    f"{path}:{line_no}: 未知 evidence_ref {row.get('evidence_ref')!r}"
                )
            key = (
                row["eval_id"],
                row["task_id"],
                row["claim_id"],
                row["evidence_ref"],
                row["role"],
                row["labeler"],
            )
            if key in seen:
                raise AnnotationError(f"{path}:{line_no}: 重复标注 {key}")
            seen.add(key)
            rows.append(row)
    return rows


def compute_semantic_metrics(
    rows: list[dict], *, eval_dir: Path | None = None
) -> dict:
    """Compute semantic_support_rate and companion fields from annotations."""
    defaults = {
        "semantic_support_rate": None,
        "semantic_support_status": "not_measured",
        "semantic_support_note": "未测（需人工抽检）",
        "semantic_support_pairs": 0,
        "semantic_support_tasks": 0,
        "semantic_support_partial_rate": None,
        "semantic_support_wrong_status_rate": None,
        "semantic_support_agreement": None,
    }
    primary = [row for row in rows if row.get("role") == "primary"]
    if not primary:
        return defaults
    total = len(primary)
    support = sum(1 for row in primary if row.get("label") == "support")
    partial = sum(1 for row in primary if row.get("label") == "partial")
    wrong = sum(1 for row in primary if row.get("label") == "wrong_status")
    tasks = sorted({row["task_id"] for row in primary})
    review = [row for row in rows if row.get("role") == "review"]
    agreement = None
    if review:
        primary_map = {
            (row["task_id"], row["claim_id"], row["evidence_ref"]): row["label"]
            for row in primary
        }
        review_map = {
            (row["task_id"], row["claim_id"], row["evidence_ref"]): row["label"]
            for row in review
        }
        common = sorted(set(primary_map) & set(review_map))
        if common:
            agreement = round(
                sum(
                    1 for key in common if primary_map[key] == review_map[key]
                )
                / len(common),
                3,
            )
    by_split: dict[str, dict] = {}
    if eval_dir is not None:
        split_by_task: dict[str, str] = {}
        try:
            for record in _load_results(Path(eval_dir)):
                split_by_task[record.get("task_id")] = (
                    record.get("split") or "unknown"
                )
        except AnnotationError:
            split_by_task = {}
        for split in sorted(set(split_by_task.values())):
            split_rows = [
                row
                for row in primary
                if split_by_task.get(row["task_id"]) == split
            ]
            if split_rows:
                by_split[split] = {
                    "semantic_support_rate": round(
                        sum(
                            1
                            for row in split_rows
                            if row.get("label") == "support"
                        )
                        / len(split_rows),
                        3,
                    ),
                    "semantic_support_pairs": len(split_rows),
                }
    return {
        "semantic_support_rate": round(support / total, 3),
        "semantic_support_status": "measured",
        "semantic_support_note": (
            f"人工抽检：support/引用对（{support}/{total}，目标 ≥70%）"
        ),
        "semantic_support_pairs": total,
        "semantic_support_tasks": len(tasks),
        "semantic_support_partial_rate": round(partial / total, 3),
        "semantic_support_wrong_status_rate": round(wrong / total, 3),
        "semantic_support_agreement": agreement,
        "by_split": by_split,
        "primary_labelers": sorted(
            {row.get("labeler") for row in primary if row.get("labeler")}
        ),
        "review_labelers": sorted(
            {row.get("labeler") for row in review if row.get("labeler")}
        ),
        "task_ids": tasks,
    }
