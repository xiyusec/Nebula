"""Conservative PII redaction for cloud-bound text."""

from __future__ import annotations

import re

PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "邮箱",
        re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
        "[EMAIL]",
    ),
    (
        "身份证号",
        re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"),
        "[ID]",
    ),
    (
        "手机号",
        re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),
        "[PHONE]",
    ),
    (
        "银行卡号",
        re.compile(r"(?<!\d)\d{16,19}(?!\d)"),
        "[CARD]",
    ),
]


def redact_text(text: str) -> tuple[str, list[dict]]:
    redactions: list[dict] = []
    result = text
    for reason, pattern, placeholder in PATTERNS:
        if pattern.search(result):
            result = pattern.sub(placeholder, result)
            redactions.append(
                {
                    "field": "query",
                    "reason": reason,
                    "method": "mask",
                }
            )
    return result, redactions
