"""Budget, privacy and approval gates."""

from __future__ import annotations

from dataclasses import dataclass

from .redact import redact_text


class PolicyError(Exception):
    pass


@dataclass
class Budget:
    max_calls: int
    max_cost_usd: float
    calls: int = 0
    cost_usd: float = 0.0

    @property
    def remaining_calls(self) -> int:
        return max(0, self.max_calls - self.calls)

    @property
    def remaining_cost(self) -> float:
        return max(0.0, self.max_cost_usd - self.cost_usd)

    def spend(self, calls: int = 1, cost_usd: float = 0.0) -> None:
        if calls > self.remaining_calls:
            raise PolicyError(
                f"云端调用预算不足：还需要 {calls} 次，剩余 {self.remaining_calls} 次"
            )
        if cost_usd > self.remaining_cost + 1e-9:
            raise PolicyError(
                f"云端成本预算不足：还需要 ${cost_usd:.4f}，剩余 ${self.remaining_cost:.4f}"
            )
        self.calls += calls
        self.cost_usd += cost_usd


class PolicyEngine:
    def __init__(self, intent: dict, provider_kind: str):
        constraints = intent["constraints"]
        budget = constraints["budget"]
        self.intent = intent
        self.provider_kind = provider_kind
        self.budget = Budget(
            max_calls=int(budget["max_cloud_calls"]),
            max_cost_usd=float(budget["max_cost_usd"]),
        )
        self.redactions: list[dict] = []
        self._privacy = constraints["privacy"]

    def preflight(self) -> None:
        if self.provider_kind == "cloud" and self._privacy["local_only"]:
            raise PolicyError(
                "意图要求 local_only，但当前 provider 需要联网。"
                "请改用 `--provider mock`，或移除 --local-only。"
            )
        if self.provider_kind == "cloud" and self.budget.max_calls < 1:
            raise PolicyError("云端预算为 0，但当前任务需要检索公开来源")

    def sanitize(self, text: str) -> str:
        if self.provider_kind != "cloud" or not self._privacy["redact_before_cloud"]:
            return text
        redacted, items = redact_text(text)
        self.redactions.extend(items)
        return redacted

    @property
    def redactions_applied(self) -> bool:
        return bool(self.redactions)
