"""Ollama client with JSON-schema constrained decoding and one repair loop."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Callable


class LLMError(Exception):
    pass


def _extract_json(text: str) -> dict | None:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


class OllamaClient:
    def __init__(
        self,
        host: str,
        model: str,
        *,
        think: bool = False,
        temperature: float = 0.0,
        num_ctx: int = 16384,
        num_predict: int = 2048,
        timeout: int = 180,
    ):
        self.host = host.rstrip("/")
        self.model = model
        self.think = think
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.timeout = timeout

    # -- public ------------------------------------------------------------
    def json_call(
        self,
        *,
        system: str,
        user: str,
        schema: dict,
        validate: Callable[[dict], None] | None = None,
        retries: int = 2,
    ) -> dict:
        last_error = ""
        prompt = user
        for attempt in range(retries + 1):
            content = self._chat(system, prompt, schema)
            obj = _extract_json(content)
            if obj is None:
                last_error = "输出不是合法 JSON"
            elif validate is not None:
                try:
                    validate(obj)
                    return obj
                except Exception as exc:  # schema/field validation
                    last_error = str(exc)
            else:
                return obj

            if attempt < retries:
                prompt = (
                    f"{user}\n\n"
                    f"上一次输出未通过校验：{last_error}\n"
                    "请只输出符合给定 JSON Schema 的对象，不要 Markdown，不要解释。"
                )

        raise LLMError(f"模型连续 {retries + 1} 次未产出合法结果：{last_error}")

    def list_models(self) -> list[str]:
        url = f"{self.host}/api/tags"
        try:
            with urllib.request.urlopen(url, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, json.JSONDecodeError) as exc:
            raise LLMError(f"无法连接 Ollama {self.host}: {exc}") from exc
        return [item.get("name", "") for item in data.get("models", [])]

    # -- internals ---------------------------------------------------------
    def _chat(self, system: str, user: str, schema: dict) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "format": schema,
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict,
            },
        }
        if self.think or "qwen3" in self.model.lower():
            payload["think"] = self.think

        try:
            data = self._post(payload)
        except LLMError as exc:
            message = str(exc).lower()
            if "format" in message or "schema" in message or "grammar" in message:
                payload["format"] = "json"
                data = self._post(payload)
            else:
                raise

        message = data.get("message") or {}
        content = message.get("content") or ""
        if not content.strip():
            raise LLMError("Ollama 返回了空内容（可能是模型名不存在或显存不足）")
        return content

    def _post(self, payload: dict) -> dict:
        request = urllib.request.Request(
            f"{self.host}/api/chat",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise LLMError(f"Ollama HTTP {exc.code}: {body[:800]}") from exc
        except urllib.error.URLError as exc:
            raise LLMError(
                f"无法连接 Ollama {self.host}: {exc.reason}。"
                "请先运行 `ollama serve`，并确认模型已 pull。"
            ) from exc
