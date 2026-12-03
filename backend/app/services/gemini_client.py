"""Google AI Studio Gemini API free-tier LLMClient adapter (ADR-014)."""

from __future__ import annotations

import re
import time
from typing import Any

import httpx

from app.interfaces.llm import LLMRequest, LLMResponse, TokenUsage

_VALID_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_UNSUPPORTED_RESPONSE_JSON_SCHEMA_KEYS = frozenset({"minLength", "maxLength"})


def _gemini_response_json_schema(value: Any) -> Any:
    """Remove unsupported validation keywords while preserving schema structure.

    The application still validates the returned payload with Pydantic, so these
    constraints remain enforced locally after generation.
    """
    if isinstance(value, dict):
        return {
            key: _gemini_response_json_schema(item)
            for key, item in value.items()
            if key not in _UNSUPPORTED_RESPONSE_JSON_SCHEMA_KEYS
        }
    if isinstance(value, list):
        return [_gemini_response_json_schema(item) for item in value]
    return value


_REASON_TOKEN_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,63}$")


def _safe_error_reason(resp: httpx.Response) -> str:
    """Return provider status/reason codes only (e.g. INVALID_ARGUMENT/API_KEY_INVALID).

    Free-text messages and metadata are dropped so no request data or key material can
    leak into errors, traces or logs.
    """
    try:
        err = resp.json().get("error", {})
    except (ValueError, AttributeError):
        return ""
    if not isinstance(err, dict):
        return ""
    tokens: list[str] = []
    status = err.get("status")
    if isinstance(status, str) and _REASON_TOKEN_RE.match(status):
        tokens.append(status)
    for detail in err.get("details") or []:
        reason = detail.get("reason") if isinstance(detail, dict) else None
        if isinstance(reason, str) and _REASON_TOKEN_RE.match(reason) and reason not in tokens:
            tokens.append(reason)
    return "/".join(tokens[:3])


class DailyQuotaExhaustedError(RuntimeError):
    """Raised when daily free-tier quota is exhausted (maps to budget_stop)."""


class GeminiResponseError(RuntimeError):
    """Classified Gemini response/safety/empty error for Trace error_code recording."""

    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code


class GeminiFreeLLMClient:
    """HTTP adapter for Google AI Studio Gemini API with 429/5xx/network backoff."""

    def __init__(
        self,
        *,
        api_key: str,
        model_id: str,
        max_retries: int = 2,
        base_backoff_seconds: float = 0.5,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("DEVTRACE_LLM_API_KEY is required for gemini_free provider.")
        if not _VALID_MODEL_ID_RE.match(model_id):
            raise ValueError("Invalid Gemini model_id format.")
        self._api_key = api_key
        self._model_id = model_id
        self._max_retries = max_retries
        self._base_backoff = base_backoff_seconds
        self._transport = transport

    def generate(self, request: LLMRequest) -> LLMResponse:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self._model_id}:generateContent"
        )
        gen_config: dict[str, Any] = {"maxOutputTokens": request.max_tokens}
        if request.response_schema is not None:
            gen_config["responseMimeType"] = "application/json"
            # Pydantic emits JSON Schema with constructs such as $defs/$ref.
            # Gemini's responseSchema field accepts only its OpenAPI-like Schema
            # subset; responseJsonSchema is the field for standard JSON Schema.
            gen_config["responseJsonSchema"] = _gemini_response_json_schema(
                request.response_schema
            )

        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": request.system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": request.user_prompt}]}],
            "generationConfig": gen_config,
        }
        headers = {"x-goog-api-key": self._api_key, "Content-Type": "application/json"}

        with httpx.Client(timeout=30.0, transport=self._transport) as client:
            for attempt in range(self._max_retries + 1):
                try:
                    resp = client.post(url, json=payload, headers=headers)
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    if attempt < self._max_retries:
                        time.sleep(self._base_backoff * (2**attempt))
                        continue
                    raise GeminiResponseError(
                        "GEMINI_NETWORK_ERROR", f"Network/timeout error: {type(exc).__name__}"
                    ) from exc

                if resp.status_code == 200:
                    return self._parse_success(resp.json())

                if resp.status_code == 429:
                    body_lower = resp.text.lower()
                    if "daily" in body_lower or "per_day" in body_lower:
                        raise DailyQuotaExhaustedError("Daily free-tier quota exhausted.")
                    if attempt < self._max_retries:
                        time.sleep(self._base_backoff * (2**attempt))
                        continue
                    raise DailyQuotaExhaustedError("Rate limit retries exhausted.")

                if 500 <= resp.status_code < 600:
                    if attempt < self._max_retries:
                        time.sleep(self._base_backoff * (2**attempt))
                        continue
                    raise GeminiResponseError(
                        f"GEMINI_HTTP_{resp.status_code}", "Gemini server error."
                    )

                reason = _safe_error_reason(resp)
                raise GeminiResponseError(
                    f"GEMINI_HTTP_{resp.status_code}",
                    f"Gemini API request failed (HTTP {resp.status_code}"
                    + (f", {reason})." if reason else ")."),
                )

        raise DailyQuotaExhaustedError("Rate limit retries exhausted.")

    def _parse_success(self, data: dict[str, Any]) -> LLMResponse:
        feedback = data.get("promptFeedback", {})
        if isinstance(feedback, dict) and feedback.get("blockReason"):
            raise GeminiResponseError(
                f"GEMINI_BLOCKED_{feedback['blockReason']}",
                "Prompt blocked by provider safety policy.",
            )

        candidates = data.get("candidates", [])
        if not candidates:
            raise GeminiResponseError("GEMINI_NO_CANDIDATES", "No candidates returned.")

        first = candidates[0]
        finish_reason = first.get("finishReason")
        if finish_reason and finish_reason != "STOP":
            raise GeminiResponseError(
                f"GEMINI_FINISH_{finish_reason}",
                f"Generation stopped with finishReason={finish_reason}.",
            )

        parts = first.get("content", {}).get("parts", [])
        text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict)).strip()
        if not text:
            raise GeminiResponseError("GEMINI_EMPTY_RESPONSE", "Empty text returned.")

        meta = data.get("usageMetadata", {})
        thoughts = int(meta.get("thoughtsTokenCount", 0))
        out_tokens = int(meta.get("candidatesTokenCount", 0)) + thoughts
        return LLMResponse(
            model_version=self._model_id,
            content=text,
            usage=TokenUsage(
                input_tokens=int(meta.get("promptTokenCount", 0)),
                output_tokens=out_tokens,
                thoughts_tokens=thoughts,
            ),
        )
