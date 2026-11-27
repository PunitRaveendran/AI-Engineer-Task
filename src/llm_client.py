"""OpenAI-compatible LLM configuration and JSON completion client with offline fallback."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Literal, Optional

from dotenv import load_dotenv
from pydantic import BaseModel

try:
    import openai
except ImportError:  # pragma: no cover - openai is in requirements.txt
    openai = None  # type: ignore[assignment]

_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*\r?\n?(.*?)\r?\n?\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)
_VALID_PROVIDERS = {"auto", "openai", "offline"}


class LLMConfig(BaseModel):
    """Runtime configuration for OpenAI-compatible LLM calls."""

    provider: Literal["auto", "openai", "offline"] = "auto"
    api_key: Optional[str] = None
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    timeout_seconds: float = 30.0
    max_retries: int = 1

    @classmethod
    def from_env(cls, env_path: str | Path | None = None) -> "LLMConfig":
        """Load .env (non-overriding) and build config from environment variables."""
        if env_path is not None:
            load_dotenv(dotenv_path=Path(env_path), override=False)
        else:
            repo_env = Path(__file__).resolve().parent.parent / ".env"
            if repo_env.exists():
                load_dotenv(dotenv_path=repo_env, override=False)
            else:
                load_dotenv(override=False)

        raw_provider = (os.getenv("LLM_PROVIDER") or "auto").strip().lower()
        provider: Literal["auto", "openai", "offline"] = (
            raw_provider if raw_provider in _VALID_PROVIDERS else "auto"  # type: ignore[assignment]
        )

        llm_key = (os.getenv("LLM_API_KEY") or "").strip()
        openai_key = (os.getenv("OPENAI_API_KEY") or "").strip()
        api_key = llm_key or openai_key or None

        base_url = (os.getenv("LLM_BASE_URL") or "").strip() or "https://api.openai.com/v1"
        model = (os.getenv("LLM_MODEL") or "").strip() or "gpt-4o-mini"

        return cls(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model=model,
        )


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    match = _CODE_FENCE_RE.match(text)
    if match:
        return match.group(1).strip()
    return text


def _parse_json_object(raw_text: str) -> Optional[dict[str, Any]]:
    cleaned = _strip_json_fences(raw_text)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _sanitize_error(exc: Exception, api_key: Optional[str]) -> str:
    msg = f"{type(exc).__name__}: {exc}"
    if api_key:
        msg = msg.replace(api_key, "[REDACTED]")
    return msg


def _is_response_format_bad_request(exc: Exception) -> bool:
    is_bad_req = (
        openai is not None
        and hasattr(openai, "BadRequestError")
        and isinstance(exc, openai.BadRequestError)
    ) or type(exc).__name__ == "BadRequestError"
    if not is_bad_req:
        return False
    lower_msg = str(exc).lower()
    return "response_format" in lower_msg or "json_object" in lower_msg


class LLMClient:
    """Wrapper around OpenAI-compatible chat completions with safe offline fallback."""

    def __init__(
        self,
        config: Optional[LLMConfig] = None,
        client: Optional[Any] = None,
    ) -> None:
        self._config = config if config is not None else LLMConfig.from_env()
        self._injected_client = client
        self._client: Optional[Any] = client
        self._last_error: Optional[str] = None

    @property
    def config(self) -> LLMConfig:
        return self._config

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    def get_active_mode(self) -> Literal["llm", "offline"]:
        """Return 'llm' when OpenAI provider is selected or auto has key/client."""
        if self._config.provider == "offline":
            return "offline"
        if self._config.provider == "openai":
            return "llm"
        has_key = bool(self._config.api_key and self._config.api_key.strip())
        if has_key or self._injected_client is not None:
            return "llm"
        return "offline"

    def _ensure_client(self) -> Optional[Any]:
        if self._client is not None:
            return self._client
        if openai is None:
            self._last_error = "ImportError: openai package is not installed"
            return None
        try:
            self._client = openai.OpenAI(
                api_key=self._config.api_key or "",
                base_url=self._config.base_url,
                timeout=self._config.timeout_seconds,
                max_retries=self._config.max_retries,
            )
            return self._client
        except Exception as exc:  # pragma: no cover - defensive
            self._last_error = _sanitize_error(exc, self._config.api_key)
            return None

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 1600,
    ) -> Optional[dict[str, Any]]:
        """Call chat completions expecting a JSON object, returning None on offline/error."""
        self._last_error = None
        if self.get_active_mode() == "offline":
            return None

        client = self._ensure_client()
        if client is None:
            return None

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        try:
            response = client.chat.completions.create(
                model=self._config.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            if _is_response_format_bad_request(exc):
                try:
                    response = client.chat.completions.create(
                        model=self._config.model,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                except Exception as retry_exc:
                    self._last_error = _sanitize_error(retry_exc, self._config.api_key)
                    return None
            else:
                self._last_error = _sanitize_error(exc, self._config.api_key)
                return None

        try:
            choices = getattr(response, "choices", None) or []
            if not choices:
                self._last_error = "ValueError: LLM returned empty choices"
                return None
            content = getattr(choices[0].message, "content", None)
            if not isinstance(content, str) or not content.strip():
                self._last_error = "ValueError: LLM returned empty message content"
                return None
            parsed = _parse_json_object(content)
            if parsed is None:
                self._last_error = "ValueError: LLM response was not valid JSON object"
                return None
            return parsed
        except Exception as exc:
            self._last_error = _sanitize_error(exc, self._config.api_key)
            return None


def get_active_mode(config: Optional[LLMConfig] = None) -> Literal["llm", "offline"]:
    """Module-level helper reporting active reasoning mode ('llm' or 'offline')."""
    cfg = config if config is not None else LLMConfig.from_env()
    return LLMClient(config=cfg).get_active_mode()
