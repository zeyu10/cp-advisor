"""Hosted Google Gemini LLM client (google-genai SDK).

The API key is read from the GEMINI_API_KEY environment variable only; it is
never logged or stored.  When no key is configured (or a call fails) callers
gracefully fall back to deterministic offline behaviour.
"""
from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

from backend.app.config import get_settings

logger = logging.getLogger(__name__)


class LLMUnavailable(RuntimeError):
    """Raised when no Gemini API key is configured."""


class LLMError(RuntimeError):
    """Raised when a Gemini API call fails."""


class GeminiClient:
    def __init__(self, api_key: str, model: str, temperature: float = 0.15,
                 fallback_models: list[str] | None = None) -> None:
        from google import genai  # imported lazily so offline mode works without network
        from google.genai import types

        self._genai = genai
        # Disable the SDK's own long retry loop (it can wait tens of seconds on HTTP 503);
        # GeminiClient.generate applies its own short retry and model fallback instead.
        try:
            http_options = types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1))
            self.client = genai.Client(api_key=api_key, http_options=http_options)
        except Exception:
            self.client = genai.Client(api_key=api_key)
        self.model = model
        self.fallback_models = [m for m in (fallback_models or []) if m and m != model]
        self.temperature = temperature
        self.mode = "gemini"

    def generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        temperature: float | None = None,
        json_mode: bool = False,
        max_output_tokens: int | None = None,
    ) -> str:
        from google.genai import types

        cfg_kwargs: dict[str, Any] = {
            "temperature": self.temperature if temperature is None else temperature,
        }
        if system_instruction:
            cfg_kwargs["system_instruction"] = system_instruction
        if json_mode:
            cfg_kwargs["response_mime_type"] = "application/json"
        if max_output_tokens:
            cfg_kwargs["max_output_tokens"] = max_output_tokens
        last_error: Exception | None = None
        models = [self.model] + self.fallback_models
        for model_name in models:
            for attempt in range(2):
                try:
                    response = self.client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=types.GenerateContentConfig(**cfg_kwargs),
                    )
                    text = getattr(response, "text", None)
                    if not text:
                        raise LLMError("Gemini returned an empty response")
                    if model_name != self.model:
                        logger.info("Gemini fallback model '%s' answered after '%s' was unavailable", model_name, self.model)
                    return text.strip()
                except LLMError:
                    raise
                except Exception as exc:  # network / quota / temporary 503 demand spikes / safety errors
                    last_error = exc
                    logger.warning("Gemini call failed (model=%s, attempt %d/2): %s", model_name, attempt + 1, str(exc)[:240])
                    if attempt == 0:
                        time.sleep(1.0)
            # try the next fallback model (if any)
        raise LLMError(str(last_error)) from last_error

    def generate_json(self, prompt: str, *, system_instruction: str | None = None,
                      temperature: float | None = None) -> dict[str, Any]:
        text = self.generate(prompt, system_instruction=system_instruction,
                             temperature=temperature, json_mode=True)
        return parse_json_block(text)


def parse_json_block(text: str) -> dict[str, Any]:
    """Parse a JSON object from an LLM response (tolerates markdown fences)."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.S)
        if not match:
            raise LLMError("LLM response did not contain a JSON object")
        data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise LLMError("LLM JSON response is not an object")
    return data


def get_llm() -> GeminiClient | None:
    settings = get_settings()
    if not settings.gemini_api_key:
        return None
    try:
        fallbacks = [m.strip() for m in settings.gemini_fallback_models.split(",") if m.strip()]
        return GeminiClient(settings.gemini_api_key, settings.gemini_model, settings.llm_temperature, fallbacks)
    except Exception as exc:
        logger.warning("Could not initialise Gemini client: %s", exc)
        return None


def llm_mode_label(llm: GeminiClient | None) -> str:
    return "gemini" if llm is not None else "offline_rules"
