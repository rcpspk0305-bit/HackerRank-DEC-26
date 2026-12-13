"""OpenRouter (:free) and Gemini Free Tier model pools with automatic quota failover."""

from __future__ import annotations

import base64
import json
import re
import time
from typing import Any

import httpx
from google.genai import types

from retry_utils import (
    DEFAULT_BASE_DELAY,
    MAX_HTTP_RETRIES,
    MODEL_COOLDOWN,
    is_non_retryable_quota_error,
    post_with_retries,
)


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    m = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```\s*$", text, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else text

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"

# Verified live OpenRouter :free tool-capable & multimodal models
OPENROUTER_FREE_PRIMARY_MODELS = [
    "meta/muse-ember-1.1:free",
    "nvidia/nemotron-3.5-super-vl:free",
    "nvidia/nemotron-3.5-lightning:free",
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
    "openrouter/free",
]

OPENROUTER_FREE_ESCALATION_MODELS = [
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "meta/muse-ember-1.1:free",
    "nvidia/nemotron-3.5-super-vl:free",
    "google/gemma-4-31b-it:free",
    "openrouter/free",
]

OPENROUTER_FREE_MEDIA_MODELS = [
    "meta/muse-ember-1.1:free",
    "nvidia/nemotron-3.5-super-vl:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
]

# Verified live AI Studio Free Tier models
GEMINI_FREE_PRIMARY_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
    "gemini-3-flash-preview",
    "gemini-3.6-flash",
    "gemini-4-hydrogen",
    "gemma-4-26b-a4b-it",
]

GEMINI_FREE_ESCALATION_MODELS = [
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3-flash-preview",
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
]

GEMINI_FREE_MEDIA_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3-flash-preview",
    "gemini-4-hydrogen",
    "gemma-4-26b-a4b-it",
]


def gemini_supports_thinking(model: str) -> bool:
    """Gemma models reject ThinkingConfig with HTTP 400; Gemini 3.x / 4.x models support it."""
    return not model.startswith("gemma-")


def declarations_to_openai_tools(decls: list[types.FunctionDeclaration]) -> list[dict[str, Any]]:
    """Convert google-genai FunctionDeclarations into OpenAI / OpenRouter tool definitions."""
    out: list[dict[str, Any]] = []
    for d in decls:
        out.append(
            {
                "type": "function",
                "function": {
                    "name": d.name,
                    "description": d.description or "",
                    "parameters": d.parameters_json_schema or {"type": "object", "properties": {}, "required": []},
                },
            }
        )
    return out


async def openrouter_chat_completion(
    http_client: httpx.AsyncClient,
    api_key: str,
    messages: list[dict[str, Any]],
    candidate_models: list[str],
    *,
    tools: list[dict[str, Any]] | None = None,
    reasoning_effort: str | None = None,
    json_mode: bool = False,
    max_retries: int = MAX_HTTP_RETRIES,
    base_delay: float = DEFAULT_BASE_DELAY,
) -> tuple[dict[str, Any], str, int, int, int, int, float]:
    """Call OpenRouter chat/completions across candidate :free models with backoff and cooldown failover.

    Returns: (assistant_message_dict, served_model, in_tok, cached_tok, out_tok, reasoning_tok, latency_ms)
    """
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://hackerrank.com/orchestrate",
        "X-Title": "HackerRank Orchestrate Marketing Agent",
    }
    candidates = MODEL_COOLDOWN.filter_available(candidate_models)
    if not candidates:
        candidates = list(candidate_models)

    last_err = "No OpenRouter models available"

    for cand in candidates:
        payload: dict[str, Any] = {
            "model": cand,
            "messages": messages,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if reasoning_effort in ("low", "medium", "high"):
            payload["reasoning"] = {"effort": reasoning_effort}
        if json_mode and not tools:
            payload["response_format"] = {"type": "json_object"}

        t0 = time.perf_counter()
        resp = await post_with_retries(
            http_client,
            OPENROUTER_CHAT_URL,
            headers=headers,
            json_payload=payload,
            max_retries=max_retries,
            base_delay=base_delay,
        )
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        body_text = resp.text
        data: dict[str, Any] = {}
        if resp.status_code == 200:
            try:
                data = resp.json()
            except Exception as exc:
                last_err = f"Invalid OpenRouter JSON ({cand}): {exc}"
                MODEL_COOLDOWN.mark_cooldown(cand, 60.0)
                continue

        err_obj = data.get("error") if isinstance(data, dict) else None
        if resp.status_code != 200 or err_obj or not data.get("choices"):
            err_msg = json.dumps(err_obj) if err_obj else f"HTTP {resp.status_code}: {body_text[:240]}"
            last_err = f"{cand} -> {err_msg}"
            if "free-models-per-day" in err_msg.lower():
                for m in candidate_models:
                    if m.endswith(":free") or m == "openrouter/free":
                        MODEL_COOLDOWN.mark_exhausted(m)
                break
            if is_non_retryable_quota_error(err_msg, status_code=resp.status_code) or resp.status_code in (400, 404):
                MODEL_COOLDOWN.mark_exhausted(cand)
            else:
                MODEL_COOLDOWN.mark_cooldown(cand, 90.0)
            continue

        choice0 = data["choices"][0]
        msg = choice0.get("message") or {}
        served_model = str(data.get("model") or cand)
        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens") or 0)
        prompt_details = usage.get("prompt_tokens_details") or {}
        cached_tok = int(prompt_details.get("cached_tokens") or 0)
        out_tok = int(usage.get("completion_tokens") or 0)
        comp_details = usage.get("completion_tokens_details") or {}
        think_tok = int(comp_details.get("reasoning_tokens") or 0)
        if think_tok > 0 and out_tok >= think_tok:
            # OpenRouter completion_tokens includes reasoning_tokens; separate them cleanly for UsageTracker
            out_tok = out_tok - think_tok
        return msg, served_model, in_tok, cached_tok, out_tok, think_tok, lat_ms

    raise RuntimeError(f"OpenRouter free pool failed: {last_err}")


async def extract_media_via_openrouter(
    http_client: httpx.AsyncClient,
    api_key: str,
    media_bytes: bytes,
    mime_type: str,
    prompt_text: str,
) -> tuple[dict[str, Any], str, int, int, int, int, float]:
    """Extract structured JSON from image or mp4 video via OpenRouter multimodal :free models."""
    b64 = base64.b64encode(media_bytes).decode("ascii")
    data_uri = f"data:{mime_type};base64,{b64}"
    if mime_type.startswith("video/"):
        media_part: dict[str, Any] = {"type": "video_url", "video_url": {"url": data_uri}}
    else:
        media_part = {"type": "image_url", "image_url": {"url": data_uri}}

    messages = [
        {
            "role": "user",
            "content": [
                media_part,
                {"type": "text", "text": prompt_text},
            ],
        }
    ]
    msg, served_model, in_tok, cached_tok, out_tok, think_tok, lat_ms = await openrouter_chat_completion(
        http_client=http_client,
        api_key=api_key,
        messages=messages,
        candidate_models=OPENROUTER_FREE_MEDIA_MODELS,
        json_mode=False,
    )
    raw = _strip_json_fences(str(msg.get("content") or "{}"))
    parsed = json.loads(raw)
    return parsed, served_model, in_tok, cached_tok, out_tok, think_tok, lat_ms
