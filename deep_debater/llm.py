"""Unified Local + Cloud Frontier LLM client with TRUE Constrained/Structured Decoding.

Enforces grammar/JSON-schema constrained generation wherever the backend supports it:
- OpenAI, llama-server (GBNF grammar), vLLM (XGrammar/Outlines), Ollama, LM Studio:
  sends `response_format={"type": "json_schema", "json_schema": {"name": ..., "strict": True, "schema": ...}}`
  on BOTH local and cloud endpoints, caching per-endpoint capability if a server lacks schema support.
- Anthropic Claude: uses forced `tool_use` (`tool_choice={"type": "tool", "name": ...}`)
  for guaranteed schema-constrained JSON output.
- Fallback: `<think>...</think>` stripping, balanced JSON extraction, Pydantic validation,
  and targeted schema-repair retry.
"""

from __future__ import annotations

import copy
import json
import os
import re
import threading
import urllib.error
import urllib.request
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from deep_debater.config import DebateConfig

T = TypeVar("T", bound=BaseModel)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)

# Cache which (base_url, model) endpoints accept strict json_schema vs json_object vs prompt-only
_SCHEMA_CAPABILITY_CACHE: dict[tuple[str, str], str] = {}
# Serialize requests to single-threaded mlx_lm.server so concurrent workers never crash Metal generation
_LOCAL_MLX_LOCK = threading.Lock()


def strip_thinking(text: str) -> str:
    """Remove `<think>...</think>` reasoning blocks emitted by Qwen3/R1 models."""
    if not text:
        return ""
    cleaned = _THINK_RE.sub("", text)
    if "<think>" in cleaned and "</think>" not in cleaned:
        cleaned = cleaned.split("<think>", 1)[0]
    return cleaned.strip()


def _make_strict_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Normalize a Pydantic JSON schema for strict constrained decoding (OpenAI / llama.cpp / vLLM).

    Recursively sets `additionalProperties: false` and ensures all properties are listed
    in `required` on object definitions so strict grammar compilers accept the schema.
    """
    out = copy.deepcopy(schema)

    def _visit(node: Any):
        if isinstance(node, list):
            for x in node:
                _visit(x)
            return
        if not isinstance(node, dict):
            return
        if node.get("type") == "object" and "properties" in node:
            node.setdefault("additionalProperties", False)
            node["required"] = list(node["properties"].keys())
        for k in ("properties", "$defs", "definitions"):
            if isinstance(node.get(k), dict):
                for v in node[k].values():
                    _visit(v)
        for k in ("items", "anyOf", "oneOf", "allOf"):
            if k in node:
                _visit(node[k])

    _visit(out)
    return out


def extract_json_object(text: str) -> str:
    """Extract the first valid JSON object or array from model text."""
    cleaned = strip_thinking(text)
    if not cleaned:
        raise ValueError("Empty LLM response")

    try:
        json.loads(cleaned)
        return cleaned
    except json.JSONDecodeError:
        pass

    for m in _CODE_FENCE_RE.finditer(cleaned):
        candidate = m.group(1).strip()
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            continue

    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = cleaned.find(open_ch)
        if start == -1:
            continue
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(cleaned)):
            ch = cleaned[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    candidate = cleaned[start : i + 1]
                    try:
                        json.loads(candidate)
                        return candidate
                    except json.JSONDecodeError:
                        break

    raise ValueError(f"Could not extract valid JSON from response: {cleaned[:300]!r}")


class LLMClient:
    """Multi-provider LLM client with grammar/schema constrained generation."""

    def __init__(self, config: DebateConfig, role: str = "default"):
        self.config = config
        self.role = role
        self.settings = config.for_role(role)
        self._openai_client = None

    @property
    def provider(self) -> str:
        return self.settings["provider"]

    @property
    def model(self) -> str:
        return self.settings["model"]

    def _cap_key(self) -> tuple[str, str]:
        return (self.settings["base_url"], self.model)

    def _get_openai_client(self):
        if self._openai_client is None:
            from openai import OpenAI

            kwargs: dict[str, Any] = {
                "api_key": self.settings["api_key"],
                "timeout": self.settings["timeout"],
            }
            if self.settings["base_url"]:
                kwargs["base_url"] = self.settings["base_url"]
            self._openai_client = OpenAI(**kwargs)
        return self._openai_client

    def _is_anthropic(self) -> bool:
        return self.provider == "anthropic" or (
            self.model.startswith("claude-") and "openrouter" not in self.settings["base_url"]
        )

    def _is_local_endpoint(self) -> bool:
        bu = self.settings["base_url"]
        return self.provider in ("local-mlx", "local-llama", "ollama") or any(
            h in bu for h in ("127.0.0.1", "localhost", "0.0.0.0")
        )

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
        response_schema: dict | None = None,
        schema_name: str = "StructuredOutput",
    ) -> str:
        """Run a chat completion and return clean text (thinking stripped)."""
        temp = self.settings["temperature"] if temperature is None else temperature
        mtok = self.settings["max_tokens"] if max_tokens is None else max_tokens

        if self._is_anthropic():
            return self._complete_anthropic(
                messages,
                temperature=temp,
                max_tokens=mtok,
                response_schema=response_schema,
                schema_name=schema_name,
            )

        return self._complete_openai_compat(
            messages,
            temperature=temp,
            max_tokens=mtok,
            json_mode=json_mode,
            response_schema=response_schema,
            schema_name=schema_name,
        )

    def _complete_openai_compat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
        response_schema: dict | None,
        schema_name: str,
    ) -> str:
        client = self._get_openai_client()
        cap_key = self._cap_key()
        cap = _SCHEMA_CAPABILITY_CACHE.get(cap_key, "json_schema")
        use_constrained = self.settings.get("use_constrained_decoding", True)

        def _build_kwargs(mode: str) -> dict[str, Any]:
            kw: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "max_tokens": max_tokens,
            }
            if not re.match(r"^o[134]", self.model):
                kw["temperature"] = temperature
                kw["top_p"] = self.settings["top_p"]

            extra_body: dict[str, Any] = {}
            if self._is_local_endpoint() or self.provider == "openrouter":
                if self.settings.get("min_p") is not None:
                    extra_body["min_p"] = self.settings["min_p"]
                if self.settings.get("top_nsigma") is not None:
                    extra_body["top_nsigma"] = self.settings["top_nsigma"]
                if self.settings.get("xtc_probability") is not None:
                    extra_body["xtc_probability"] = self.settings["xtc_probability"]
                if self.settings.get("xtc_threshold") is not None:
                    extra_body["xtc_threshold"] = self.settings["xtc_threshold"]
                if self.settings.get("dry_multiplier") is not None:
                    extra_body["dry_multiplier"] = self.settings["dry_multiplier"]
                    if self.settings.get("dry_base") is not None:
                        extra_body["dry_base"] = self.settings["dry_base"]
                    if self.settings.get("dry_allowed_length") is not None:
                        extra_body["dry_allowed_length"] = self.settings["dry_allowed_length"]
            if self.settings["disable_thinking"] and self._is_local_endpoint():
                extra_body["chat_template_kwargs"] = {"enable_thinking": False}
            if extra_body and mode != "prompt_only_minimal":
                kw["extra_body"] = extra_body

            if use_constrained and response_schema is not None:
                if mode == "json_schema":
                    kw["response_format"] = {
                        "type": "json_schema",
                        "json_schema": {
                            "name": schema_name,
                            "strict": True,
                            "schema": _make_strict_json_schema(response_schema),
                        },
                    }
                elif mode == "json_schema_relaxed":
                    kw["response_format"] = {
                        "type": "json_schema",
                        "json_schema": {
                            "name": schema_name,
                            "strict": False,
                            "schema": response_schema,
                        },
                    }
                elif mode == "json_object":
                    kw["response_format"] = {"type": "json_object"}
            elif use_constrained and json_mode and mode != "prompt_only":
                kw["response_format"] = {"type": "json_object"}
            return kw

        # Walk down constrained-decoding levels ONLY if the server explicitly rejects a stricter mode
        modes_to_try = [cap]
        for nxt in ("json_schema_relaxed", "json_object", "prompt_only", "prompt_only_minimal"):
            if nxt not in modes_to_try:
                modes_to_try.append(nxt)

        last_exc: Exception | None = None
        for mode in modes_to_try:
            kw = _build_kwargs(mode)
            try:
                if self.provider == "local-mlx":
                    with _LOCAL_MLX_LOCK:
                        resp = client.chat.completions.create(**kw)
                else:
                    resp = client.chat.completions.create(**kw)
                if mode != cap:
                    _SCHEMA_CAPABILITY_CACHE[cap_key] = mode
                return strip_thinking(resp.choices[0].message.content or "")
            except Exception as e:
                last_exc = e
                err_l = str(e).lower()
                if "max_completion_tokens" in err_l:
                    kw.pop("max_tokens", None)
                    kw["max_completion_tokens"] = max_tokens
                    kw.pop("temperature", None)
                    kw.pop("top_p", None)
                    resp = client.chat.completions.create(**kw)
                    return strip_thinking(resp.choices[0].message.content or "")
                if any(
                    tok in err_l
                    for tok in (
                        "response_format", "json_schema", "schema", "strict",
                        "extra_body", "chat_template_kwargs", "min_p", "top_nsigma",
                        "xtc_", "dry_", "unsupported", "unknown", "extra inputs",
                    )
                ):
                    continue
                raise

        assert last_exc is not None
        raise last_exc

    def _complete_anthropic(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        response_schema: dict | None = None,
        schema_name: str = "StructuredOutput",
    ) -> str:
        api_key = self.settings["api_key"] or os.environ.get("ANTHROPIC_API_KEY", "")
        base = (
            self.settings["base_url"]
            or os.environ.get("ANTHROPIC_BASE_URL")
            or "https://api.anthropic.com"
        ).rstrip("/")
        url = f"{base}/v1/messages"

        system_parts = [m["content"] for m in messages if m["role"] == "system"]
        chat_msgs = [
            {"role": m["role"], "content": m["content"]}
            for m in messages
            if m["role"] in ("user", "assistant")
        ]
        if not chat_msgs:
            chat_msgs = [{"role": "user", "content": "Begin."}]

        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": min(max(temperature, 0.0), 1.0),
            "messages": chat_msgs,
        }
        if system_parts:
            body["system"] = "\n\n".join(system_parts)

        # Forced tool_use = guaranteed schema-constrained structured output on Claude!
        if response_schema is not None and self.settings.get("use_constrained_decoding", True):
            tool_name = re.sub(r"[^a-zA-Z0-9_-]", "_", schema_name)[:60] or "emit_result"
            body["tools"] = [
                {
                    "name": tool_name,
                    "description": f"Emit the validated {schema_name} JSON payload.",
                    "input_schema": response_schema,
                }
            ]
            body["tool_choice"] = {"type": "tool", "name": tool_name}

        headers = {
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        }
        auth_token = os.environ.get("ANTHROPIC_AUTH_TOKEN", "")
        if auth_token and not api_key:
            headers.pop("x-api-key", None)
            headers["Authorization"] = f"Bearer {auth_token}"

        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.settings["timeout"]) as r:
                data = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="ignore")[:500]
            raise RuntimeError(f"Anthropic API error {e.code}: {detail}") from e

        for blk in data.get("content", []):
            if blk.get("type") == "tool_use" and isinstance(blk.get("input"), dict):
                return json.dumps(blk["input"], ensure_ascii=False)

        texts = [blk.get("text", "") for blk in data.get("content", []) if blk.get("type") == "text"]
        return strip_thinking("\n".join(texts))

    def complete_structured(
        self,
        messages: list[dict[str, str]],
        response_model: type[T],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        repair_attempts: int = 2,
    ) -> dict[str, Any]:
        """Request a Pydantic-validated JSON dict using constrained decoding + repair."""
        schema = response_model.model_json_schema()
        schema_str = json.dumps(schema, indent=2)

        augmented = list(messages)
        schema_instruction = (
            "\n\nRespond ONLY with a valid JSON INSTANCE object (NOT the JSON Schema itself, "
            "and NEVER wrap your answer inside a 'properties' key; no markdown fences) "
            "matching this schema:\n"
            f"{schema_str}"
        )
        if augmented and augmented[-1]["role"] == "user":
            augmented[-1] = {
                "role": "user",
                "content": augmented[-1]["content"] + schema_instruction,
            }
        else:
            augmented.append({"role": "user", "content": schema_instruction.strip()})

        last_err: Exception | None = None
        last_raw = ""
        convo = list(augmented)

        for attempt in range(repair_attempts + 1):
            raw = self.complete(
                convo,
                temperature=0.25 if attempt > 0 else temperature,
                max_tokens=max_tokens,
                json_mode=True,
                response_schema=schema,
                schema_name=response_model.__name__,
            )
            last_raw = raw
            try:
                json_str = extract_json_object(raw)
                parsed = json.loads(json_str)
                # Guard against smaller local models echoing JSON Schema {"properties": {...}} wrapper
                if (
                    isinstance(parsed, dict)
                    and "properties" in parsed
                    and isinstance(parsed["properties"], dict)
                    and "properties" not in response_model.model_fields
                ):
                    parsed = parsed["properties"]
                validated = response_model.model_validate(parsed)
                return validated.model_dump()
            except (ValueError, json.JSONDecodeError, ValidationError) as e:
                last_err = e
                convo = list(augmented) + [
                    {"role": "assistant", "content": raw[:2000]},
                    {
                        "role": "user",
                        "content": (
                            f"Your JSON failed validation with error:\n{e}\n\n"
                            "Fix the JSON and return ONLY the corrected JSON object matching the schema."
                        ),
                    },
                ]

        raise RuntimeError(
            f"Structured output failed for {response_model.__name__} after "
            f"{repair_attempts + 1} attempts: {last_err}\nLast raw output: {last_raw[:400]}"
        )
