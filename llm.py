"""
Provider-agnostic LLM layer.

Design notes:
  - One swappable provider seam. Heavy-industry customers often cannot let data
    leave their network, so the provider must be a one-line change (incl. a
    local/self-hosted model). Nothing above this file knows which vendor we use.
  - Structured output is enforced by the *provider's* JSON-schema mode when
    available, then validated again by pydantic on our side, then repaired with
    a feedback retry. Never trust a single layer.
  - Every call is metered (calls / tokens / latency) and capped. An agent loop
    without a budget cap is a production incident waiting to happen.

Env:
  LLM_PROVIDER = cohere | groq | gemini | openai | mock     (default: cohere)
  <PROVIDER>_API_KEY
  LLM_MODEL      optional override of the per-provider default
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Type, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

T = TypeVar("T", bound=BaseModel)


# --------------------------------------------------------------------------
# Budget / metering  -- the cost and latency guardrail
# --------------------------------------------------------------------------
@dataclass
class Budget:
    max_calls: int = 60
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    log: list[dict] = field(default_factory=list)

    def check(self) -> None:
        if self.calls >= self.max_calls:
            raise RuntimeError(
                f"LLM budget exceeded ({self.calls}/{self.max_calls} calls). "
                "Halting instead of burning money."
            )

    def record(self, model: str, dt: float, tin: int, tout: int, tag: str) -> None:
        self.calls += 1
        self.seconds += dt
        self.input_tokens += tin
        self.output_tokens += tout
        self.log.append(
            {"n": self.calls, "tag": tag, "model": model, "s": round(dt, 2),
             "in": tin, "out": tout}
        )

    def summary(self) -> str:
        return (f"{self.calls} calls | {self.input_tokens} in / "
                f"{self.output_tokens} out tokens | {self.seconds:.1f}s")


BUDGET = Budget()


# --------------------------------------------------------------------------
# Provider config
# --------------------------------------------------------------------------
PROVIDER = os.getenv("LLM_PROVIDER", "cohere").lower().strip()

DEFAULT_MODELS = {
    "cohere": "command-a-03-2025",
    # Not every Groq model supports json_schema decoding -- llama-3.3-70b does
    # not, gpt-oss does. We default to one that does and degrade automatically
    # for one that does not (see _NO_JSON_SCHEMA below).
    "groq": "openai/gpt-oss-120b",
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o-mini",
    "mock": "mock-1",
}

# Models that rejected json_schema decoding. Learned at runtime, once per model,
# so we downgrade to plain json_object instead of failing the whole run.
_NO_JSON_SCHEMA: set[str] = set()
MODEL = os.getenv("LLM_MODEL") or DEFAULT_MODELS.get(PROVIDER, "")

_client = None


KEY_ENV = {"cohere": "COHERE_API_KEY", "groq": "GROQ_API_KEY",
           "gemini": "GEMINI_API_KEY", "openai": "OPENAI_API_KEY"}


class ConfigError(RuntimeError):
    """Misconfiguration, not a model failure. Never retried, never swallowed by a
    per-record escalation -- a missing key is not something a human reviewer can
    fix by looking at the record."""


def _key(provider: str) -> str:
    env = KEY_ENV[provider]
    k = os.getenv(env)
    if not k:
        raise ConfigError(
            f"{env} is not set. Put it in .env, or run with "
            f"--provider mock to exercise the pipeline without any key."
        )
    return k


def _client_for(provider: str):
    """Lazy client construction so importing this module never fails without a key."""
    if provider == "cohere":
        import cohere
        return cohere.ClientV2(api_key=_key("cohere"),
                               log_warning_experimental_features=False)
    if provider == "groq":
        from groq import Groq
        return Groq(api_key=_key("groq"))
    if provider == "gemini":
        from google import genai
        return genai.Client(api_key=_key("gemini"))
    if provider == "openai":
        from openai import OpenAI
        return OpenAI(api_key=_key("openai"))
    if provider == "mock":
        return "mock"
    raise ConfigError(f"unknown provider: {provider!r}; "
                      f"expected one of {list(DEFAULT_MODELS)}")


def use(provider: str, model: str | None = None) -> None:
    """Hot-swap provider at runtime.  `use('groq')` when Cohere rate-limits you."""
    global PROVIDER, MODEL, _client
    PROVIDER = provider.lower().strip()
    MODEL = model or DEFAULT_MODELS.get(PROVIDER, "")
    _client = None
    print(f"[llm] provider -> {PROVIDER} ({MODEL})")


def _get_client():
    global _client
    if _client is None:
        _client = _client_for(PROVIDER)
    return _client


# --------------------------------------------------------------------------
# Core text call
# --------------------------------------------------------------------------
def llm(
    prompt: str,
    system: str | None = None,
    temperature: float = 0.0,
    json_schema: dict | None = None,
    tag: str = "llm",
) -> str:
    """Single completion. temperature defaults to 0: extraction must be reproducible."""
    BUDGET.check()
    t0 = time.time()
    c = _get_client()
    tin = tout = 0

    if PROVIDER == "mock":
        text = _mock_response(json_schema, prompt)

    elif PROVIDER in ("cohere", "groq", "openai"):
        msgs = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": prompt}]

        def _fmt(with_schema: bool) -> dict[str, Any]:
            if not json_schema:
                return {}
            if not with_schema:
                # Degraded mode: the schema still reaches the model through the
                # system prompt (call_json always inlines it); we only lose
                # grammar-level enforcement. Validation and the repair retry
                # still cover the rest.
                return {"response_format": {"type": "json_object"}}
            if PROVIDER == "cohere":
                return {"response_format": {"type": "json_object", "schema": json_schema}}
            return {"response_format": {
                "type": "json_schema",
                "json_schema": {"name": "out", "schema": json_schema, "strict": False}}}

        def _send(fmt: dict):
            if PROVIDER == "cohere":
                return c.chat(model=MODEL, messages=msgs, temperature=temperature, **fmt)
            return c.chat.completions.create(model=MODEL, messages=msgs,
                                             temperature=temperature, **fmt)

        want_schema = bool(json_schema) and MODEL not in _NO_JSON_SCHEMA
        try:
            r = _with_backoff(lambda: _send(_fmt(want_schema)))
        except Exception as e:
            # A schema the decoder will not accept is a permanent error. Retrying
            # it just burns rate limit, so record the capability and degrade once.
            if not (want_schema and _rejects_schema(e)):
                raise
            _NO_JSON_SCHEMA.add(MODEL)
            print(f"[llm] {MODEL} rejected schema decoding ({_short_err(e, 90)}); "
                  f"degrading to json_object + schema in the prompt")
            r = _with_backoff(lambda: _send(_fmt(False)))

        if PROVIDER == "cohere":
            text = r.message.content[0].text
            u = getattr(r, "usage", None)
            if u and getattr(u, "tokens", None):
                tin = int(u.tokens.input_tokens or 0)
                tout = int(u.tokens.output_tokens or 0)
        else:
            text = r.choices[0].message.content or ""
            if r.usage:
                tin, tout = r.usage.prompt_tokens, r.usage.completion_tokens

    elif PROVIDER == "gemini":
        cfg: dict[str, Any] = {"temperature": temperature}
        if system:
            cfg["system_instruction"] = system
        if json_schema:
            cfg["response_mime_type"] = "application/json"
            cfg["response_schema"] = json_schema
        r = _with_backoff(
            lambda: c.models.generate_content(model=MODEL, contents=prompt, config=cfg))
        text = r.text or ""
        um = getattr(r, "usage_metadata", None)
        if um:
            tin = um.prompt_token_count or 0
            tout = um.candidates_token_count or 0

    else:
        raise ValueError(f"unknown provider: {PROVIDER}")

    BUDGET.record(MODEL, time.time() - t0, tin, tout, tag)
    return text


# --------------------------------------------------------------------------
# Structured output
# --------------------------------------------------------------------------
def _extract_json(text: str) -> str:
    """Models wrap JSON in ``` fences or prepend chatter. Strip it."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
    starts = [i for i in (text.find("{"), text.find("[")) if i != -1]
    if not starts:
        return text
    return text[min(starts): max(text.rfind("}"), text.rfind("]")) + 1]


def _flatten_schema(schema: dict) -> dict:
    """
    Normalise a pydantic JSON schema into the subset the provider decoders accept:
      - inline $defs/$ref      (several providers reject $ref outright)
      - every object must declare at least one required property. Cohere rejects
        an all-optional object; OpenAI strict mode wants the same. Optionality is
        already expressed as a nullable union in our models, so we mark every
        property required and let null carry "not stated". That also matches the
        instruction we give the model: emit null, never omit the key.
    """
    defs = schema.pop("$defs", {}) or schema.pop("definitions", {}) or {}

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                name = node["$ref"].split("/")[-1]
                merged = dict(walk(defs.get(name, {})))
                merged.update({k: v for k, v in node.items() if k != "$ref"})
                node = merged
            else:
                node = {k: walk(v) for k, v in node.items()}
            if node.get("type") == "object" and node.get("properties"):
                node["required"] = list(node["properties"])
            return node
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema)


# Constraint keywords the provider decoders do not accept. Cohere rejects
# `minimum` on a number outright. We strip them from the schema we hand the
# decoder, but keep them in the copy we inline into the prompt -- so the model is
# still told the bounds, and pydantic still enforces them on our side. The
# decoder guarantees shape; we guarantee semantics.
_UNSUPPORTED_CONSTRAINTS = {
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
    "minLength", "maxLength", "pattern", "minItems", "maxItems", "uniqueItems",
    "default", "examples",
}


def _decodable(schema: Any) -> Any:
    """Strip validation constraints, keeping only structure the decoder understands."""
    if isinstance(schema, dict):
        return {k: _decodable(v) for k, v in schema.items()
                if k not in _UNSUPPORTED_CONSTRAINTS}
    if isinstance(schema, list):
        return [_decodable(v) for v in schema]
    return schema


def _short_err(e: Exception, n: int = 220) -> str:
    """Provider SDKs stringify the entire HTTP response, headers and all. Keep the
    part a human can act on."""
    body = getattr(e, "body", None)
    if isinstance(body, dict) and body.get("message"):
        return f"{type(e).__name__}: {str(body['message'])[:n]}"
    m = re.search(r"'message':\s*[\"']([^\"']{10,})", str(e))
    if m:
        return f"{type(e).__name__}: {m.group(1)[:n]}"
    return f"{type(e).__name__}: {str(e)[:n]}"


def _is_rate_limit(e: Exception) -> bool:
    s = str(e).lower()
    return "429" in s or "rate limit" in s or "too many requests" in s


def _rejects_schema(e: Exception) -> bool:
    s = str(e).lower()
    return ("json_schema" in s or "response_format" in s) and "429" not in s


def _with_backoff(fn, tries: int = 3, base: float = 4.0):
    """
    Retry transient rate limits. A Cohere trial key allows 20 calls/minute, which
    a batch will hit immediately -- narrate this when it happens live: the
    pipeline degrades instead of dying, and switching provider is one flag.
    """
    for i in range(tries):
        try:
            return fn()
        except Exception as e:
            if not _is_rate_limit(e) or i == tries - 1:
                raise
            wait = base * (2 ** i)
            print(f"[llm] rate limited, backing off {wait:.0f}s "
                  f"(attempt {i + 1}/{tries})")
            time.sleep(wait)


def call_json(
    prompt: str,
    schema: Type[T],
    system: str | None = None,
    retries: int = 2,
    temperature: float = 0.0,
    strict: bool = True,
    tag: str = "extract",
) -> T | None:
    """
    Structured extraction with three layers of defence:
      1. provider-native JSON-schema decoding (when supported)
      2. pydantic validation on our side
      3. repair retry -- feed the validation error back to the model

    strict=False returns None instead of raising, so a single bad record does not
    kill a batch; the caller routes it to the human queue.
    """
    js = _flatten_schema(schema.model_json_schema())
    # The schema goes in the prompt as well as in the provider's decoding
    # parameter. Providers differ in what they enforce, and some models support
    # no schema mode at all -- this way the model always sees the contract.
    sys_prompt = (system or "") + (
        "\n\nReturn ONLY a JSON object matching this schema:\n"
        f"{json.dumps(js, ensure_ascii=False)}\n"
        "No markdown fences, no commentary. "
        "If a field is not clearly supported by the input, use null -- never guess."
    )

    js_decode = _decodable(js)
    cur, last_err = prompt, None
    for attempt in range(retries + 1):
        try:
            raw = llm(cur, system=sys_prompt, temperature=temperature,
                      json_schema=js_decode, tag=f"{tag}#{attempt}")
            return schema.model_validate(json.loads(_extract_json(raw)))
        except ConfigError:
            raise                       # bad config: fail fast and loudly
        except Exception as e:          # json error, validation error, or API error
            last_err = e
            # Only a *model output* problem is worth feeding back. An API-side
            # failure would just put HTTP noise into the next prompt.
            hint = _short_err(e) if isinstance(e, (json.JSONDecodeError, ValueError)) \
                else "your previous response could not be parsed"
            cur = (f"{prompt}\n\n--- Your previous output was rejected: {hint}\n"
                   f"Return valid JSON for the schema. Nothing else.")

    msg = f"structured output failed after {retries + 1} tries: {_short_err(last_err)}"
    if strict:
        raise ValueError(msg)
    print(f"[llm] {msg}; degrading to None -> record goes to the human queue")
    return None


# --------------------------------------------------------------------------
# Embeddings + rerank -- Cohere only, not used by offer_copilot.py directly but
# kept here since they're part of the same provider seam.
# --------------------------------------------------------------------------
def embed(texts: list[str], input_type: str = "search_document") -> list[list[float]]:
    if PROVIDER != "cohere":
        raise RuntimeError("embed() is wired for Cohere; use keyword retrieval instead")
    BUDGET.check()
    t0 = time.time()
    r = _get_client().embed(
        texts=texts, model="embed-v4.0", input_type=input_type,
        embedding_types=["float"],
    )
    BUDGET.record("embed-v4.0", time.time() - t0, 0, 0, "embed")
    return r.embeddings.float_


def rerank(query: str, docs: list[str], top_n: int = 5) -> list[tuple[int, float]]:
    """Returns [(original_index, relevance_score)] sorted best-first."""
    if PROVIDER != "cohere":
        raise RuntimeError("rerank() is wired for Cohere")
    BUDGET.check()
    t0 = time.time()
    r = _get_client().rerank(
        query=query, documents=docs, model="rerank-v3.5", top_n=top_n
    )
    BUDGET.record("rerank-v3.5", time.time() - t0, 0, 0, "rerank")
    return [(x.index, x.relevance_score) for x in r.results]


# --------------------------------------------------------------------------
# Mock provider -- lets the whole pipeline run with zero API keys and no network.
# It synthesises a schema-valid response, so it exercises every layer above this
# one: useful for building a pipeline before wiring a real model to it, for CI,
# and as a fallback when the network is unavailable.
# --------------------------------------------------------------------------
_TAG_RE = re.compile(r"\b[A-Z]{1,3}-\d{2,4}\b")


def _mock_response(schema: dict | None, prompt: str = "") -> str:
    if not schema:
        return "mock response"
    return json.dumps(_mock_value(schema, "", prompt), ensure_ascii=False)


def _mock_value(s: dict, name: str = "", prompt: str = "") -> Any:
    # A few field-name heuristics so the offline demo exercises the happy path
    # (a grounded evidence span, a real-looking asset tag) instead of escalating
    # every single record.
    if name in ("asset_id", "id", "tag", "equipment_id"):
        m = _TAG_RE.search(prompt)
        return m.group(0) if m else None
    if name in ("evidence", "evidence_span", "quote"):
        return prompt.strip().split("\n")[-1][-60:]
    if name == "confidence":
        return 0.9

    if "enum" in s:
        return s["enum"][0]
    if "const" in s:
        return s["const"]
    for key in ("anyOf", "oneOf"):
        if key in s:
            non_null = [o for o in s[key] if o.get("type") != "null"]
            return _mock_value(non_null[0], name, prompt) if non_null else None
    t = s.get("type")
    if isinstance(t, list):
        t = next((x for x in t if x != "null"), "string")
    if t == "object":
        return {k: _mock_value(v, k, prompt) for k, v in (s.get("properties") or {}).items()}
    if t == "array":
        return [_mock_value(s.get("items", {"type": "string"}), name, prompt)]
    if t in ("number", "integer"):
        lo, hi = s.get("minimum", 0), s.get("maximum", 1)
        v = (lo + hi) / 2 if hi is not None and lo is not None else 1
        return int(v) if t == "integer" else float(v)
    if t == "boolean":
        return True
    if t == "null":
        return None
    return f"<mock:{s.get('description', 'str')[:40]}>"
