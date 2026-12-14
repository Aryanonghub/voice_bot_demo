"""LLM understanding step: one structured-output call per caller turn (Gemini by default, or Claude).

The model only extracts facts (intent, digits, amount, date...). It never writes what the
agent says, so a bad completion can mis-understand a turn but cannot break a call rule.
Both providers get the same system prompt (config/prompts/nlu_system.md) and JSON schema.
"""
from __future__ import annotations

import calendar
import datetime as dt
import json
import time

import os

import httpx

from ..config import Config
from .schema import JSON_SCHEMA, Facts, facts_from_json


class LLMError(Exception):
    pass


def _system_prompt(cfg: Config) -> str:
    c = cfg.customer
    jan15 = dt.date(c.call_date.year + (c.call_date.month > 1 or c.call_date.day > 15), 1, 15)
    return cfg.nlu_system_prompt.format(
        call_date=c.call_date.isoformat(),
        call_date_long=f"{calendar.day_name[c.call_date.weekday()]}, {c.call_date.day} {calendar.month_name[c.call_date.month]} {c.call_date.year}",
        borrower_name=c.borrower_name,
        borrower_first_name=c.borrower_first_name,
        emi_amount_inr=c.emi_amount_inr,
        next_jan_15=jan15.isoformat(),
    )


def _user_message(text: str, transcript: list[dict], expecting: str) -> str:
    history = "\n".join(f"{m['role'].upper()}: {m['text']}" for m in transcript[-12:])
    return (f"Conversation so far:\n{history or '(none)'}\n\n"
            f"The agent is currently waiting for: {expecting}\n\n"
            f"Caller's latest utterance:\n{text}")


class GeminiNLU:
    """Google Gemini (AI Studio REST API, free tier) with a JSON-schema response.

    Free-tier quotas are per project *per model* (15 requests/min each), and busy models return 503.
    So we keep an ordered chain of models on the same key: if one answers 429/503 we try the next
    straight away (those errors come back in ~0.2 s) and skip it until its cooldown has passed.
    Timeouts are not retried on another model: the dialogue's deadline owns that case."""
    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self, cfg: Config):
        s = cfg.settings["nlu"]
        self.model = s["gemini_model"]
        self.models = [self.model] + list(s.get("gemini_fallback_models") or [])
        self.cooldown_until: dict[str, float] = {}
        self.used: dict[str, int] = {}
        self.thinking = s.get("gemini_thinking") or {}
        self.key = os.environ.get("GEMINI_API_KEY")
        if not self.key:
            raise LLMError("GEMINI_API_KEY is not set")
        # No retries: the dialogue has its own deadline and falls back to rules instead.
        self.http = httpx.Client(timeout=s.get("timeout_s", 3.0))
        self.system = _system_prompt(cfg)
        self.usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0}

    def understand(self, text: str, transcript: list[dict], expecting: str) -> Facts:
        now = time.monotonic()
        ready = [m for m in self.models if self.cooldown_until.get(m, 0) <= now] or self.models[:1]
        errors = []
        for model in ready:
            try:
                facts = self._call(model, text, transcript, expecting)
                self.used[model] = self.used.get(model, 0) + 1
                return facts
            except _Busy as e:
                self.cooldown_until[model] = time.monotonic() + e.retry_s
                errors.append(f"{model}: {e}")
        raise LLMError("all Gemini models busy: " + "; ".join(errors))

    def _call(self, model: str, text: str, transcript: list[dict], expecting: str) -> Facts:
        body = {
            "systemInstruction": {"parts": [{"text": self.system}]},
            "contents": [{"role": "user", "parts": [{"text": _user_message(text, transcript, expecting)}]}],
            "generationConfig": {"responseMimeType": "application/json", "responseJsonSchema": JSON_SCHEMA,
                                 "temperature": 0, **({"thinkingConfig": self.thinking} if self.thinking else {})},
        }
        t0 = time.monotonic()
        try:
            r = self.http.post(self.URL.format(model=model), json=body, headers={"x-goog-api-key": self.key})
        except httpx.TimeoutException as e:
            raise LLMError(f"timeout after {time.monotonic() - t0:.2f}s") from e
        except httpx.HTTPError as e:
            raise LLMError(f"connection error: {type(e).__name__}") from e
        if r.status_code in (429, 503):
            retry = 60.0 if r.status_code == 429 else 20.0
            try:
                for det in r.json()["error"].get("details", []):
                    if "retryDelay" in det:
                        retry = float(det["retryDelay"].rstrip("s"))
            except (ValueError, KeyError, TypeError):
                pass
            raise _Busy(f"HTTP {r.status_code}", retry)
        if r.status_code != 200:
            raise LLMError(f"API error {r.status_code}: {r.text[:200]}")
        d = r.json()
        meta = d.get("usageMetadata", {})
        self.usage["calls"] += 1
        self.usage["input_tokens"] += meta.get("promptTokenCount", 0)
        self.usage["output_tokens"] += meta.get("candidatesTokenCount", 0) + meta.get("thoughtsTokenCount", 0)
        cands = d.get("candidates") or []
        if not cands:
            raise LLMError(f"no candidates (blocked?): {str(d.get('promptFeedback'))[:200]}")
        if cands[0].get("finishReason") not in (None, "STOP"):
            raise LLMError(f"finish reason {cands[0].get('finishReason')}")
        text_out = "".join(p.get("text", "") for p in cands[0].get("content", {}).get("parts", []) if not p.get("thought"))
        try:
            return facts_from_json(json.loads(text_out), source=f"llm:{model}")
        except (json.JSONDecodeError, TypeError) as e:
            raise LLMError(f"bad JSON from model: {text_out[:200]}") from e


class GroqNLU:
    """An open-weight model (gpt-oss-20b) on Groq: ~0.3 s of compute, ~0.6-0.9 s end to end, so most
    turns need no filler. The free tier allows 8,000 tokens/min and 100 requests/day; a call is
    ~1,600 tokens. On 429 the chain skips Groq until its reset time and the next provider answers."""
    URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self, cfg: Config):
        s = cfg.settings["nlu"]
        self.model = s.get("groq_model", "openai/gpt-oss-20b")
        self.effort = s.get("groq_reasoning_effort", "low")
        self.key = os.environ.get("GROQ_API_KEY")
        if not self.key:
            raise LLMError("GROQ_API_KEY is not set")
        self.http = httpx.Client(timeout=s.get("timeout_s", 3.0))
        self.system = _system_prompt(cfg)
        self.usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0}

    def understand(self, text: str, transcript: list[dict], expecting: str) -> Facts:
        body = {"model": self.model, "temperature": 0, "reasoning_effort": self.effort,
                "messages": [{"role": "system", "content": self.system},
                             {"role": "user", "content": _user_message(text, transcript, expecting)}],
                "response_format": {"type": "json_schema", "json_schema": {"name": "facts", "schema": JSON_SCHEMA}}}
        t0 = time.monotonic()
        try:
            r = self.http.post(self.URL, json=body, headers={"Authorization": f"Bearer {self.key}"})
        except httpx.TimeoutException as e:
            raise LLMError(f"timeout after {time.monotonic() - t0:.2f}s") from e
        except httpx.HTTPError as e:
            raise LLMError(f"connection error: {type(e).__name__}") from e
        if r.status_code in (429, 503):
            retry = r.headers.get("retry-after")
            raise _Busy(f"HTTP {r.status_code}", float(retry) if retry and retry.replace(".", "").isdigit() else 60.0)
        if r.status_code != 200:
            raise LLMError(f"API error {r.status_code}: {r.text[:200]}")
        d = r.json()
        u = d.get("usage", {})
        self.usage["calls"] += 1
        self.usage["input_tokens"] += u.get("prompt_tokens", 0)
        self.usage["output_tokens"] += u.get("completion_tokens", 0)
        text_out = d["choices"][0]["message"].get("content") or ""
        try:
            return facts_from_json(json.loads(text_out), source=f"llm:{self.model}")
        except (json.JSONDecodeError, TypeError) as e:
            raise LLMError(f"bad JSON from model: {text_out[:200]}") from e


def _groq_compose(self, system: str, user: str) -> str:
    body = {"model": self.model, "temperature": 0.3, "reasoning_effort": self.effort, "max_completion_tokens": 400,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    try:
        r = self.http.post(self.URL, json=body, headers={"Authorization": f"Bearer {self.key}"})
    except httpx.HTTPError as e:
        raise LLMError(f"compose: {type(e).__name__}") from e
    if r.status_code in (429, 503):
        raise _Busy(f"HTTP {r.status_code}", 60.0)
    if r.status_code != 200:
        raise LLMError(f"compose API error {r.status_code}: {r.text[:200]}")
    d = r.json()
    u = d.get("usage", {})
    self.usage["calls"] += 1
    self.usage["input_tokens"] += u.get("prompt_tokens", 0)
    self.usage["output_tokens"] += u.get("completion_tokens", 0)
    return _clean_reply(d["choices"][0]["message"].get("content") or "")


def _gemini_compose(self, system: str, user: str) -> str:
    errors = []
    for model in [m for m in self.models if self.cooldown_until.get(m, 0) <= time.monotonic()] or self.models[:1]:
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {"temperature": 0.3, "maxOutputTokens": 400}}
        try:
            r = self.http.post(self.URL.format(model=model), json=body, headers={"x-goog-api-key": self.key})
        except httpx.HTTPError as e:
            raise LLMError(f"compose: {type(e).__name__}") from e
        if r.status_code in (429, 503):
            self.cooldown_until[model] = time.monotonic() + 30
            errors.append(f"{model}: HTTP {r.status_code}")
            continue
        if r.status_code != 200:
            raise LLMError(f"compose API error {r.status_code}: {r.text[:200]}")
        d = r.json()
        meta = d.get("usageMetadata", {})
        self.usage["calls"] += 1
        self.usage["input_tokens"] += meta.get("promptTokenCount", 0)
        self.usage["output_tokens"] += meta.get("candidatesTokenCount", 0) + meta.get("thoughtsTokenCount", 0)
        parts = ((d.get("candidates") or [{}])[0].get("content") or {}).get("parts", [])
        return _clean_reply("".join(p.get("text", "") for p in parts if not p.get("thought")))
    raise _Busy("; ".join(errors), 30.0)


def _clean_reply(text: str) -> str:
    text = text.strip().strip('"').replace("\n", " ")
    return " ".join(text.split())


class ChainNLU:
    """Providers in order (e.g. Groq, then Gemini). A provider that is rate-limited or busy is skipped
    until its cooldown ends; any other error moves on to the next provider for this turn. The
    dialogue's deadline still bounds the whole thing (then the rules fallback answers)."""

    def __init__(self, providers: list):
        self.providers = providers
        self.cooldown_until: dict[int, float] = {}
        self.usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0}

    def understand(self, text: str, transcript: list[dict], expecting: str) -> Facts:
        errors = []
        for i, p in enumerate(self.providers):
            if self.cooldown_until.get(i, 0) > time.monotonic() and i < len(self.providers) - 1:
                continue
            before = dict(p.usage)
            try:
                return p.understand(text, transcript, expecting)
            except _Busy as e:
                self.cooldown_until[i] = time.monotonic() + e.retry_s
                errors.append(f"{type(p).__name__}: {e}")
            except LLMError as e:
                errors.append(f"{type(p).__name__}: {e}")
            finally:
                for k in self.usage:
                    self.usage[k] += p.usage.get(k, 0) - before.get(k, 0)
        raise LLMError("; ".join(errors) or "no provider available")

    def compose(self, system: str, user: str) -> str:
        """Free-form reply text from the first available provider (same cooldowns as understand)."""
        errors = []
        for i, p in enumerate(self.providers):
            if self.cooldown_until.get(i, 0) > time.monotonic() and i < len(self.providers) - 1:
                continue
            before = dict(p.usage)
            try:
                return p.compose(system, user)
            except _Busy as e:
                self.cooldown_until[i] = time.monotonic() + e.retry_s
                errors.append(f"{type(p).__name__}: {e}")
            except LLMError as e:
                errors.append(f"{type(p).__name__}: {e}")
            finally:
                for k in self.usage:
                    self.usage[k] += p.usage.get(k, 0) - before.get(k, 0)
        raise LLMError("; ".join(errors) or "no provider available")


class _Busy(Exception):
    """429 / 503 from one model: try the next one in the chain."""

    def __init__(self, msg: str, retry_s: float):
        super().__init__(msg)
        self.retry_s = retry_s


class AnthropicNLU:
    def __init__(self, cfg: Config):
        import anthropic          # only needed when this provider is selected
        self.anthropic = anthropic
        self.cfg = cfg
        s = cfg.settings["nlu"]
        self.model = s["model"]
        self.effort = s.get("effort", "low")
        self.max_tokens = s.get("max_tokens", 2048)
        # No SDK retries: the dialogue has its own deadline and falls back to rules instead.
        self.client = anthropic.Anthropic(timeout=s.get("timeout_s", 3.0), max_retries=0)
        self.system = _system_prompt(cfg)
        self.usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0}

    def understand(self, text: str, transcript: list[dict], expecting: str) -> Facts:
        user = _user_message(text, transcript, expecting)
        anthropic = self.anthropic
        t0 = time.monotonic()
        try:
            resp = self.client.beta.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=self.system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": JSON_SCHEMA}},
                cache_control={"type": "ephemeral"},
                # If a safety classifier declines, the API retries on a fallback model in the same call.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.APITimeoutError as e:
            raise LLMError(f"timeout after {time.monotonic() - t0:.2f}s") from e
        except anthropic.RateLimitError as e:
            raise LLMError("rate limited") from e
        except anthropic.APIStatusError as e:
            raise LLMError(f"API error {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise LLMError("connection error") from e

        self.usage["calls"] += 1
        self.usage["input_tokens"] += (resp.usage.input_tokens or 0) + (getattr(resp.usage, "cache_read_input_tokens", 0) or 0) + (
            getattr(resp.usage, "cache_creation_input_tokens", 0) or 0)
        self.usage["output_tokens"] += resp.usage.output_tokens or 0
        if resp.stop_reason == "refusal":
            raise LLMError("model refused")
        if resp.stop_reason == "max_tokens":
            raise LLMError("hit max_tokens")
        text_out = "".join(b.text for b in resp.content if b.type == "text")
        try:
            return facts_from_json(json.loads(text_out), source=f"llm:{self.model}")
        except (json.JSONDecodeError, TypeError) as e:
            raise LLMError(f"bad JSON from model: {text_out[:200]}") from e


GroqNLU.compose = _groq_compose
GeminiNLU.compose = _gemini_compose
