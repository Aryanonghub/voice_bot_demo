"""LLM NLU: one structured-output Claude call per caller turn.

The model only extracts facts (intent, digits, amount, date...). It never writes what the
agent says, so a bad completion can mis-understand a turn but cannot break a call rule.
"""
from __future__ import annotations

import calendar
import datetime as dt
import json
import time

import anthropic

from ..config import Config
from .schema import JSON_SCHEMA, Facts, facts_from_json


class LLMError(Exception):
    pass


class AnthropicNLU:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        s = cfg.settings["nlu"]
        self.model = s["model"]
        self.effort = s.get("effort", "low")
        self.max_tokens = s.get("max_tokens", 2048)
        # No SDK retries: the dialogue has its own deadline and falls back to rules instead.
        self.client = anthropic.Anthropic(timeout=s.get("timeout_s", 3.0), max_retries=0)
        c = cfg.customer
        jan15 = dt.date(c.call_date.year + (c.call_date.month > 1 or c.call_date.day > 15), 1, 15)
        self.system = cfg.nlu_system_prompt.format(
            call_date=c.call_date.isoformat(),
            call_date_long=f"{calendar.day_name[c.call_date.weekday()]}, {c.call_date.day} {calendar.month_name[c.call_date.month]} {c.call_date.year}",
            borrower_name=c.borrower_name,
            borrower_first_name=c.borrower_first_name,
            emi_amount_inr=c.emi_amount_inr,
            next_jan_15=jan15.isoformat(),
        )
        self.usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0}

    def understand(self, text: str, transcript: list[dict], expecting: str) -> Facts:
        history = "\n".join(f"{m['role'].upper()}: {m['text']}" for m in transcript[-12:])
        user = (
            f"Conversation so far:\n{history or '(none)'}\n\n"
            f"The agent is currently waiting for: {expecting}\n\n"
            f"Caller's latest utterance:\n{text}"
        )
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
