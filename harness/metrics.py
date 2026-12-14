"""Latency percentiles and the cost estimate."""
from __future__ import annotations

import math


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    xs = sorted(values)
    k = (len(xs) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def cost_per_call(results: list[dict], pricing: dict) -> dict:
    """LLM cost from measured tokens, scaled to a call of `pricing.call_minutes`. STT/TTS only if priced."""
    calls = [r for r in results if r.get("agent_turns")]
    tok_in = sum(r["usage"].get("input_tokens", 0) for r in calls)
    tok_out = sum(r["usage"].get("output_tokens", 0) for r in calls)
    secs = sum(r["call_seconds"] for r in calls) or 1
    minutes = pricing.get("call_minutes", 3)
    llm_usd = (tok_in * pricing["llm_input_usd_per_mtok"] + tok_out * pricing["llm_output_usd_per_mtok"]) / 1e6
    # average LLM cost per call, stretched to a call of `minutes` minutes (cost grows with turns ≈ with time)
    llm_per_call = llm_usd / len(calls) * (minutes * 60 / (secs / len(calls))) if calls else 0
    out = {
        "minutes": minutes,
        "llm_tokens_in": tok_in,
        "llm_tokens_out": tok_out,
        "llm_usd": llm_per_call,
        "stt_usd": None,
        "tts_usd": None,
    }
    if pricing.get("stt_usd_per_min") is not None:
        out["stt_usd"] = pricing["stt_usd_per_min"] * minutes
    if pricing.get("tts_usd_per_1k_chars") is not None:
        out["tts_usd"] = None  # needs audio-mode character counts
    out["total_usd"] = sum(v for v in (out["llm_usd"], out["stt_usd"], out["tts_usd"]) if v)
    out["total_inr"] = out["total_usd"] * pricing.get("usd_to_inr", 85.0)
    return out
