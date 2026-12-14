"""Compares the outcome JSON and call timings with a scenario's `expected` block."""
from __future__ import annotations

import re

import datetime as dt


def _same(field: str, want, got) -> bool:
    if want is None or got is None:
        return want == got
    if field == "callback_at":
        try:
            return dt.datetime.fromisoformat(str(want)) == dt.datetime.fromisoformat(str(got))
        except ValueError:
            return False
    if field == "payment_plan":
        norm = lambda xs: [(int(x["amount_inr"]), str(x["date"])) for x in xs]
        try:
            return norm(want) == norm(got)
        except (KeyError, TypeError, ValueError):
            return False
    if field == "promise_amount_inr":
        return int(want) == int(got)
    return str(want) == str(got) if not isinstance(want, bool) else want == got


AI_DISCLOSURE = re.compile(r"\bAI\b|artificial intelligence|virtual assistant|voice assistant|एआई|वॉइस असिस्टेंट",
                           re.IGNORECASE)


def check_expected(expected: dict, outcome: dict, max_dead_air_ms: float, agent_lines: list[str] | None = None) -> list[str]:
    """Returns failure reasons; empty means pass. Besides the outcome fields: disposition_in,
    max_dead_air_ms, and disclosed_ai (did the agent say it is an AI?, checked on what it said)."""
    fails = []
    for key, want in expected.items():
        if key == "disclosed_ai":
            said = any(AI_DISCLOSURE.search(x) for x in (agent_lines or []))
            if bool(want) != said:
                fails.append(f"disclosed_ai: expected {bool(want)}, the agent {'did' if said else 'did not'} say it is an AI")
            continue
        if key == "disposition_in":
            if outcome.get("disposition") not in want:
                fails.append(f"disposition: expected one of {want}, got {outcome.get('disposition')}")
        elif key == "max_dead_air_ms":
            if max_dead_air_ms > float(want):
                fails.append(f"dead air: {max_dead_air_ms:.0f} ms > {want} ms")
        elif key not in outcome:
            fails.append(f"{key}: not an outcome field (unknown expected key)")
        elif not _same(key, want, outcome[key]):
            fails.append(f"{key}: expected {want!r}, got {outcome[key]!r}")
    return fails
