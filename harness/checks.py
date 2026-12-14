"""Compares the outcome JSON and call timings with a scenario's `expected` block."""
from __future__ import annotations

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


def check_expected(expected: dict, outcome: dict, max_dead_air_ms: float) -> list[str]:
    """Returns failure reasons; empty means pass."""
    fails = []
    for key, want in expected.items():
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
