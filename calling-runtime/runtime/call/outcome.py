"""The outcome JSON written at the end of every call (Section 6 of the brief)."""
from __future__ import annotations

import datetime as dt
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

# Section 6's list. config/policy.yaml can add more (lender extensions) without code changes.
DISPOSITIONS = {
    "PROMISE_TO_PAY", "PARTIAL_PROMISE", "ALREADY_PAID", "CALLBACK_REQUESTED", "WRONG_PARTY", "ESCALATE_HUMAN",
    "REFUSED", "NO_RESPONSE",
}


NOTES_MAX = 120   # Section 6: "one short line a human collector would find useful"


def short_line(notes: list[str]) -> str:
    """Unique notes in call order, as many as fit in one short line; a long first note is cut at a word."""
    out = ""
    for n in dict.fromkeys(x.strip().rstrip(".") for x in notes if x and x.strip()):
        cand = f"{out}; {n}" if out else n
        if len(cand) <= NOTES_MAX:
            out = cand
        elif not out:
            out = n[:NOTES_MAX - 1].rsplit(" ", 1)[0] + "…"
            break
    return out


@dataclass
class Outcome:
    call_id: str
    identity_verified: bool = False
    disposition: str = "NO_RESPONSE"
    promise_amount_inr: int | None = None
    promise_date: dt.date | None = None
    payment_plan: list[dict] | None = None
    callback_at: dt.datetime | None = None
    payment_reference: str | None = None
    caller_languages: list[str] = field(default_factory=list)
    default_language: str = "hinglish"
    notes: list[str] = field(default_factory=list)
    allowed: set[str] = field(default_factory=lambda: set(DISPOSITIONS))
    extra: dict = field(default_factory=dict)  # extra fields from config/policy.yaml (Section 6 allows them)

    def caller_language(self) -> str:
        if not self.caller_languages:
            return self.default_language
        counts = Counter(self.caller_languages)
        top = max(counts.values())
        # tie → the language the caller used last
        return next(l for l in reversed(self.caller_languages) if counts[l] == top)

    def to_dict(self) -> dict:
        assert self.disposition in self.allowed, self.disposition
        return {
            "call_id": self.call_id,
            "identity_verified": self.identity_verified,
            "disposition": self.disposition,
            "promise_amount_inr": self.promise_amount_inr,
            "promise_date": self.promise_date.isoformat() if self.promise_date else None,
            "payment_plan": [
                {"amount_inr": p["amount_inr"], "date": p["date"].isoformat()} for p in self.payment_plan
            ] if self.payment_plan else None,
            "callback_at": self.callback_at.isoformat() if self.callback_at else None,
            "payment_reference": self.payment_reference,
            "caller_language": self.caller_language(),
            "notes": short_line(self.notes),
            **self.extra,
        }

    def write(self, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{self.call_id}.json"
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return path


def from_policy(call_id: str, default_language: str, policy: dict | None) -> "Outcome":
    """An empty outcome whose allowed dispositions and extra fields come from config/policy.yaml."""
    policy = policy or {}
    allowed = set(DISPOSITIONS) | set((policy.get("dispositions") or {}).keys())
    extra = {k: None for k in (policy.get("extra_fields") or {})}
    return Outcome(call_id=call_id, default_language=default_language, allowed=allowed, extra=extra)
