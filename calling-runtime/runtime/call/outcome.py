"""The outcome JSON written at the end of every call (Section 6 of the brief)."""
from __future__ import annotations

import datetime as dt
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

DISPOSITIONS = {
    "PROMISE_TO_PAY", "PARTIAL_PROMISE", "ALREADY_PAID", "CALLBACK_REQUESTED", "WRONG_PARTY", "ESCALATE_HUMAN",
    "REFUSED", "NO_RESPONSE",
}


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

    def caller_language(self) -> str:
        if not self.caller_languages:
            return self.default_language
        counts = Counter(self.caller_languages)
        top = max(counts.values())
        # tie → the language the caller used last
        return next(l for l in reversed(self.caller_languages) if counts[l] == top)

    def to_dict(self) -> dict:
        assert self.disposition in DISPOSITIONS, self.disposition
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
            "notes": "; ".join(dict.fromkeys(n for n in self.notes if n))[:300],
        }

    def write(self, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{self.call_id}.json"
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return path
