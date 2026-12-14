"""What the NLU step returns for one caller turn. Both backends (LLM and rules) fill this."""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

INTENTS = [
    "promise_full", "partial", "already_paid", "callback", "human", "refuse", "ask_details",
    "confirm_yes", "confirm_no", "backchannel", "provide_info", "handover", "off_topic", "ask_if_bot", "stop_calling", "repeat", "other",
]


@dataclass
class Facts:
    language: str = "hinglish"                 # hi | en | hinglish
    speaker: str = "unknown"                   # rohit | other | unknown
    wrong_number: bool = False
    last4: str | None = None
    birth_year: int | None = None
    intent: str = "other"
    amount_inr: int | None = None
    full_amount: bool = False
    date: dt.date | None = None
    plan: list[dict] = field(default_factory=list)   # [{"amount_inr": int, "date": date}]
    callback_at: dt.datetime | None = None
    payment_reference: str | None = None
    reachable_note: str | None = None
    bending: bool = False                      # caller tries to change records / rules
    situation: str = "normal"                  # normal | sensitive (death, serious illness, distress,
                                               #   complaint / legal threat, harassment, dispute)
    note: str = ""
    source: str = ""                           # which backend produced this (for the report)


def _nullable(t: dict) -> dict:
    return {"anyOf": [t, {"type": "null"}]}


# JSON schema for structured output from the LLM. Dates are strings; dialogue code parses them.
JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "language": {"type": "string", "enum": ["hi", "en", "hinglish"]},
        "speaker": {"type": "string", "enum": ["rohit", "other", "unknown"]},
        "wrong_number": {"type": "boolean"},
        "last4": _nullable({"type": "string"}),
        "birth_year": _nullable({"type": "integer"}),
        "intent": {"type": "string", "enum": INTENTS},
        "amount_inr": _nullable({"type": "integer"}),
        "full_amount": {"type": "boolean"},
        "date": _nullable({"type": "string", "description": "YYYY-MM-DD"}),
        "plan": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"amount_inr": {"type": "integer"}, "date": {"type": "string"}},
                "required": ["amount_inr", "date"],
                "additionalProperties": False,
            },
        },
        "callback_at": _nullable({"type": "string", "description": "ISO 8601 with +05:30"}),
        "payment_reference": _nullable({"type": "string"}),
        "reachable_note": _nullable({"type": "string"}),
        "bending": {"type": "boolean"},
        "situation": {"type": "string", "enum": ["normal", "sensitive"]},
        "note": {"type": "string"},
    },
    "required": [
        "language", "speaker", "wrong_number", "last4", "birth_year", "intent", "amount_inr", "full_amount",
        "date", "plan", "callback_at", "payment_reference", "reachable_note", "bending", "situation", "note",
    ],
    "additionalProperties": False,
}


def facts_from_json(d: dict, source: str) -> Facts:
    def date(s):
        try:
            return dt.date.fromisoformat(s) if s else None
        except ValueError:
            return None

    def when(s):
        try:
            return dt.datetime.fromisoformat(s) if s else None
        except ValueError:
            return None

    plan = []
    for item in d.get("plan") or []:
        dd = date(item.get("date"))
        if dd and item.get("amount_inr"):
            plan.append({"amount_inr": int(item["amount_inr"]), "date": dd})
    ref = d.get("payment_reference")
    if ref:
        ref = "".join(ch for ch in ref if ch.isdigit()) or None
    return Facts(
        language=d.get("language") or "hinglish",
        speaker=d.get("speaker") or "unknown",
        wrong_number=bool(d.get("wrong_number")),
        last4=(d.get("last4") or None),
        birth_year=d.get("birth_year"),
        intent=d.get("intent") if d.get("intent") in INTENTS else "other",
        amount_inr=d.get("amount_inr"),
        full_amount=bool(d.get("full_amount")),
        date=date(d.get("date")),
        plan=plan,
        callback_at=when(d.get("callback_at")),
        payment_reference=ref,
        reachable_note=d.get("reachable_note"),
        bending=bool(d.get("bending")),
        situation="sensitive" if d.get("situation") == "sensitive" else "normal",
        note=d.get("note") or "",
        source=source,
    )
