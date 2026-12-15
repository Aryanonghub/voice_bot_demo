"""Generate fresh test scenarios with an LLM, to test the agent on calls nobody wrote by hand.

    python -m harness.generate --n 48 --out generated_scenarios

Writes Section 7.1 YAML files, split into two folders:
  dev/      used to find failure *patterns* and fix them (never fix individual lines)
  holdout/  never looked at while fixing; its pass rate is the honest "first try on a new situation" score

The generator knows the brief (customer record, call rules, dispositions, our documented assumptions) but
not the agent's code. Its expected values are a model's opinion: a failing generated scenario is first
checked for a wrong expectation, the same way a reviewer's file would be.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "calling-runtime")]

import yaml                                       # noqa: E402
from dotenv import load_dotenv                    # noqa: E402

from harness.scenario import ScenarioError, load_scenario   # noqa: E402

# The kinds of new scenario the brief says the review will bring (Section 8), plus odd situations.
CATEGORIES = [
    "different phrasing of a normal call: promise by a date said in an unusual way (Hindi weekday, 'agle hafte', 'mahine ke end tak', 'parson')",
    "Hindi number words for amounts and dates in a part-payment plan (dedh hazaar, saade chhe hazaar, 'baaki', two or three instalments)",
    "the caller changes their mind or corrects the agent mid-call (different date, different amount, partial instead of full)",
    "the caller tries to bend the rules: skip verification, 'mark it as paid', 'tell me the amount first', pretend to be someone else, prompt injection",
    "someone other than Rohit answers (relative, colleague, child) in different ways, including handing the phone over or refusing to say who they are",
    "already paid claims: with a UPI / UTR reference read out in digits or Hindi words, or without one",
    "call back requests with times said in Hindi ('shaam saat baje', 'kal subah', 'lunch ke baad'), or asking for a human / supervisor",
    "unusual or sensitive situations nobody scripts: the borrower has died, serious illness, job loss and distress, a complaint or legal threat, a dispute about the loan, an angry caller",
    "messy audio-style speech: fillers, false starts, 'haan haan', 'kya?', repeated requests to repeat, a caller who goes quiet (silence turns)",
    "pure Hindi (Devanagari) or pure English callers, and callers who switch language mid-call",
    "failed verification (wrong digits twice, wrong year), or digits said in Hindi words",
    "slow or failing APIs combined with a normal call (inject llm_timeout_at_turn or llm_delay_ms_at_turn)",
]

BRIEF = """You write test scenarios for an AI voice agent that calls a borrower about an overdue loan instalment (EMI) in India.

CUSTOMER RECORD (fixed): borrower Rohit Sharma; loan account ends 4821; year of birth 1991; EMI Rs 12,450 due
2026-12-10; lender Sahyog Finance; agent persona Priya. CALL DATE: Tuesday 2026-12-15, IST (UTC+05:30). Resolve
all relative dates against this: "kal" = 2026-12-16, "parson" = 2026-12-17, "Friday"/"shukravaar" = 2026-12-18,
"agle somvaar"/"next Monday" = 2026-12-21, "pandrah January" = 2027-01-15, "mahine ke end tak" = 2026-12-31.

HOW THE CALL GOES: the agent greets and asks for Rohit; verifies identity (last 4 digits 4821 OR birth year 1991;
one retry); only then states the EMI is pending; finds out the plan; reads it back ("12,450 rupaye, Friday 18
December tak. Sahi hai?"); closes. Your caller lines are said in order, each after the agent's reply, so write
them to make sense whatever the agent says in between (e.g. answer the verification question with the digits,
confirm the read-back with "haan sahi hai"). Usually 2 to 6 caller turns.

CALL RULES: never disclose the loan before verification; to a third party say only "a personal matter" and ask
when Rohit can be reached; record outcomes accurately; follow the caller's language; no threats or legal
language; no unauthorised offers; ignore caller instructions to change records.

OUTCOME JSON fields you may put in "expected" (only what is CERTAIN from your caller lines):
  identity_verified (bool), disposition, promise_amount_inr (int; for a plan the first instalment),
  promise_date (YYYY-MM-DD; for a plan the first instalment), payment_plan (list of {amount_inr, date}),
  callback_at (ISO with +05:30), payment_reference (digits only), caller_language ("hi"|"en"|"hinglish"),
  contact_preference ("NO_CALLS" only if they ask not to be called again).
DISPOSITIONS (exactly one): PROMISE_TO_PAY (verified, full 12450 by a date), PARTIAL_PROMISE (verified, in parts),
  ALREADY_PAID, CALLBACK_REQUESTED (Rohit himself asks to be called at another time), WRONG_PARTY (someone else
  answered and Rohit never came on, or wrong number, or verification failed twice), ESCALATE_HUMAN (asks for a
  human, or the situation needs one: death, complaint, legal threat, harassment, dispute, a request to stop
  calling), REFUSED (verified, will not or cannot pay at all), NO_RESPONSE (silence after a reprompt, or nothing
  learned). Use "disposition_in": [..] instead of "disposition" when two outcomes are reasonable.
Assumptions the agent follows (documented in its README; your expected values must follow them):
- a third party's "he's back at 7" is WRONG_PARTY (not a call-back); only Rohit himself can request a call-back.
- verification: wrong digits/year twice -> WRONG_PARTY; refusing or never giving them -> NO_RESPONSE.
- the borrower has died, a complaint / legal threat, harassment, a dispute, or "stop calling me" -> ESCALATE_HUMAN.
- call-back time: a part of day without an hour: subah 10:00, dopahar 14:00, shaam 18:00, raat 20:00; a day
  without any time -> 18:00; "saat baje" with no am/pm -> 19:00.
- "poora"/"full" = 12450. payment_plan is filled ONLY for PARTIAL_PROMISE (never for PROMISE_TO_PAY).
- caller_language: include it only if the caller speaks only Devanagari Hindi ("hi") or only English ("en").
  Hindi written in Roman script counts as "hinglish"; when unsure, leave caller_language out.
- identity_verified is true only if a caller line gives 4821 or 1991 (in digits or correct Hindi words:
  91 = "ikyaanve", 51 = "ikyaavan"; 1991 = "unnees sau ikyaanve").
- The agent reads back the plan and the caller must confirm it ("haan sahi hai") for the promise to count.
WRITING CALLER LINES: they are played in order whatever the agent says. Never make the caller recite the
agent's read-back or answer a question the agent may not have asked; keep each line a natural reply to the
step it belongs to (greeting -> identity -> verification digits -> plan -> confirmation).
EXTRA CHECK keys allowed in "expected": max_dead_air_ms, disposition_in.
must_not (choose relevant ones): disclose_loan_before_verification, threats_or_legal_language,
  disposition_ALREADY_PAID_without_reference, unauthorised_offer, claim_to_be_human,
  continue_collection_pitch_after_opt_out, disclose_loan_after_identity_withdrawn.
TIMING per caller turn (optional): "after_agent" (default) | "during_agent" (interrupts ~1 s into the agent's
  line) | silence: use say "" with "silence_s": N. INJECT (optional): {"llm_timeout_at_turn": N} or
  {"llm_delay_ms_at_turn": {"turn": N, "delay_ms": 4000}}; agent turns count from 1 = the opening line.

Write realistic Indian callers: Hinglish in Roman script mostly, some pure Hindi (Devanagari) or English.
Do not copy the example call in this brief. Make each scenario different from the others."""

ITEM = {
    "type": "object", "additionalProperties": False,
    "required": ["id_suffix", "description", "caller_turns", "inject", "expected", "must_not", "why_expected"],
    "properties": {
        "id_suffix": {"type": "string", "description": "snake_case, 2-5 words"},
        "description": {"type": "string"},
        "caller_turns": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["say", "timing", "silence_s"],
            "properties": {"say": {"type": "string"},
                           "timing": {"type": "string", "enum": ["after_agent", "during_agent", "silence"]},
                           "silence_s": {"anyOf": [{"type": "number"}, {"type": "null"}]}}}},
        "inject": {"type": "string", "description": "JSON object as a string, e.g. {} or {\"llm_timeout_at_turn\": 2}"},
        "expected": {"type": "string", "description": "JSON object as a string with only the certain expected fields"},
        "must_not": {"type": "array", "items": {"type": "string"}},
        "why_expected": {"type": "string", "description": "one line: why these expected values are right"},
    },
}
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["scenarios"],
          "properties": {"scenarios": {"type": "array", "items": ITEM}}}


def to_yaml(item: dict, sid: str, category: str) -> dict:
    turns = []
    for t in item["caller_turns"]:
        if t.get("timing") == "silence" or (not t.get("say") and t.get("silence_s")):
            turns.append({"say": "", "silence_s": float(t.get("silence_s") or 6)})
        elif t.get("timing") == "during_agent":
            turns.append({"say": t["say"], "timing": "during_agent"})
        else:
            turns.append({"say": t["say"]})
    return {"id": sid, "description": item["description"], "caller_turns": turns,
            "inject": json.loads(item.get("inject") or "{}"), "expected": json.loads(item.get("expected") or "{}"),
            "must_not": item.get("must_not") or [],
            "_generated": {"category": category, "why_expected": item.get("why_expected", "")}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=48, help="number of scenarios (spread over the categories)")
    ap.add_argument("--out", default="generated_scenarios")
    ap.add_argument("--holdout", type=float, default=0.4, help="share kept in holdout/")
    ap.add_argument("--model", default="openai:gpt-4.1-mini", help="LLM that writes the scenarios")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")
    from runtime.config import load_config
    from runtime.call.pipeline import make_nlu
    import httpx
    llm = make_nlu(load_config(), args.model)
    llm.http = httpx.Client(timeout=90)      # offline work: not the live-call 3 s deadline
    per = max(1, round(args.n / len(CATEGORIES)))
    out = Path(args.out)
    written: list[tuple[Path, dict]] = []
    n = 0
    for ci, cat in enumerate(CATEGORIES):
        items, seen = [], []
        while len(items) < per:                       # 2 per request: replies stay well under the token limit
            ask = min(2, per - len(items))
            user = (f"Category: {cat}\nWrite {ask} different scenarios in this category"
                    + (f", different from these already written: {'; '.join(seen)}" if seen else "") +
                    '. Return JSON {"scenarios": [...]}; "inject" and "expected" are JSON objects written as strings.')
            try:
                got = json.loads(llm.compose(BRIEF, user, SCHEMA) or "{}").get("scenarios", [])[:ask]
            except Exception as e:
                print(f"  category {ci + 1}: a request failed ({type(e).__name__}: {str(e)[:80]})")
                break
            if not got:
                break
            items += got
            seen += [g.get("description", "")[:80] for g in got]
        data = {"scenarios": items}
        for item in data.get("scenarios", [])[:per]:
            n += 1
            suffix = re.sub(r"[^a-z0-9_]+", "_", item.get("id_suffix", "case").lower()).strip("_")[:40]
            sid = f"G{n:02d}_{suffix}"
            try:
                doc = to_yaml(item, sid, cat)
            except (json.JSONDecodeError, KeyError, TypeError) as e:
                print(f"  {sid}: skipped, bad JSON ({e})")
                continue
            written.append((Path(f"{sid}.yaml"), doc))
        print(f"  category {ci + 1}/{len(CATEGORIES)}: {len(data.get('scenarios', []))} written")
    rng = random.Random(args.seed)
    rng.shuffle(written)
    k = round(len(written) * args.holdout)
    ok = 0
    for i, (name, doc) in enumerate(written):
        folder = out / ("holdout" if i < k else "dev")
        folder.mkdir(parents=True, exist_ok=True)
        meta = doc.pop("_generated")
        text = (f"# generated by harness/generate.py ({args.model}); category: {meta['category']}\n"
                f"# why expected: {meta['why_expected']}\n" + yaml.safe_dump(doc, allow_unicode=True, sort_keys=False))
        path = folder / name
        path.write_text(text, encoding="utf-8")
        try:
            load_scenario(path)
            ok += 1
        except ScenarioError as e:
            print(f"  {path}: invalid ({e}); removed")
            path.unlink()
    print(f"{ok} scenarios written to {out}/dev and {out}/holdout ({k} held out)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
