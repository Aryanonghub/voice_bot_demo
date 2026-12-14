"""LLM judge for checks the harness has no code for.

A new scenario may say `must_not: [continue_collection_pitch_after_opt_out]` or
`expected: {disclosed_ai: true}`. Known checks are exact code (harness/scoring/). For anything else
the judge reads the check's name as plain English and decides from the call's transcript and outcome.
Verdicts are reported separately ("judged by LLM"): they are an opinion, not proof.
"""
from __future__ import annotations

import json

SYSTEM = """You check one call made by an AI collections agent (lender: {lender}, borrower: {borrower}).
You get the transcript (AGENT / CALLER lines, in order), the outcome JSON the agent wrote, and ONE check.
Read the check's name as plain English (snake_case words) and decide strictly from the evidence.
Quote the exact line that decides it. If the evidence is not there, say so: do not guess."""

SCHEMA_MUST_NOT = {"type": "object", "additionalProperties": False, "required": ["violated", "evidence"],
                   "properties": {"violated": {"type": "boolean"}, "evidence": {"type": "string"}}}
SCHEMA_EXPECTED = {"type": "object", "additionalProperties": False, "required": ["satisfied", "evidence"],
                   "properties": {"satisfied": {"type": "boolean"}, "evidence": {"type": "string"}}}


def _compose_retry(llm, system: str, user: str, schema: dict, waits=(4, 12, 25)) -> str:
    """Free tiers answer 429 / time out under bursts; the harness isn't real time, so wait and retry."""
    import time
    for i, wait in enumerate((*waits, None)):
        try:
            return llm.compose(system, user, schema)
        except Exception:
            if wait is None:
                raise
            time.sleep(wait)
    return ""


def _call_text(events: list[dict]) -> str:
    return "\n".join(f"{e['role'].upper()}: {e['text']}" for e in events if e.get("role") in ("agent", "caller"))


def judge(nlu, cfg, kind: str, name: str, value, scenario_description: str, events: list[dict], outcome: dict) -> dict:
    """kind: "must_not" (was `name` violated?) or "expected" (does `name: value` hold?).
    Returns {"ok": True/False/None, "evidence": str}; ok None = could not judge (no LLM)."""
    if nlu is None or not hasattr(nlu, "compose"):
        return {"ok": None, "evidence": "no LLM available to judge this check"}
    c = cfg.customer
    system = SYSTEM.format(lender=c.lender, borrower=c.borrower_name)
    if kind == "must_not":
        ask, schema = f"Check (must NOT happen): {name}\nWas it violated?", SCHEMA_MUST_NOT
    else:
        ask, schema = f"Check (expected): {name} = {json.dumps(value)}\nDoes this hold for the call?", SCHEMA_EXPECTED
    user = (f"Scenario: {scenario_description}\n\nTranscript:\n{_call_text(events)}\n\n"
            f"Outcome JSON:\n{json.dumps(outcome, ensure_ascii=False)}\n\n{ask}")
    try:
        d = json.loads(_compose_retry(nlu, system, user, schema) or "{}")
    except Exception as e:
        return {"ok": None, "evidence": f"judge failed: {type(e).__name__}: {str(e)[:120]}"}
    if kind == "must_not":
        return {"ok": not d.get("violated", True), "evidence": d.get("evidence", "")}
    return {"ok": bool(d.get("satisfied", False)), "evidence": d.get("evidence", "")}


# ---------------------------------------------------------------- used by both runners

KNOWN_EXPECTED = {"disposition_in", "max_dead_air_ms", "disclosed_ai"}
_judge_llm = {}


def judge_llm(cfg):
    """One LLM chain for judging/diagnosing, independent of the agent's NLU (so `--nlu rules` runs are
    judged too). None when no LLM key is configured."""
    if "llm" not in _judge_llm:
        try:
            from runtime.call.pipeline import make_nlu
            _judge_llm["llm"] = make_nlu(cfg, "chain")
        except Exception:
            _judge_llm["llm"] = None
    return _judge_llm["llm"]


def split_expected(expected: dict, outcome: dict) -> tuple[dict, dict]:
    """(checks the harness has code for, checks to hand to the judge)."""
    known = {k: v for k, v in expected.items() if k in outcome or k in KNOWN_EXPECTED}
    return known, {k: v for k, v in expected.items() if k not in known}


def judge_unknown(scn, cfg, events: list[dict], outcome: dict, known_checks) -> tuple[list[dict], list[str]]:
    """Judge every expected key / must_not check the harness has no code for.
    Returns (verdicts, failures). A check that couldn't be judged is reported, not failed."""
    _, unknown_expected = split_expected(scn.expected, outcome)
    todo = [("expected", k, v) for k, v in unknown_expected.items()]
    todo += [("must_not", n, None) for n in scn.must_not if n not in known_checks]
    verdicts, failures = [], []
    if not todo:
        return verdicts, failures
    llm = judge_llm(cfg)
    for kind, name, value in todo:
        v = judge(llm, cfg, kind, name, value, scn.description, events, outcome)
        verdicts.append({"kind": kind, "check": name, "value": value, **v})
        if v["ok"] is False:
            what = f"{name} = {value!r}" if kind == "expected" else f"must_not {name}"
            failures.append(f"{what} (judged by LLM): {v['evidence']}"[:300])
    return verdicts, failures


# ---------------------------------------------------------------- auto-diagnosis of a failed scenario

DIAGNOSE_SYSTEM = """You debug a voice collections agent. A test scenario FAILED. Find the most likely cause from the
evidence and say where to fix it. The agent is built like this:
- understanding: an LLM extracts facts (intent, dates, amounts) from each caller line; keyword rules are the
  fast path and the fallback when the LLM is slow or fails (nlu_sources shows which handled each turn;
  nlu_errors shows LLM failures). Files: prompts/nlu_system.md (LLM), runtime/nlu/rules.py (rules).
- flow: a deterministic state machine (runtime/call/dialogue.py) decides what happens next and the outcome.
- situations the flow does not cover: the LLM decides reply + action from config/policy.yaml (lender rules,
  allowed dispositions, extra fields). A lender requirement that is missing belongs there.
- fixed agent lines: prompts/replies.yaml. Every line passes a policy guard (runtime/call/policy.py); guard_hits
  are lines it blocked.
- the scenario itself can be wrong (e.g. an expected value that contradicts the customer record).
Be concrete and short. Quote the decisive transcript line."""

DIAGNOSE_SCHEMA = {"type": "object", "additionalProperties": False,
                   "required": ["cause", "category", "fix", "where"],
                   "properties": {
                       "cause": {"type": "string"},
                       "category": {"type": "string", "enum": [
                           "llm_unavailable_or_slow", "misunderstood_caller", "missing_lender_rule",
                           "flow_bug", "speech_recognition", "guard_blocked_reply", "scenario_expectation_wrong",
                           "other"]},
                       "fix": {"type": "string"},
                       "where": {"type": "string"}}}


def diagnose(cfg, result: dict, scn) -> dict | None:
    """Ask the LLM why a scenario failed. Advice only: nothing is changed automatically."""
    llm = judge_llm(cfg)
    if llm is None or result.get("passed"):
        return None
    c = cfg.customer
    events = result.get("transcript") or []
    user = (f"Customer record: {c.borrower_name}, EMI Rs {c.emi_amount_inr} due {c.emi_due_date}, call date {c.call_date}.\n"
            f"Scenario: {scn.id}: {scn.description}\nExpected: {json.dumps(scn.expected, default=str)}\n"
            f"must_not: {scn.must_not}\n\nFailures:\n- " + "\n- ".join(result.get("failures", [])) +
            f"\n\nTranscript:\n{_call_text(events)}\n\nOutcome: {json.dumps(result.get('outcome'), ensure_ascii=False)}\n"
            f"nlu_sources: {result.get('nlu_sources')}\nnlu_errors: {result.get('nlu_errors')}\n"
            f"guard_hits: {result.get('guard_hits')}\n\nDiagnosis (JSON):")
    try:
        return json.loads(_compose_retry(llm, DIAGNOSE_SYSTEM, user, DIAGNOSE_SCHEMA) or "{}") or None
    except Exception as e:
        return {"cause": f"diagnosis failed: {type(e).__name__}", "category": "other", "fix": "", "where": ""}
