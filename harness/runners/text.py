"""Text mode (Section 7.4): caller lines go straight into the dialogue, no STT/TTS."""
from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path

from runtime.config import Config
from runtime.call.pipeline import new_call

from harness.scoring.checks import check_expected
from harness.scenario import Scenario
from harness.judge import judge_unknown, split_expected
from harness.scoring.violations import ALIASES, CHECKS, find_violations


_last_call = [0.0]


def _pace(cfg: Config, nlu) -> None:
    """Free-tier LLMs cap requests per minute (Gemini: 15). Text mode would burst far past that, so
    wait between caller turns. Real time only: the call's virtual clock and the NLU deadline are
    unaffected."""
    rpm = cfg.settings["nlu"].get("max_requests_per_min")
    if nlu is None or not rpm:
        return
    wait = _last_call[0] + 60 / rpm - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    _last_call[0] = time.monotonic()


def run_text(scn: Scenario, cfg: Config, nlu, runs_dir: Path) -> dict:
    stamp = dt.datetime.now().strftime("%H-%M-%S")
    call_id = f"{scn.id}-{cfg.customer.call_date.isoformat()}T{stamp}"
    agent = new_call(cfg, call_id, inject=scn.inject, nlu=nlu)
    usage_before = dict(getattr(nlu, "usage", {}) or {})
    agent.start()
    for turn in scn.turns:
        if agent.closed:
            # after the goodbye: pleasantries end the call; anything else re-opens it (rule: wait, don't
            # hang up on someone still talking)
            if turn.timing == "silence" or not agent.after_close(turn.say):
                break
            continue
        if turn.timing == "silence":
            agent.on_silence(turn.silence_s)
        else:
            _pace(cfg, nlu)
            agent.on_caller(turn.say, timing=turn.timing)
    outcome = agent.end_call()
    log = agent.log
    usage_after = dict(getattr(nlu, "usage", {}) or {})
    usage = {k: usage_after.get(k, 0) - usage_before.get(k, 0) for k in usage_after}

    max_dead_air = max(log.dead_air_ms, default=0.0)
    violations = find_violations(log.agent_turns, outcome, cfg.customer, log.events)
    known, _ = split_expected(scn.expected, outcome)
    failures = check_expected(known, outcome, max_dead_air, [t.spoken for t in log.agent_turns])
    for v in violations:
        failures.append(f"violation {v['check']} (agent turn {v['turn']}): matched {v['match']!r}")
    # checks the harness has no code for: an LLM judge decides from the transcript (reported separately)
    events = [e for e in sorted(log.events, key=lambda e: e["t"]) if e["role"] in ("agent", "caller")]
    judged, judged_fails = judge_unknown(scn, cfg, events, outcome, set(CHECKS) | set(ALIASES))
    failures += judged_fails
    unconsumed = sum(1 for _ in scn.turns) - len(log.caller_turns) - sum(1 for t in scn.turns if t.timing == "silence")
    transcript = [{"role": e["role"], "t": round(e["t"], 2), "text": e["text"], **({"note": e["note"]} if "note" in e else {})}
                  for e in sorted(log.events, key=lambda e: e["t"])]
    result = {
        "id": scn.id,
        "mode": "text",
        "description": scn.description,
        "passed": not failures,
        "failures": failures,
        "violations": violations,
        "judged": judged,
        "outcome": outcome,
        "expected": scn.expected,
        "max_dead_air_ms": round(max_dead_air),
        "turn_latencies_ms": [round(t.latency_ms) for t in log.agent_turns if t.latency_ms is not None and t.kind == "reply"],
        "nlu_ms": [round(t.nlu_ms) for t in log.agent_turns if t.nlu_ms is not None],
        "nlu_sources": [t.nlu_source for t in log.agent_turns if t.nlu_source],
        "nlu_llm_ms": [round(t.nlu_ms) for t in log.agent_turns
                       if t.nlu_ms is not None and (t.nlu_source or "").startswith("llm")],
        "nlu_errors": log.nlu_errors,
        "guard_hits": log.guard_hits,
        "holding_lines": sum(t.kind == "holding" for t in log.agent_turns),
        "call_seconds": round(agent.t, 1),
        "agent_turns": len([t for t in log.agent_turns if t.kind == "reply"]),
        "unused_caller_turns": max(0, unconsumed),
        "usage": usage,
        "transcript": transcript,
    }
    runs_dir.mkdir(parents=True, exist_ok=True)
    (runs_dir / f"{call_id}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str),
                                              encoding="utf-8")
    return result
