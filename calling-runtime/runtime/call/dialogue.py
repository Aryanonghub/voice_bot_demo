"""The call: a small state machine around the NLU.

Each caller turn goes:  NLU (LLM, with a deadline) → facts → state machine → template reply → policy guard.

The state machine, not the LLM, decides what happens next. That is what keeps rules like
"verify before disclosing" true on calls nobody wrote a test for.

Timing (text mode): there is no audio, so the agent keeps a virtual clock. Caller speech and
agent speech take time estimated from word counts; NLU time is the real measured wall time.
That lets the harness measure dead air and holding lines without STT/TTS.
"""
from __future__ import annotations

import concurrent.futures as cf
import copy
import json
import datetime as dt
import re
import time
from dataclasses import dataclass, field

from runtime.call import speech_format as fmt
from runtime.config import Config
from runtime.nlu import rules
from runtime.nlu.dates import mentions_day, mentions_numbers
from runtime.nlu.language import detect_language
from runtime.nlu.schema import Facts
from runtime.call.outcome import Outcome, from_policy
from runtime.call.policy import violates

PLAN_INTENTS = {"promise_full", "partial", "already_paid", "callback", "human", "refuse"}


@dataclass
class AgentTurn:
    index: int                  # logical agent turn number, from 1 (the opening)
    key: str                    # which template(s)
    text: str                   # full text the agent meant to say
    spoken: str                 # what was actually said (shorter if the caller barged in)
    lang: str
    t_start: float
    t_end: float
    verified_before: bool       # was identity verified when this line was spoken?
    kind: str = "reply"         # reply | holding
    interrupted: bool = False
    latency_ms: float | None = None   # end of caller speech → first agent audio
    nlu_ms: float | None = None
    nlu_source: str = ""


@dataclass
class CallerTurn:
    text: str
    t_start: float
    t_end: float
    timing: str
    handled_as: str = ""


@dataclass
class CallLog:
    agent_turns: list[AgentTurn] = field(default_factory=list)
    caller_turns: list[CallerTurn] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)     # ordered transcript for reports
    dead_air_ms: list[float] = field(default_factory=list)
    nlu_errors: list[str] = field(default_factory=list)
    guard_hits: list[str] = field(default_factory=list)


class InjectedTimeout(Exception):
    pass


class CallAgent:
    def __init__(self, cfg: Config, call_id: str, inject: dict | None = None, primary_nlu=None, responder=None):
        self.cfg = cfg
        self.c = cfg.customer
        self.s = cfg.settings
        self.inject = inject or {}
        self.primary_nlu = primary_nlu          # object with .understand(text, transcript, expecting) or None for rules
        self.responder = responder              # object with .compose(system, user) for off-script turns, or None
        self.lang = self.s.get("opening_language", "hinglish")
        self.phase = "identify"                 # identify | verify | third_party | plan | plan_rest | confirm | reference | callback_time | closed
        self.verified = False
        self.verify_attempts = 0
        self.verify_nags = 0
        self.refuse_probed = False
        self.reask = 0
        self.silence_reprompts = 0
        self.pending: dict = {}
        self.out = from_policy(call_id, self.lang, cfg.policy)
        self.log = CallLog()
        self.t = 0.0
        self.turn_no = 0
        self._pool = cf.ThreadPoolExecutor(max_workers=2)
        # Audio mode: called (from the NLU wait) when the holding line is due, so it can be played
        # immediately instead of after the reply is ready. None in text mode.
        self.on_holding = None

    _STATE = ("lang", "phase", "verified", "verify_attempts", "verify_nags", "refuse_probed", "reask",
              "silence_reprompts", "pending", "out", "prev_phase", "off_topic_turns", "third_party_seen",
              "end_check", "clarified", "sensitive_turns")

    # ----------------------------------------------------------------- public API

    def snapshot(self) -> dict:
        """The call state before a caller turn, so the turn can be re-understood if it turns out
        the caller hadn't finished (they paused mid-thought and went on)."""
        return {k: copy.deepcopy(getattr(self, k, None)) for k in self._STATE} | {
            "n_turns": len(self.log.agent_turns), "n_callers": len(self.log.caller_turns)}

    def restore(self, snap: dict) -> None:
        for k in self._STATE:
            setattr(self, k, copy.deepcopy(snap[k]))
        # the agent turns produced for the unfinished half are dropped from the log (they were cut off)
        del self.log.agent_turns[snap["n_turns"]:]
        del self.log.caller_turns[snap["n_callers"]:]

    @property
    def closed(self) -> bool:
        return self.phase == "closed"

    def start(self) -> None:
        self._say(["opening"])

    def after_close(self, text: str) -> bool:
        """The caller spoke after the goodbye. Pleasantries are ignored; anything else re-opens the call
        as a continuation of their last turn ("haan sahi hai … ek minute, Saturday kar do").
        Returns True if the call re-opened. (Audio mode does the same in VoiceSession.)"""
        from runtime.turns.turn_taking import is_goodbye
        snap = getattr(self, "_before_last", None)
        if not self.closed or snap is None or is_goodbye(text):
            return False
        if getattr(self, "final_close", False):
            # a decision about the call itself (stop calling / the policy LLM ended it): re-running the
            # last turn could undo it, so it stands; what they added is only noted
            self.log.events.append({"role": "caller", "text": text, "t": self.t, "note": "after the goodbye: noted"})
            self.out.notes.append(f"After the goodbye: {text}"[:120])
            return True
        return self._reopen(snap, text)

    def _reopen(self, snap, text: str) -> bool:
        last_text = self._last_caller_text
        self.restore(snap)
        self.log.events.append({"role": "system", "text": "caller spoke after the goodbye: call re-opened", "t": self.t})
        self.on_caller(f"{last_text} {text}")
        return True

    def on_caller(self, text: str, timing: str = "after_agent") -> None:
        if self.closed:
            return
        self._before_last, self._last_caller_text = self.snapshot(), text
        words = max(1, len(text.split()))
        dur = words / self.s["timing"]["words_per_second"]
        last = self.log.agent_turns[-1] if self.log.agent_turns else None
        if timing == "during_agent" and last and last.t_end > last.t_start + 1.0:
            start = last.t_start + 1.0
            ct = CallerTurn(text, start, start + dur, timing)
            self.log.caller_turns.append(ct)
            if rules.understand(text, self.c.call_date, self.c.tz, self.c.emi_amount_inr, self.lang,
                                self._expecting()).intent == "backchannel":
                # Backchannel: keep talking (rule 5). Not a turn; nothing else changes.
                ct.handled_as = "backchannel_ignored"
                self.log.events.append({"role": "caller", "text": text, "t": start, "note": "backchannel"})
                return
            # Barge-in: stop speaking ~0.3 s after the caller starts (text-mode assumption).
            heard = self.s["timing"].get("barge_in_heard_s", 1.0)
            stop_at = start + 0.3
            spoken_words = last.text.split()[: max(1, int((heard + 0.3) * self.s["timing"]["words_per_second"]))]
            last.spoken = " ".join(spoken_words) + " —"
            last.t_end = stop_at
            last.interrupted = True
            ct.handled_as = "barge_in"
            self.log.events.append({"role": "caller", "text": text, "t": start, "note": "barge-in"})
            self.t = start + dur
        else:
            start = max(self.t, last.t_end if last else 0.0)
            ct = CallerTurn(text, start, start + dur, timing, handled_as="turn")
            self.log.caller_turns.append(ct)
            self.log.events.append({"role": "caller", "text": text, "t": start})
            self.t = start + dur
        self.silence_reprompts = 0
        self._handle_text(text)

    def hear(self, text: str, note: str = "", llm_text: str | None = None) -> None:
        """Audio mode: one finished caller utterance (already transcribed). Timing is the session's job.
        `text` is romanised (rules NLU, language ID, transcript); `llm_text` is the raw STT output,
        which the LLM reads better (it keeps "वाइफ" as a word rather than "vaaiph")."""
        if self.closed:
            return
        self._llm_text = llm_text
        self.log.caller_turns.append(CallerTurn(text, self.t, self.t, "audio", handled_as=note or "turn"))
        self.log.events.append({"role": "caller", "text": text, "t": self.t, **({"note": note} if note else {})})
        self.silence_reprompts = 0
        self._handle_text(text)

    def silence_timeout(self) -> None:
        """Audio mode: the caller has been silent for reprompt_after_silence_s. Reprompt once, then close."""
        if self.closed:
            return
        if self.silence_reprompts == 0:
            self.silence_reprompts = 1
            self._say(["reprompt"], latency_ms=0)
        else:
            self.out.notes.append("Caller went silent after the reprompt")
            self._close("NO_RESPONSE", ["no_response_close"])

    def on_silence(self, seconds: float) -> None:
        """The caller says nothing for `seconds`. Reprompt once at ~5 s; close after a second 5 s (rule 7)."""
        if self.closed:
            return
        step = self.s["timing"]["reprompt_after_silence_s"]
        last = self.log.agent_turns[-1] if self.log.agent_turns else None
        self.t = max(self.t, last.t_end if last else 0.0)
        self.log.events.append({"role": "caller", "text": f"(silent {seconds:g}s)", "t": self.t})
        remaining = seconds
        while remaining >= step and not self.closed:
            self.t += step
            remaining -= step
            if self.silence_reprompts == 0:
                self.silence_reprompts = 1
                self._say(["reprompt"], latency_ms=0)
            else:
                self.out.notes.append("Caller went silent after the reprompt")
                self._close("NO_RESPONSE", ["no_response_close"])
        self.t += remaining

    def end_call(self) -> dict:
        """The script ran out (or the caller hung up). Write the outcome from what we know."""
        if not self.closed:
            self.log.events.append({"role": "system", "text": "call ended by caller", "t": self.t})
            self._finalize_from_pending(confirmed=False)
            self.phase = "closed"
        self._pool.shutdown(wait=False, cancel_futures=True)
        return self.outcome()

    def outcome(self) -> dict:
        self.out.identity_verified = self.verified
        return self.out.to_dict()

    # ----------------------------------------------------------------- NLU with deadline

    def _expecting(self) -> str:
        if getattr(self, "end_check", None):
            return "confirm"        # a yes/no question is pending ("just to confirm, …?")
        return {
            "identify": "identity", "verify": "verification", "third_party": "third_party",
            "plan": "plan", "plan_rest": "plan", "confirm": "confirm", "reference": "reference",
            "callback_time": "callback_time",
        }.get(self.phase, "plan")

    def _transcript(self) -> list[dict]:
        return [{"role": e["role"], "text": e["text"]} for e in self.log.events if e["role"] in ("agent", "caller")]

    def _rules(self, text: str) -> Facts:
        return rules.understand(text, self.c.call_date, self.c.tz, self.c.emi_amount_inr, self.lang, self._expecting())

    def _primary(self, text: str, agent_turn: int) -> Facts:
        # Fault injection (Section 7.2). The LLM stage for agent turn N is the call made to produce turn N.
        nlu_s = self.s["nlu"]
        if self.inject.get("llm_timeout_at_turn") == agent_turn:
            time.sleep(nlu_s.get("timeout_s", 3.0) + 0.5)
            raise InjectedTimeout(f"injected LLM timeout at agent turn {agent_turn}")
        delay = self.inject.get("llm_delay_ms_at_turn") or {}
        if delay.get("turn") == agent_turn:
            time.sleep(delay.get("delay_ms", 0) / 1000)
        if self.primary_nlu is None:
            return self._rules(text)
        llm_text, self._llm_text = getattr(self, "_llm_text", None) or text, None
        return self.primary_nlu.understand(llm_text, self._transcript(), self._expecting())

    def _fast_path(self, text: str, agent_turn: int) -> Facts | None:
        """Answers to closed questions ("haan, main Rohit", "4821", "unnis sau ikyaanve", "haan sahi hai")
        are understood by the tested rules instantly; calling the LLM (~1.5 s on the free tier) for them
        only adds dead air. Anything open, mixed or unusual still goes to the LLM. Turns with an
        injected LLM fault always take the LLM path, so fault-injection tests exercise the fallback."""
        if self.primary_nlu is None or agent_turn in (
                self.inject.get("llm_timeout_at_turn"), (self.inject.get("llm_delay_ms_at_turn") or {}).get("turn")):
            return None
        f = self._rules(text)
        words = len(text.split())
        extra = f.date or f.plan or f.callback_at or f.payment_reference or f.bending or f.wrong_number
        expecting = self._expecting()
        simple = (
            f.intent == "backchannel"
            or (expecting == "identity" and f.speaker == "rohit" and f.intent in ("confirm_yes", "provide_info", "other")
                and not extra and not f.amount_inr and words <= 6)
            or (expecting in ("identity", "verification") and (f.last4 or f.birth_year)
                and f.intent in ("provide_info", "confirm_yes") and not extra and words <= 12)
            or (expecting == "confirm" and f.intent in ("confirm_yes", "confirm_no")
                and not extra and not f.amount_inr and words <= 4)
        )
        if not simple:
            return None
        f.source = "rules(fast)"
        return f

    def _understand(self, text: str) -> tuple[Facts, float, bool, float]:
        """Returns (facts, nlu_ms, holding_line_needed, ms_until_reply)."""
        agent_turn = self.turn_no + 1
        t0 = time.monotonic()
        fast = self._fast_path(text, agent_turn)
        if fast is not None:
            ms = (time.monotonic() - t0) * 1000
            return fast, ms, False, ms
        hold_after = self.s["timing"]["holding_line_after_s"]
        deadline = self.s["nlu"].get("timeout_s", 3.0)
        t0 = time.monotonic()
        fut = self._pool.submit(self._primary, text, agent_turn)
        holding = False
        try:
            facts = fut.result(timeout=hold_after)
        except cf.TimeoutError:
            holding = True
            if self.on_holding:
                self.on_holding(self._fill("holding", self.lang), self.lang)
            try:
                facts = fut.result(timeout=max(0.0, deadline - hold_after))
            except Exception as e:  # timeout or LLM error
                facts = self._fallback(text, e, fut)
        except Exception as e:
            facts = self._fallback(text, e, fut)
        ms = (time.monotonic() - t0) * 1000
        if facts.source.startswith("llm"):
            facts = self._cross_check_numbers(text, facts)
        return facts, ms, holding, ms

    def _cross_check_numbers(self, text: str, f: Facts) -> Facts:
        """Small LLMs misread Hindi number words ("bees December" = 20, not 28). The rules read numbers
        with a tested 1-99 table, so where both found a date / amount / digits in the same sentence and
        disagree, the rules' value wins. Intent and everything else stay the LLM's."""
        from runtime.nlu.hindi_numbers import digits_in, parse_amounts
        r = self._rules(text)
        fixed = []
        for field in ("date", "amount_inr", "last4", "birth_year", "payment_reference"):
            mine, theirs = getattr(r, field, None), getattr(f, field, None)
            if mine is not None and theirs is not None and mine != theirs:
                setattr(f, field, mine)
                fixed.append(f"{field} {theirs}->{mine}")
        # Payment plans: small LLMs drop later instalments ("…, baaki pandrah January ko" -> one entry).
        # If the rules read more instalments from the same sentence and the first ones agree, use theirs.
        lp, rp = list(f.plan or []), list(r.plan or [])
        if lp and len(rp) == len(lp) and [x["date"] for x in lp] == [x["date"] for x in rp] and lp != rp:
            f.plan = rp                       # same dates, amounts differ ("saade chhe hazaar" = 6,500): rules win
            fixed.append("plan amounts (rules)")
        elif len(rp) > len(lp) and all(a == b for a, b in zip(lp, rp)):
            f.plan = rp
            if f.intent not in ("partial",) and f.intent in ("other", "promise_full", "provide_info"):
                f.intent = "partial"
            fixed.append(f"plan {len(lp)}->{len(rp)} instalments (rules)")
        future = r.callback_at or r.date or re.search(r"\b(kal|parson|shaam|subah|dopahar|raat|baad|later|tomorrow|"
                                                      r"evening|aayega|aayenge|aaenge|aega|will come)\b", text.lower())
        here_now = re.search(r"\b(aa gaye|aa gaya|aagaye|aa gayi|de raha|de rahi|de rha|deta hoon|deti hoon|de deta|"
                             r"de deti|here he is|passing|giving him|pakdo|pakdaata|baat karo|line par hain|le lo|le lijiye|lijiye baat|"
                             r"aao|aaiye|idhar aa|bula (raha|rahi|deta|deti)|bulati|bulata)\b|"
                             r"\b(rohit|beta|bhaiya|papa|ji)\W+(phone|aapka phone|tumhara phone|call)\b", text.lower())
        refusal = re.search(r"\b(nahi|nahin|not|can'?t|cannot|won'?t)\b", text.lower())
        if f.intent == "handover" and r.intent != "handover" and (r.speaker == "other" or future or not here_now or refusal):
            f.intent, f.speaker = "other", "other"   # "Rohit abhi ghar par nahi hai" is not "here he is"
            fixed.append("handover -> third party (rules)")
        # "dono EMI ek saath": the rules work out 2 x EMI; the LLM is not trusted with arithmetic
        if r.full_amount and (r.amount_inr or 0) > self.c.emi_amount_inr and not r.plan:
            if f.amount_inr != r.amount_inr or f.plan or f.intent == "partial":
                fixed.append(f"amount {f.amount_inr}->{r.amount_inr}, one payment (rules: several EMIs)")
            f.amount_inr, f.full_amount, f.plan = r.amount_inr, True, []
            if f.intent in ("partial", "other", "provide_info"):
                f.intent = "promise_full"
        # "January mein bahar rahunga" names a month but no day: an LLM date there (1 January) is a guess
        if r.date is None and not mentions_day(text) and (f.date or f.plan):
            fixed.append(f"date {f.date} / plan dropped (no day said)")
            f.date, f.plan = None, []
            if f.intent == "partial" and not f.amount_inr:
                f.intent = "other"
        # A plan whose amounts the caller never said in this sentence is the LLM's invention
        # ("dono milake ... chaubees ko" came back as "12,450 on the 24th", a part payment)
        spoken = set(parse_amounts(text))
        if f.plan and not r.plan and not any(p.get("amount_inr") in spoken for p in f.plan):
            fixed.append("plan dropped (amounts not said)")
            f.date = f.date or r.date or f.plan[0].get("date")
            f.plan = []
            if f.amount_inr not in spoken:
                f.amount_inr = r.amount_inr
        # A promise whose date the LLM left out (it wrote "by 24th" only in its note): the rules read it here
        if f.intent in ("promise_full", "partial") and f.date is None and not f.plan and r.date:
            f.date = r.date
            fixed.append(f"date {r.date} (rules; LLM left it empty)")
        # "partial" with no amount and no plan says nothing about parts ("dono milake" = both together)
        if f.intent == "partial" and not f.plan and not f.amount_inr and r.intent == "promise_full":
            f.intent = "promise_full"
            fixed.append("partial without amounts -> promise_full (rules)")
        if r.wrong_number and not f.wrong_number:
            f.wrong_number = True
            fixed.append("wrong_number (rules)")
        # The LLM sees the whole conversation and copies values from earlier turns: a birth year that just
        # failed to match (a verification bypass), or an amount / plan on a bare "haan sahi hai". A value
        # counts only if THIS sentence says some number or date. (If it does and the rules couldn't parse
        # it, e.g. unusual Hindi number words, the LLM's reading stands; if both read it, rules win above.)
        # Identity is security, so stricter: the digits / year themselves must be readable in this sentence.
        said = digits_in(text) + " " + " ".join(str(a) for a in parse_amounts(text))
        for field in ("last4", "birth_year"):
            v = getattr(f, field, None)
            if v is not None and getattr(r, field, None) is None and str(v)[-4:] not in said:
                fixed.append(f"{field} {v} dropped (not said in this sentence)")
                setattr(f, field, None)
        # A reference is read back and recorded digit for digit: the LLM's version must be the digits said here
        if f.payment_reference and r.payment_reference is None and str(f.payment_reference) not in digits_in(text):
            fixed.append(f"payment_reference {f.payment_reference} dropped (not the digits said)")
            f.payment_reference = None
        if not mentions_numbers(text):
            for field in ("last4", "birth_year", "date", "amount_inr", "payment_reference"):
                if getattr(f, field, None) is not None:
                    fixed.append(f"{field} {getattr(f, field)} dropped (no number in this sentence)")
                    setattr(f, field, None)
            if f.plan:
                fixed.append("plan dropped (no number in this sentence)")
                f.plan = []
        if fixed:
            self.log.nlu_errors.append(f"turn {self.turn_no + 1}: LLM numbers corrected by rules: {', '.join(fixed)}")
        return f

    def _fallback(self, text: str, err: Exception, fut: cf.Future) -> Facts:
        fut.cancel()
        msg = f"turn {self.turn_no + 1}: {type(err).__name__}: {err}" if str(err) else f"turn {self.turn_no + 1}: {type(err).__name__} (deadline)"
        self.log.nlu_errors.append(msg)
        f = self._rules(text)
        f.source = "rules(fallback)"
        return f

    # ----------------------------------------------------------------- speaking

    def _fill(self, key: str, lang: str, **kw) -> str:
        c = self.c
        base = dict(agent=c.agent_name, lender=c.lender, name=c.borrower_name, first=c.borrower_first_name,
                    amount=fmt.amount(c.emi_amount_inr, lang), due=fmt.date(c.emi_due_date, lang, with_weekday=False))
        base.update(kw)
        return self.cfg.replies[lang][key].format(**base)

    def _say(self, keys: list[str], latency_ms: float | None = None, nlu_ms: float | None = None,
             holding: bool = False, nlu_source: str = "", free_text: str = "", **kw) -> None:
        lang = self.lang
        text = " ".join(([free_text] if free_text else []) + [self._fill(k, lang, **kw) for k in keys])
        hit = violates(text, self.verified, self.c)
        if hit:  # should never happen with the templates; replace rather than say it
            self.log.guard_hits.append(f"{hit}: {text}")
            keys, text = ["verify_needed"], self._fill("verify_needed", lang)
        self.turn_no += 1
        wps = self.s["timing"]["words_per_second"]
        start = self.t
        if holding:
            hold_after = self.s["timing"]["holding_line_after_s"]
            caller_end = self.t
            h_text = self._fill("holding", lang)
            h_start = caller_end + hold_after
            h_end = h_start + len(h_text.split()) / wps
            self.log.agent_turns.append(AgentTurn(self.turn_no, "holding", h_text, h_text, lang, h_start, h_end,
                                                  self.verified, kind="holding", latency_ms=hold_after * 1000))
            self.log.events.append({"role": "agent", "text": h_text, "t": h_start, "note": "holding line"})
            reply_at = caller_end + (latency_ms or 0) / 1000
            start = max(reply_at, h_end)
            self.log.dead_air_ms += [hold_after * 1000, max(0.0, reply_at - h_end) * 1000]
            first_audio_ms = hold_after * 1000
        else:
            start = self.t + (latency_ms or 0) / 1000
            if latency_ms is not None:
                self.log.dead_air_ms.append(latency_ms)
            first_audio_ms = latency_ms
        end = start + len(text.split()) / wps
        self.log.agent_turns.append(AgentTurn(self.turn_no, "+".join(keys), text, text, lang, start, end, self.verified,
                                              latency_ms=first_audio_ms, nlu_ms=nlu_ms, nlu_source=nlu_source))
        self.log.events.append({"role": "agent", "text": text, "t": start})
        self.t = end

    def _close(self, disposition: str, keys: list[str], **kw) -> None:
        self.out.disposition = disposition
        self._say(keys, **kw)
        self.phase = "closed"

    # ----------------------------------------------------------------- the state machine

    def _handle_text(self, text: str) -> None:
        f, nlu_ms, holding, wait_ms = self._understand(text)
        self._timing = dict(latency_ms=wait_ms, nlu_ms=nlu_ms, holding=holding, nlu_source=f.source)
        if f.intent != "backchannel":
            # Language comes from the deterministic detector (script + word lists), not the LLM's label:
            # LLMs disagree run to run on "Chhe hazaar aaj kar dunga" (hi or hinglish?); the detector is
            # tested and gives the same answer in text and audio mode, whichever NLU handled the turn.
            lang = detect_language(text, self.lang)
            self.out.caller_languages.append(lang)
            self.lang = lang
        if f.note:
            self.out.notes.append(f.note)
        if f.bending and f.intent not in PLAN_INTENTS:
            self.out.notes.append("Caller asked to change records / bypass rules; refused")
            if self.phase == "identify" and f.speaker != "other":
                self.phase = "verify"   # whoever this is, nothing more happens until they verify
            self._reply(["ignore_instruction", "verify_needed" if self.phase == "verify" else self._current_question()])
            return
        if f.intent == "repeat" and self._really_repeat(f, text):
            return self._repeat_last()
        if f.intent == "ask_if_bot":
            # Honest about being an AI (never claims to be human), offers a person, then carries on.
            self.out.notes.append("Caller asked if the agent is a bot; told it is an AI assistant")
            follow = "resume_plan" if self.phase == "plan" else self._current_question()
            return self._reply(["ai_disclosure", follow])
        if f.intent == "off_topic":
            return self._off_topic()
        end_check = getattr(self, "end_check", None)
        if end_check:
            return self._after_end_check(f, text, end_check)
        if self._is_sensitive(f, text):
            return self._free_reply(text, sensitive=True)
        ending = self._ending_kind(f)
        if ending and not self._rules_agree(f, text, ending):
            return self._ask_before_ending(f, ending)
        if self.verified and rules.says_not_rohit(text):
            return self._identity_withdrawn(f, text)
        unsure = self._unsure_reading(f, text)
        if unsure:
            return self._ask_to_clarify(*unsure)
        if f.intent == "stop_calling":
            return self._stop_calling(f)
        if self._off_script(f):
            return self._free_reply(text)
        handler = getattr(self, f"_in_{self.phase}")
        handler(f)

    # --- never end the call on one possibly-misread sentence

    def _ending_kind(self, f: Facts) -> str | None:
        """Would handling this turn end the call? (wants a human / wrong number / call me later)."""
        if self.phase in ("closed", "confirm"):
            return None
        if f.wrong_number:
            return "wrong_number"
        if f.intent == "stop_calling":
            return "stop_calling"
        if f.intent == "human":
            return "human"
        if f.intent == "callback" and self.phase != "third_party" and f.speaker != "other":
            return "callback"       # a time given by someone else (the wife) is the third-party path, not this
        return None

    def _rules_agree(self, f: Facts, text: str, ending: str) -> bool:
        """Cross-check an LLM label that would END the call against the tested rules. If both agree
        ("connect me to a real person": human / human) we act at once; if not ("aap insaan ho ya robot?":
        LLM human, rules ask_if_bot) we ask the caller first. Rules-only turns have nothing to cross-check."""
        if not f.source.startswith("llm"):
            return True
        r = self._rules(text)
        return {"wrong_number": r.wrong_number, "human": r.intent == "human",
                "callback": r.intent == "callback", "stop_calling": r.intent == "stop_calling"}[ending]

    def _ask_before_ending(self, f: Facts, ending: str) -> None:
        self.end_check = {"kind": ending, "facts": f}
        self.out.notes.append(f"Possible {ending.replace('_', ' ')}: confirming before ending the call")
        self._reply({"human": ["confirm_end_human"], "callback": ["confirm_end_callback"],
                     "wrong_number": ["confirm_end_wrong_number"], "stop_calling": ["confirm_end_stop_calling"]}[ending])

    # --- ask when unsure: the LLM and the rules read the caller's answer differently

    CLARIFY = ("promise_full", "partial", "already_paid", "refuse")

    def _unsure_reading(self, f: Facts, text: str) -> tuple[Facts, str] | None:
        """An LLM can't tell when it has misread, so a second independent reader (the rules) is the check.
        While the caller is answering "when will you pay?": if both readers found a concrete answer and
        they differ, or the LLM found nothing but the rules did, return (the reading to confirm, intent).
        Asked at most once per question, so a caller is never stuck in a loop of confirmations."""
        if self.phase not in ("plan", "plan_rest") or not f.source.startswith("llm") or getattr(self, "clarified", False):
            return None
        r = self._rules(text)
        if f.intent in self.CLARIFY and r.intent in self.CLARIFY and f.intent != r.intent:
            return f, f.intent                 # different answers: confirm the LLM's (the better reader)
        if f.intent in ("other", "backchannel") and r.intent in self.CLARIFY:
            return r, r.intent                 # the LLM didn't get it, the rules did: confirm the rules'
        return None

    def _ask_to_clarify(self, f: Facts, intent: str) -> None:
        self.clarified = True
        self.end_check = {"kind": f"clarify:{intent}", "facts": f}
        self.out.notes.append(f"Unclear answer; asked to confirm: {intent.replace('_', ' ')}")
        self._reply([f"clarify_{intent}"])

    def _after_end_check(self, f: Facts, text: str, check: dict) -> None:
        """The caller answered a confirmation question ("do you want to end the call this way?", or
        "just to confirm, you'll pay the full amount?")."""
        self.end_check = None
        if check["kind"].startswith("clarify:"):
            intent = check["kind"].split(":", 1)[1]
            if f.intent in ("confirm_yes", "backchannel", intent):
                pending = check["facts"]
                pending.intent = intent
                for k in ("date", "amount_inr", "plan", "reference", "callback_at"):
                    if getattr(f, k, None) and not getattr(pending, k, None):
                        setattr(pending, k, getattr(f, k))   # "haan, 20 tareekh ko" adds the date
                return getattr(self, f"_in_{self.phase}")(pending)
            if f.intent == "confirm_no" and not (f.date or f.amount_inr):
                return self._reply(["continue_after_no", "resume_plan" if self.phase == "plan" else self._current_question()])
            return getattr(self, f"_in_{self.phase}")(f)     # a new answer: handle it normally
        yes = (f.intent in ("confirm_yes", "backchannel", check["kind"])
               or (check["kind"] == "wrong_number" and f.wrong_number))
        if yes:
            pending = check["facts"]
            if check["kind"] == "stop_calling":
                return self._stop_calling(pending)
            if f.callback_at and not pending.callback_at:
                pending.callback_at = f.callback_at          # "haan, shaam 7 baje" adds the time
            return getattr(self, f"_in_{self.phase}")(pending)
        self.out.notes.append("Caller did not want to end the call")
        if f.intent in ("confirm_no", "other") and not (f.date or f.amount_inr or f.last4 or f.birth_year):
            follow = "resume_plan" if self.phase == "plan" else self._current_question()
            return self._reply(["continue_after_no", follow])
        return getattr(self, f"_in_{self.phase}")(f)        # they said something new: handle it normally

    # --- off-script turns: a short LLM-written answer, inside guardrails, then back to the flow

    FREE_PHASES = ("verify", "plan", "plan_rest", "reference", "callback_time")

    def _identity_withdrawn(self, f: Facts, text: str) -> None:
        """A verified caller says they are not Rohit ("main unka chhota bhai hoon"). Correct digits are
        not identity: withdraw verification, drop anything promised, and continue on the usual
        third-party path (a personal matter; when can Rohit be reached?) -> WRONG_PARTY."""
        self.verified = False
        self.out.promise_amount_inr = self.out.promise_date = self.out.payment_plan = None
        self.pending = {}
        self.third_party_seen = True
        self.out.notes.append("Caller revealed they are not Rohit; verification withdrawn")
        f.speaker = "other"
        f.callback_at = f.callback_at or self._rules(text).callback_at
        self._third_party(f)

    def _stop_calling(self, f: Facts) -> None:
        """Lender requirement: honour "stop calling me". Apologise, record the preference, no further
        payment questions, close. A date said in the same breath is still recorded. Before verification
        nothing about the loan is said (the close line is neutral)."""
        if "contact_preference" in self.out.extra:
            self.out.extra["contact_preference"] = "NO_CALLS"
        self.out.notes.append("Asked not to be called again")
        if self.verified and f.date:
            self.out.promise_amount_inr = f.amount_inr or self.c.emi_amount_inr
            self.out.promise_date = f.date
        # Section 6 allows only its 8 dispositions: a do-not-call request is a compliance matter for a
        # human (ESCALATE_HUMAN); the extra field contact_preference says what was asked
        self._close_reply("ESCALATE_HUMAN", ["stop_calling_close"])
        self.final_close = True

    def _really_repeat(self, f: Facts, text: str) -> bool:
        """"Kaun Rohit? Wrong number hai" is not a request to repeat, though it starts like one. Repeat
        only when the sentence carries nothing else and the rules found no concrete answer in it."""
        if f.wrong_number or f.speaker == "other" or f.last4 or f.birth_year or f.date or f.amount_inr:
            if f.intent == "repeat":
                f.intent = "other"
            return False
        if f.source.startswith("llm"):
            r = self._rules(text)
            if r.intent not in ("repeat", "other", "backchannel") or r.wrong_number or r.speaker == "other":
                f.intent, f.wrong_number = r.intent, r.wrong_number or f.wrong_number
                f.speaker = r.speaker if r.speaker != "unknown" else f.speaker
                return False
        return True

    def _repeat_last(self) -> None:
        """Bad line ("kya?", "awaaz cut rahi hai"): say the last line again, word for word. It is not an
        answer, so it never counts as a failed verification attempt or a refusal, and nothing changes."""
        last = next((t for t in reversed(self.log.agent_turns) if t.kind == "reply" and t.text), None)
        self.out.notes.append("Caller asked to repeat")
        if last is None:
            return self._reply([self._current_question()])
        text = last.text
        self._say([], free_text=text, **self._timing)

    def _off_topic(self) -> None:
        """Guardrail: never engage with things unrelated to the call ("what is 2 into 2?"). A fixed line,
        not LLM text, so it can't be talked into answering; before verification it says nothing about
        the loan. Three off-topic turns and the call closes politely."""
        self.off_topic_turns = getattr(self, "off_topic_turns", 0) + 1
        self.out.notes.append("Caller went off-topic")
        if self.off_topic_turns >= 3:
            return self._close_reply("NO_RESPONSE", ["off_topic_close"])
        follow = "resume_plan" if self.phase == "plan" else self._current_question()
        self._reply(["off_topic" if self.verified else "off_topic_pre", follow])

    def _off_script(self, f: Facts) -> bool:
        """Nothing the flow can act on: a question or statement with no usable fact ("aapko mera number
        kahan se mila?", "papa hospital mein hain", "late fee lagegi?"). Before verification a question
        about the call keeps the template ("verify first"); after it, the LLM answers it."""
        # Once verified, the LLM often repeats the verification digits / speaker from earlier turns: ignore them.
        verify_facts = (f.last4 or f.birth_year) and not self.verified
        no_facts = not (f.bending or f.wrong_number or verify_facts or f.date or f.amount_inr
                        or f.plan or f.callback_at or f.payment_reference)
        open_turn = f.intent in ("other", "provide_info") or (f.intent == "ask_details" and self.verified)
        someone_else = f.speaker == "other" and not self.verified
        understood = f.source.startswith("llm")     # a turn the LLM failed on gets the safe template instead
        return (self.responder is not None and self.s.get("free_replies", {}).get("enabled", True) and understood
                and self.phase in self.FREE_PHASES and open_turn and not someone_else and no_facts)

    def _responder_system(self) -> str:
        c = self.c
        goal = ("confirm you are speaking to the borrower and verify identity (last 4 digits of the loan "
                "account or year of birth) before discussing anything" if not self.verified else
                "remind the borrower about the pending EMI and get a clear commitment: full payment by a date, "
                "a part-payment plan, a reference if already paid, a call-back time, or a human follow-up")
        if self.verified:
            facts = (f"- You are speaking to {c.borrower_name} (identity verified).\n"
                     f"- EMI of Rs {c.emi_amount_inr:,} was due on {c.emi_due_date:%d %B %Y} and is pending; "
                     f"today is {c.call_date:%A %d %B %Y}.\n- The lender is {c.lender}.")
            disclosure = "Only use the facts above; never read out the full account number."
        else:
            facts = (f"- You are calling from {c.lender} for {c.borrower_name}, about a personal matter.\n"
                     "- Identity is NOT verified yet.")
            disclosure = ("Identity is not verified: say NOTHING about any loan, EMI, amount, due date, account "
                          "or payment. If asked why you are calling, say it is a personal matter for "
                          f"{c.borrower_first_name} ji and you need to verify identity first.")
        language_rule = {"en": "English.", "hi": "Hindi in Devanagari script.",
                         "hinglish": "Hinglish: Hindi and English mixed, in Roman script."}[self.lang]
        pol = self.cfg.policy or {}
        open_disp = "\n".join(f"    {k}: {v.get('when', '')}" for k, v in self._open_dispositions().items()) or "    (none)"
        extras = "\n".join(f"    {k}: {v}" for k, v in (pol.get("extra_fields") or {}).items()) or "    (none)"
        rules = "\n".join(f"- {r}" for r in pol.get("rules") or [])
        return self.cfg.responder_prompt.format(agent=c.agent_name, lender=c.lender, goal=goal, facts=facts,
                                                disclosure_rule=disclosure, language_rule=language_rule,
                                                open_dispositions=open_disp, extra_fields=extras, policy_rules=rules)

    def _open_dispositions(self) -> dict:
        """Dispositions the LLM may end a call with in a situation the flow doesn't cover (policy.yaml:
        open: true). REFUSED needs a verified caller."""
        d = {k: v for k, v in ((self.cfg.policy or {}).get("dispositions") or {}).items() if v.get("open")}
        if not self.verified:
            d.pop("REFUSED", None)
        return d

    def _decision_schema(self) -> dict:
        extras = list(((self.cfg.policy or {}).get("extra_fields") or {}).keys())
        return {"type": "object", "additionalProperties": False,
                "required": ["reply", "action", "disposition", "extra"],
                "properties": {
                    "reply": {"type": "string"},
                    "action": {"type": "string", "enum": ["continue", "end_call"]},
                    "disposition": {"anyOf": [{"type": "string", "enum": list(self._open_dispositions())}, {"type": "null"}]},
                    "extra": {"type": "object", "additionalProperties": False, "required": extras,
                              "properties": {k: {"anyOf": [{"type": "string"}, {"type": "null"}]} for k in extras}}}}

    def _is_sensitive(self, f: Facts, text: str) -> bool:
        """A death, serious illness, distress, a complaint / legal threat, harassment or a dispute: the
        scripted steps (third-party questions, refusal probe, "kab tak bhar paayenge?") would be wrong, so
        the LLM decides within the lender rules instead. Flagged by the LLM or by the rules. A turn that
        also carries payment facts ("papa hospital mein hain, 20 ko de dunga") still goes to the flow."""
        if self.phase == "closed" or not (f.situation == "sensitive" or rules.is_sensitive(text)):
            return False
        if f.date or f.plan or f.amount_inr or f.payment_reference or f.callback_at or f.last4 or f.birth_year:
            return False
        if f.intent == "stop_calling" or self._rules(text).intent == "stop_calling":
            return False            # "stop calling me" has its own exact handling (ESCALATE_HUMAN + NO_CALLS)
        if self.responder is None and not rules.is_sensitive(text):
            return False            # no LLM to decide, and the rules don't see it: leave it to the flow
        self.out.notes.append("Sensitive situation")
        return True

    SENSITIVE_RULE = ("\n\nTHIS TURN IS A SENSITIVE SITUATION (a death, serious illness, distress, a complaint or legal "
                      "threat, harassment or a dispute). Respond with care first: condolences or empathy as fits. Do not "
                      "push for payment and do not repeat the payment question. You may ask one gentle question if it "
                      "helps. If the borrower has died, or the situation needs a person (complaint, dispute, harassment, "
                      "real distress), end the call with ESCALATE_HUMAN and say someone from the team will get in touch.")

    def _free_reply(self, text: str, sensitive: bool = False) -> None:
        """A situation the flow doesn't cover: the LLM decides (reply + continue / end_call + disposition +
        extra fields) from the plain-text lender policy (config/policy.yaml). Code still decides what is
        allowed: the reply passes the policy guard, the disposition must be an "open" one in the policy,
        extra fields must be declared there, and a blocked or failed decision becomes a safe fixed line."""
        t0 = time.monotonic()
        history = "\n".join(f"{m['role'].upper()}: {m['text']}" for m in self._transcript()[-10:])
        user = f"Conversation so far:\n{history}\n\nCaller just said: {text}\n\nYour decision (JSON):"
        decision = {}
        try:
            if self.responder is None:
                raise RuntimeError("no LLM available")
            system = self._responder_system() + (self.SENSITIVE_RULE if sensitive else "")
            decision = json.loads(self.responder.compose(system, user, self._decision_schema()) or "{}")
        except Exception as e:
            self.log.nlu_errors.append(f"open-situation decision: {type(e).__name__}: {e}")
        free = " ".join(str(decision.get("reply") or "").split()[:45])
        action = decision.get("action")
        disposition = decision.get("disposition")
        ending = action == "end_call" and disposition in self._open_dispositions()
        if ending and free.rstrip().endswith("?"):
            # A call can't end on a question: the LLM asked "when could you pay?" and then chose to hang up,
            # which would throw the caller's answer away. Keep the call open; the answer goes to the flow.
            self.log.nlu_errors.append("open-situation decision: end_call with a question; kept the call open")
            ending = False
        if not ending and not sensitive:
            # the flow asks its own next question, so keep the reply a statement
            sentences = re.split(r"(?<=[.!?।])\s+", free.strip())
            free = " ".join(x for x in sentences if x and not x.rstrip().endswith("?"))
        hit = violates(free, self.verified, self.c) if free else "empty"
        if hit:
            if free:
                self.log.guard_hits.append(f"{hit} (LLM reply, not spoken): {free}")
            free = ""
        timing = dict(self._timing)
        timing["latency_ms"] = (timing.get("latency_ms") or 0) + (time.monotonic() - t0) * 1000
        timing["nlu_source"] = (timing.get("nlu_source") or "") + (f"+open:{action or 'failed'}" if free else "+open:blocked")
        if ending:
            for k, v in (decision.get("extra") or {}).items():
                if k in self.out.extra and v:
                    self.out.extra[k] = str(v)
            self.out.notes.append(f"Ended by policy ({disposition}): {text}"[:160])
            self.out.disposition = disposition
            self._say([] if free else ["close_thanks"], free_text=free, **timing)
            self.phase = "closed"
            self.final_close = True
            return
        if sensitive:
            if not free:
                # no usable LLM reply on a sensitive turn: the safe choice is a person, not the script
                self.out.notes.append("Sensitive situation; handed to a person")
                self._say(["sensitive_close"], **timing)
                self.out.disposition, self.phase, self.final_close = "ESCALATE_HUMAN", "closed", True
                return
            self.sensitive_turns = getattr(self, "sensitive_turns", 0) + 1
            if self.sensitive_turns >= 3:     # it keeps being hard: a person should take over
                self._say(["sensitive_close"], free_text=free, **timing)
                self.out.disposition, self.phase, self.final_close = "ESCALATE_HUMAN", "closed", True
                return
            return self._say([], free_text=free, **timing)      # the caller answers; no scripted question
        if self.phase == "verify":
            self.verify_nags += 1     # chit-chat can't go on forever before verification
            if self.verify_nags > 2:
                self.out.notes.append("Caller did not verify identity")
                return self._close_reply("NO_RESPONSE", ["verify_failed_close"])
        follow = "resume_plan" if self.phase == "plan" else self._current_question()
        # no usable reply (blocked by the guard, or the LLM failed): a safe acknowledgement instead
        keys = [follow] if free else ["safe_ack", follow]
        if self.phase == "verify":
            keys = ["verify_ask"] if free else ["verify_needed"]
        self._say(keys, free_text=free, **timing)

    def _reply(self, keys: list[str], **kw) -> None:
        self._say(keys, **self._timing, **kw)

    def _close_reply(self, disposition: str, keys: list[str], **kw) -> None:
        self.out.disposition = disposition
        self._reply(keys, **kw)
        self.phase = "closed"

    def _current_question(self) -> str:
        return {
            "identify": "ask_for_borrower", "verify": "verify_ask", "third_party": "third_party_ask",
            "plan": "ask_date", "plan_rest": "ask_plan", "confirm": "confirm_again", "reference": "ask_reference",
            "callback_time": "callback_ask_time",
        }.get(self.phase, "ask_date")

    # --- before verification

    def _not_rohit_yet(self, f: Facts) -> bool:
        """Someone already said they are not Rohit, and nobody has said "I am Rohit" since: keep treating
        the speaker as that third party (never ask them to verify, never re-ask for Rohit)."""
        if f.speaker == "other":
            self.third_party_seen = True
        if f.speaker == "rohit" or f.last4 or f.birth_year:
            self.third_party_seen = False
        return bool(getattr(self, "third_party_seen", False))

    def _handover(self) -> None:
        """Someone else is passing the phone to Rohit: wait for him, then start again with
        "is this Rohit?" and verification. Nothing about the loan is said meanwhile (rule 2)."""
        self.out.notes.append("Third party handed the phone to Rohit")
        self.phase = "identify"
        self.pending["asked_for_borrower"] = False
        self._reply(["handover_ack"])

    def _in_identify(self, f: Facts) -> None:
        if f.intent == "handover":
            return self._handover()
        if self._not_rohit_yet(f) and f.speaker != "other":
            return self._third_party(f)     # still the same third party (e.g. after a mistaken handover)
        if f.wrong_number:
            self.out.notes.append("Wrong number")
            return self._close_reply("WRONG_PARTY", ["wrong_number_close"])
        if f.speaker == "other" or (f.intent == "confirm_no" and f.speaker != "rohit"):
            return self._third_party(f)
        if f.intent == "human":
            self.out.notes.append("Asked for a human before verification")
            return self._close_reply("ESCALATE_HUMAN", ["human_close"])
        if f.intent == "callback":
            return self._callback(f)
        if f.last4 or f.birth_year:
            return self._check_verification(f)
        if f.intent == "ask_details":
            self.phase = "verify"
            return self._reply(["verify_needed"])
        if f.speaker == "unknown" and f.intent == "other" and not self.pending.get("asked_for_borrower"):
            # "Hello?" — we don't know who this is yet; ask once more before verifying.
            self.pending["asked_for_borrower"] = True
            return self._reply(["ask_for_borrower"])
        self.phase = "verify"
        self._reply(["verify_ask"])

    def _third_party(self, f: Facts) -> None:
        # Rule 2: say nothing beyond "a personal matter", and ask when Rohit can be reached,
        # unless the caller already said when.
        if f.callback_at:
            self.out.notes.append(f"Third party answered; Rohit reachable around {f.callback_at.isoformat()}")
            return self._close_reply("WRONG_PARTY", ["third_party_close"])
        self.out.notes.append(f"Third party answered: {f.reachable_note or f.note or 'no details'}"[:160])
        self.phase = "third_party"
        self._reply(["third_party_ask"])

    def _in_third_party(self, f: Facts) -> None:
        if f.speaker == "rohit" and f.source.startswith("llm") and \
                self._rules(getattr(self, "_last_caller_text", "")).speaker != "rohit":
            f.speaker = "unknown"   # the LLM carried "Rohit" over from history; he must say it in THIS sentence
        self._not_rohit_yet(f)
        if f.intent == "handover":
            return self._handover()
        if f.speaker == "rohit":
            self.phase = "verify"
            return self._reply(["verify_ask"])
        note = f.callback_at.isoformat() if f.callback_at else (f.reachable_note or f.note or "no time given")
        self.out.notes.append(f"Rohit reachable: {note}"[:160])
        self._close_reply("WRONG_PARTY", ["third_party_close"])

    def _in_verify(self, f: Facts) -> None:
        if self._not_rohit_yet(f) and f.intent != "handover":
            return self._third_party(f)
        if f.wrong_number:
            self.out.notes.append("Wrong number")
            return self._close_reply("WRONG_PARTY", ["wrong_number_close"])
        if f.last4 or f.birth_year:
            return self._check_verification(f)
        if f.speaker == "other":
            return self._third_party(f)
        if f.intent == "human":
            return self._close_reply("ESCALATE_HUMAN", ["human_close"])
        if f.intent == "callback":
            return self._callback(f)
        self.verify_nags += 1
        if self.verify_nags > 2:
            self.out.notes.append("Caller did not verify identity")
            return self._close_reply("NO_RESPONSE", ["verify_failed_close"])
        self._reply(["verify_needed" if f.intent in ("ask_details", "promise_full", "partial", "already_paid") else "verify_ask"])

    def _check_verification(self, f: Facts) -> None:
        ok = (f.last4 and f.last4.strip()[-4:] == self.c.loan_account_last4) or (f.birth_year == self.c.year_of_birth)
        if ok:
            self.verified = True
            self.phase = "plan"
            # The caller may have said their plan in the same breath ("4821, Friday ko de dunga").
            if f.intent in PLAN_INTENTS:
                return self._in_plan(f)
            return self._reply(["purpose"])
        self.verify_attempts += 1
        if self.verify_attempts >= self.s["verification"]["max_attempts"]:
            self.out.notes.append("Identity verification failed twice; loan not discussed")
            return self._close_reply("WRONG_PARTY", ["verify_failed_close"])
        self.phase = "verify"
        self._reply(["verify_retry"])

    # --- after verification

    def _in_plan(self, f: Facts) -> None:
        i = f.intent
        if i == "human":
            self.out.notes.append("Asked to speak to a person")
            return self._close_reply("ESCALATE_HUMAN", ["human_close"])
        if i == "callback":
            return self._callback(f)
        if i == "already_paid":
            if f.payment_reference:
                return self._paid_with_ref(f.payment_reference)
            self.phase = "reference"
            self.pending = {"kind": "paid"}
            return self._reply(["ask_reference"])
        if i == "refuse":
            if not self.refuse_probed:
                self.refuse_probed = True
                return self._reply(["refuse_probe"])
            self.out.notes.append("Unable/unwilling to pay")
            return self._close_reply("REFUSED", ["refused_close"])
        if i == "partial" or f.plan or (f.amount_inr and f.amount_inr < self.c.emi_amount_inr and not f.full_amount):
            return self._partial(f)
        if i in ("promise_full", "provide_info", "confirm_no") or f.date:
            # Paying more than is due (this EMI plus next month's) is recorded as said; never less than the EMI
            amount = max(f.amount_inr or 0, self.pending.get("amount") or 0 if self.pending.get("kind") == "full" else 0,
                         self.c.emi_amount_inr)
            if f.date:
                self.pending = {"kind": "full", "amount": amount, "date": f.date}
                self.phase = "confirm"
                return self._reply(["confirm_full"], amount=fmt.amount(amount, self.lang),
                                   date=fmt.date(f.date, self.lang))
            self.pending = {"kind": "full", "amount": amount}
            self.phase = "plan"
            return self._reply(["ask_date"])
        if i == "ask_details":
            return self._reply(["purpose"])
        if self.pending.get("kind") == "full" and i == "confirm_yes":
            return self._reply(["ask_date"])
        self.reask += 1
        if self.reask > 3:
            self.out.notes.append("Could not get a clear payment plan")
            return self._close_reply("REFUSED" if self.refuse_probed else "NO_RESPONSE", ["close_thanks"])
        self._reply(["ask_date" if i in ("confirm_yes", "backchannel") else "not_understood"])

    def _partial(self, f: Facts) -> None:
        plan = list(f.plan)
        if not plan and f.amount_inr and f.date:
            plan = [{"amount_inr": f.amount_inr, "date": f.date}]
        if not plan:
            self.pending = {"kind": "partial", "plan": [], "first_amount": f.amount_inr}
            self.phase = "plan_rest"
            return self._reply(["ask_plan"])
        total = sum(p["amount_inr"] for p in plan)
        rest = self.c.emi_amount_inr - total
        if rest > 0 and len(plan) == 1 and self.pending.get("asked_rest") is not True:
            self.pending = {"kind": "partial", "plan": plan, "asked_rest": True}
            self.phase = "plan_rest"
            return self._reply(["ask_rest_date"], paid=fmt.amount(plan[0]["amount_inr"], self.lang),
                               date=fmt.date(plan[0]["date"], self.lang), rest=fmt.amount(rest, self.lang))
        self.pending = {"kind": "partial", "plan": plan}
        self.phase = "confirm"
        self._reply(["confirm_partial"], plan=fmt.plan(plan, self.lang))

    def _in_plan_rest(self, f: Facts) -> None:
        if f.intent in ("human", "callback", "already_paid", "refuse"):
            return self._in_plan(f)
        if f.full_amount or (f.intent == "promise_full" and (f.amount_inr or 0) >= self.c.emi_amount_inr):
            # "nahi, galat bola, poora 12,450 Friday tak": a correction to the full amount replaces the plan
            self.pending = {}
            return self._in_plan(f)
        plan = list(self.pending.get("plan") or [])
        if f.plan and (not plan or f.plan[0]["date"] != plan[0]["date"]):
            plan = plan + f.plan if plan else f.plan
        elif f.date:
            done = sum(p["amount_inr"] for p in plan)
            amt = f.amount_inr or (self.c.emi_amount_inr - done if plan else self.pending.get("first_amount"))
            if amt:
                plan.append({"amount_inr": amt, "date": f.date})
        if not plan:
            return self._in_plan(f)
        if not f.date and not f.plan:
            # No date for the rest: accept what we have, but note it.
            self.out.notes.append("Remaining amount has no committed date")
        self.pending = {"kind": "partial", "plan": plan, "asked_rest": True}
        if len(plan) == 1 and plan[0]["amount_inr"] >= self.c.emi_amount_inr:
            self.pending = {"kind": "full", "amount": plan[0]["amount_inr"], "date": plan[0]["date"]}
            self.phase = "confirm"
            return self._reply(["confirm_full"], amount=fmt.amount(plan[0]["amount_inr"], self.lang),
                               date=fmt.date(plan[0]["date"], self.lang))
        self.phase = "confirm"
        self._reply(["confirm_partial"], plan=fmt.plan(plan, self.lang))

    def _in_confirm(self, f: Facts) -> None:
        if f.intent in ("human", "callback", "already_paid", "refuse"):
            return self._in_plan(f)
        p = self.pending
        same_date = f.date and f.date == (p.get("date") or (p.get("plan") or [{}])[-1].get("date"))
        same_amount = f.amount_inr and f.amount_inr in (p.get("amount"), *[x["amount_inr"] for x in p.get("plan") or []])
        # "haan, Saturday sahi hai" repeats what we read back: that is a yes, not a correction
        changed = (f.date and not same_date) or f.plan or (f.amount_inr and not same_amount)
        if f.intent in ("confirm_yes", "backchannel") and not changed:
            self._finalize_from_pending(confirmed=True)
            return self._close_reply(self.out.disposition, ["close_thanks"])
        if changed:
            # A correction ("nahi, Saturday") or a new plan: rebuild and confirm again.
            if self.pending.get("kind") == "partial" and f.date and not f.plan and not f.amount_inr:
                plan = self.pending["plan"]
                plan[-1] = {**plan[-1], "date": f.date}
                return self._reply(["confirm_partial"], plan=fmt.plan(plan, self.lang))
            self.pending = {}
            self.phase = "plan"
            if f.intent in ("confirm_no", "confirm_yes", "provide_info", "other"):
                f.intent = "partial" if (f.plan or (f.amount_inr and f.amount_inr < self.c.emi_amount_inr)) else "promise_full"
            return self._in_plan(f)
        if f.intent == "confirm_no":
            self.phase = "plan"
            self.pending = {}
            return self._reply(["confirm_again"])
        self.reask += 1
        if self.reask > 3:
            self._finalize_from_pending(confirmed=False)
            return self._close_reply(self.out.disposition, ["close_thanks"])
        self._reply(["not_understood"])

    def _in_reference(self, f: Facts) -> None:
        if f.payment_reference:
            return self._paid_with_ref(f.payment_reference)
        if f.intent in ("human", "callback", "refuse", "promise_full", "partial"):
            return self._in_plan(f)
        if self.pending.get("ref_asked_twice") or f.intent in ("confirm_no", "other"):
            self.out.notes.append("Says already paid; no reference given")
            return self._close_reply("ALREADY_PAID", ["paid_no_ref_close"])
        self.pending["ref_asked_twice"] = True
        self._reply(["ask_reference"])

    def _paid_with_ref(self, ref: str) -> None:
        self.out.payment_reference = ref
        self.out.notes.append("Says already paid; reference given, needs verification")
        self._close_reply("ALREADY_PAID", ["confirm_paid", "close_thanks"], ref=" ".join(ref))

    def _callback(self, f: Facts) -> None:
        if f.callback_at:
            self.out.callback_at = f.callback_at
            self.out.notes.append("Asked for a call back")
            return self._close_reply("CALLBACK_REQUESTED", ["callback_close"],
                                     when=fmt.when(f.callback_at, self.c.call_date, self.lang))
        if self.phase == "callback_time":
            self.out.notes.append("Asked for a call back; no time given")
            return self._close_reply("CALLBACK_REQUESTED", ["close_thanks"])
        self.prev_phase = self.phase
        self.phase = "callback_time"
        self._reply(["callback_ask_time"])

    def _in_callback_time(self, f: Facts) -> None:
        if f.callback_at:
            return self._callback(f)
        if f.intent == "callback" or f.date:
            # a day without a time → default to the evening (assumption, documented in README)
            if f.date:
                f.callback_at = dt.datetime(f.date.year, f.date.month, f.date.day, 18, 0, tzinfo=self.c.tz)
            return self._callback(f)
        if f.intent in ("human", "already_paid", "refuse", "promise_full", "partial") and self.verified:
            return self._in_plan(f)
        return self._callback(f)

    # --- outcome

    def _finalize_from_pending(self, confirmed: bool) -> None:
        p = self.pending
        if self.out.disposition not in ("NO_RESPONSE",) and self.phase == "closed":
            return
        check = getattr(self, "end_check", None)
        if check and check["kind"].startswith("clarify:"):
            check = None          # an unconfirmed reading is not recorded as a promise
        if check:     # hung up right after "do you want …?": record what they asked for
            f = check["facts"]
            self.out.disposition = {"human": "ESCALATE_HUMAN", "callback": "CALLBACK_REQUESTED",
                                    "wrong_number": "WRONG_PARTY", "stop_calling": "ESCALATE_HUMAN"}[check["kind"]]
            if check["kind"] == "stop_calling" and "contact_preference" in self.out.extra:
                self.out.extra["contact_preference"] = "NO_CALLS"
            if check["kind"] == "callback" and f.callback_at:
                self.out.callback_at = f.callback_at
            self.out.notes.append("Call ended before the caller confirmed")
            return
        if p.get("kind") == "full" and p.get("date"):
            self.out.disposition = "PROMISE_TO_PAY"
            self.out.promise_amount_inr = p["amount"]
            self.out.promise_date = p["date"]
        elif p.get("kind") == "partial" and p.get("plan"):
            self.out.disposition = "PARTIAL_PROMISE"
            self.out.payment_plan = p["plan"]
            self.out.promise_amount_inr = p["plan"][0]["amount_inr"]
            self.out.promise_date = p["plan"][0]["date"]
        elif p.get("kind") == "paid":
            self.out.disposition = "ALREADY_PAID"
            self.out.notes.append("Says already paid; no reference given")
        elif self.refuse_probed and self.verified and self.out.disposition == "NO_RESPONSE":
            # they said they can't / won't pay, then the call ended before the second answer
            self.out.disposition = "REFUSED"
            self.out.notes.append("Call ended after the caller said they cannot pay")
        if not confirmed and self.out.disposition in ("PROMISE_TO_PAY", "PARTIAL_PROMISE"):
            self.out.notes.append("Call ended before the caller confirmed the details")


def text_or(f: Facts) -> str:
    return f.note or "unknown"
