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
import datetime as dt
import re
import time
from dataclasses import dataclass, field

from runtime.call import speech_format as fmt
from runtime.config import Config
from runtime.nlu import rules
from runtime.nlu.language import detect_language
from runtime.nlu.schema import Facts
from runtime.call.outcome import Outcome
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
        self.out = Outcome(call_id=call_id, default_language=self.lang)
        self.log = CallLog()
        self.t = 0.0
        self.turn_no = 0
        self._pool = cf.ThreadPoolExecutor(max_workers=2)
        # Audio mode: called (from the NLU wait) when the holding line is due, so it can be played
        # immediately instead of after the reply is ready. None in text mode.
        self.on_holding = None

    _STATE = ("lang", "phase", "verified", "verify_attempts", "verify_nags", "refuse_probed", "reask",
              "silence_reprompts", "pending", "out", "prev_phase", "off_topic_turns", "third_party_seen")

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
        return facts, ms, holding, ms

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
        if f.intent == "off_topic":
            return self._off_topic()
        if self._off_script(f):
            return self._free_reply(text)
        handler = getattr(self, f"_in_{self.phase}")
        handler(f)

    # --- off-script turns: a short LLM-written answer, inside guardrails, then back to the flow

    FREE_PHASES = ("verify", "plan", "plan_rest", "reference", "callback_time")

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
        return self.cfg.responder_prompt.format(agent=c.agent_name, lender=c.lender, goal=goal, facts=facts,
                                                disclosure_rule=disclosure, language_rule=language_rule)

    def _free_reply(self, text: str) -> None:
        t0 = time.monotonic()
        history = "\n".join(f"{m['role'].upper()}: {m['text']}" for m in self._transcript()[-10:])
        free = ""
        try:
            free = self.responder.compose(self._responder_system(), f"Conversation so far:\n{history}\n\n"
                                          f"Caller just said: {text}\n\nYour short answer:")
        except Exception as e:
            self.log.nlu_errors.append(f"free reply: {type(e).__name__}: {e}")
        # keep it a statement: drop any question the model asked (the flow asks its own next question)
        sentences = re.split(r"(?<=[.!?।])\s+", free.strip())
        free = " ".join(x for x in sentences if x and not x.rstrip().endswith("?"))
        free = " ".join(free.split()[:45])
        hit = violates(free, self.verified, self.c) if free else "empty"
        if hit:
            if free:
                self.log.guard_hits.append(f"{hit} (LLM free reply, not spoken): {free}")
            free = ""
        timing = dict(self._timing)
        timing["latency_ms"] = (timing.get("latency_ms") or 0) + (time.monotonic() - t0) * 1000
        timing["nlu_source"] = (timing.get("nlu_source") or "") + ("+free_reply" if free else "+free_reply_blocked")
        if self.phase == "verify":
            self.verify_nags += 1     # chit-chat can't go on forever before verification
            if self.verify_nags > 2:
                self.out.notes.append("Caller did not verify identity")
                return self._close_reply("NO_RESPONSE", ["verify_failed_close"])
        follow = "resume_plan" if self.phase == "plan" else self._current_question()
        # no usable free reply (blocked by the guard, or the LLM failed): a safe acknowledgement instead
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
            if f.date:
                self.pending = {"kind": "full", "amount": self.c.emi_amount_inr, "date": f.date}
                self.phase = "confirm"
                return self._reply(["confirm_full"], amount=fmt.amount(self.c.emi_amount_inr, self.lang),
                                   date=fmt.date(f.date, self.lang))
            self.pending = {"kind": "full", "amount": self.c.emi_amount_inr}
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
        if not confirmed and self.out.disposition in ("PROMISE_TO_PAY", "PARTIAL_PROMISE"):
            self.out.notes.append("Call ended before the caller confirmed the details")


def text_or(f: Facts) -> str:
    return f.note or "unknown"
