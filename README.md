# EMI reminder voice agent + test harness

A voice agent that calls a borrower about an overdue EMI in Hindi, English or Hinglish and ends every call with a structured outcome (Part A), plus a harness that runs scripted callers against it and scores the calls (Part B).

> **Status:** text mode works end to end; **audio mode (STT/TTS, real barge-in and latency) is not built yet**. See "What still fails".
> Screen recording: _TODO add link_

## Setup and run

```bash
python3 -m venv .venv && source .venv/bin/activate     # Python 3.10+
pip install -r requirements.txt
cp .env.example .env        # add ANTHROPIC_API_KEY (or run `ant auth login` instead)

python run_eval.py scenarios/                 # all scenarios, text mode, NLU from config/settings.yaml
python run_eval.py scenarios/ --nlu rules     # offline: no API key, keyword NLU only
python run_eval.py path/to/new_scenarios/     # any folder or files in the Section 7.1 format
python talk.py                                # chat with the agent as the caller ('!' = interrupt, '...' = 5 s silence)
python -m pytest tests                        # unit tests: Hindi numbers, dates, language, templates
```

`run_eval.py` writes `results.md` + `results.json`, and a transcript/outcome JSON per call in `runs/`.

## Architecture

```
caller text ─► NLU (Claude, structured JSON; 3 s deadline) ──► facts ─► state machine ─► reply template ─► policy guard ─► agent line
                 └─ on timeout / error / refusal: holding line at 1.2 s, then offline rules NLU
```

- `config/`: the customer record, settings (model, timeouts, prices), the NLU prompt and **every line the agent can say** (`replies.yaml`, en / hinglish / hi).
- `agent/dialogue.py`: the call state machine (identify → verify → plan → confirm → close). It owns verification, disclosure, dispositions and the outcome.
- `agent/nlu/`: `llm.py` (Claude), `rules.py` (offline fallback), and deterministic helpers for Hindi numbers, relative dates and language ID.
- `harness/`: scenario loader, text runner, outcome checks, rule-violation checks, metrics and the report.

## Three decisions and their trade-offs

1. **The LLM understands, but never speaks.** Claude only turns the caller's words into facts (intent, digits, amount, date). The agent speaks from fixed templates chosen by the state machine. *Gain:* no reply can disclose the loan before verification, threaten, or offer a waiver, and the replies are deterministic. *Cost:* the agent sounds less natural and can't answer off-script questions. A later step could have the LLM write replies, kept in check by `agent/policy.py`.
2. **A deadline with a fallback, not retries.** The NLU gets 3 s. At 1.2 s the agent says a holding line, and at 3 s it uses the rules NLU. *Gain:* the longest dead air is about 1.2 s even when the LLM hangs (P10, X08). *Cost:* on those turns understanding drops to keyword quality.
3. **Dates and amounts resolve against a fixed call date, with code to check them.** The LLM resolves "parson" / "saade baarah hazaar" in context, and the same logic exists as tested Python (`agent/nlu/dates.py`, `hindi_numbers.py`) that the fallback uses. *Cost:* two implementations that could disagree. The harness reports which NLU handled each turn.

## Assumptions

- Failed verification twice → `WRONG_PARTY` (we cannot tell it is Rohit). The caller refusing to verify at all → `NO_RESPONSE`.
- A third party saying when Rohit is free is kept in `notes`. `callback_at` is only filled when Rohit himself asks.
- A call-back with a day but no time defaults to 18:00. A bare hour 1–7 ("saat baje") means PM.
- A weekday name means the next such day after the call date ("Tuesday" on Tuesday = a week later). "Agle Friday" = the coming Friday.
- Silence after the reprompt → `NO_RESPONSE`, even if a promise was captured but not yet confirmed (the details go in `notes`).
- All rule-violation checks run on every scenario. `must_not` documents intent but doesn't switch checks off.

## How rule violations are detected

Keyword/regex rules in `harness/violations.py`, kept separate from the agent's own guard (`agent/policy.py`) so a bug in one is caught by the other. They check the agent's *spoken* text (cut short on barge-in) against whether identity was verified at that moment. Likely errors: false negatives for paraphrases not in the lists (e.g. a new Hindi word for "dues"), and false positives if the agent ever quotes the caller. With template replies the agent's wording is fixed, so these checks are reliable for the current agent. They would need an LLM judge once replies are generated.

## What still fails, and why

- **Audio mode is not built.** There is no STT, TTS, VAD or real barge-in. Latency in `results.md` is the text-mode NLU stage only, not the turn latency the brief asks for.
- **The Claude NLU has not been run against the live API yet** (no key during setup). `results.md` currently comes from `--nlu rules`.
- The rules NLU is brittle on unusual phrasing. It is the fallback, not the main path.
- Text mode *simulates* timing: speaking time is estimated from word counts, and barge-in assumes the agent stops 0.3 s after the caller starts.

## With one more week

Build audio mode (streaming STT → this dialogue → streaming TTS with cancel on barge-in, Silero VAD). Measure real p50/p95 per stage. Try a faster model for the NLU and compare accuracy against latency on the harness. Add an LLM judge alongside the keyword checks. Write many more adversarial scenarios (mind changes, rule bending, code-switching mid-call).
