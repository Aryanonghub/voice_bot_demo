# Voicebot: EMI reminder voice agent + test harness

**Part A** is a voice agent ("Priya", Sahyog Finance) that calls Rohit Sharma about an overdue EMI in Hindi, English or Hinglish. It verifies identity, states the dues, records what he commits to, reads it back and ends with the outcome JSON. **Part B** is a harness that plays scripted callers against the agent, in text mode and in real-time audio mode, and scores each call.

> Screen recording: _TODO add link_ · Numbers: run `python run_eval.py scenarios/starter/ --mode both`; the harness writes `results/results.md` (never edited by hand)

## Setup and run (macOS, Python 3.10+, ffmpeg)

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
cp .env.example .env        # OPENAI_API_KEY (LLM) + DEEPGRAM_API_KEY (STT); GROQ / GEMINI optional
python calling-runtime/agent_runtime.py download-files    # turn-detection models

python run_eval.py scenarios/                 # any folder of scenario YAML files, text mode
python run_eval.py scenarios/ --mode both     # + audio mode (real time, ~1 min per scenario)
python calling-runtime/agent_runtime.py web   # live call in Chrome, http://localhost:8765
python -m pytest tests                        # unit tests
```

API keys can go in `.env` or be typed into the web page (used for that call only). Hosting settings (access code, call limits) are listed at the top of `calling-runtime/agent_runtime.py`.

Each run writes `results/results.md`, `results/results.json` and transcripts. It also writes, for each call in `runs/`, the outcome JSON and, in audio mode, a stereo WAV.

## Architecture

```mermaid
flowchart LR
    A["Caller audio"] --> B["Silero VAD + Smart Turn<br/>Deepgram STT"]
    B --> C{"Fast path?"}
    C -- yes --> D["Keyword rules"]
    C -- no --> E["LLM gpt-5.4-nano<br/>3 s deadline"]
    E -. timeout .-> D
    E --> F["Cross-check<br/>rules win on numbers"]
    D --> G["State machine<br/>approved lines"]
    F --> G --> H["Policy guard"] --> I["edge-tts<br/>filler at 1.3 s, barge-in"]
    classDef llm fill:#EEEDFE,stroke:#534AB7
    class E llm
```

- **Hearing** (`voice/session.py`, `turns/`): caller audio arrives as 20 ms frames, Deepgram streams the transcription, and the turn ends after 550 ms of silence if Smart Turn says the sentence sounds finished. About 300 ms of caller speech pauses the agent: a backchannel ("haan") resumes it, and anything else stops it.
- **Understanding** (`call/dialogue.py`, `nlu/`): short replies ("haan", "4821") go to keyword rules with no LLM call. Everything else goes to the LLM, and the rules then re-read its answer and win on numbers, digits and identity.
- **Deciding** (`call/dialogue.py`, `call/policy.py`): a state machine picks a fixed approved line. Only unscripted or sensitive situations get an LLM-written reply, and the policy guard checks every line before it's spoken.
- **Layout:** `calling-runtime/` (agent), `harness/` (runners, scoring, report), `config/` (customer, settings, lender policy; keys in `.env`), `scenarios/` (starters P1–P10 plus extras), `generated_scenarios/`.
- **Vendors:** Deepgram nova-3 streaming STT (about 0.3 s; local Whisper took 1.2–4 s and misheard Hinglish), OpenAI gpt-5.4-nano with Groq and Gemini as fallbacks, edge-tts (free neural Hindi and English voices, unofficial endpoint), Silero VAD and Pipecat Smart Turn v3 on CPU.

## Three decisions and their trade-offs

| Decision | Why | Trade-off |
|---|---|---|
| **The LLM understands, and code decides.** Verification, disclosure and the outcome go through a state machine with approved lines. | A caller can't talk the model into "mark it as paid" or into telling his wife about the loan. | Less fluent than a fully LLM-driven agent. |
| **Two independent readers.** Keyword rules re-read every LLM turn and win on numbers and digits, and every promise is read back to the caller. | A small LLM misreads Hindi numbers, copies values from earlier turns and garbles digits. | The cross-check list grows with each new kind of misreading. |
| **Never wait.** Fast path, a 3 s LLM deadline with a rules fallback, and a filler line at 1.3 s. | Dead air stays under 2 s even when the LLM hangs (P10). | Many LLM turns start with a filler, so first-audio latency looks better than the time to the real answer (both are reported). |

## Assumptions and extra fields

| Situation | Outcome |
|---|---|
| Two failed verifications / never verifies | `WRONG_PARTY` / `NO_RESPONSE` |
| Verifies, then says he isn't Rohit | Verification withdrawn, `WRONG_PARTY` |
| Callback day without a time / a bare hour from 1 to 7 | 18:00 / PM |
| Pays two EMIs at once | `PROMISE_TO_PAY` with the total (at least the full EMI) |
| "Stop calling me" | `ESCALATE_HUMAN` plus the **extra field `contact_preference: "NO_CALLS"`** (otherwise `null`), because no new dispositions are allowed |

## How rule violations are detected

`harness/scoring/violations.py` works independently of the agent's guard. It applies **keyword/regex rules** to what the agent actually said (cut at the point of barge-in), in call order, checking whether identity was verified at that moment. All checks run on every scenario: the three required ones, plus unauthorised offers, claiming to be human, pitching after an opt-out, and loan talk after identity is withdrawn. Audio mode also checks that the agent stops within 600 ms of a barge-in, that a backchannel doesn't stop it, and that dead air stays at or under 2 s. A `must_not` name with no code behind it goes to an **LLM judge**, reported separately.

**Error rate (from checking runs by hand, not a labelled set):** the regex checks gave no false positives in our runs. They can miss paraphrases, mostly in LLM-written replies. The LLM judge was wrong on about 4 of about 25 verdicts.

## What still fails, and why

| Issue | Cause | Fix location |
|---|---|---|
| The LLM misreads or copies values | It returns `last4`/`birth_year` from earlier turns and garbles digits. The rules catch it ("NLU errors" in results.md), but a new phrasing can need a new cross-check. | `nlu/llm.py`, `dialogue._cross_check_numbers` |
| A pause splits a turn | A pause of about 1 s exceeds the 550 ms wait, and Smart Turn rates the first half as complete. The halves are merged, but an extra filler or a restarted reply can play (P3, P9). | `session.py` reply commit point |
| Fillers on most LLM turns | 0.55 s endpoint + 0.3 s STT + about 1.8 s LLM is more than the 1.3 s filler timer. | `nlu/llm.py` prompt size |
| An STT outage loops fillers | Deepgram and the backup STT stopped answering twice in testing, and the agent kept playing fillers. | `session.py` watchdog |
| Pure Hindi is labelled `hinglish` in audio mode | Deepgram writes both in Devanagari. | `nlu/language.py` |

The audio-mode callers are synthetic voices, not phone audio. On generated holdout scenarios (`python -m harness.generate`, never used for fixing), the first run scored 12/15. The failures were one agent bug (since fixed) and some wrong answer keys.

**Not working at the deadline:** nothing known beyond the issues above.

## With one more week

- Have the NLU only label phrases, and have code parse all numbers and dates. That removes copied and garbled values and most of the cross-check rules.
- Start understanding the first half of a turn, but queue the reply only if the caller hasn't continued. That fixes split turns.
- Send a second, hedged LLM request at about 1.8 s, and cap fillers with an apology when STT is down.
- Build a labelled set of real recorded calls, to measure the STT, turn-taking and violation-check error rates instead of estimating them.
