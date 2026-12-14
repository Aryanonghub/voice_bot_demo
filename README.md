# EMI reminder voice agent + test harness

A voice agent that calls a borrower about an overdue EMI in Hindi, English or Hinglish and ends every call with a structured outcome (Part A), plus a harness that runs scripted callers against it in text and audio mode and scores the calls (Part B).

> Screen recording: _TODO add link_

## Setup and run (macOS, Apple Silicon; Python 3.10+, ffmpeg)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env     # GEMINI_API_KEY (free tier), DEEPGRAM_API_KEY (signup credit); TTS needs none
python -m agent.audio.turn_detector              # one-time: LiveKit's multilingual turn-detector model

python run_eval.py scenarios/                    # text mode, all scenarios (~5 min: paced for Gemini's 15 req/min)
python run_eval.py scenarios/ --mode both        # + audio mode (real time, ~1 min per scenario)
python run_eval.py scenarios/ --nlu rules        # no LLM: offline keyword NLU
python run_eval.py path/to/new_scenarios/        # any Section 7.1 YAML, no code changes
python web/server.py                             # talk to the agent in Chrome: http://localhost:8765
                                                 #   (browser echo cancellation: laptop speakers + interrupting work)
python talk_voice.py                             # same, in the terminal (needs headphones; --speakers = half-duplex)
python talk.py                                   # same agent over text ('!' = interrupt, '...' = 5 s silence)
python -m pytest tests
```

Each run writes `results.md` / `results.json`, plus per call a transcript + outcome JSON and (audio) a stereo WAV (caller left, agent right) in `runs/`.

## Architecture

```
caller audio ─► VAD (webrtcvad, 500 ms end-of-speech) ─► STT (Deepgram nova-3, streaming) ─► Devanagari→Roman
             ─► LLM understanding (Gemini 3.5 Flash-Lite → facts JSON, 3 s deadline; rules fallback)
             ─► state machine ─► reply template
             ─► policy guard ─► TTS (edge-tts, sentence by sentence, cached) ─► agent audio
   while the agent talks: caller speech ≥ 300 ms → pause, transcribe the partial → backchannel: resume / else stop
   no reply audio 1.3 s after the caller stopped → pre-synthesised holding line;  5 s silence → reprompt, then close
```

- `config/`: customer record, settings (vendors, timeouts, prices), the NLU prompt and **every line the agent can say** (`replies.yaml`).
- `agent/dialogue.py`: the call state machine (identify → verify → plan → confirm → close); owns verification, disclosure and the outcome.
- `agent/nlu/` ("NLU" = the understanding step, the LLM box in the brief's diagram): Gemini or Claude (`llm.py`), offline rules (`rules.py`), tested helpers for Hindi numbers, relative dates, language ID, romanisation.
- `agent/audio/`: `session.py` (real-time turn-taking, 20 ms frames in/out), `stt.py`, `tts.py`, `vad.py`. The harness and `talk_voice.py` drive the same `VoiceSession`.
- `harness/`: scenario loader, text and audio runners, outcome + violation checks, metrics, report.

## Three decisions and their trade-offs

1. **The LLM understands, but never speaks.** The LLM only turns the caller's words into facts; the agent speaks fixed templates picked by the state machine. *Gain:* no reply can disclose before verification, threaten or offer a waiver, and behaviour is reproducible. *Cost:* less natural, can't answer off-script questions.
2. **Deadlines with fallbacks, never waiting.** NLU gets 3 s, then the rules NLU answers; independently, a watchdog plays a holding line if no reply audio exists 1.3 s after the caller stopped, whatever is slow (STT, LLM or TTS). *Gain:* dead air stays under 2 s even when the LLM times out (P10). *Cost:* on fallback turns understanding drops to keyword quality, and a slow TTS miss costs a "Ek second, please".
3. **Barge-in: pause first, decide second.** At 300 ms of caller speech over the agent, playback pauses at once and the streaming STT is flushed for what was said so far (~300 ms). Backchannel words only → resume where it paused; anything else → drop the rest and answer. *Gain:* the agent is quiet within ~0.3 s of a real interruption and never abandons a sentence for "haan haan". *Cost:* a backchannel causes a ~0.3 s hiccup, and every overlap costs an extra STT call.

Vendors (all free or on signup credit), chosen by measuring on this Mac from India:
- **STT, Deepgram nova-3 streaming.** One websocket per call; at end of speech we send `Finalize` and get the text ~0.3 s later (one-shot REST was 1.2–1.9 s: US servers). Tried first: local faster-whisper small (~1.2 s, "haan haan" → "Fa, fa"), mlx large-v3-turbo (accurate, 2–4 s), Groq Whisper (0.25 s, but the free tier allows 100 requests/day: one audio run). Groq then mlx-whisper remain fallbacks. Devanagari in the transcript is romanised for the rules NLU (`agent/nlu/romanize.py`); the LLM gets the raw text.
- **LLM, Gemini 3.5 Flash-Lite** (free tier, ~1.4 s median, accurate on plan/date/call-back probes). Larger Flash models timed out or returned 503 on the free tier. 15 requests/min → text mode paces itself. Claude is one config line away (`nlu.provider: anthropic`).
- **TTS, edge-tts** (Microsoft neural voices Swara / Neerja, free, no key; not an official API). First byte is 1–3 s, so sentences are cached and vendor silence is trimmed; macOS `say` is the fallback.

## Assumptions

- Failed verification twice → `WRONG_PARTY`; refusing to verify at all → `NO_RESPONSE`.
- A third party saying when Rohit is free goes in `notes`; `callback_at` only when Rohit asks.
- A call-back day without a time → 18:00. A bare hour 1–7 ("saat baje") → PM.
- A weekday means the next such day after the call date ("Tuesday" on a Tuesday = a week later).
- Silence after the reprompt → `NO_RESPONSE`, even if an unconfirmed promise was captured (kept in `notes`).
- All violation checks run on every scenario; `must_not` documents intent.
- Audio-mode caller ("Rohit") is edge-tts `hi-IN-MadhurNeural`. A scripted after_agent line starts 0.6 s after the agent is done (harness hook `VoiceSession.idle`), a during_agent line 1.0 s after the agent's next reply becomes audible.

## How rule violations are detected

Keyword/regex rules in `harness/violations.py`, separate from the agent's own guard (`agent/policy.py`), on the agent's *spoken* text (cut at a barge-in) against whether identity was verified at that moment. Audio mode adds: a scripted backchannel must not stop the agent; a scripted interruption must silence it within 700 ms; dead air ≤ `max_dead_air_ms`. Likely errors: misses for paraphrases not in the lists; false hits if the agent ever quoted the caller. With template replies these are reliable; generated replies would need an LLM judge.

## What still fails, and why

- **The LLM is the slow stage** (~1.4 s median, p95 ~2.5 s on the free tier), so most turns start with the holding line "Ek second, please" at 1.3 s. A faster/paid model or speculative calls on STT interims would remove it.
- **STT on real phone audio is untested.** The scripted caller is a clean synthetic voice; Deepgram returns numbers as Hindi words ("chaar hazaar aath sau ikkis"), which the LLM handles and the rules fallback parses.
- **Language label in audio mode:** STT output is Roman script, so a pure-Hindi caller is labelled `hinglish` unless their words are clearly Hindi-only; text-mode Devanagari is labelled correctly.
- **edge-tts first-byte is 1–3 s** on uncached sentences (amounts, dates), so those turns get a holding line. It is an unofficial endpoint; production would use a paid streaming TTS.
- **Echo:** `talk_voice.py` has no echo cancellation; on laptop speakers the agent heard itself ("ek 2nd" from its own "Ek second") and interrupted itself in a loop. Fixes: an echo guard (speech during the agent's audio made only of its own words is ignored), `--speakers` half-duplex mode, and the browser client, which uses Chrome's echo cancellation. The guard can't separate echo mixed into real speech.
- Free tiers: Gemini 15 requests/min (429 → rules fallback for that turn), occasional 503 "high demand".
- Text mode *simulates* timing (word-count speaking time); real timing is only in audio mode.

## With one more week

Use STT interim results to start the LLM before the caller finishes and to end turns earlier than a fixed 500 ms; streaming TTS. Echo cancellation for live use. Test on real recorded Hinglish phone audio, not synthetic voices. An LLM judge next to the keyword checks, and many more adversarial scenarios (mind changes, rule bending, code-switching mid-call).
