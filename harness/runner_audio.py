"""Audio mode (Section 7.4): synthesise caller lines, stream them into the agent's real audio
input, capture its audio output, and measure latency / barge-in / dead air from the audio.

Not built yet. Plan:
  1. TTS each `say` line to 16 kHz PCM (Hindi-capable voice), cache by text hash.
  2. Feed frames in real time into the agent's audio input; for during_agent, start 1 s after
     the agent's first non-silent output frame; for silence_s, feed silence.
  3. Record the agent's output; "end of caller audio" = last frame of the caller clip,
     "first audio" = first output frame above -40 dBFS after it.
"""
from __future__ import annotations


def run_audio(*_args, **_kwargs) -> dict:
    raise NotImplementedError("audio mode is not built yet: run with --mode text")
