"""Audio building blocks: PCM helpers and end-of-speech detection (uses macOS `say` for real speech)."""
import shutil

import numpy as np
import pytest

from runtime.voice.pcm import FRAME, RATE, frames, from_wav_bytes, to_wav_bytes, trim
from runtime.turns.turn_taking import is_backchannel
from runtime.turns.vad import Endpointer

VAD_CFG = {"aggressiveness": 2, "min_speech_ms": 120, "end_silence_ms": 500, "preroll_ms": 200}


def test_wav_roundtrip_and_frames():
    a = (np.sin(np.arange(RATE) / 10) * 8000).astype(np.int16)
    assert np.array_equal(from_wav_bytes(to_wav_bytes(a)), a)
    fs = frames(a[:1000])
    assert all(len(f) == FRAME for f in fs) and len(fs) == 4


def test_trim_cuts_silence():
    tone = (np.sin(np.arange(RATE // 2) / 5) * 8000).astype(np.int16)
    padded = np.concatenate([np.zeros(RATE, np.int16), tone, np.zeros(RATE, np.int16)])
    assert abs(len(trim(padded)) - len(tone)) <= FRAME


@pytest.mark.parametrize("text,expected", [("haan", True), ("Hmm.", True), ("ji", True), ("ok", True),
                                           ("kitna amount hai?", False), ("ruko", False)])
def test_backchannel_words(text, expected):
    assert is_backchannel(text) is expected


@pytest.mark.skipif(not shutil.which("say"), reason="needs macOS say")
def test_endpointer_finds_one_utterance():
    from runtime.providers.tts import SayTTS
    speech = trim(SayTTS({}).synth("Haan, Rohit bol raha hoon", voice="Rishi"))
    stream = np.concatenate([np.zeros(RATE // 2, np.int16), speech, np.zeros(RATE, np.int16)])
    ep = Endpointer(VAD_CFG)
    events = [e for f in frames(stream) if (e := ep.feed(f))]
    assert [e[0] for e in events] == ["start", "end"]
    # the utterance handed to STT covers the speech (± preroll / tail)
    assert abs(len(events[1][1]) - len(speech)) < RATE * 0.4


@pytest.mark.parametrize("text,verdict", [("Haan, haaan.", "backchannel"), ("Hmmm", "backchannel"), ("Haha.", "backchannel"),
                                          ("Hai.", "unsure"), ("", "unsure"), ("Ruko ruko", "interrupt"),
                                          ("kitna amount", "interrupt"), ("Haan, kitna amount hai?", "interrupt")])
def test_classify_partial(text, verdict):
    from runtime.turns.turn_taking import classify_partial
    assert classify_partial(text) == verdict


def test_echo_guard():
    from collections import deque
    from runtime.voice.session import VoiceSession
    s = VoiceSession.__new__(VoiceSession)
    s.echo_max_dbfs = -40
    s.recent_said = deque(["Namaste, main Priya bol rahi hoon Sahyog Finance se.", "Ek second, please.",
                           "Dhanyavaad. Verification ke liye, apne loan account ke last 4 digits ya apna birth year bata dijiye."], maxlen=3)
    # what the laptop mic actually picked up in a live test without headphones
    assert s._is_echo("namaste.") and s._is_echo("ek sec")
    assert not s._is_echo("ek") and not s._is_echo("ji")    # one short word: could be the caller
    from runtime.nlu.romanize import romanize
    assert s._is_echo(romanize("ek 2nd."))        # Deepgram's numerals option writes "second" as "2nd"
    # loudness decides when the words match: a person saying "Namaste!" into the mic vs faint leakage
    loud = (np.sin(np.arange(16000) / 3) * 10000).astype(np.int16)     # ~-13 dBFS
    faint = (np.sin(np.arange(16000) / 3) * 100).astype(np.int16)      # ~-53 dBFS
    assert not s._is_echo("namaste", loud) and s._is_echo("namaste", faint)
    assert s._is_echo("last 4 digits")                 # the agent's own words → echo
    assert not s._is_echo("haan haan, kitna amount hai")  # a real interruption
    assert not s._is_echo("chaar hazaar aath sau ikkis")


def test_unfinished_turns_and_spellings():
    from runtime.turns.turn_taking import is_backchannel, looks_unfinished
    assert looks_unfinished("main yah") and looks_unfinished("mera birth year to nahin lekin")
    assert not looks_unfinished("kal tak kar dunga.") and not looks_unfinished("4821")
    assert is_backchannel("achchhi achchha,") and is_backchannel("accha")    # romanised अच्छा spellings
