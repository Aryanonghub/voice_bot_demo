"""Barge-in vs backchannel while the agent is speaking (rule 5).

Plan: when VAD fires during agent speech, wait for the first STT partial (~300 ms). If it is a
backchannel ("haan", "hmm", "ji", "ok" — same list as agent/nlu/rules.BACKCHANNELS), keep
talking; otherwise cancel TTS and hand the turn to the dialogue. Text mode already uses this logic.
"""
from agent.nlu.rules import BACKCHANNELS


def is_backchannel(partial_text: str) -> bool:
    return partial_text.strip().lower().strip(".!?, ") in BACKCHANNELS
