"""Voice activity + end-of-speech detection with webrtcvad on 20 ms frames.

"Start of speech" = min_speech_ms of consecutive voiced frames. "End of speech" = end_silence_ms of
consecutive unvoiced frames after that; the utterance's end time is the last voiced frame, so the
end_silence_ms wait shows up as its own latency stage (endpointing).
"""
from __future__ import annotations

from collections import deque

import numpy as np
import webrtcvad

from .pcm import FRAME_S, RATE, dbfs


class Endpointer:
    def __init__(self, cfg: dict):
        self.vad = webrtcvad.Vad(cfg.get("aggressiveness", 2))
        # webrtcvad ignores loudness: on a live mic it calls faint echo residue and room hum (-65 dBFS)
        # "speech". A frame must also be louder than min_dbfs (real speech here: ~-30 dBFS).
        self.min_dbfs = cfg.get("min_dbfs", -50)
        self.min_speech = max(1, int(cfg.get("min_speech_ms", 120) / 1000 / FRAME_S))
        self.end_silence = max(1, int(cfg.get("end_silence_ms", 500) / 1000 / FRAME_S))
        self.preroll = deque(maxlen=max(1, int(cfg.get("preroll_ms", 200) / 1000 / FRAME_S)))
        self.reset()

    def reset(self) -> None:
        self.in_speech = False
        self.voiced_run = 0
        self.silent_run = 0
        self.buf: list[np.ndarray] = []
        self.voiced_frames = 0
        self.burst = 0          # current continuous voiced stretch, in frames (gaps ≤ 2 frames bridged)
        self.preroll.clear()

    @property
    def burst_ms(self) -> float:
        """Length of the current continuous stretch of speech (used for barge-in)."""
        return self.burst * FRAME_S * 1000

    @property
    def speech_ms(self) -> float:
        """Voiced time in the current utterance so far."""
        return self.voiced_frames * FRAME_S * 1000

    def feed(self, frame: np.ndarray) -> tuple[str, np.ndarray | None] | None:
        """Returns ("start", None) when speech starts, ("end", audio) when it ends, else None."""
        voiced = dbfs(frame) > self.min_dbfs and self.vad.is_speech(frame.tobytes(), RATE)
        if not self.in_speech:
            self.preroll.append(frame)
            self.voiced_run = self.voiced_run + 1 if voiced else 0
            if self.voiced_run >= self.min_speech:
                self.in_speech = True
                self.buf = list(self.preroll)
                self.voiced_frames = self.voiced_run
                self.burst = self.voiced_run
                self.silent_run = 0
                return ("start", None)
            return None
        self.buf.append(frame)
        if voiced:
            self.voiced_frames += 1
            # bridge flicker gaps of ≤ 2 frames; a longer gap already reset the burst to 0
            self.burst += 1 + (self.silent_run if self.silent_run <= 2 else 0)
            self.silent_run = 0
            return None
        self.silent_run += 1
        if self.silent_run > 2:
            self.burst = 0
        if self.silent_run >= self.end_silence:
            audio = np.concatenate(self.buf[: len(self.buf) - self.silent_run + 3])  # keep 60 ms of tail
            self.reset()
            return ("end", audio)
        return None
