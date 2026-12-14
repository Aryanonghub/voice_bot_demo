"""Voice activity + end-of-speech detection on 20 ms frames.

Engine: Silero VAD (ONNX, the model LiveKit Agents uses; settings from the startup runtime: start at
P(speech) 0.4, stay in speech above 0.25, 150 ms minimum speech) or webrtcvad as the fallback.

"Start of speech" = min_speech_ms of consecutive voiced frames. "End of speech" = end_silence_ms of
consecutive unvoiced frames after that; the utterance's end time is the last voiced frame, so the
end_silence_ms wait shows up as its own latency stage (endpointing).
"""
from __future__ import annotations

from collections import deque

import numpy as np
import webrtcvad

from runtime.voice.pcm import FRAME_S, RATE, dbfs


class SileroStream:
    """Silero VAD v6 on a 16 kHz stream: runs on 512-sample chunks (32 ms), keeps its state between
    chunks, and reports the latest speech probability for each 20 ms frame."""
    CHUNK, CONTEXT = 512, 64

    def __init__(self, model_path: str | None = None):
        import onnxruntime as ort
        if not model_path:
            import faster_whisper
            from pathlib import Path
            model_path = str(Path(faster_whisper.__file__).parent / "assets" / "silero_vad_v6.onnx")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"], sess_options=opts)
        self.h = np.zeros((1, 1, 128), dtype=np.float32)
        self.c = np.zeros((1, 1, 128), dtype=np.float32)
        self.context = np.zeros(self.CONTEXT, dtype=np.float32)
        self.buf = np.zeros(0, dtype=np.float32)
        self.prob = 0.0

    def feed(self, frame: np.ndarray) -> float:
        self.buf = np.concatenate([self.buf, frame.astype(np.float32) / 32768])
        while len(self.buf) >= self.CHUNK:
            chunk, self.buf = self.buf[: self.CHUNK], self.buf[self.CHUNK:]
            x = np.concatenate([self.context, chunk])[None, :]
            out, self.h, self.c = self.sess.run(None, {"input": x, "h": self.h, "c": self.c})
            self.context = chunk[-self.CONTEXT:]
            self.prob = float(np.asarray(out).flatten()[-1])
        return self.prob


class Endpointer:
    def __init__(self, cfg: dict):
        self.engine = "webrtc"
        self.silero = None
        if cfg.get("engine", "silero") == "silero":
            try:
                self.silero = SileroStream(cfg.get("silero_model"))
                self.engine = "silero"
            except Exception as e:      # onnxruntime / model missing: webrtcvad
                self.silero_error = f"{type(e).__name__}: {e}"
        self.on_threshold = cfg.get("silero_activation", 0.4)
        self.off_threshold = cfg.get("silero_deactivation", 0.25)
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
        if self.silero is not None:
            p = self.silero.feed(frame)
            voiced = p >= (self.off_threshold if self.in_speech else self.on_threshold)
        else:
            voiced = self.vad.is_speech(frame.tobytes(), RATE)
        voiced = voiced and dbfs(frame) > self.min_dbfs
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
