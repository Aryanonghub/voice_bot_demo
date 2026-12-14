"""PCM helpers. Everything in audio mode is 16 kHz, mono, int16, in 20 ms frames (320 samples)."""
from __future__ import annotations

import io
import wave

import numpy as np

RATE = 16000
FRAME = 320                     # 20 ms
FRAME_S = FRAME / RATE


def silence(n_frames: int = 1) -> np.ndarray:
    return np.zeros(FRAME * n_frames, dtype=np.int16)


def frames(audio: np.ndarray) -> list[np.ndarray]:
    """Split into 20 ms frames, zero-padding the last one."""
    pad = (-len(audio)) % FRAME
    if pad:
        audio = np.concatenate([audio, np.zeros(pad, dtype=np.int16)])
    return [audio[i:i + FRAME] for i in range(0, len(audio), FRAME)]


def dbfs(frame: np.ndarray) -> float:
    if not len(frame):
        return -120.0
    rms = float(np.sqrt(np.mean(frame.astype(np.float64) ** 2)))
    return 20 * np.log10(max(rms, 1e-9) / 32768)


def to_wav_bytes(audio: np.ndarray, rate: int = RATE, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(audio.astype(np.int16).tobytes())
    return buf.getvalue()


def from_wav_bytes(data: bytes) -> np.ndarray:
    """Decode a 16-bit WAV to mono int16 at 16 kHz (resamples linearly if needed)."""
    with wave.open(io.BytesIO(data), "rb") as w:
        rate, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError(f"expected 16-bit WAV, got {8 * width}-bit")
    a = np.frombuffer(raw, dtype=np.int16)
    if ch > 1:
        a = a.reshape(-1, ch).mean(axis=1).astype(np.int16)
    if rate != RATE:
        n = int(len(a) * RATE / rate)
        a = np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a).astype(np.int16)
    return a


def trim(audio: np.ndarray, threshold_dbfs: float = -45.0) -> np.ndarray:
    """Cut leading/trailing silence (used for harness caller clips, so clip bounds = speech bounds)."""
    fs = frames(audio)
    loud = [i for i, f in enumerate(fs) if dbfs(f) > threshold_dbfs]
    if not loud:
        return audio[:0]
    return np.concatenate(fs[loud[0]: loud[-1] + 1])
