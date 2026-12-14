"""Text-to-speech.

Providers (config: audio.tts.provider / fallback):
  edge    Microsoft Edge neural voices via the `edge-tts` package (free, no key; natural Hindi,
          Hinglish and Indian English). It uses Edge's read-aloud service, not an official API.
  say     macOS `say` (offline, robotic). Fallback.
  sarvam  Sarvam bulbul:v3 (hosted, paid), kept as an option.

synth() returns the whole sentence as 16 kHz int16 PCM. The session speaks a reply sentence by
sentence, so only the first sentence's synthesis time is on the latency path.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import os
import subprocess
import tempfile
import time
from pathlib import Path

import httpx
import numpy as np

from .pcm import RATE, from_wav_bytes, to_wav_bytes, trim

SENTENCE_GAP_S = 0.15   # natural pause kept after each sentence once vendor padding is trimmed


def _tidy(audio: np.ndarray) -> np.ndarray:
    """Vendors pad clips with ~0.3 s of silence at the start and more at the end. Leading silence is
    pure latency and trailing silence is dead air, so cut both and keep a short pause."""
    a = trim(audio)
    return np.concatenate([a, np.zeros(int(SENTENCE_GAP_S * RATE), dtype=np.int16)]) if len(a) else a

SARVAM_TTS_URL = "https://api.sarvam.ai/text-to-speech"


class TTSError(Exception):
    pass


class SarvamTTS:
    name = "sarvam"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.key = os.environ.get("SARVAM_API_KEY")
        if not self.key:
            raise TTSError("SARVAM_API_KEY is not set")
        self.http = httpx.Client(timeout=cfg.get("timeout_s", 4.0))
        self.label = f"Sarvam {cfg['sarvam_model']} (speaker {cfg['sarvam_speaker']})"

    def synth(self, text: str, lang: str) -> np.ndarray:
        payload = {
            "text": text,
            "target_language_code": self.cfg["sarvam_language"].get(lang, "hi-IN"),
            "speaker": self.cfg["sarvam_speaker"],
            "model": self.cfg["sarvam_model"],
            "speech_sample_rate": RATE,
        }
        try:
            r = self.http.post(SARVAM_TTS_URL, json=payload, headers={"api-subscription-key": self.key})
        except httpx.HTTPError as e:
            raise TTSError(f"sarvam tts: {type(e).__name__}: {e}") from e
        if r.status_code != 200:
            raise TTSError(f"sarvam tts HTTP {r.status_code}: {r.text[:200]}")
        audios = r.json().get("audios") or []
        if not audios:
            raise TTSError("sarvam tts returned no audio")
        return np.concatenate([from_wav_bytes(base64.b64decode(a)) for a in audios])


class EdgeTTS:
    name = "edge"

    def __init__(self, voices: dict, timeout_s: float = 4.0):
        try:
            import edge_tts
        except ImportError as e:
            raise TTSError(f"edge-tts unavailable: {e}") from e
        self.edge = edge_tts
        self.voices = voices
        self.timeout = timeout_s
        self.label = "edge-tts (" + ", ".join(sorted(set(voices.values()))) + ")"

    async def _mp3(self, text: str, voice: str) -> bytes:
        out = bytearray()
        async for chunk in self.edge.Communicate(text, voice).stream():
            if chunk["type"] == "audio":
                out += chunk["data"]
        return bytes(out)

    def synth(self, text: str, lang: str = "hinglish", voice: str | None = None) -> np.ndarray:
        voice = voice or self.voices.get(lang, "hi-IN-SwaraNeural")
        try:
            mp3 = asyncio.run(asyncio.wait_for(self._mp3(text, voice), self.timeout))
        except Exception as e:   # network, timeout, service errors
            raise TTSError(f"edge-tts: {type(e).__name__}: {e}") from e
        if not mp3:
            raise TTSError("edge-tts returned no audio")
        p = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-f", "s16le", "-ac", "1",
                            "-ar", str(RATE), "pipe:1"], input=mp3, capture_output=True)
        if p.returncode != 0:
            raise TTSError(f"ffmpeg decode failed: {p.stderr.decode()[:200]}")
        return np.frombuffer(p.stdout, dtype=np.int16).copy()


class SayTTS:
    """macOS `say`. Free and offline; robotic, but Lekha (hi_IN) reads Devanagari and Roman Hinglish."""
    name = "say"

    def __init__(self, voices: dict):
        self.voices = voices
        self.label = "macOS say (" + ", ".join(sorted(set(voices.values()))) + ")"

    def synth(self, text: str, lang: str = "hinglish", voice: str | None = None) -> np.ndarray:
        voice = voice or self.voices.get(lang, "Lekha")
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "out.wav"
            p = subprocess.run(["say", "-v", voice, "-o", str(out), "--data-format=LEI16@16000", text],
                               capture_output=True, text=True)
            if p.returncode != 0:
                raise TTSError(f"say failed: {p.stderr.strip()}")
            return from_wav_bytes(out.read_bytes())


class TTS:
    """Primary with fallback. Returns (audio, ms, provider_name)."""

    def __init__(self, cfg: dict, provider: str | None = None):
        self.cfg = cfg
        self.say = SayTTS(cfg["say_voice"])
        provider = provider or cfg["provider"]
        self.primary, self.init_error = self.say, None
        try:
            if provider == "sarvam":
                self.primary = SarvamTTS(cfg)
            elif provider == "edge":
                self.primary = EdgeTTS(cfg["edge_voice"], cfg.get("timeout_s", 4.0))
        except TTSError as e:
            self.init_error = str(e)
        self.fallback = self.say if cfg.get("fallback") == "say" else None
        self.chars = 0                 # billed characters (cache misses on a hosted provider)
        self.errors: list[str] = []
        self.cache = Path(cfg["cache_dir"]) if cfg.get("cache_dir") else None
        if self.cache:
            self.cache.mkdir(parents=True, exist_ok=True)
        self.hits = self.misses = 0

    @property
    def label(self) -> str:
        s = self.primary.label
        if self.init_error:
            s += f" — primary unavailable: {self.init_error}"
        return s

    def _cache_path(self, text: str, lang: str) -> Path | None:
        if not self.cache:
            return None
        voice = getattr(self.primary, "voices", {}).get(lang) or getattr(self.primary, "cfg", {}).get("sarvam_speaker", "")
        key = hashlib.sha1(f"{self.primary.name}|{voice}|{lang}|{text}".encode()).hexdigest()[:20]
        return self.cache / f"{self.primary.name}-{key}.wav"

    def synth(self, text: str, lang: str, fail: bool = False) -> tuple[np.ndarray, float, str]:
        t0 = time.monotonic()
        try:
            if fail:
                raise TTSError("injected TTS failure")
            path = self._cache_path(text, lang)
            if path and path.exists():
                self.hits += 1
                return _tidy(from_wav_bytes(path.read_bytes())), (time.monotonic() - t0) * 1000, self.primary.name + "(cache)"
            audio, used = _tidy(self.primary.synth(text, lang)), self.primary.name
            self.misses += 1
            if path:
                path.write_bytes(to_wav_bytes(audio))
            if self.primary is not self.say:
                self.chars += len(text)
        except TTSError as e:
            if not self.fallback or self.fallback is self.primary and not fail:
                raise
            self.errors.append(str(e))
            audio, used = _tidy(self.fallback.synth(text, lang)), self.fallback.name + "(fallback)"
        return audio, (time.monotonic() - t0) * 1000, used
