"""End-of-turn model: Pipecat's Smart Turn v3 (pipecat-ai/smart-turn-v3, BSD-2-Clause, usable standalone).

It listens to the caller's audio for the current turn (up to the last 8 s) and returns P(the turn is
complete), from prosody (pitch, rhythm, a trailing-off voice) as well as words, so it does not depend
on how Hinglish is spelled. Same pre-processing as the reference implementation
(github.com/pipecat-ai/smart-turn, inference.py): Whisper log-mel features, 8 s window, ONNX on CPU.

Note: an earlier version used LiveKit's turn-detector model standalone. Its licence only allows use
inside the LiveKit Agents framework, so it was removed (see README).
If the model can't be loaded, available is False and the session falls back to a word list.
"""
from __future__ import annotations

import numpy as np

from runtime.voice.pcm import RATE

REPO, FILENAME = "pipecat-ai/smart-turn-v3", "smart-turn-v3.2-cpu.onnx"
WINDOW_S = 8


class SmartTurn:
    def __init__(self, cfg: dict):
        self.threshold = cfg.get("threshold", 0.5)
        self.available = False
        self.error = ""
        if not cfg.get("enabled", True):
            self.error = "Smart Turn off"
            return
        try:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
            from transformers import WhisperFeatureExtractor
            path = cfg.get("model_path")
            if not path:
                try:      # already downloaded: no network call (and no Hub warning)
                    path = hf_hub_download(REPO, FILENAME, local_files_only=True)
                except Exception:
                    path = hf_hub_download(REPO, FILENAME)          # first run: 8 MB download
            opts = ort.SessionOptions()
            opts.inter_op_num_threads = 1
            opts.intra_op_num_threads = 1
            self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"], sess_options=opts)
            self.features = WhisperFeatureExtractor(chunk_length=WINDOW_S)
            self.available = True
            self.label = f"Smart Turn v3.2 (Pipecat, BSD-2, ONNX CPU), complete if P >= {self.threshold}"
        except Exception as e:           # offline, package missing: fall back
            self.error = f"{type(e).__name__}: {e}"

    def probability(self, audio: np.ndarray) -> float:
        """P(turn complete) for the caller's audio so far (16 kHz int16)."""
        a = audio.astype(np.float32) / 32768
        a = a[-WINDOW_S * RATE:]
        x = self.features(a, sampling_rate=RATE, return_tensors="np", padding="max_length",
                          max_length=WINDOW_S * RATE, truncation=True, do_normalize=True)
        out = self.sess.run(None, {"input_features": x.input_features.astype(np.float32)})
        return float(np.asarray(out[0]).flatten()[0])

    def finished(self, audio: np.ndarray) -> bool:
        return self.probability(audio) >= self.threshold


if __name__ == "__main__":
    # optional pre-download:  python calling-runtime/agent_runtime.py download-files
    st = SmartTurn({})
    print("Smart Turn ready" if st.available else f"Smart Turn unavailable: {st.error}")
