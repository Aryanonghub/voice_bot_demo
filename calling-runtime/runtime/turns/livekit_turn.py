"""End-of-turn model (optional, for comparison): LiveKit's multilingual turn detector (livekit/turn-detector, v0.4.1-intl), run
locally with onnxruntime + tokenizers. Same model and input format as the LiveKit Agents plugin used in
the startup runtime this project borrows settings from.

LICENCE: the model is under the "LiveKit Model License", which only permits use together with the
LiveKit Agents framework, not standalone as here. It is therefore OFF by default (audio.turn_model:
smart_turn) and offered only as a selectable option to compare against Smart Turn in testing.

Given the last few turns and the caller's words so far, it returns P(the caller has finished). We feed
it the raw STT text: Deepgram writes Hindi in Devanagari, which the model handles far better than Roman
Hinglish ("मैं यह" → 0.0004 = not finished; "मैं यह चौबीस तारीख तक कर दूंगा" → 0.82 = finished).
If the model files aren't found, available is False and the session falls back to a word list.
"""
from __future__ import annotations

import glob
import json
import os
import re
import unicodedata
from pathlib import Path

import numpy as np

MAX_TOKENS = 128          # as in the LiveKit plugin
MAX_TURNS = 6


def _find_model_dir(configured: str | None) -> Path | None:
    candidates = [configured] if configured else []
    hub = os.path.expanduser("~/.cache/huggingface/hub/models--livekit--turn-detector/snapshots/*")
    candidates += sorted(glob.glob(hub))
    for c in candidates:
        if c and Path(c, "onnx", "model_q8.onnx").exists() and "hi" in json.loads(Path(c, "languages.json").read_text()):
            return Path(c)          # the multilingual revision (has a Hindi threshold)
    return None


class LiveKitTurn:
    def __init__(self, cfg: dict):
        self.threshold = cfg.get("threshold", 0.2)
        self.available = False
        self.error = ""
        d = _find_model_dir(cfg.get("model_dir"))
        if d is None:
            self.error = "livekit/turn-detector (multilingual) not found; see README to download it"
            return
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
            self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            self.sess = ort.InferenceSession(str(d / "onnx" / "model_q8.onnx"), providers=["CPUExecutionProvider"],
                                             sess_options=opts)
            self.available = True
            self.label = f"LiveKit turn-detector multilingual ({d.name[:8]}), threshold {self.threshold}"
        except Exception as e:            # missing package, bad file: fall back
            self.error = f"{type(e).__name__}: {e}"

    @staticmethod
    def _norm(text: str) -> str:
        t = unicodedata.normalize("NFKC", text.lower())
        t = "".join(ch for ch in t if not (unicodedata.category(ch).startswith("P") and ch not in "'-"))
        return re.sub(r"\s+", " ", t).strip()

    def probability(self, history: list[tuple[str, str]], text: str) -> float:
        """history: [(role, text)] with role "assistant"/"user"; text: the caller's words so far."""
        msgs: list[list[str]] = []
        for role, content in history[-(MAX_TURNS - 1):] + [("user", text)]:
            content = self._norm(content)
            if not content:
                continue
            if msgs and msgs[-1][0] == role:          # merge adjacent turns, as in training
                msgs[-1][1] += " " + content
            else:
                msgs.append([role, content])
        convo = "".join(f"<|im_start|>{r}\n{c}<|im_end|>\n" for r, c in msgs)
        convo = convo[: convo.rfind("<|im_end|>")]   # the current turn is still open
        ids = self.tok.encode(convo, add_special_tokens=False).ids[-MAX_TOKENS:]
        out = self.sess.run(None, {"input_ids": np.array([ids], dtype=np.int64)})[0]
        return float(out.flatten()[-1])

    def finished(self, history: list[tuple[str, str]], text: str) -> bool:
        return self.probability(history, text) >= self.threshold


if __name__ == "__main__":
    # One-time setup on a new machine:  python calling-runtime/agent_runtime.py download-files
    from huggingface_hub import hf_hub_download
    for f in ["tokenizer.json", "tokenizer_config.json", "languages.json", "config.json", "onnx/model_q8.onnx"]:
        path = hf_hub_download("livekit/turn-detector", f, revision="v0.4.1-intl")
    print("turn detector ready:", Path(path).parent.parent)
