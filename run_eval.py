#!/usr/bin/env python3
"""Run every scenario in a folder against the agent and write results.md.

    python run_eval.py scenarios/                      # text mode, NLU from config/settings.yaml
    python run_eval.py scenarios/ --nlu rules          # offline, no API key
    python run_eval.py scenarios/starter/P1_happy_path.yaml new_scenarios/
    python run_eval.py scenarios/ --mode both          # text for all, then audio (real time, ~1 min/scenario)
    python run_eval.py scenarios/ --mode audio --stt mlx --tts say --nlu rules   # audio fully offline
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# The agent lives in calling-runtime/ (a folder name with a hyphen, so not a package): put it on the path.
sys.path.insert(0, str(Path(__file__).resolve().parent / "calling-runtime"))

from dotenv import load_dotenv

from runtime.config import load_config
from runtime.call.pipeline import make_nlu
from harness.report import write_report
from harness.runners.text import run_text
from harness.scenario import ScenarioError, discover, load_scenario


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="scenario files or folders")
    ap.add_argument("--mode", choices=["text", "audio", "both"], default="text")
    ap.add_argument("--nlu", choices=["chain", "groq", "gemini", "rules"], help="override nlu.provider in settings.yaml")
    ap.add_argument("--stt", choices=["deepgram", "groq", "mlx", "whisper"], help="override audio.stt.provider")
    ap.add_argument("--tts", choices=["edge", "say"], help="override audio.tts.provider")
    ap.add_argument("--out", default="results/results.md")
    ap.add_argument("--runs-dir", default="runs", help="per-call transcripts and outcome JSON")
    args = ap.parse_args()

    load_dotenv()
    cfg = load_config()
    provider = args.nlu or cfg.settings["nlu"]["provider"]
    nlu = make_nlu(cfg, provider)
    n = cfg.settings["nlu"]
    label = {             "chain": f"chain: Groq {n.get('groq_model')} → Gemini {n['gemini_model']} (+ {', '.join(n.get('gemini_fallback_models') or [])}) on rate limits",
             "groq": f"Groq {n.get('groq_model')}",
             "gemini": f"Gemini {n['gemini_model']} (Google AI Studio; on 429/503: {', '.join(n.get('gemini_fallback_models') or []) or 'none'})"}.get(provider, "rules (offline keyword NLU)")
    cfg.settings["nlu"]["active_model"] = {"gemini": n["gemini_model"], "groq": n.get("groq_model"),
                                           "chain": f"{n.get('groq_model')} → {n['gemini_model']}"}.get(provider, "none (rules)")

    scenarios = []
    for path in discover(args.paths):
        try:
            scenarios.append(load_scenario(path))
        except ScenarioError as e:
            print(f"SKIP {path}: {e}", file=sys.stderr)

    results = []
    modes = ["text", "audio"] if args.mode == "both" else [args.mode]
    audio_labels = None
    for mode in modes:
        if mode == "audio":
            from runtime.providers.stt import STT
            from runtime.providers.tts import TTS
            from harness.runners.audio import run_audio
            a = cfg.settings["audio"]
            stt, tts = STT(a["stt"], args.stt), TTS(a["tts"], args.tts)
            from runtime.turns.livekit_turn import LiveKitTurn
            from runtime.turns.smart_turn import SmartTurn
            from runtime.turns.vad import Endpointer
            kind = a.get("turn_model", "smart_turn")
            td = LiveKitTurn(a.get("livekit_turn", {})) if kind == "livekit" else \
                SmartTurn({**a.get("smart_turn", {}), "enabled": kind == "smart_turn"})
            vad = Endpointer(a["vad"])
            wait = (a["vad"]["end_silence_ms_livekit"] if kind == "livekit" else a["vad"]["end_silence_ms_with_turn_model"]) \
                if td.available else a["vad"]["end_silence_ms"]
            audio_labels = {"stt": stt.label, "tts": tts.label,
                            "vad": (f"{'Silero VAD (ONNX)' if vad.engine == 'silero' else 'webrtcvad'}, {wait} ms silence, then "
                                    + (td.label if td.available else f"a trailing-word check only ({td.error or kind})")),
                            "caller": f"edge-tts {a['caller_voice']} (macOS say if unreachable)"}
            print(f"audio mode — STT: {stt.label}; TTS: {tts.label}", file=sys.stderr)
        for scn in scenarios:
            if mode == "audio":
                r = run_audio(scn, cfg, nlu, stt, tts, Path(args.runs_dir))
            else:
                r = run_text(scn, cfg, nlu, Path(args.runs_dir))
            results.append(r)
            status = "PASS" if r["passed"] else "FAIL"
            print(f"{status}  {mode:<5} {scn.id:<32} {r['outcome']['disposition']:<20} " + ("; ".join(r["failures"]) if r["failures"] else ""))

    if not results:
        print("no scenarios ran", file=sys.stderr)
        return 2
    write_report(results, cfg.settings, label, Path(args.out), audio_labels)
    passed = sum(r["passed"] for r in results)
    print(f"\n{passed} / {len(results)} passed. Report: {args.out}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
