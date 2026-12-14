#!/usr/bin/env python3
"""Run every scenario in a folder against the agent and write results.md.

    python run_eval.py scenarios/                      # text mode, NLU from config/settings.yaml
    python run_eval.py scenarios/ --nlu rules          # offline, no API key
    python run_eval.py scenarios/P1_happy_path.yaml new_scenarios/
    python run_eval.py scenarios/ --mode both          # text for all, then audio (real time, ~1 min/scenario)
    python run_eval.py scenarios/ --mode audio --stt mlx --tts say --nlu rules   # audio fully offline
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from agent.config import load_config
from agent.pipeline import make_nlu
from harness.report import write_report
from harness.runner_text import run_text
from harness.scenario import ScenarioError, discover, load_scenario


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="scenario files or folders")
    ap.add_argument("--mode", choices=["text", "audio", "both"], default="text")
    ap.add_argument("--nlu", choices=["chain", "groq", "gemini", "anthropic", "rules"], help="override nlu.provider in settings.yaml")
    ap.add_argument("--stt", choices=["deepgram", "groq", "mlx", "whisper", "sarvam"], help="override audio.stt.provider")
    ap.add_argument("--tts", choices=["edge", "say", "sarvam"], help="override audio.tts.provider")
    ap.add_argument("--out", default="results.md")
    ap.add_argument("--runs-dir", default="runs", help="per-call transcripts and outcome JSON")
    args = ap.parse_args()

    load_dotenv()
    cfg = load_config()
    provider = args.nlu or cfg.settings["nlu"]["provider"]
    nlu = make_nlu(cfg, provider)
    n = cfg.settings["nlu"]
    label = {"anthropic": f"Claude {n['model']} (effort {n.get('effort')})",
             "chain": f"chain: Groq {n.get('groq_model')} → Gemini {n['gemini_model']} (+ {', '.join(n.get('gemini_fallback_models') or [])}) on rate limits",
             "groq": f"Groq {n.get('groq_model')}",
             "gemini": f"Gemini {n['gemini_model']} (Google AI Studio; on 429/503: {', '.join(n.get('gemini_fallback_models') or []) or 'none'})"}.get(provider, "rules (offline keyword NLU)")
    cfg.settings["nlu"]["active_model"] = {"anthropic": n["model"], "gemini": n["gemini_model"], "groq": n.get("groq_model"),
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
            from agent.audio.stt import STT
            from agent.audio.tts import TTS
            from harness.runner_audio import run_audio
            a = cfg.settings["audio"]
            stt, tts = STT(a["stt"], args.stt), TTS(a["tts"], args.tts)
            audio_labels = {"stt": stt.label, "tts": tts.label,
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
