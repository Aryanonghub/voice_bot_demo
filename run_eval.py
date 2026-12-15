#!/usr/bin/env python3
"""Run scenarios against the agent and write results/results.md.

    python run_eval.py                                 # in a terminal: menu to pick scenarios (or paste a new one)
    python run_eval.py scenarios/                      # all of scenarios/, text mode, no questions (the brief's form)
    python run_eval.py --all                           # same as scenarios/
    python run_eval.py scenarios/ --nlu rules          # offline, no API key
    python run_eval.py scenarios/starter/P1_happy_path.yaml new_scenarios/
    python run_eval.py scenarios/ --mode both          # text for all, then audio (real time, ~1 min/scenario)
    python run_eval.py scenarios/ --mode audio --stt mlx --tts say --nlu rules   # audio fully offline
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import os
import time
import warnings

# keep the terminal clean: no Hugging Face / transformers chatter
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore")

# The agent lives in calling-runtime/ (a folder name with a hyphen, so not a package): put it on the path.
sys.path.insert(0, str(Path(__file__).resolve().parent / "calling-runtime"))

from dotenv import load_dotenv

from runtime.config import load_config
from runtime.call.pipeline import make_nlu
from harness.judge import diagnose
from harness.scoring.score import score
from harness.report import write_report
from harness.runners.text import run_text
from harness import ui
from harness.scenario import ScenarioError, discover, load_scenario


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="scenario files or folders (none: interactive menu in a terminal, "
                                            "otherwise all of scenarios/)")
    ap.add_argument("--all", action="store_true", help="run all of scenarios/ without the menu")
    ap.add_argument("--mode", choices=["text", "audio", "both"])
    ap.add_argument("--nlu", choices=["chain", "groq", "gemini", "rules"], help="override nlu.provider in settings.yaml")
    ap.add_argument("--stt", choices=["deepgram", "groq", "mlx", "whisper"], help="override audio.stt.provider")
    ap.add_argument("--tts", choices=["edge", "say"], help="override audio.tts.provider")
    ap.add_argument("--out", default="results/results.md")
    ap.add_argument("--runs-dir", default="runs", help="per-call transcripts and outcome JSON")
    ap.add_argument("--no-diagnose", action="store_true", help="skip the LLM diagnosis of failed scenarios")
    args = ap.parse_args()
    used_menu = False
    if not args.paths:
        if args.all or not sys.stdin.isatty():
            args.paths = ["scenarios"]
        else:
            from harness.menu import choose
            try:
                args.paths, args.mode = choose(args.mode)
                used_menu = True
            except (KeyboardInterrupt, EOFError):
                print("\ncancelled")
                return 130
    args.mode = args.mode or "text"

    load_dotenv()
    cfg = load_config()
    provider = args.nlu or cfg.settings["nlu"]["provider"]
    nlu = make_nlu(cfg, provider)
    n = cfg.settings["nlu"]
    # the label is built from the configured chain, so it always shows the models really in use
    chain = [c.replace("groq:", "Groq ").replace("openai:", "OpenAI ") if ":" in c else
             {"gemini": f"Gemini {n['gemini_model']}", "groq": f"Groq {n.get('groq_model')}",
              "openai": f"OpenAI {n.get('openai_model')}"}.get(c, c) for c in n.get("chain", [])]
    label = {"chain": "chain: " + " → ".join(chain) + "  (next one on failure / rate limit)",
             "groq": f"Groq {n.get('groq_model')}", "openai": f"OpenAI {n.get('openai_model')}",
             "gemini": f"Gemini {n['gemini_model']}"}.get(provider, "rules (offline keyword NLU)")
    cfg.settings["nlu"]["active_model"] = {"gemini": n["gemini_model"], "groq": n.get("groq_model"),
                                           "openai": n.get("openai_model"), "chain": " → ".join(chain)}.get(provider, "none (rules)")

    scenarios, skipped = [], []
    for path in discover(args.paths):
        try:
            scenarios.append(load_scenario(path))
        except ScenarioError as e:
            skipped.append(f"{path}: {e}")

    if not used_menu:
        ui.title("EMI reminder agent · evaluation")
    else:
        print()
    ui.kv("scenarios", f"{len(scenarios)}" + (ui.yellow(f"  ({len(skipped)} skipped)") if skipped else ""))
    ui.kv("mode", args.mode)
    ui.kv("LLM", label)
    for sk in skipped:
        print(f"  {ui.yellow('skip')}         {sk}")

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
        if mode == "audio":
            ui.section("Audio mode  " + ui.dim("(real time: about 1 min per scenario; the call prints as it happens)"))
            ui.kv("STT", stt.label)
            ui.kv("voice", tts.label)
            ui.kv("turns", audio_labels["vad"])
            print()
        else:
            ui.section("Text mode")
        for i, scn in enumerate(scenarios, 1):
            t0 = time.monotonic()
            if mode == "audio":
                live = sys.stdout.isatty()
                if live:
                    print(f"  [{i:>2}/{len(scenarios)}]  {ui.cyan(scn.id)}  {ui.dim(scn.description[:50])}")
                r = run_audio(scn, cfg, nlu, stt, tts, Path(args.runs_dir), live=live)
            else:
                r = run_text(scn, cfg, nlu, Path(args.runs_dir))
            # §5: breaking a PDF rule fails the scenario even if the JSON is right; the score shows how close it got
            sc = score(r, mode)
            for x in sc["rules"]:
                if x["ok"] is False and x["n"] in ("6", "§6", "5") and not any(x["why"] and x["why"] in f for f in r["failures"]):
                    r["failures"].append(f"rule {x['n']} {x['rule']}: {x['why']}")
            r["passed"] = not r["failures"]
            r.update(score(r, mode))
            results.append(r)
            ui.result_line(i, len(scenarios), scn.id, mode, r["passed"], r["outcome"]["disposition"],
                           time.monotonic() - t0, r["score"])
            ui.comparison(r["fields"], r["rules"])
            if r["failures"]:
                ui.failure_detail(r["failures"])
                if not args.no_diagnose:
                    r["diagnosis"] = diagnose(cfg, r, scn)     # advice only, nothing is changed
                    ui.diagnosis(r["diagnosis"])
            # LLM-judged checks are in the rule list above (rows marked "+") and in failures when they fail

    if not results:
        print(ui.red("  no scenarios ran"))
        return 2
    write_report(results, cfg.settings, label, Path(args.out), audio_labels)
    rows = [(m, sum(r["passed"] for r in results if r["mode"] == m), sum(r["mode"] == m for r in results),
             sum(r["score"] for r in results if r["mode"] == m) / max(1, sum(r["mode"] == m for r in results)))
            for m in modes]
    ui.summary(rows, args.out, str(Path(args.out).parent / "transcripts") + "/")
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
