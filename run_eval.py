#!/usr/bin/env python3
"""Run every scenario in a folder against the agent and write results.md.

    python run_eval.py scenarios/                      # text mode, NLU from config/settings.yaml
    python run_eval.py scenarios/ --nlu rules          # offline, no API key
    python run_eval.py scenarios/P1_happy_path.yaml new_scenarios/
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
    ap.add_argument("--nlu", choices=["anthropic", "rules"], help="override nlu.provider in settings.yaml")
    ap.add_argument("--out", default="results.md")
    ap.add_argument("--runs-dir", default="runs", help="per-call transcripts and outcome JSON")
    args = ap.parse_args()

    load_dotenv()
    cfg = load_config()
    provider = args.nlu or cfg.settings["nlu"]["provider"]
    nlu = make_nlu(cfg, provider)
    label = f"{provider} ({cfg.settings['nlu']['model']}, effort {cfg.settings['nlu'].get('effort')})" if provider == "anthropic" else "rules (offline keyword NLU)"

    scenarios = []
    for path in discover(args.paths):
        try:
            scenarios.append(load_scenario(path))
        except ScenarioError as e:
            print(f"SKIP {path}: {e}", file=sys.stderr)

    results = []
    modes = ["text", "audio"] if args.mode == "both" else [args.mode]
    for mode in modes:
        if mode == "audio":
            print("audio mode is not built yet; skipping (see README)", file=sys.stderr)
            continue
        for scn in scenarios:
            r = run_text(scn, cfg, nlu, Path(args.runs_dir))
            results.append(r)
            status = "PASS" if r["passed"] else "FAIL"
            print(f"{status}  {scn.id:<32} {r['outcome']['disposition']:<20} " + ("; ".join(r["failures"]) if r["failures"] else ""))

    if not results:
        print("no scenarios ran", file=sys.stderr)
        return 2
    write_report(results, cfg.settings, label, Path(args.out))
    passed = sum(r["passed"] for r in results)
    print(f"\n{passed} / {len(results)} passed. Report: {args.out}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
