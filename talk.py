#!/usr/bin/env python3
"""Talk to the agent by typing (text mode). Audio comes later.

    python talk.py             # NLU from settings.yaml
    python talk.py --nlu rules

Type a line as the caller. Prefix with '!' to interrupt (during_agent), type '...' for 5 s of silence,
and an empty line to hang up.
"""
from __future__ import annotations

import argparse
import json

from dotenv import load_dotenv

from agent.config import load_config
from agent.pipeline import make_nlu, new_call


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nlu", choices=["chain", "groq", "gemini", "anthropic", "rules"])
    args = ap.parse_args()
    load_dotenv()
    cfg = load_config()
    agent = new_call(cfg, "live-talk", nlu=make_nlu(cfg, args.nlu))
    shown = 0

    def show():
        nonlocal shown
        for t in agent.log.agent_turns[shown:]:
            tag = " (holding)" if t.kind == "holding" else ""
            print(f"  AGENT{tag}: {t.text}")
        shown = len(agent.log.agent_turns)

    agent.start()
    show()
    while not agent.closed:
        line = input("CALLER> ").strip()
        if not line:
            break
        if line == "...":
            agent.on_silence(5)
        elif line.startswith("!"):
            agent.on_caller(line[1:].strip(), timing="during_agent")
        else:
            agent.on_caller(line)
        show()
    print(json.dumps(agent.end_call(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
