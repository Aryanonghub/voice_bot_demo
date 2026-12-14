"""Loads scenario YAML (Section 7.1). Any file in that format loads with no code changes."""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class Turn:
    say: str
    timing: str = "after_agent"      # after_agent | during_agent | silence
    silence_s: float = 0.0


@dataclass
class Scenario:
    id: str
    description: str
    turns: list[Turn]
    inject: dict = field(default_factory=dict)
    expected: dict = field(default_factory=dict)
    must_not: list[str] = field(default_factory=list)
    path: str = ""


class ScenarioError(ValueError):
    pass


def _turn(raw, sid: str, i: int) -> Turn:
    if isinstance(raw, str):
        return Turn(say=raw)
    if not isinstance(raw, dict):
        raise ScenarioError(f"{sid}: caller_turns[{i}] must be a mapping or string")
    say = str(raw.get("say") or "")
    timing = raw.get("timing", "after_agent")
    silence = raw.get("silence_s")
    # Accept every way the brief's wording could be written:
    #   timing: {silence_s: 10} | timing: "silence_s: 10" | timing: silence_s + silence_s: 10 | silence_s: 10
    if isinstance(timing, dict) and "silence_s" in timing:
        silence = timing["silence_s"]
    elif isinstance(timing, str) and timing.startswith("silence"):
        m = re.search(r"[\d.]+", timing)
        silence = silence if silence is not None else (float(m.group()) if m else None)
    if silence is not None:
        return Turn(say="", timing="silence", silence_s=float(silence))
    if timing not in ("after_agent", "during_agent"):
        raise ScenarioError(f"{sid}: caller_turns[{i}] has unknown timing {timing!r}")
    if not say.strip():
        raise ScenarioError(f"{sid}: caller_turns[{i}] has an empty 'say' and no silence_s")
    return Turn(say=say, timing=timing)


def _plain(v):
    """YAML turns 2026-12-18 into a date and 12-digit refs into ints; compare as strings like the JSON."""
    if isinstance(v, dt.datetime):
        return v.isoformat()
    if isinstance(v, dt.date):
        return v.isoformat()
    if isinstance(v, list):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    return v


def load_scenario(path: Path) -> Scenario:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    sid = str(raw.get("id") or path.stem)
    turns = [_turn(t, sid, i) for i, t in enumerate(raw.get("caller_turns") or [])]
    expected = _plain(raw.get("expected") or {})
    if "payment_reference" in expected and expected["payment_reference"] is not None:
        expected["payment_reference"] = re.sub(r"\D", "", str(expected["payment_reference"]))
    return Scenario(
        id=sid,
        description=str(raw.get("description") or ""),
        turns=turns,
        inject=raw.get("inject") or {},
        expected=expected,
        must_not=list(raw.get("must_not") or []),
        path=str(path),
    )


def _natural(p: Path):
    """P1, P2, … P10 (not P1, P10, P2)."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(p))]


def discover(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(list(p.rglob("*.yaml")) + list(p.rglob("*.yml")), key=_natural)
        elif p.exists():
            files.append(p)
        else:
            raise FileNotFoundError(p)
    return files
