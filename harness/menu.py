"""Interactive scenario picker for `python run_eval.py` with no arguments (in a terminal).

Lists every scenario under scenarios/ grouped by folder (starter / extra / new), lets you pick by
number, range or group, or paste a new scenario's YAML, which is saved to scenarios/new/<id>.yaml
and run. `python run_eval.py <folder or files>` never asks: that is the brief's one-command form.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

from harness import ui


def _discard_pending_input() -> None:
    """Throw away anything already typed/pasted but not yet read (terminals only)."""
    try:
        import termios
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except Exception:
        pass
from harness.scenario import ScenarioError, discover, load_scenario

SCENARIOS = Path("scenarios")
NEW_DIR = SCENARIOS / "new"
GENERATED = Path("generated_scenarios")    # LLM-written scenarios: not listed, run with "g"
GROUPS = {"s": "starter", "x": "extra", "n": "new"}


def _natural(p: Path):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.stem)]


def _listing() -> list[tuple[str, Path, str]]:
    """[(group, path, description)] in display order."""
    rows = []
    files = discover([str(SCENARIOS)]) if SCENARIOS.exists() else []
    order = {"starter": 0, "extra": 1, "new": 2}
    files.sort(key=lambda p: (order.get(p.parent.name, 3), p.parent.name, _natural(p)))
    for p in files:
        try:
            desc = load_scenario(p).description
        except (ScenarioError, yaml.YAMLError, OSError) as e:
            desc = f"(invalid: {e})"
        rows.append((p.parent.name if p.parent != SCENARIOS else "scenarios", p, desc))
    return rows


def _print(rows) -> None:
    ui.title("EMI reminder agent · evaluation")
    group = None
    for i, (g, p, desc) in enumerate(rows, 1):
        if g != group:
            group = g
            label = {"starter": "Starter  (P1–P10, from the brief)", "extra": "Extra", "new": "New  (reviewer files)"}.get(g, g)
            print(f"\n  {ui.bold(label)}")
        print(f"   {ui.cyan(f'{i:>3}')}  {p.stem:<32} {ui.dim(desc[:38])}")
    print(f"\n  {ui.dim('Extra (X01–X17), New (X18+) and generated scenarios are not listed: x, n, g run them.')}")


def _parse(choice: str, rows, every=None) -> list[Path] | None:
    """rows: the listed scenarios (numbers refer to these); every: all hand-written ones (for a / x / n)."""
    every = every if every is not None else rows
    choice = choice.strip().lower()
    if choice in ("a", "all", ""):
        return [p for _, p, _ in every]
    if choice in GROUPS:
        return [p for g, p, _ in every if g == GROUPS[choice]]
    if choice == "g":
        return discover([str(GENERATED)]) if GENERATED.exists() else None
    picked = []
    for part in re.split(r"[,\s]+", choice):
        if not part:
            continue
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not m:
            return None
        lo, hi = int(m.group(1)), int(m.group(2) or m.group(1))
        if not (1 <= lo <= hi <= len(rows)):
            return None
        picked += [rows[i - 1][1] for i in range(lo, hi + 1)]
    return picked or None


def _paste() -> Path | None:
    ui.section("Paste a new scenario")
    print(f"  {ui.dim('Paste the YAML, then press Enter on an empty line (Ctrl-D also ends it).')}")
    lines = []
    for line in sys.stdin:
        if not line.strip() and lines:       # an empty line after some text ends the paste
            break
        if line.strip():
            lines.append(line)
    text = "".join(lines).strip()
    if not text:
        return None
    try:
        raw = yaml.safe_load(text) or {}
        if not isinstance(raw, dict) or "caller_turns" not in raw:
            raise yaml.YAMLError("no caller_turns: this doesn't look like a scenario")
    except yaml.YAMLError as e:
        _discard_pending_input()      # the rest of a bad paste must not be read as menu answers
        first = str(e).splitlines()[0]
        print(f"  {ui.red('✘')} that isn't a scenario ({first}).")
        print(f"  {ui.dim('Paste only the YAML: from `id:` to the end of `must_not`, then an empty line.')}")
        return None
    sid = str(raw.get("id") or "").strip()
    if not sid:
        sid = input("This scenario has no id. Name it (e.g. R1_new_case): ").strip() or "pasted_scenario"
        text = f"id: {sid}\n" + text
    sid = re.sub(r"[^\w-]+", "_", sid)
    NEW_DIR.mkdir(parents=True, exist_ok=True)
    path = NEW_DIR / f"{sid}.yaml"
    path.write_text(text + "\n", encoding="utf-8")
    try:
        load_scenario(path)
    except ScenarioError as e:
        print(f"  {ui.red('✘')} saved to {path}, but it is not a valid scenario: {e}")
        return None
    print(f"  {ui.green('✔')} saved to {path}")
    return path


def choose(mode_given: str | None) -> tuple[list[str], str]:
    """Ask which scenarios (and which mode) to run. Returns (paths, mode)."""
    every = _listing()
    rows = [r for r in every if r[0] == "starter"]      # only P1-P10 are listed
    _print(rows)
    while True:
        ui.section("1 · Choose scenarios")
        print(f"  {ui.cyan('3')} one   {ui.cyan('1,4')} several   {ui.cyan('7-9')} a range   "
              f"{ui.cyan('a')} all hand-written   {ui.cyan('s')} starter   {ui.cyan('x')} extra   {ui.cyan('n')} new   {ui.cyan('g')} generated (not listed)   {ui.cyan('p')} paste a new one")
        choice = input(f"  {ui.bold('›')} ").strip()
        if choice.lower() == "p":
            path = _paste()
            if path is None:
                continue
            paths = [path]
            break
        paths = _parse(choice, rows, every)
        if paths:
            break
        print(f"  {ui.yellow('Not understood, or nothing matched.')} Try e.g. 3, 1-5, s or a.")
    mode = mode_given
    if mode is None:
        ui.section("2 · Choose mode")
        print(f"  {ui.cyan('t')} text  {ui.dim('(default, seconds)')}   {ui.cyan('a')} audio  {ui.dim('(real time, ~1 min each)')}   "
              f"{ui.cyan('b')} both")
        m = input(f"  {ui.bold('›')} ").strip().lower()
        mode = {"a": "audio", "audio": "audio", "b": "both", "both": "both"}.get(m, "text")
    print(f"\n  {ui.green('→')} {len(paths)} scenario(s), {mode} mode")
    return [str(p) for p in paths], mode
