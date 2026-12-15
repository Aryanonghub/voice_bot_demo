"""Terminal output for run_eval.py: one consistent look for the header, menu, progress and summary.
Colours only when writing to a real terminal (plain text in logs / CI)."""
from __future__ import annotations

import os
import sys

_TTY = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None
WIDTH = 78


def _c(code: str, s: str) -> str:
    return f"\033[{code}m{s}\033[0m" if _TTY else s


def bold(s: str) -> str: return _c("1", s)
def dim(s: str) -> str: return _c("2", s)
def green(s: str) -> str: return _c("32", s)
def red(s: str) -> str: return _c("31", s)
def yellow(s: str) -> str: return _c("33", s)
def cyan(s: str) -> str: return _c("36", s)


def rule(char: str = "─") -> None:
    print(dim(char * WIDTH))


def title(text: str) -> None:
    print()
    rule("═")
    print(bold(f"  {text}"))
    rule("═")


def section(text: str) -> None:
    print()
    print(bold(text))
    rule()


def kv(key: str, value: str) -> None:
    print(f"  {dim(key.ljust(12))} {value}")


def result_line(i: int, n: int, sid: str, mode: str, passed: bool, disposition: str, seconds: float) -> None:
    mark = green("✔ PASS") if passed else red("✘ FAIL")
    print(f"  [{i:>2}/{n}]  {sid:<34} {mark}   {disposition:<19} {dim(f'{seconds:5.1f} s')}")


def failure_detail(lines: list[str]) -> None:
    for line in lines:
        print(f"           {red('└')} {line}")


def judged_line(j: dict) -> None:
    mark = {True: green("✔"), False: red("✘"), None: yellow("?")}[j["ok"]]
    what = f"{j['check']} = {j['value']!r}" if j["kind"] == "expected" else f"must_not {j['check']}"
    print(f"           {dim('judged by LLM')} {mark} {what}  {dim(str(j['evidence'])[:90])}")


def diagnosis(d: dict | None) -> None:
    if not d:
        return
    print(f"           {yellow('diagnosis')} [{d.get('category', '')}] {d.get('cause', '')}")
    if d.get("fix"):
        print(f"           {yellow('fix')}       {d['fix']}  {dim(d.get('where', ''))}")


def summary(rows: list[tuple[str, int, int]], report: str, transcripts: str) -> None:
    print()
    rule("═")
    for mode, passed, total in rows:
        colour = green if passed == total else red
        print(f"  {bold(mode.ljust(6))} {colour(f'{passed} / {total} passed')}")
    rule()
    kv("report", report)
    kv("outcomes", report.replace(".md", ".json"))
    kv("transcripts", transcripts)
    rule("═")
