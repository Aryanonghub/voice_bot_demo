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


def result_line(i: int, n: int, sid: str, mode: str, passed: bool, disposition: str, seconds: float,
                pct: int | None = None) -> None:
    mark = green("✔ PASS") if passed else red("✘ FAIL")
    sc = "" if pct is None else (green if pct == 100 else yellow if pct >= 70 else red)(f"{pct:>3}/100")
    print(f"  [{i:>2}/{n}]  {sid:<34} {mark}  {sc}   {disposition:<19} {dim(f'{seconds:5.1f} s')}")


def _v(x) -> str:
    if isinstance(x, list):
        return "; ".join(f"{p.get('amount_inr')}@{p.get('date')}" if isinstance(p, dict) else str(p) for p in x) or "[]"
    return "null" if x is None else str(x).lower() if isinstance(x, bool) else str(x)


def comparison(fields: list[dict], rules: list[dict]) -> None:
    """Expected (scenario YAML) next to the agent's outcome JSON, then the PDF rules ticked."""
    if fields:
        print(f"           {dim('field'.ljust(20))} {dim('expected (yaml)'.ljust(26))} {dim('agent json')}")
        for f in fields:
            mark = green("✔") if f["ok"] else red("✘")
            got = _v(f["got"])
            print(f"         {mark} {f['field'][:20].ljust(20)} {_v(f['expected'])[:26].ljust(26)} "
                  f"{got if f['ok'] else red(got)}")
    print(f"           {dim('PDF rules')}  {dim('(– = does not apply to this run)')}")
    for x in rules:
        mark = {True: green("✔"), False: red("✘"), None: dim("–")}[x["ok"]]
        print(f"         {mark} {x['n']:>2}  {x['rule']}")


def _plain(s: str) -> str:
    import re
    return re.sub(r"\x1b\[[0-9;]*m", "", s)


def failure_detail(lines: list[str]) -> None:
    for line in lines:
        print(f"           {red('└')} {' '.join(str(line).split())[:200]}")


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
    for mode, passed, total, avg in rows:
        colour = green if passed == total else red
        print(f"  {bold(mode.ljust(6))} {colour(f'{passed} / {total} passed')}   average score {avg:.0f}/100")
    rule()
    kv("report", report)
    kv("outcomes", report.replace(".md", ".json"))
    kv("transcripts", transcripts)
    rule("═")
