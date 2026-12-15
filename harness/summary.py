"""Cost and latency per service, as terminal tables.

Printed once at the end of every run of run_eval.py, after all modes have finished.
"""
from __future__ import annotations

from harness.scoring.metrics import cost_per_call, percentile


def compute(results: list[dict], settings: dict, git: str = "", when: str = "") -> dict:
    p = settings["pricing"]
    c = cost_per_call(results, p)
    fx = p.get("usd_to_inr", 85.0)
    minutes = c["minutes"]
    audio = [r for r in results if r["mode"] == "audio"]
    secs = sum(r["call_seconds"] for r in audio) or 1
    chars = sum(r.get("spoken_chars", 0) for r in audio) * minutes * 60 / secs if audio else None
    prod = p.get("tts_production_usd_per_1k_chars")
    tts_usd = c["tts_usd"] or 0.0
    llm_name = (settings["nlu"].get("chain") or [settings["nlu"].get("provider", "")])[0]
    llm_name = {"openai": "OpenAI", "groq": "Groq", "gemini": "Gemini"}.get(llm_name.split(":")[0], llm_name) + \
        (" " + llm_name.split(":", 1)[1] if ":" in llm_name else "")
    stt_name = {"deepgram": "Deepgram nova-3 streaming"}.get(settings["audio"]["stt"].get("provider", ""),
                                                              settings["audio"]["stt"].get("provider", ""))
    tts_name = {"edge": "edge-tts", "say": "macOS say"}.get(settings["audio"]["tts"].get("provider", ""),
                                                           settings["audio"]["tts"].get("provider", ""))
    rows = [
        {"service": "STT (speech-to-text)", "what": stt_name,
         "unit": f"${p.get('stt_usd_per_min')} / min of audio", "usd": c["stt_usd"]},
        {"service": "LLM (understanding)", "what": llm_name,
         "unit": f"${p['llm_input_usd_per_mtok']} / 1M in, ${p['llm_output_usd_per_mtok']} / 1M out", "usd": c["llm_usd"]},
        {"service": "TTS (agent voice)", "what": tts_name,
         "unit": (f"${p.get('tts_usd_per_1k_chars')} / 1k chars" if p.get("tts_usd_per_1k_chars") else "free (unofficial)"),
         "usd": tts_usd if audio else None},
    ]
    total = sum(r["usd"] or 0 for r in rows)
    for r in rows:
        r["share"] = (r["usd"] or 0) / total * 100 if total else 0

    def pq(xs):
        return {"p50": percentile(xs, 50), "p95": percentile(xs, 95), "n": len(xs)}

    st = [s for r in audio for s in r.get("stages", [])]
    src = [s for r in audio for s in r.get("nlu_sources", [])]
    lat = {}
    if audio:
        lat = {
            "vad": pq([s["endpoint_ms"] for s in st if s.get("endpoint_ms") is not None]),
            "stt": pq([s["stt_ms"] for s in st if s.get("stt_ms") is not None]),
            "llm": pq([x for r in audio for x in r.get("nlu_llm_ms", [])]),
            "tts": pq([s["tts_first_ms"] for s in st if s.get("tts_first_ms") is not None]),
            "first_audio": pq([x for r in audio for x in r["turn_latencies_ms"]]),
            "answer": pq([x for r in audio for x in r.get("answer_latencies_ms", [])]),
            "turns": len(st),
            "llm_turns": sum(s.startswith("llm") for s in src),
            "fast_turns": sum(s == "rules(fast)" for s in src),
        }
    text = [r for r in results if r["mode"] == "text"]
    return {
        "git": git, "when": when, "minutes": minutes, "usd_to_inr": fx,
        "passed": {m: [sum(r["passed"] for r in results if r["mode"] == m), sum(r["mode"] == m for r in results)]
                   for m in ("text", "audio") if any(r["mode"] == m for r in results)},
        "cost": rows, "total_usd": total, "spoken_chars": chars, "tts_production_usd_per_1k_chars": prod,
        "latency": lat,
        "text_llm": pq([x for r in text for x in r.get("nlu_llm_ms", [])]) if text else None,
    }


# ------------------------------------------------------------------------- drawing

def _box(headers: list[str], rows: list[list[str]], right: set[int] = frozenset()) -> str:
    w = [max(len(str(x)) for x in col) for col in zip(headers, *rows)]
    line = lambda l, m, r: l + m.join("─" * (x + 2) for x in w) + r
    cell = lambda vals: "│" + "│".join(
        f" {str(v).rjust(w[i]) if i in right else str(v).ljust(w[i])} " for i, v in enumerate(vals)) + "│"
    out = [line("┌", "┬", "┐"), cell(headers), line("├", "┼", "┤")]
    for k, r in enumerate(rows):
        out.append(cell(r))
        if k < len(rows) - 1:
            out.append(line("├", "┼", "┤"))
    out.append(line("└", "┴", "┘"))
    return "\n".join(out)


def _money(usd: float | None, fx: float) -> str:
    return "–" if usd is None else f"${usd:.4f} (₹{usd * fx:.2f})"


def _ms(v) -> str:
    return "–" if v is None else f"{v:,.0f} ms"


def render(d: dict) -> str:
    fx, mins = d["usd_to_inr"], d["minutes"]
    out = []
    head = "  ".join(f"{m} {p}/{n} passed" for m, (p, n) in d["passed"].items())
    out.append(f"Run: {head}" + (f"   ·   commit {d['git']}" if d.get("git") else "") +
               (f"   ·   {d['when']}" if d.get("when") else ""))
    out.append("")
    out.append(f"Cost per service (per minute and per {mins}-minute call)")
    rows = [[r["service"], r["what"], r["unit"], _money(None if r["usd"] is None else r["usd"] / mins, fx),
             _money(r["usd"], fx), f"{r['share']:.0f}%"] for r in d["cost"]]
    rows.append(["Total", "", "", _money(d["total_usd"] / mins, fx), _money(d["total_usd"], fx), "100%"])
    out.append(_box(["Service", "What we use", "Unit price", "Per minute", f"Per {mins}-min call", "Share"], rows, {5}))
    if d["cost"][0]["usd"] is None:
        out.append("  STT and TTS are only measured in audio mode: run with --mode audio or both.")
    out.append("")
    lat = d.get("latency") or {}
    if lat:
        out.append(f"Latency per stage (audio mode, {lat['turns']} turns)")
        L = lambda k: [_ms(lat[k]["p50"]), _ms(lat[k]["p95"])]
        rows = [
            ["End of speech (VAD)", "Silence wait before the turn counts as over", *L("vad")],
            ["STT", "Final transcript after the caller stops", *L("stt")],
            ["LLM", f"Understanding, on the {lat['llm_turns']} of {lat['turns']} turns that used it", *L("llm")],
            ["Fast path (rules)", f"{lat['fast_turns']} turns answered by the rules, no LLM", "~0 ms", "~0 ms"],
            ["TTS", "First sentence ready (cached lines are instant)", *L("tts")],
            ["Time to first agent audio", "Caller stops → agent makes a sound (a filler counts)", *L("first_audio")],
            ["Time to the real answer", "Caller stops → the actual reply is queued", *L("answer")],
        ]
        out.append(_box(["Stage", "What it is", "p50", "p95"], rows, {2, 3}))
        out.append("")
        c = {r["service"].split()[0]: r for r in d["cost"]}
        out.append("Cost vs latency by service")
        out.append(_box(["Service", "Share of cost", "Waiting time (p50)"], [
            ["STT", f"{c['STT']['share']:.0f}%", _ms(lat["stt"]["p50"])],
            ["LLM", f"{c['LLM']['share']:.0f}%", _ms(lat["llm"]["p50"])],
            ["TTS", f"{c['TTS']['share']:.0f}%", _ms(lat["tts"]["p50"])],
        ], {1, 2}))
    elif d.get("text_llm"):
        t = d["text_llm"]
        out.append(f"LLM latency (text mode, {t['n']} LLM turns): p50 {_ms(t['p50'])}, p95 {_ms(t['p95'])}. "
                   "Run audio mode for the full per-stage latency.")
    if d.get("spoken_chars"):
        prod = d.get("tts_production_usd_per_1k_chars")
        out.append("")
        out.append(f"Note: TTS is $0 because edge-tts is free and lines are cached. A paid TTS would bill about "
                   f"{d['spoken_chars']:,.0f} characters per {mins}-minute call" +
                   (f" (≈ ${prod * d['spoken_chars'] / 1000:.4f} at ${prod}/1k chars)." if prod else
                    "; set pricing.tts_production_usd_per_1k_chars in config/settings.yaml to include it."))
    return "\n".join(out)
