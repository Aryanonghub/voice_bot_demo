"""Spoken dates and times → calendar values, relative to the fixed call date.

"kal" → tomorrow, "parson" → day after, "shukravaar" / "Friday" → the next Friday,
"pandrah January" → 2027-01-15, "shaam saat baje" → 19:00.
"""
from __future__ import annotations

import datetime as dt
import re

from runtime.nlu.hindi_numbers import _TOKEN, _unit

_WEEKDAYS = {
    0: ["monday", "somvaar", "somvar", "somwar", "somwaar", "सोमवार"],
    1: ["tuesday", "mangalvaar", "mangalvar", "mangalwar", "मंगलवार"],
    2: ["wednesday", "budhvaar", "budhvar", "budhwar", "बुधवार"],
    3: ["thursday", "guruvaar", "guruvar", "guruwar", "veervaar", "brihaspativaar", "गुरुवार", "बृहस्पतिवार"],
    4: ["friday", "shukravaar", "shukravar", "shukrawar", "shukrvaar", "shukarvaar", "शुक्रवार"],
    5: ["saturday", "shanivaar", "shanivar", "shaniwar", "शनिवार"],
    6: ["sunday", "ravivaar", "ravivar", "raviwar", "itvaar", "itwar", "इतवार", "रविवार"],
}


def _spell(word: str) -> str:
    """Fold common Roman-Hindi spelling variants (STT and people spell these freely):
    w→v, doubled vowels → single. 'shukrawaar', 'shukravaar', 'shukravar' all become 'shukravar'."""
    w = word.lower().replace("w", "v")
    for a, b in (("aa", "a"), ("ee", "i"), ("oo", "u")):
        w = w.replace(a, b)
    return w


_WEEKDAY_OF = {_spell(w): d for d, words in _WEEKDAYS.items() for w in words}
_MONTHS = {
    "january": 1, "jan": 1, "जनवरी": 1, "janvari": 1, "janavri": 1, "janwari": 1,
    "february": 2, "feb": 2, "फरवरी": 2, "farvari": 2, "faravri": 2, "farwari": 2, "march": 3, "mar": 3, "मार्च": 3,
    "april": 4, "apr": 4, "अप्रैल": 4, "may": 5, "मई": 5, "june": 6, "jun": 6, "जून": 6, "july": 7, "jul": 7, "जुलाई": 7,
    "august": 8, "aug": 8, "अगस्त": 8, "september": 9, "sep": 9, "sept": 9, "सितंबर": 9, "october": 10, "oct": 10,
    "अक्टूबर": 10, "november": 11, "nov": 11, "नवंबर": 11, "december": 12, "dec": 12, "दिसंबर": 12,
}
_RELATIVE = {
    "aaj": 0, "aj": 0, "today": 0, "आज": 0,
    "kal": 1, "tomorrow": 1, "कल": 1,
    "parson": 2, "parso": 2, "parsoon": 2, "परसों": 2,
    "narson": 3, "narso": 3, "नरसों": 3,
}
_MONTH_END = re.compile(r"(mahine|month|महीने)\s*(ke|ka|के|का)?\s*(end|aakhir|akhir|आख़िर|अंत)|month[- ]end|end of (the )?month")
_DAYPART_HOUR = {"subah": 10, "morning": 10, "सुबह": 10, "dopahar": 14, "afternoon": 14, "दोपहर": 14,
                 "shaam": 18, "sham": 18, "evening": 18, "शाम": 18, "raat": 20, "night": 20, "रात": 20}


def _next_weekday(today: dt.date, weekday: int) -> dt.date:
    days = (weekday - today.weekday()) % 7
    return today + dt.timedelta(days=days or 7)


def _month_day(today: dt.date, month: int, day: int) -> dt.date | None:
    year = today.year if (month, day) >= (today.month, today.day) else today.year + 1
    try:
        return dt.date(year, month, day)
    except ValueError:
        return None


def _small_number(tok: str) -> int | None:
    if tok.isdigit():
        return int(tok)
    v = _unit(tok)   # same spelling-tolerant lookup as amounts ("pachchees" = "pachchis" = 25)
    return int(v) if v is not None else None


_EMI_COUNT = re.compile(
    r"\b(dono|donon|both|do|two|teen|three|2|3)\s+(emi|emis|kisht|kishte|kishtein|installments?|mahine ki emi)\b"
    r"|\b(is|iss|this)\s+(mahine|month)('s)?\s+(ki|ka|ke)?\s*(aur|and|or|plus)\s+(agle|next)\s+(mahine|month)"
    r"|\bagle\s+mahine\s+ki\s+(emi\s+)?bhi\b|\bnext month'?s?\s+(emi\s+)?(too|as well|also)\b|दोनों\s+(emi|किश्त)")


def emi_count(text: str) -> int:
    """How many EMIs the caller says they will pay together: "dono EMI", "is mahine ki aur agle mahine ki",
    "two EMIs", "teen kisht" -> 2 / 3. 1 when nothing like that is said."""
    m = _EMI_COUNT.search(text.lower())
    if not m:
        return 1
    return 3 if re.search(r"\b(teen|three|3)\b", m.group(0)) else 2


def mentions_day(text: str) -> bool:
    """Does the sentence name a day, not just a month? "January mein bahar rahunga" names no day, so a
    date the LLM puts on it (1 January) is a guess."""
    t = text.lower()
    if re.search(r"\d", t) or _MONTH_END.search(t):
        return True
    for tok in _TOKEN.findall(t):
        n = _small_number(tok) if tok != "ek" else None
        if (n and 1 <= n <= 31) or tok in _RELATIVE or _spell(tok) in _WEEKDAY_OF:
            return True
    return False


def mentions_numbers(text: str) -> bool:
    """Does this sentence say any number or date at all (digits, Hindi/English number words, weekdays,
    months, kal/parson/aaj)? Used to stop the LLM copying amounts, dates or digits from earlier turns."""
    t = text.lower()
    if re.search(r"\d", t) or emi_count(t) > 1:
        return True
    for tok in _TOKEN.findall(t):
        if tok == "ek":                        # "ek minute", "ek baar": too common to count on its own
            continue
        if _unit(tok) is not None or tok in _MONTHS or tok in _RELATIVE or _spell(tok) in _WEEKDAY_OF:
            return True
        if tok in ("hazaar", "hazar", "hajar", "sau", "lakh", "thousand", "hundred", "baaki", "baki", "poora",
                   "pura", "full", "tareekh", "tarikh", "hafte", "mahine", "week", "month", "dedh", "dhai", "saade"):
            return True
    return False


def find_dates(text: str, today: dt.date) -> list[dt.date]:
    """Every date mentioned in the text, in order."""
    t = text.lower()
    toks = _TOKEN.findall(t)
    out: list[dt.date] = []
    bounds: list[dt.date] = []
    i = 0
    while i < len(toks):
        tok = toks[i]
        nxt = toks[i + 1] if i + 1 < len(toks) else ""
        prv = toks[i - 1] if i else ""
        # "15 January", "pandrah jan"
        n = _small_number(tok)
        if n and 1 <= n <= 31 and nxt in _MONTHS:
            d = _month_day(today, _MONTHS[nxt], n)
            if d:
                out.append(d)
            i += 2
            continue
        # "January 15" (but not the month in "15 January", handled above)
        nn = _small_number(nxt) if nxt else None
        if tok in _MONTHS and nn and 1 <= nn <= 31:
            d = _month_day(today, _MONTHS[tok], nn)
            if d:
                out.append(d)
            i += 2
            continue
        # "agle mahine pandrah (tarikh) ko", "next month 15th", "15th of next month" → that day next month
        nm = (today.month % 12) + 1, today.year + (today.month == 12)
        # ("ek saath" = together, "do" = give: not day numbers unless "tarikh"/"ko" follows)
        near = " ".join(toks[max(0, i - 4):i + 5])     # "agle mahine" must be next to the day number
        if (n and 1 <= n <= 31 and re.search(r"(agle|next|अगले)\s+(mahine|month|महीने)", near)
                and (tok not in ("ek", "do") or nxt in ("tarikh", "tareekh", "taarikh", "ko"))):
            try:
                out.append(dt.date(nm[1], nm[0], n))
                i += 1
                continue
            except ValueError:
                pass
        # "18 tarikh" → that day this month, or next month if already past
        # "chaubees ko" (on the 24th): a bare day number followed by "ko" is a date like "24 tarikh"
        if n and 1 <= n <= 31 and (nxt in ("tarikh", "taarikh", "tareekh", "तारीख", "तारीख़", "th", "st", "nd", "rd")
                                   or (nxt == "ko" and tok != "ek")):
            month, year = today.month, today.year
            if n < today.day:
                month, year = (1, year + 1) if month == 12 else (month + 1, year)
            try:
                d = dt.date(year, month, n)
                after = toks[i + 2:i + 4]
                if (after[:1] == ["se"] and after[1:2] and after[1] in ("pehle", "pahle", "phle", "pehley", "पहले")) \
                        or after[:1] == ["before"] or prv == "before":
                    bounds.append(d)          # "pachchees tareekh se pehle": a deadline, not the day itself
                out.append(d)
            except ValueError:
                pass
            i += 2
            continue
        if _spell(tok) in _WEEKDAY_OF:
            out.append(_next_weekday(today, _WEEKDAY_OF[_spell(tok)]))
        elif tok in _RELATIVE:
            out.append(today + dt.timedelta(days=_RELATIVE[tok]))
        i += 1
    # dd/mm or dd-mm
    for m in re.finditer(r"\b(\d{1,2})[/-](\d{1,2})(?:[/-](\d{2,4}))?\b", t):
        try:
            d = dt.date(int(m.group(3)) if m.group(3) and len(m.group(3)) == 4 else today.year,
                        int(m.group(2)), int(m.group(1)))
            if d < today and not m.group(3):
                d = d.replace(year=d.year + 1)
            out.append(d)
        except ValueError:
            pass
    if _MONTH_END.search(t):
        nm = dt.date(today.year + (today.month == 12), today.month % 12 + 1, 1)
        out.append(nm - dt.timedelta(days=1))
    # "25 se pehle, chaubees ko": when a day is also named, the "before" date is only the deadline
    if bounds and any(d not in bounds for d in out):
        out = [d for d in out if d not in bounds]
    # "Friday, 18 December" names one date twice
    return [d for k, d in enumerate(out) if k == 0 or d != out[k - 1]]


def find_date(text: str, today: dt.date) -> dt.date | None:
    ds = find_dates(text, today)
    return ds[0] if ds else None


def find_callback_time(text: str, today: dt.date, tz: dt.timezone) -> dt.datetime | None:
    """A call-back time like "shaam 7 baje ke baad", "after 7 pm", "kal subah"."""
    t = text.lower()
    toks = _TOKEN.findall(t)
    day = find_date(text, today) or today
    hour = minute = None
    part = next((_DAYPART_HOUR[x] for x in toks if x in _DAYPART_HOUR), None)
    m = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)", t)
    if m:
        hour, minute = int(m.group(1)) % 12, int(m.group(2) or 0)
        if m.group(3).startswith("p"):
            hour += 12
    else:
        for i, tok in enumerate(toks):
            if tok in ("baje", "bje", "बजे", "o'clock", "oclock") and i:
                n = _small_number(toks[i - 1])
                if n is not None and 0 < n <= 24:
                    hour, minute = n, 0
                    if toks[i - 2:i - 1] and toks[i - 2] in ("saade", "sadhe"):
                        minute = 30
                break
        if hour is not None and hour < 12:
            # "saat baje" with no am/pm: use the part of day, else assume a sensible call hour
            if part is not None and part >= 14:
                hour += 12
            elif part is None and hour < 8:
                hour += 12
    if hour is None and part is not None:
        hour, minute = part, 0
    if hour is None:
        return None
    return dt.datetime(day.year, day.month, day.day, hour, minute, tzinfo=tz)
