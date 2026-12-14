"""How amounts, dates and times are read out in each language."""
from __future__ import annotations

import datetime as dt

_WD_EN = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
_WD_HI = ["सोमवार", "मंगलवार", "बुधवार", "गुरुवार", "शुक्रवार", "शनिवार", "रविवार"]
_MO_EN = ["", "January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
_MO_HI = ["", "जनवरी", "फ़रवरी", "मार्च", "अप्रैल", "मई", "जून", "जुलाई", "अगस्त", "सितंबर", "अक्टूबर", "नवंबर", "दिसंबर"]


def inr(n: int) -> str:
    s = str(int(n))
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return ",".join(parts) + "," + tail


def amount(n: int, lang: str) -> str:
    return f"{inr(n)} rupaye" if lang == "hinglish" else f"₹{inr(n)}"


def date(d: dt.date, lang: str, with_weekday: bool = True) -> str:
    if lang == "hi":
        return f"{_WD_HI[d.weekday()]}, {d.day} {_MO_HI[d.month]}" if with_weekday else f"{d.day} {_MO_HI[d.month]}"
    return f"{_WD_EN[d.weekday()]}, {d.day} {_MO_EN[d.month]}" if with_weekday else f"{d.day} {_MO_EN[d.month]}"


def plan(items: list[dict], lang: str) -> str:
    joiner = {"en": " and ", "hinglish": " aur ", "hi": " और "}[lang]
    on = {"en": "{a} on {d}", "hinglish": "{a} {d} ko", "hi": "{a} {d} को"}[lang]
    return joiner.join(on.format(a=amount(i["amount_inr"], lang), d=date(i["date"], lang)) for i in items)


def when(t: dt.datetime, today: dt.date, lang: str) -> str:
    h12 = t.hour % 12 or 12
    clock = f"{h12}:{t.minute:02d}" if t.minute else f"{h12}"
    if lang == "en":
        day = "today" if t.date() == today else ("tomorrow" if t.date() == today + dt.timedelta(days=1) else f"on {date(t.date(), lang)}")
        return f"{day} at {clock} {'PM' if t.hour >= 12 else 'AM'}"
    part_hi = "सुबह" if t.hour < 12 else "दोपहर" if t.hour < 17 else "शाम" if t.hour < 20 else "रात"
    part = {"सुबह": "subah", "दोपहर": "dopahar", "शाम": "shaam", "रात": "raat"}[part_hi]
    if lang == "hi":
        day = "आज" if t.date() == today else ("कल" if t.date() == today + dt.timedelta(days=1) else date(t.date(), lang) + " को")
        return f"{day} {part_hi} {clock} बजे"
    day = "aaj" if t.date() == today else ("kal" if t.date() == today + dt.timedelta(days=1) else date(t.date(), lang) + " ko")
    return f"{day} {part} {clock} baje"
