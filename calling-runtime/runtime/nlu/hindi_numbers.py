"""Hindi / Hinglish number words → integers.

Handles what callers actually say about money: "saade baarah hazaar" (12,500),
"paanch hazaar" (5,000), "dedh lakh", "sava do sau", "12 hazaar 450", "12,450", "12.5k".
"""
from __future__ import annotations

import re

# 0-99 in romanised Hindi (common spellings) and Devanagari.
_UNITS = {
    "shunya": 0, "zero": 0,
    "ek": 1, "do": 2, "teen": 3, "tin": 3, "char": 4, "chaar": 4, "paanch": 5, "panch": 5, "pach": 5,
    "chhe": 6, "chhah": 6, "che": 6, "chah": 6, "saat": 7, "sat": 7, "aath": 8, "ath": 8, "nau": 9, "das": 10, "dus": 10,
    "gyarah": 11, "gyaarah": 11, "barah": 12, "baarah": 12, "barha": 12, "terah": 13, "tera": 13, "chaudah": 14, "chauda": 14,
    "pandrah": 15, "pandra": 15, "pundrah": 15, "solah": 16, "sola": 16, "satrah": 17, "satra": 17, "atharah": 18, "athara": 18,
    "unnis": 19, "unees": 19, "bees": 20, "bis": 20, "ikkis": 21, "ikkees": 21, "baais": 22, "bais": 22, "teis": 23, "tees": 30,
    "chaubis": 24, "pachchis": 25, "pachees": 25, "chhabbis": 26, "sattais": 27, "atthais": 28, "untis": 29, "untees": 29,
    "chalis": 40, "chaalis": 40, "pachas": 50, "pachaas": 50, "saath": 60, "sattar": 70, "assi": 80, "nabbe": 90, "nabbe": 90,
    "ikyavan": 51, "ikyaanve": 91, "ikyanve": 91, "ikkyanve": 91, "baanve": 92, "tirpan": 53, "pachpan": 55, "pachhattar": 75,
    # English
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
    # Devanagari
    "एक": 1, "दो": 2, "तीन": 3, "चार": 4, "पांच": 5, "पाँच": 5, "छह": 6, "छः": 6, "सात": 7, "आठ": 8, "नौ": 9, "दस": 10,
    "ग्यारह": 11, "बारह": 12, "तेरह": 13, "चौदह": 14, "पंद्रह": 15, "पन्द्रह": 15, "सोलह": 16, "सत्रह": 17, "अठारह": 18,
    "उन्नीस": 19, "बीस": 20, "पच्चीस": 25, "तीस": 30, "चालीस": 40, "पचास": 50,
}
# 1-99 in standard romanisation (STT and people spell these many ways; _fold() absorbs most variants).
_ONE_TO_99 = """
ek do teen chaar paanch chhah saat aath nau das gyaarah baarah terah chaudah pandrah solah satrah athaarah unnees bees
ikkees baaees teis chaubees pachchees chhabbees sattaees atthaees untees tees ikattees battees taintees chauntees
paintees chhattees saintees adtees untaalees chaalees iktaalees bayaalees taintaalees chavaalees paintaalees chhiyaalees
saintaalees adtaalees unchaas pachaas ikyaavan baavan tirpan chauvan pachpan chhappan sattaavan atthaavan unsath saath
iksath baasath tirsath chausath painsath chhiyaasath sadsath adsath unhattar sattar ikhattar bahattar tihattar chauhattar
pachhattar chhihattar satattar athattar unaasi assi ikyaasi bayaasi tiraasi chauraasi pachaasi chhiyaasi sattaasi
atthaasi navaasi nabbe ikyaanve baanve tiraanve chauraanve pachaanve chhiyaanve sattaanve atthaanve ninyaanve
""".split()
_EXTRA_SPELLINGS = {"chautis": 34, "chauntis": 34, "artis": 38, "byalis": 42, "chawalis": 44, "unchas": 49,
                    "sarsath": 67, "arsath": 68, "chhiyasath": 66, "chhe": 6, "che": 6}


def _fold(word: str) -> str:
    """Fold spelling variants: 'unnees'/'unnis' → 'unis', 'ikyaanve'/'ikkyanve' → 'ikyanve'."""
    w = word.lower().replace("w", "v").replace("ee", "i").replace("oo", "u")
    return re.sub(r"(.)\1+", r"\1", w)


_SCALES = {
    "sau": 100, "so": 100, "hundred": 100, "सौ": 100,
    "hazaar": 1000, "hazar": 1000, "hajar": 1000, "hajaar": 1000, "thousand": 1000, "k": 1000, "हज़ार": 1000, "हजार": 1000,
    "lakh": 100000, "lac": 100000, "laakh": 100000, "लाख": 100000,
}
# Fractions that apply to the next scale word: "saade baarah hazaar" = 12.5 * 1000.
_PREFIX = {"saade": 0.5, "sadhe": 0.5, "saadhe": 0.5, "साढ़े": 0.5, "sava": 0.25, "savaa": 0.25, "सवा": 0.25,
           "paune": -0.25, "पौने": -0.25}
# Whole-number fraction words: "dedh hazaar" = 1500, "dhai hazaar" = 2500.
_FRACTION_WORDS = {"dedh": 1.5, "derh": 1.5, "डेढ़": 1.5, "dhai": 2.5, "dhaai": 2.5, "ढाई": 2.5}

_FOLDED = {}
for _i, _w in enumerate(_ONE_TO_99, start=1):
    _FOLDED.setdefault(_fold(_w), _i)
for _w, _v in {**_EXTRA_SPELLINGS, **{k: v for k, v in _UNITS.items() if k.isascii()}}.items():
    _FOLDED.setdefault(_fold(_w), _v)


def _unit(tok: str) -> int | None:
    """Value of a 0-99 number word, tolerant of romanisation variants."""
    if tok in _UNITS:
        return _UNITS[tok]
    if tok.isascii() and tok.isalpha() and len(tok) >= 3:     # short words ("so", "do") only exact
        return _FOLDED.get(_fold(tok))
    return None


_TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[^\s\d.,!?;:₹\"'()\[\]{}\-\u0964]+", re.UNICODE)


def _num(tok: str) -> float | None:
    if re.fullmatch(r"\d+(?:,\d{2,3})+", tok):  # 12,450 or 1,20,000
        return float(tok.replace(",", ""))
    if re.fullmatch(r"\d+(?:\.\d+)?", tok):
        return float(tok)
    return None


def parse_amounts(text: str) -> list[int]:
    """All money-like numbers in the text, in order of appearance."""
    cleaned = re.sub(r"₹|\brs\.?(?=\s|\d)", " ", text.lower())
    toks = _TOKEN.findall(cleaned)
    out: list[int] = []
    total = cur = prefix = 0.0
    active = False

    def flush():
        nonlocal total, cur, prefix, active
        if active and total + cur > 0:
            out.append(int(round(total + cur)))
        total = cur = prefix = 0.0
        active = False

    for t in toks:
        n = _num(t)
        if n is None:
            n = _unit(t)
            if n is None:
                n = _FRACTION_WORDS.get(t)
        if n is not None:
            n = float(n)
            if not active or cur == 0:
                cur = n
            elif cur >= 100 and cur % 100 == 0 and n < 100:      # "chaar sau pachaas"
                cur += n
            elif 20 <= cur < 100 and cur % 10 == 0 and n < 10:   # "twenty five"
                cur += n
            else:                                                # a new number starts
                flush()
                cur = n
            active = True
        elif t in _PREFIX:
            if active and cur:
                flush()
            prefix = _PREFIX[t]
        elif t in _SCALES and (active or prefix):
            base = (cur or 1.0) + prefix
            if _SCALES[t] == 100:
                cur = base * 100
            else:
                total += base * _SCALES[t]
                cur = 0.0
            prefix = 0.0
            active = True
        elif t in ("aur", "and", "rupaye", "rupay", "rupees", "rupee", "रुपये", "रुपए") and active:
            continue  # "baarah hazaar aur chaar sau rupaye"
        else:
            flush()
    flush()
    return out


def parse_amount(text: str) -> int | None:
    """The largest money-like number in the text, or None."""
    vals = parse_amounts(text)
    return max(vals) if vals else None


def digits_in(text: str) -> str:
    """All digits in the text, including spoken digit words ("chaar aath do ek" → "4821")."""
    out = []
    for t in _TOKEN.findall(text.lower()):
        if t.replace(",", "").isdigit():
            out.append(t.replace(",", ""))
        elif (u := _unit(t)) is not None and u < 10:
            out.append(str(u))
    return "".join(out)
