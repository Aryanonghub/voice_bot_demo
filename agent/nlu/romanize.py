"""Devanagari → Roman Hinglish, the way people type it ("कल तक पूरा कर दूँगा" → "kal tak pura kar dunga").

Used on STT output only. Whisper (even when steered to Roman script) sometimes returns part of a
Hinglish sentence in Devanagari: "Shukrawaar तक पूरा कर दूँगा". Downstream (keyword NLU, language
detection, transcripts) expects the same Roman Hinglish that text mode gets, so we normalise here.

Rules: consonants carry an inherent "a" unless a vowel sign or virama follows. The inherent "a" is
dropped at the end of a word (तक → tak), except after a consonant cluster (शून्य → shunya), and between a vowel and a consonant that carries its own
vowel sign (कितना → kitna, परसों → parson). Long ī/ū are written i/u; a word-final ā is written a
(दूँगा → dunga) but kept as "aa" inside a word (हज़ार → hazaar). It is a heuristic, not a full
transliterator: names and English loanwords come out close but not always as a person would spell them.
"""
from __future__ import annotations

import re

_CONS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n", "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n", "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m", "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh",
    "ष": "sh", "स": "s", "ह": "h",
}
_NUKTA = {"क": "q", "ख": "kh", "ग": "g", "ज": "z", "ड": "r", "ढ": "rh", "फ": "f"}
_VOWELS = {"अ": "a", "आ": "aa", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au",
           "ऋ": "ri", "ऑ": "o"}
_SIGNS = {"ा": "aa", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "ृ": "ri", "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ॉ": "o"}
_NASAL = {"ं": "n", "ँ": "n"}
_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_PRECOMPOSED = {"क़": "क़", "ख़": "ख़", "ग़": "ग़", "ज़": "ज़", "ड़": "ड़", "ढ़": "ढ़", "फ़": "फ़"}
_DEV_WORD = re.compile(r"[ऀ-ॿ]+")


def _word(w: str) -> str:
    for a, b in _PRECOMPOSED.items():
        w = w.replace(a, b)
    # units: (roman, kind) with kind C = consonant with inherent a, V = explicit vowel, N = nasal/other
    units: list[list] = []
    i = 0
    while i < len(w):
        ch = w[i]
        nxt = w[i + 1] if i + 1 < len(w) else ""
        if ch in _CONS:
            roman = _NUKTA.get(ch, _CONS[ch]) if nxt == "़" else _CONS[ch]
            i += 2 if nxt == "़" else 1
            nxt = w[i] if i < len(w) else ""
            if nxt == "्":
                units.append([roman, "C0"])            # half consonant, no vowel
                i += 1
            elif nxt in _SIGNS:
                units.append([roman + _SIGNS[nxt], "CV"])
                i += 1
            else:
                units.append([roman + "a", "Ca"])       # inherent a (may be dropped below)
        elif ch in _VOWELS:
            units.append([_VOWELS[ch], "V"])
            i += 1
        elif ch in _NASAL:
            units.append([_NASAL[ch], "N"])
            i += 1
        elif ch == "ः":
            units.append(["h", "N"])
            i += 1
        else:                                            # danda, stray signs: drop
            i += 1
    # schwa deletion
    for k, (roman, kind) in enumerate(units):
        if kind != "Ca":
            continue
        last = k == len(units) - 1 or all(u[1] == "N" for u in units[k + 1:])
        prev_vowel = k > 0 and units[k - 1][1] in ("CV", "Ca", "V")
        next_cv = k + 1 < len(units) and units[k + 1][1] in ("CV", "Ca", "C0")
        after_cluster = k > 0 and units[k - 1][1] == "C0"      # शून्य → shunya, सत्य → satya: keep the final a
        if (last and k > 0 and not after_cluster) or (prev_vowel and next_cv and k + 1 < len(units) and units[k + 1][1] == "CV"):
            units[k][0] = roman[:-1]
    out = "".join(u[0] for u in units)
    if out.endswith("aa") and len(out) > 3:
        out = out[:-1]                                   # दूँगा → dunga, पूरा → pura
    return out


_ORDINALS = {"1st": "first", "2nd": "second", "3rd": "third"}
_ORDINAL = re.compile(r"\b(1st|2nd|3rd)\b", re.IGNORECASE)


def romanize(text: str) -> str:
    """Replace every Devanagari word with its Roman spelling; leave Latin text, digits and punctuation.
    Also undo STT number formatting of ordinals ("ek 2nd" → "ek second"): in speech they are words."""
    text = _ORDINAL.sub(lambda m: _ORDINALS[m.group(1).lower()], text)
    if not _DEV_WORD.search(text):
        return text
    text = text.translate(_DIGITS).replace("।", ".")
    return _DEV_WORD.sub(lambda m: _word(m.group()), text)
