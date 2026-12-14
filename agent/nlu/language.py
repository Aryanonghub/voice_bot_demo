"""Rough language ID for a caller turn: "hi", "en" or "hinglish".

Devanagari script → hi. Otherwise count romanised-Hindi words against English words.
"""
from __future__ import annotations

import re

_HINDI_ROMAN = set("""
haan han ha ji nahi nahin na hai hain hoon hu hun main mein mai mera meri mere aap aapka aapki apna apni kya kyun kyon
kab kal aaj parson tak se ko ka ki ke ne bhi toh to woh wo yeh ye abhi baad pehle kar karunga karungi karenga dunga dungi
de dena sakta sakti sakte paunga paungi bol bolo raha rahi rahe tha thi the baat paise paisa rupaye hazaar hazar sau lakh
baaki bacha thoda poora pura sahi galat theek thik accha achha acha bas bilkul nahin shaam subah raat dopahar baje
ghar office gaadi chala chala rahi hoon hun gaya gayi kisi dusre baje phir dobara mujhe humko hum unka unki unse
salary tankhwah mahina mahine hafte agle pichle somvaar shukravaar shanivaar ravivaar mangalvaar budhvaar guruvaar
""".split())
_ENGLISH = set("""
i i'm im am is are was were will would can could the a an and or but my your you he she it we they this that
yes no okay ok please sorry thanks thank pay paid payment amount by on at to for of in with from about call back later
tomorrow today friday monday tuesday wednesday thursday saturday sunday morning evening night after before
want need talk speak person human agent number account last digits year birth already transaction reference
i'll ill i've ive i'd don't dont can't cant won't wont it's its that's what when where why how who which
have has had do does did said say know think look looking into check will just still not sure fine good
right correct wrong english hindi language understand mean money salary next week month day time
busy driving work office home later soon now there here some any much many more less also very really
""".split())
# An explicit request to switch ("can you speak in English?", "Hindi mein baat karo") wins at once.
_ASK_EN = re.compile(r"\b(speak|talk|reply|answer)\b.*\benglish\b|\benglish (please|mein|me)\b|\bi don'?t (know|speak|understand) hindi\b", re.I)
_ASK_HI = re.compile(r"\bhindi (mein|me|please)\b|\b(speak|talk)\b.*\bhindi\b|angrezi nahi", re.I)
_SHARED = {"ok", "okay", "payment", "account", "emi", "upi", "number", "loan", "please", "sorry", "thank", "you", "hello"}
_WORD = re.compile(r"[a-zA-Z']+")


def _is_number_word(w: str) -> bool:
    # STT writes spoken numbers as Hindi words even for English speakers ("chaar hazaar aath sau ikkis"):
    # numbers say nothing about the caller's language.
    from .hindi_numbers import _SCALES, _unit
    return _unit(w) is not None or w in _SCALES


def detect_language(text: str, previous: str | None = None) -> str:
    """Follows the caller immediately: an all-English utterance gets English, an all-Hindi one Hindi /
    Hinglish. The previous language is kept only when there is no signal at all ("4821", "ok")."""
    if _ASK_EN.search(text):
        return "en"
    if _ASK_HI.search(text):
        return "hinglish" if not re.search(r"[ऀ-ॿ]", text) else "hi"
    if re.search(r"[ऀ-ॿ]", text):
        latin = len(_WORD.findall(text))
        return "hinglish" if latin >= 3 else "hi"
    words = [w.lower() for w in _WORD.findall(text) if not _is_number_word(w.lower())]
    hi = sum(w in _HINDI_ROMAN for w in words if w not in _SHARED)
    en = sum(w in _ENGLISH for w in words if w not in _SHARED)
    if hi + en == 0:
        return previous or "hinglish"
    if hi and en:
        # mostly-English sentences with one Hindi filler ("yes ji") still count as English
        if en >= 3 * hi:
            return "en"
        if hi >= 4 * en and previous == "hi":
            return "hi"
        return "hinglish"
    if en:
        return "en"
    # Roman-script Hindi with no English words: callers usually expect a Hinglish reply
    return "hi" if previous == "hi" else "hinglish"
