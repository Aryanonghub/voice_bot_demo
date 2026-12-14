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
    from runtime.nlu.hindi_numbers import _SCALES, _unit
    return _unit(w) is not None or w in _SCALES


# Language is decided by GRAMMAR words, not nouns: Hinglish borrows English nouns ("salary", "next week",
# "payment") into Hindi sentences, so "Okay so my salary aayegi next week tab de dunga" is Hindi.
_EN_GRAMMAR = set("""
i i'm im i'll ill i've ive i'd me my mine you your yours he him his she her it its it's we our they their them
is am are was were be been will would can could shall should does did don't dont can't cant won't wont didn't
doesn't isn't aren't wasn't have has had the an this that these those and or but because if then of in on at
for with from by about not yes what when where why how who which let let's that's there here already just
really very also only still please would've should've into than
""".split())
_HI_GRAMMAR = set("""
hai hain hoon hun hu tha thi ka ki ke ko se mein me par tak ne bhi toh main mai mera meri mere mujhe mujhko hum
humko humara hamara aap aapka aapki aapke apna apni apne woh wo yeh ye vah yah vo kya kyun kyon kab kaise kahan
jab tab lekin magar aur ya nahi nahin na haan ji abhi phir bas sab kuch koi kisi unka unki unke unhe usko isko
uska iska kar karna karni karunga karungi karenge kardunga dunga dungi denge de dena doonga dijiye raha rahi rahe
sakta sakti sakte paunga paungi paayenge hoga hogi jayega jayegi jaayega jaayegi aayega aayegi aayenge aa gaya
gaye gayi bol bolo boliye bataiye batao chahiye wala wali wale
""".split())
_HI_VERB = re.compile(r"(unga|ungi|enge|egi|ega|iye|iyega|enge|wala|wali)$")


def _scores(text: str) -> tuple[int, int, int]:
    """(hindi, english, devanagari) counts of grammar words; nouns and numbers are neutral."""
    dev = len(re.findall(r"[\u0900-\u097F]+", text))
    hi = en = 0
    for w in (w.lower() for w in _WORD.findall(text)):
        if _is_number_word(w):
            continue
        if w in _HI_GRAMMAR or (len(w) > 4 and _HI_VERB.search(w)):
            hi += 1
        elif w in _EN_GRAMMAR:
            en += 1
    return hi + dev, en, dev


def detect_language(text: str, previous: str | None = None) -> str:
    """The language to reply in. Follows the caller turn by turn, by majority of grammar words (the same
    rule that picks the fillers, so the two always agree). An explicit request ("can you speak in
    English?", "Hindi mein baat karo") wins; no signal at all ("4821", "ok") keeps the current language."""
    if _ASK_EN.search(text):
        return "en"
    if _ASK_HI.search(text):
        return "hinglish" if not re.search(r"[ऀ-ॿ]", text) else "hi"
    lang = dominant_language(text, previous or "hinglish")
    if lang == "hinglish" and previous == "hi" and _scores(text)[1] == 0:
        return "hi"        # a Hindi (Devanagari) caller answering in Roman script stays Hindi
    return lang


def dominant_language(text: str, previous: str = "hinglish") -> str:
    """Which language carries most of this sentence, by majority of grammar words (nouns and numbers
    don't count: "my salary aayegi next week tab de dunga" is Hindi).
    Used to pick filler lines the moment the transcript arrives: "en" → English fillers, otherwise
    Hindi ones ("hi" for Devanagari-dominant, "hinglish" for Roman Hindi)."""
    hi, en, dev = _scores(text)
    if en > hi:
        return "en"
    if hi > en:
        return "hi" if dev > hi - dev else "hinglish"
    return previous
