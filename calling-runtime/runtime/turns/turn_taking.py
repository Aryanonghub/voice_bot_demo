"""Backchannel vs barge-in while the agent is speaking (rule 5).

The session transcribes the caller's speech so far once they have talked over the agent for
barge_in_after_ms, and asks classify_partial() what it is:
  backchannel  every word is an acknowledgement ("haan haan", "hmm", "ji", "ok") → keep talking
  unsure       a single short word (≤ 3 letters, e.g. "hai", "ha") from a clipped 300 ms partial:
               too little to act on → listen a little longer, then ask again
  interrupt    anything else → stop talking now
"""
import re

from runtime.nlu.rules import BACKCHANNELS

_TOKEN = re.compile(r"[\w\u0900-\u097F]+")


def _fold(word: str) -> str:
    """Collapse spelling variants: 'haaan' → 'han', 'hmmm' → 'hm', 'achchha'/'achha'/'accha' → 'acha'."""
    w = word.lower().replace("chch", "ch").replace("cch", "ch").replace("chh", "ch")
    return re.sub(r"(.)\1+", r"\1", w)


_WORDS = {_fold(w) for phrase in BACKCHANNELS for w in phrase.split()} | {"haha", "hahan", "achi"}

# Words a Hinglish speaker trails off on mid-thought: a transcript ending in one is not a finished turn.
_CONTINUES = {"main", "mai", "yah", "yeh", "ye", "to", "toh", "aur", "ki", "ke", "ka", "ko", "se", "par", "lekin",
              "magar", "mera", "meri", "mere", "matlab", "jo", "agar", "kyunki", "kyonki", "ya", "aap", "hum",
              "and", "but", "so", "my", "the", "because", "or", "umm", "um", "uh", "er"}


def looks_unfinished(text: str) -> bool:
    words = _TOKEN.findall(text.lower())
    return bool(words) and _fold(words[-1]) in {_fold(w) for w in _CONTINUES}


def is_backchannel(text: str) -> bool:
    words = [_fold(w) for w in _TOKEN.findall(text.lower())]
    return bool(words) and all(w in _WORDS for w in words)


def classify_partial(text: str) -> str:
    if is_backchannel(text):
        return "backchannel"
    words = _TOKEN.findall(text.lower())
    if not words or (len(words) == 1 and len(words[0]) <= 3):
        return "unsure"
    return "interrupt"


_GOODBYE = {_fold(w) for w in """ok okay bye byee goodbye thank thanks thankyou you dhanyavaad dhanyawad shukriya
theek thik hai haan ji acha achha chalo namaste alvida tc take care sure fine have good day aapka bhi din shubh ho
""".split()}


def is_goodbye(text: str) -> bool:
    """Only pleasantries ("ok bye", "thank you", "aapka bhi din shubh ho"): nothing to act on."""
    words = [_fold(w) for w in _TOKEN.findall(text.lower())]
    return bool(words) and all(w in _GOODBYE or w in _WORDS for w in words)
