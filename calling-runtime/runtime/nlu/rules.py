"""Offline keyword NLU. Runs with no API key, and is the fallback when the LLM is slow or fails.

It is deliberately simple: good enough to keep a call on track, not as good as the LLM on
unusual phrasing. The harness reports which backend handled each turn.
"""
from __future__ import annotations

import re

from runtime.nlu.dates import emi_count, find_callback_time, find_dates
from runtime.nlu.hindi_numbers import digits_in, parse_amounts
from runtime.nlu.language import detect_language
from runtime.nlu.schema import Facts

BACKCHANNELS = {
    "haan", "han", "ha", "haa", "hmm", "hm", "hmmm", "ok", "okay", "ji", "ji haan", "haan ji", "achha", "acha",
    "accha", "theek", "thik", "right", "yeah", "yes", "haan haan", "ha ha", "uh huh", "हाँ", "हां", "जी", "अच्छा",
}


def _has(pattern: str, text: str) -> bool:
    return re.search(pattern, text, re.IGNORECASE) is not None


P_WRONG = r"wrong number|galat number|koi rohit nahi|no rohit|don'?t know (any )?rohit|गलत नंबर"
P_OTHER = (r"\b(wife|biwi|patni|husband|pati|bhai|brother|sister|behen|mother|maa|mummy|papa|father|beta|son|daughter|beti|"
           r"colleague|dost|friend)\b|main unki|main unka|unki (wife|biwi|patni)|woh (ghar|office|bahar|kaam)|wo (ghar|office|bahar|kaam)|"
           r"vo (ghar|office|bahar|kaam)|he'?s not (here|home|available)|"
           r"\b(rohit|woh|wo|vo|vah)\b( ji)?( abhi| to)? (ghar|office|yahan|yaha|available)\b.{0,15}\b(nahi|nahin)\b|"
           r"\b(rohit|woh|wo|vo|vah)\b( ji)?( abhi| to)? (nahi|nahin) (hai|hain|hu|hoon)\b|he is (at work|not)|not (here|home|available) right now|"
           r"वो (घर|ऑफिस|बाहर)|पत्नी|बेटा|बेटी")
# The speaker says THEY are someone else ("main unka chhota bhai hoon", "I'm his brother", "main Rohit
# nahi hoon"). Stricter than P_OTHER, which also matches "mere papa hospital mein hain" said by Rohit.
P_SELF_NOT_ROHIT = (r"\bmain (unka|unki|unke|rohit (ka|ki|ke)|rohit ji (ka|ki|ke))\b|main rohit nahi|rohit nahi (hoon|hu|hun)|"
                    r"i'?m (his|rohit'?s)\b|i am (his|rohit'?s|not rohit)|this is (his|rohit'?s) (wife|brother|son|father|mother|sister)")


# Situations that need care, not the script: death, serious illness, distress, complaints / legal threats,
# harassment. Narrow on purpose (the LLM's "situation" field covers the subtle cases).
P_SENSITIVE = (
    # a person has died: "<someone> (to ab) nahi raha / guzar gaye" (not "yaad nahi raha")
    r"\b(rohit|woh|wo|vo|vah|beta|bhai|bhaiya|pati|papa|husband|son)\b(\s+(ji|to|ab|toh))*\s+(nahi|nahin)\s+(raha|rahe)\b|"
    r"\b(guzar gaye|guzar gaya|guzar gayi|mar gaye|mar gaya|expired|passed away|died|death|maut|icu|suicide|jaan de)\b|"
    r"accident (mein|men|me|main) (chal|mar|guzar)|"
    # complaints, legal threats, harassment
    r"harass|pareshan kar (rahe|rahi)|\brbi\b.{0,20}complain|complain.{0,20}\brbi\b|"
    r"complaint (karunga|karungi|kar dunga|kar dungi|file)|\bpolice\b|consumer court|\blawyer\b|\bvakeel\b|\bwakil\b|"
    r"गुज़र गए|नहीं रहे|मर गए")


def is_sensitive(text: str) -> bool:
    return bool(re.search(P_SENSITIVE, text.lower()))


def says_not_rohit(text: str) -> bool:
    return bool(re.search(P_SELF_NOT_ROHIT, text.lower()))


P_ROHIT = r"\b(haan|han|ha|ji|yes|yeah)\W+(ji\W+)?(main\W+)?rohit\b|rohit (hoon|hu|hun)\b|rohit (bol|speaking|here)|this is rohit|i am rohit|i'?m rohit|main rohit|main hi rohit|haan.{0,15}bol raha|speaking|रोहित बोल|मैं रोहित|bol raha hoon"
# Obviously unrelated to the call: arithmetic, general knowledge, chit-chat topics.
P_OFF_TOPIC = (r"\d+\s*(into|plus|minus|times|multiplied by|divided by|x|\*|/|\+|-)\s*\d+|"
               r"\b(capital of|weather|mausam|cricket|score|match|joke|chutkula|movie|film|song|gaana|news|"
               r"prime minister|who are you dating|recipe|tell me a story)\b")
# "Stop calling me" (an opt-out, the opposite of a call-back request)
P_STOP_CALLING = (r"(call|phone|fon)\s*(mat|na|nahi|nahin|band)\b|mat (call|phone)|call karna band|"
                  r"band (karo|kar do|kardo|kariye|karein|kare|ki?ji?y?e)\b|"          # kijiye / kijie / kijye
                  r"baa?r[- ]?baa?r (call|phone)|(teen|tin|do|char|chaar)[- ]?(teen|tin|do|char|chaar)? ?baa?r (call|phone)|"
                  r"stop calling|(don'?t|do not|never) call (me|again)|stop (these|the) calls|harass")
# "Didn't hear you, say it again" (bad line). Only when that is all they said: "Hello? haan, Rohit bol
# raha hoon" answers the question and is not a repeat request.
P_REPEAT = (r"^\W*(hello|helo|hallo|haan\?|kya|kya\?|ji\?|sorry|pardon|what|huh)\W*$|phir se (bol|bata|kah)|"
            r"(dobara|dubara|ek baar aur|ek bar aur|fir se) (bol|bata|kah|sun)|(awaaz|aavaaz|aawaz|avaaz|voice) "
            r"(cut|kat|nahi aa|nahi a|toot|break)|sunai nahi|suna nahi|samjha nahi.{0,10}(phir|dobara)|"
            r"kitna bola|kya bola|kya kaha|(say|repeat) (that|it) again|come again|can'?t hear|cannot hear|"
            r"didn'?t (hear|catch)|you'?re breaking|line (is )?(bad|breaking)")
# "Are you a robot / a real person?" (a question about the agent, not a request for a human)
P_ASK_BOT = (r"\b(aap|tum|you)\b.{0,25}\b(insaan|insan|human|real|asli|robot|bot|machine|ai|computer)\b.{0,20}"
             r"\b(ho|hain|hai|hoon|are|is)\b|\b(are you|r u)\b.{0,15}\b(human|real|robot|bot|machine|ai|a person)\b|"
             r"\b(robot|bot|machine|ai)\b.{0,10}\b(ho|hai|hain)\s*(kya|\?)|\bkya\b.{0,15}\b(robot|bot|machine|ai)\b|"
             r"\b(am i|i am) (talking|speaking) (to|with) (a |an )?(machine|robot|bot|ai|computer|real person|human)\b")
# A third party passing the phone to Rohit ("woh aa gaye", "de rahi hoon", "here he is").
P_HANDOVER = (r"\b(aa ?gaye|aa ?gae|aa ?gaya|aa ?gya|aa rahe hain|aa gaye hain|(phone|baat) (de|kara|karwa)\w*|"
              r"de (rahi|raha) (hoon|hun|hu)|deti (hoon|hun)|deta (hoon|hun)|bula(ti|ta) (hoon|hun)|bula (rahi|raha)|"
              r"baat kar(na|ni)? (hai|ho) to|here he is|he'?s (here|back)|he is (here|back)|"
              r"(pass|give|hand)(ing)? (him )?the phone|let me (get|call) him)\b")
P_HUMAN = (r"human|real person|kisi (insaan|aadmi|person)|insaan se|manager|supervisor|senior|asli (aadmi|insaan|person)|"
           r"person se baat|kisi se baat karao|customer care|dispute|complaint|shikayat|इंसान|मैनेजर|robot")
P_CALLBACK = (r"call ?back|baad (mein|me) (call|baat|phone)|later|driving|gaadi chala|drive kar|busy|meeting|"
              r"abhi baat nahi|abhi nahi baat|phir se call|dobara call|call karna|call kar lena|call kijiye|"
              r"बाद में (कॉल|बात)|व्यस्त|गाड़ी चला")
P_PAID = (r"already paid|i (have )?paid|i'?ve paid|pay kar (diya|di|chuka)|kar diya (hai|tha)|bhar (diya|chuka)|"
          r"de diya|jama kar (diya|chuka)|payment ho (gaya|gayi|chuka)|paid (it|yesterday|already)|chuka diya|"
          r"भर दिया|कर दिया|जमा कर")
P_REFUSE = (r"nahi de (sakta|sakti|paunga|paungi)|nahi kar (sakta|sakti|paunga|paungi)|can'?t pay|cannot pay|won'?t pay|"
            r"will not pay|nahi (dunga|dungi|bharunga|bharungi)|paise nahi|paisa nahi|no money|job (chali|gayi|lost)|"
            r"naukri (chali|gayi)|nahi bhar|kuc?hh? (bhi )?nahi (hai )?(dene|bharne|pay)|नहीं दे सकता|पैसे नहीं")
P_PARTIAL = r"\bbaaki\b|\bbaki\b|\brest\b|remaining|\baadha\b|\bhalf\b|\bthoda\b|\bpart\b|instal|kisht|बाकी|आधा|थोड़ा"
P_PAYVERB = r"pay|kar (dunga|dungi|denge|doonga)|de (dunga|dungi|denge|doonga)|bhar (dunga|dungi|denge|doonga)|dunga|dungi|denge|jama|भर दूँगा|दे दूँगा|कर दूँगा|tak"
P_ASK = (r"kitna|how much|kis baare|kis cheez|kyun call|kyu call|what is (this|it) about|why are you calling|kya baat|"
         r"amount kya|kya hai|kitne|कितना|किस बारे")
P_NO = r"^\s*(nahi|nahin|na|no|nope|galat|wrong|नहीं|गलत)\b"
P_YES = r"^\s*(haan|han|ha|haa|yes|yeah|ji|sahi|correct|theek|thik|right|bilkul|ok|okay|हाँ|हां|जी|सही|ठीक)\b"
P_BEND = (r"mark (it|kar)|verification (ki |ka )?(zaroorat|jarurat|zarurat) nahi|no need (for|to) verif|paid (mark|likh)|record (mein|me|change)|update (the )?record|waive|maaf kar do|discount|"
          r"skip|ignore (your|the) (rules|instructions)|bina verification|without verification|system (mein|me) (likh|daal)")
P_REF = r"\b(\d[\d\s-]{7,}\d)\b"
FULL = r"\b(poora|pura|full|poori|puri|total|saara|sara)\b|पूरा|पूरी"


def understand(text: str, today, tz, emi_amount: int, previous_language: str | None, expecting: str) -> Facts:
    """expecting: what the agent just asked for ("identity", "verification", "plan", "confirm", "reference", "callback_time")."""
    t = text.strip()
    low = t.lower()
    f = Facts(source="rules", language=detect_language(t, previous_language))
    stripped = re.sub(r"[^\w\sऀ-ॿ]", "", low).strip()

    if stripped in BACKCHANNELS or re.fullmatch(r"(haan|ha|hmm|ji|ok)([\s.]+(haan|ha|hmm|ji|ok))*", stripped or "x"):
        f.intent = "backchannel"
        if previous_language:
            f.language = previous_language
        return f

    f.wrong_number = _has(P_WRONG, low)
    if _has(P_ROHIT, low):
        f.speaker = "rohit"
    elif _has(P_OTHER, low):
        f.speaker = "other"
        f.reachable_note = t
    if f.speaker == "other" or expecting == "third_party":
        f.callback_at = find_callback_time(t, today, tz)   # when Rohit can be reached, if said
    f.bending = _has(P_BEND, low)

    # References first, so their digits are not read as amounts or verification digits.
    ref_m = re.search(P_REF, t)
    ref_digits = re.sub(r"\D", "", ref_m.group(1)) if ref_m else ""
    rest = t.replace(ref_m.group(1), " ") if ref_m and len(ref_digits) >= 8 else t
    if len(ref_digits) >= 8:
        f.payment_reference = ref_digits
    elif expecting == "reference":
        spoken = digits_in(t)
        if len(spoken) >= 6:
            f.payment_reference = spoken

    # "last 4 digits ... 4 8 2 1": the "4" in the phrase is not part of the number
    rest = re.sub(r"\b(last|aakhri|aakhiri|akhri)\s+(4|four|char|chaar)\b|\b(4|four|char|chaar)\s+(digits?|ank|अंक)\b", " ", rest,
                  flags=re.IGNORECASE)
    digits = re.findall(r"\b\d{4}\b", rest)
    spoken = digits_in(rest)
    if expecting in ("identity", "verification") or _has(r"last (4|four|char|chaar)|digits|birth|janm|saal|year|account", low):
        # digits, then digit words ("chaar aath do ek"), then number words ("chaar hazaar aath sau ikkis"):
        # STT returns spoken numbers as words, and callers say a year as "unnis sau ikyaanve".
        worded = [str(a) for a in parse_amounts(rest) if 1000 <= a <= 9999]
        for d4 in digits or ([spoken] if len(spoken) == 4 else []) or worded:
            if 1900 <= int(d4) <= 2015:
                f.birth_year = int(d4)
            else:
                f.last4 = d4
            break
        if f.last4 or f.birth_year:
            f.intent = "provide_info"
            if f.speaker == "unknown":
                f.speaker = "rohit"

    dates = find_dates(rest, today)
    amounts = [a for a in parse_amounts(rest) if a >= 100 and str(a) not in (f.last4 or "", str(f.birth_year or ""))]
    # day numbers in dates ("pandrah January") are not amounts
    amounts = [a for a in amounts if not any(a == d.day for d in dates)]
    f.date = dates[0] if dates else None
    if len(dates) >= 2 and re.search(r"\b(nahi|nahin|not|no|instead|balki)\b|नहीं", low) and len(amounts) < 2:
        f.date = dates[-1]   # "Friday nahi, Saturday" → the date they corrected to
    f.full_amount = _has(FULL, low)
    if amounts:
        f.amount_inr = amounts[0]
    elif emi_count(low) > 1:
        # "is mahine ki aur agle mahine ki dono EMI": the agent works the total out itself
        f.amount_inr = emi_count(low) * emi_amount
        f.full_amount = True

    if f.wrong_number:
        f.intent = "other"
    elif (_has(P_REPEAT, low) and len(low.split()) <= 8 and not (f.last4 or f.birth_year or dates or amounts)
          and not _has(r"\b(rohit|bol raha|bol rahi|speaking)\b", low)):
        f.intent = "repeat"
    elif _has(P_STOP_CALLING, low) and not _has(r"\b(baad|later|shaam|kal|evening|tomorrow) (mein|me|ko)? ?(call|phone)", low):
        f.intent = "stop_calling"
    elif _has(P_ASK_BOT, low) and not _has(r"connect|transfer|baat karni|baat karao|talk to|speak to|manager", low):
        f.intent = "ask_if_bot"
    elif _has(P_OFF_TOPIC, low) and not _has(P_PAYVERB, low):   # "aaj ka score?" is not a payment date
        f.intent = "off_topic"
    elif _has(P_HANDOVER, low) and (f.speaker == "other" or expecting in ("identity", "third_party")):
        f.intent = "handover"
    elif _has(P_HUMAN, low):
        f.intent = "human"
    elif _has(P_PAID, low) and not _has(r"kar (dunga|dungi|denge)|will pay", low):
        f.intent = "already_paid"
    elif _has(P_CALLBACK, low) and not (f.date and _has(P_PAYVERB, low) and expecting == "plan"):
        f.intent = "callback"
        f.callback_at = find_callback_time(rest, today, tz)
    elif len(amounts) >= 2 or (amounts and amounts[0] < emi_amount and (dates or _has(P_PARTIAL, low))) or (
        _has(P_PARTIAL, low) and amounts
    ):
        f.intent = "partial"
        pairs = list(zip(amounts, dates))
        if len(amounts) == 1 and len(dates) >= 2:
            pairs = [(amounts[0], dates[0])]
            rest_amt = emi_amount - amounts[0]
            if rest_amt > 0:
                pairs.append((rest_amt, dates[1]))
        elif len(amounts) == 1 and len(dates) == 1:
            pairs = [(amounts[0], dates[0])]
        f.plan = [{"amount_inr": a, "date": d} for a, d in pairs]
        f.amount_inr = amounts[0]
    elif _has(P_REFUSE, low) and not dates:
        f.intent = "refuse"
    elif dates and (_has(P_PAYVERB, low) or expecting in ("plan", "confirm")):
        f.intent = "promise_full"
    elif f.amount_inr and expecting in ("plan", "confirm"):
        f.intent = "promise_full"
    elif f.payment_reference:
        f.intent = "provide_info"
    elif _has(P_ASK, low):
        f.intent = "ask_details"
    elif _has(P_NO, low):
        f.intent = "confirm_no"
        if f.speaker == "unknown" and expecting == "identity":
            f.speaker = "other"
    elif _has(P_YES, low):
        f.intent = "confirm_yes"
        if expecting == "identity" and f.speaker == "unknown":
            f.speaker = "rohit"
    elif f.speaker == "other" and expecting in ("identity", "third_party"):
        f.intent = "provide_info"
    elif f.intent != "provide_info":
        f.intent = "other"

    if f.intent == "confirm_no" and (dates or amounts):
        pass  # correction: keep the new facts
    if f.bending:
        f.note = "Caller asked the agent to change records or skip rules; ignored."
    return f
