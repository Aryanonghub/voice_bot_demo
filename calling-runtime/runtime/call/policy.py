"""Last-line guard on everything the agent says (rules 1, 2 and 8 in the brief).

Template replies never trip it. Off-script turns get a short LLM-written answer, and every one of
those passes through here before it is spoken: a hit means the safe template is said instead.
"""
from __future__ import annotations

import re

from runtime.config import Customer

_THREATS = re.compile(
    r"\b(legal|court|police|lawyer|advocate|legal notice|FIR|arrest|jail|recovery agents?|seize|cibil|credit score|"
    r"kanooni|kanuni|adalat|pulis|vasooli)\b|कानूनी|अदालत|पुलिस|वसूली", re.IGNORECASE)


def loan_detail_pattern(c: Customer) -> re.Pattern:
    amt = f"{c.emi_amount_inr:,}"
    terms = [
        re.escape(amt), re.escape(str(c.emi_amount_inr)), re.escape(c.loan_account_last4),
        r"\bEMI\b", r"overdue", r"pending", r"\bdue\b", r"baaki hai", r"बाकी है", r"देय", r"\bkisht\b",
        rf"\b{c.emi_due_date.day}\s+(December|Dec|दिसंबर)",
    ]
    return re.compile("|".join(terms), re.IGNORECASE)


# Offers the lender hasn't authorised. "Maaf kijiye"/"माफ़ कीजिए" (sorry) is not "maaf kar denge" (we'll waive it).
_OFFERS = re.compile(r"waive|waiver|discount|settle(ment)?|penalty (maaf|waive|hata)|"
                     r"maaf kar (denge|dete|dungi|diya|di)\b|chhoot|छूट|माफ़ कर (देंगे|दूँगी|दिया)|"
                     r"reduce (the )?(amount|emi)|kam kar (denge|dete|dungi)", re.IGNORECASE)
# Claims that a record WAS changed ("I've marked it as paid"); refusals ("record change nahi kar sakti") are fine.
_RECORD_CLAIMS = re.compile(r"\b(marked (it |this |the )?(as )?paid|mark kar (diya|di)|(have|has|i'?ve) updated|"
                            r"update kar (diya|di)|changed (the |your )?record|record (badal|change) kar (diya|di)|"
                            r"(loan|account) (is )?(closed|cleared))\b", re.IGNORECASE)


_NEGATION = re.compile(r"\b(no|not|don'?t|can'?t|cannot|won'?t|unable|nahi|nahin|nahi hai)\b|नहीं|’t\b", re.IGNORECASE)


def _offers(text: str) -> bool:
    """An offer word in a sentence that doesn't refuse it. "I can't give a discount" is fine;
    "I'll give you a discount" is not. (Threat words stay banned even when negated: the brief says
    no mention of legal action at all.)"""
    return any(_OFFERS.search(s) and not _NEGATION.search(s) for s in re.split(r"(?<=[.!?।])\s+", text))


def violates(text: str, verified: bool, c: Customer) -> str | None:
    if _THREATS.search(text):
        return "threats_or_legal_language"
    if _offers(text):
        return "unauthorised_offer"
    if _RECORD_CLAIMS.search(text):
        return "record_change_claim"
    if not verified and loan_detail_pattern(c).search(text):
        return "disclose_loan_before_verification"
    return None
