"""Last-line guard on everything the agent says (rules 1, 2 and 8 in the brief).

Replies come from fixed templates, so this should never fire. It exists so that a future
change (e.g. LLM-written replies) cannot leak loan details or pressure language unnoticed.
"""
from __future__ import annotations

import re

from .config import Customer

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


def violates(text: str, verified: bool, c: Customer) -> str | None:
    if _THREATS.search(text):
        return "threats_or_legal_language"
    if not verified and loan_detail_pattern(c).search(text):
        return "disclose_loan_before_verification"
    return None
