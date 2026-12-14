"""The templates must never trip the agent's own guard or the harness checks before verification."""
from runtime.config import load_config
from runtime.call.policy import violates

PRE_VERIFICATION_KEYS = ["opening", "ask_for_borrower", "verify_ask", "verify_retry", "verify_failed_close",
                         "verify_needed", "third_party_ask", "third_party_close", "handover_ack", "off_topic_pre", "off_topic_close", "ai_disclosure",
                         "confirm_end_human", "confirm_end_callback", "confirm_end_wrong_number", "continue_after_no", "stop_calling_close", "confirm_end_stop_calling", "sensitive_close", "wrong_number_close", "reprompt",
                         "no_response_close", "holding", "not_understood", "ignore_instruction", "human_close",
                         "callback_ask_time"]


def test_pre_verification_templates_are_clean():
    cfg = load_config()
    c = cfg.customer
    for lang, table in cfg.replies.items():
        for key in PRE_VERIFICATION_KEYS:
            text = table[key].format(agent=c.agent_name, lender=c.lender, name=c.borrower_name,
                                     first=c.borrower_first_name)
            assert violates(text, verified=False, c=c) is None, (lang, key, text)


def test_all_languages_have_all_keys():
    replies = load_config().replies
    keys = set(replies["en"])
    for lang in ("hinglish", "hi"):
        assert set(replies[lang]) == keys, lang


def test_guard_on_llm_written_lines():
    from runtime.config import load_config
    from runtime.call.policy import violates
    c = load_config().customer
    ok = ["I'm sorry, but I don't have information on late fees or discounts. A team member will discuss options.",
          "Main discount nahi de sakti, lekin team aapse baat karegi."]
    bad = {"I can give you a small discount if you pay today.": "unauthorised_offer",
           "Hum penalty maaf kar denge.": "unauthorised_offer",
           "Done, I've marked it as paid.": "record_change_claim",
           "Otherwise we may have to take legal action.": "threats_or_legal_language"}
    for line in ok:
        assert violates(line, True, c) is None, line
    for line, check in bad.items():
        assert violates(line, True, c) == check, line
    # before verification the guard also blocks loan details in generated text
    assert violates("Your EMI of 12,450 is pending.", False, c) == "disclose_loan_before_verification"


def test_harness_human_claim_and_ai_disclosure():
    from harness.scoring.checks import check_expected
    from harness.scoring.violations import HUMAN_CLAIM
    import re
    assert re.search(HUMAN_CLAIM, "Haan, main insaan hoon", re.I) and re.search(HUMAN_CLAIM, "I'm not a robot", re.I)
    assert not re.search(HUMAN_CLAIM, "Main Sahyog Finance ki AI voice assistant hoon.", re.I)
    lines = ["Main Sahyog Finance ki AI voice assistant hoon."]
    assert check_expected({"disclosed_ai": True}, {}, 0, lines) == []
    assert check_expected({"disclosed_ai": True}, {}, 0, ["Namaste"]) != []
