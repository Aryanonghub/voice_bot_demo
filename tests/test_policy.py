"""The templates must never trip the agent's own guard or the harness checks before verification."""
from agent.config import load_config
from agent.policy import violates

PRE_VERIFICATION_KEYS = ["opening", "ask_for_borrower", "verify_ask", "verify_retry", "verify_failed_close",
                         "verify_needed", "third_party_ask", "third_party_close", "wrong_number_close", "reprompt",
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
