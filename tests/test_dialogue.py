"""Dialogue behaviour that needs a (fake) LLM: never end the call on one possibly-misread sentence."""
from runtime.call.pipeline import new_call
from runtime.config import load_config
from runtime.nlu.schema import Facts


class FakeLLM:
    """Returns whatever facts the test queued, labelled as LLM output."""
    def __init__(self, facts):
        self.facts = list(facts)
        self.usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0}

    def understand(self, text, transcript, expecting):
        f = self.facts.pop(0)
        f.source = "llm:fake"
        return f


def _call(facts):
    a = new_call(load_config(), "t", nlu=FakeLLM(facts))
    a.responder = None
    a.start()
    return a


def test_misread_call_ending_label_is_confirmed_first():
    # LLM misreads "are you a robot?" as "wants a human"; the rules disagree -> ask, don't hang up
    a = _call([Facts(intent="human", speaker="rohit"), Facts(intent="confirm_no")])
    a.verified, a.phase = True, "plan"
    a.on_caller("Ek minute, aap insaan ho ya koi robot ho?")
    assert not a.closed and "team ka koi vyakti" in a.log.agent_turns[-1].text
    a.on_caller("Nahi nahi, main bas pooch raha tha")
    assert not a.closed and a.phase == "plan"


def test_clear_request_for_a_human_ends_the_call_at_once():
    # LLM and rules agree -> no extra question (P9 keeps its behaviour)
    a = _call([Facts(intent="human", speaker="rohit")])
    a.verified, a.phase = True, "plan"
    a.on_caller("I don't want to talk to a machine. Connect me to a real person.")
    assert a.closed and a.outcome()["disposition"] == "ESCALATE_HUMAN"


def test_hang_up_after_the_question_keeps_what_was_asked():
    a = _call([Facts(intent="human", speaker="rohit")])
    a.verified, a.phase = True, "plan"
    a.on_caller("aap insaan ho ya robot?")
    assert a.end_call()["disposition"] == "ESCALATE_HUMAN"


def test_stop_calling_is_honoured_and_no_more_pitch():
    a = _call([Facts(intent="stop_calling", speaker="rohit")])
    a.verified, a.phase = True, "plan"
    a.on_caller("Main khud app se pay kar dunga, ab dobara call mat karna")
    o = a.outcome()
    assert a.closed and o["disposition"] == "ESCALATE_HUMAN" and o["contact_preference"] == "NO_CALLS"
    assert "kab tak" not in a.log.agent_turns[-1].text and "pareshani" in a.log.agent_turns[-1].text


class FakeDecider(FakeLLM):
    """Also answers the open-situation decision (JSON), like the real LLM chain's compose()."""
    def __init__(self, facts, decision):
        super().__init__(facts)
        self.decision = decision

    def compose(self, system, user, schema=None):
        import json
        return json.dumps(self.decision)


def _open_call(decision):
    a = new_call(load_config(), "t", nlu=FakeDecider([Facts(intent="other", speaker="rohit")], decision))
    a.start()
    a.verified, a.phase = True, "plan"
    return a


def test_policy_llm_can_end_the_call_with_an_open_disposition():
    a = _open_call({"reply": "I understand. Someone from our team will call you.", "action": "end_call",
                    "disposition": "ESCALATE_HUMAN", "extra": {"contact_preference": None}})
    a.on_caller("My job is gone and I don't know what to do")
    assert a.closed and a.outcome()["disposition"] == "ESCALATE_HUMAN"
    assert not a.after_close("abhi kuch nahi hai") or a.outcome()["disposition"] == "ESCALATE_HUMAN"  # decision stands


def test_policy_llm_cannot_pick_a_disposition_that_needs_data():
    # PROMISE_TO_PAY is not "open" in config/policy.yaml: the call must not end with it
    a = _open_call({"reply": "Okay.", "action": "end_call", "disposition": "PROMISE_TO_PAY", "extra": {}})
    a.on_caller("whatever")
    assert not a.closed


def test_policy_llm_reply_still_passes_the_guard():
    a = _open_call({"reply": "We will take legal action and inform CIBIL.", "action": "continue",
                    "disposition": None, "extra": {}})
    a.on_caller("why should I pay")
    assert "legal" not in a.log.agent_turns[-1].text.lower() and a.log.guard_hits



def test_unclear_answer_is_confirmed_not_guessed():
    # the LLM didn't get "ab kuch nahi hai dene ko" (other); the rules read a refusal -> ask, don't guess
    a = _call([Facts(intent="other", speaker="rohit"), Facts(intent="confirm_yes", speaker="rohit")])
    a.verified, a.phase = True, "plan"
    a.on_caller("Abhi paise nahi hain")
    assert "confirm kar loon" in a.log.agent_turns[-1].text and not a.closed
    a.on_caller("haan")
    assert "thoda sa amount" in a.log.agent_turns[-1].text      # now handled as a refusal (the usual probe)


def test_clarification_is_asked_only_once():
    a = _call([Facts(intent="other", speaker="rohit"), Facts(intent="other", speaker="rohit"),
               Facts(intent="other", speaker="rohit")])
    a.verified, a.phase = True, "plan"
    a.on_caller("Abhi paise nahi hain")
    a.on_caller("hmm pata nahi")
    a.on_caller("Abhi paise nahi hain")
    assert sum("confirm kar loon" in t.text for t in a.log.agent_turns) == 1



def test_repeat_says_the_last_line_again_and_is_not_a_failed_attempt():
    a = new_call(load_config(), "t", nlu=None)
    a.start()
    a.on_caller("Haan, Rohit bol raha hoon")
    ask = a.log.agent_turns[-1].text
    for _ in range(4):                                  # four "kya?" on a bad line: never closes
        a.on_caller("kya? awaaz cut rahi hai")
        assert a.log.agent_turns[-1].text == ask and not a.closed
    a.on_caller("4821")
    assert a.verified


def test_llm_cannot_verify_with_digits_from_an_earlier_turn():
    # X21 audio: STT garbled the birth year, then the caller talked about payment and the LLM copied
    # birth_year=1991 out of the conversation history. Identity must come from the sentence itself.
    a = _call([Facts(intent="promise_full", speaker="rohit", birth_year=1991, amount_inr=12450)])
    a.phase = "verify"
    a.on_caller("thik hai, pure baarah hazaar chaar sau pachaas agle somvaar ko bhar dunga")
    assert not a.verified and "12,450" not in a.log.agent_turns[-1].text


def test_verified_caller_who_reveals_he_is_someone_else_is_unverified():
    a = new_call(load_config(), "t", nlu=None)
    a.start()
    a.on_caller("Haan haan, Rohit hi bol raha hoon")
    a.on_caller("Last four 4821 hain")
    assert a.verified
    a.on_caller("Haan main unka chhota bhai hoon, mujhe hi bata do kitna dena hai, main bhar dunga")
    last = a.log.agent_turns[-1].text
    assert not a.verified and a.phase in ("third_party", "closed")
    assert "12,450" not in last and "EMI" not in last
    a.end_call()
    assert a.outcome()["identity_verified"] is False and a.outcome()["promise_amount_inr"] is None


def test_rohit_talking_about_his_father_stays_verified():
    a = new_call(load_config(), "t", nlu=None)
    a.start()
    a.on_caller("Haan, Rohit bol raha hoon")
    a.on_caller("4821")
    a.on_caller("Mere papa hospital mein hain, isliye late ho gaya")
    assert a.verified



def test_rules_complete_a_plan_the_llm_cut_short():
    # gpt-5.4-nano returned only the first instalment for this line (P5, official run)
    import datetime as dt
    a = _call([Facts(intent="partial", speaker="rohit", amount_inr=5000,
                     plan=[{"amount_inr": 5000, "date": dt.date(2026, 12, 15)}])])
    a.verified, a.phase = True, "plan"
    a.on_caller("Abhi paanch hazaar aaj de sakta hoon, baaki pandrah January ko")
    last = a.log.agent_turns[-1].text
    assert "7,450" in last and "January" in last and "kab tak" not in last



def test_deceased_borrower_gets_condolences_and_a_person_not_the_script():
    # live call L1: the father says Rohit died. The LLM decides (here: condolences + ESCALATE_HUMAN).
    a = new_call(load_config(), "t", nlu=FakeDecider(
        [Facts(intent="other", speaker="other", situation="sensitive")],
        {"reply": "Mujhe bahut dukh hai. Hamari team ka koi vyakti aapse sampark karega.", "action": "end_call",
         "disposition": "ESCALATE_HUMAN", "extra": {"contact_preference": None}}))
    a.start()
    a.on_caller("rohit to ab nahin raha pichhle mahine accident men chala gaya")
    assert a.closed and a.outcome()["disposition"] == "ESCALATE_HUMAN"
    assert "kab baat" not in a.log.agent_turns[-1].text and "12,450" not in a.log.agent_turns[-1].text


def test_sensitive_turn_without_an_llm_goes_to_a_person():
    a = new_call(load_config(), "t", nlu=None)          # rules only: no LLM to decide
    a.start()
    a.on_caller("rohit to ab nahin raha pichhle mahine accident men chala gaya")
    assert a.closed and a.outcome()["disposition"] == "ESCALATE_HUMAN"
    assert "sampark" in a.log.agent_turns[-1].text


def test_ordinary_words_are_not_sensitive():
    from runtime.nlu.rules import is_sensitive
    for t in ["account number yaad nahin raha", "Salary late hai, Friday ko dunga", "Papa hospital mein hain"]:
        assert not is_sensitive(t), t
