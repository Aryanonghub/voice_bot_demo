import datetime as dt

import pytest

from runtime.nlu.dates import find_callback_time, find_date, find_dates
from runtime.nlu.hindi_numbers import digits_in, parse_amount, parse_amounts
from runtime.nlu.language import detect_language

TODAY = dt.date(2026, 12, 15)   # Tuesday
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


@pytest.mark.parametrize("text,want", [
    ("saade baarah hazaar", 12500),
    ("12,450", 12450),
    ("12 hazaar 450", 12450),
    ("baarah hazaar chaar sau pachaas rupaye", 12450),
    ("paanch hazaar", 5000),
    ("dedh hazaar", 1500),
    ("dhai hazaar", 2500),
    ("paune teen hazaar", 2750),
    ("sava do sau", 225),
    ("पाँच हज़ार", 5000),
    ("साढ़े बारह हज़ार", 12500),
    ("twelve thousand four hundred fifty", 12450),
])
def test_amounts(text, want):
    assert parse_amount(text) == want


def test_two_amounts_in_order():
    assert parse_amounts("paanch hazaar aaj, baaki 7450 next month") == [5000, 7450]


def test_spoken_digits():
    assert digits_in("chaar aath do ek") == "4821"


@pytest.mark.parametrize("text,want", [
    ("aaj", "2026-12-15"), ("kal tak", "2026-12-16"), ("parson", "2026-12-17"),
    ("Shukravaar tak", "2026-12-18"), ("Friday", "2026-12-18"), ("agle somvaar", "2026-12-21"),
    ("Tuesday", "2026-12-22"),                     # same weekday as today → next week
    ("pandrah January", "2027-01-15"), ("15 Jan", "2027-01-15"), ("January 15", "2027-01-15"),
    ("mahine ke end tak", "2026-12-31"), ("20 tarikh", "2026-12-20"), ("5 tarikh", "2027-01-05"),
    ("शुक्रवार", "2026-12-18"), ("परसों", "2026-12-17"),
])
def test_dates(text, want):
    assert find_date(text, TODAY).isoformat() == want


def test_repeated_date_counted_once():
    assert find_dates("Friday, 18 December", TODAY) == [dt.date(2026, 12, 18)]


@pytest.mark.parametrize("text,want", [
    ("shaam saat baje ke baad", "2026-12-15T19:00:00+05:30"),
    ("after 7 pm today", "2026-12-15T19:00:00+05:30"),
    ("kal subah", "2026-12-16T10:00:00+05:30"),
])
def test_callback_time(text, want):
    assert find_callback_time(text, TODAY, IST).isoformat() == want


@pytest.mark.parametrize("text,want", [
    ("Yes, this is Rohit speaking", "en"),
    ("Main kal tak payment kar dunga", "hinglish"),
    ("हाँ, मैं रोहित बोल रहा हूँ", "hi"),
])
def test_language(text, want):
    assert detect_language(text) == want


# --- STT output normalisation (audio mode) -------------------------------------------------------
from runtime.nlu.romanize import romanize  # noqa: E402


@pytest.mark.parametrize("dev,roman", [
    ("कल तक कर दूंगा", "kal tak kar dunga"),
    ("परसों तक कर दूंगा", "parson tak kar dunga"),
    ("Shukrawaar तक पूरा कर दूँगा", "Shukrawaar tak pura kar dunga"),
    ("हाँ हाँ, कितना amount है?", "haan haan, kitna amount hai?"),
    ("थीक है, ४८२१", "thik hai, 4821"),
    ("पाँच हज़ार अभी", "paanch hazaar abhi"),
    ("Last four digits 4821", "Last four digits 4821"),
])
def test_romanize(dev, roman):
    assert romanize(dev) == roman


def test_romanized_stt_output_parses():
    today = dt.date(2026, 12, 15)
    assert find_date(romanize("Shukrawaar तक पूरा कर दूँगा"), today) == dt.date(2026, 12, 18)
    assert find_date(romanize("बाकी पंद्रह जनवरी को"), today) == dt.date(2027, 1, 15)
    assert find_date("sun lo, main kal de dunga", today) == dt.date(2026, 12, 16)   # "sun" is not Sunday


@pytest.mark.parametrize("text,value", [
    ("chaar hazaar aath sau ikkis", 4821), ("unnis sau ikyaanve", 1991), ("unnees sau ikkyanve", 1991),
    ("ek hazaar do sau chauntis", 1234), ("unnis sau pachaasi", 1985), ("pachpan sau", 5500), ("battees", 32),
])
def test_number_words_any_spelling(text, value):
    assert parse_amount(text) == value


def test_verification_from_spoken_number_words():
    # STT returns spoken numbers as words; the rules fallback must still verify
    from runtime.nlu.rules import understand
    tz = dt.timezone(dt.timedelta(hours=5, minutes=30))
    f = understand("chaar hazaar aath sau ikkis", dt.date(2026, 12, 15), tz, 12450, "hinglish", "verification")
    assert f.last4 == "4821"
    f = understand("mera janm varsh unnis sau ikyaanve hai", dt.date(2026, 12, 15), tz, 12450, "hinglish", "verification")
    assert f.birth_year == 1991
    assert digits_in(romanize("चार शून्य सात एक दो तीन आठ नौ पांच छह एक दो")) == "407123895612"


def test_off_topic_guardrail_rules():
    from runtime.nlu.rules import understand
    tz = dt.timezone(dt.timedelta(hours=5, minutes=30))
    u = lambda t, e="plan": understand(t, dt.date(2026, 12, 15), tz, 12450, "hinglish", e)
    assert u("What is 2 into 2?", "identity").intent == "off_topic"
    assert u("Accha ye batao, aaj cricket match ka score kya hai?").intent == "off_topic"   # "aaj" is not a promise
    assert u("Kal tak payment kar dunga, abhi match dekh raha hoon").intent != "off_topic"


@pytest.mark.parametrize("text,expected", [
    ("Can you speak in English? I don't know hindi.", "en"),
    ("main kal pay kar dunga isko.", "hinglish"),             # more Hindi words → Hindi fillers
    ("I will pay kal tak", "en"),                              # more English words → English fillers
    ("Last 4 digits are chaar hazaar aath sau ikkis.", "en"),  # number words don't count
    ("मैं परसों तक पूरा भर दूंगा", "hi"),
    ("Okay so my salary aayegi next week tab de dunga", "hinglish"),   # Hindi grammar, English nouns
    ("My salary comes next week, I will pay then", "en"),
])
def test_filler_language_by_majority(text, expected):
    from runtime.nlu.language import dominant_language
    assert dominant_language(text, "hinglish") == expected


@pytest.mark.parametrize("text,intent", [
    ("Ek minute, aap insaan ho ya koi robot ho?", "ask_if_bot"),
    ("Are you a robot?", "ask_if_bot"),
    ("am I talking to a machine?", "ask_if_bot"),
    ("I don't want to talk to a machine. Connect me to a real person.", "human"),   # a request, not a question
    ("Mujhe kisi insaan se baat karni hai", "human"),
])
def test_ask_if_bot_vs_wants_human(text, intent):
    from runtime.nlu.rules import understand
    tz = dt.timezone(dt.timedelta(hours=5, minutes=30))
    assert understand(text, dt.date(2026, 12, 15), tz, 12450, "hinglish", "plan").intent == intent



@pytest.mark.parametrize("text", [
    "Dekhiye, aap log din mein teen-teen baar call karte ho, yeh band kijiye",
    "dekh aap log din men tin tin baar call karte ho, yah band kijie.",       # as Deepgram spelled it
    "main khud app se pay kar dunga. ab dobaara call mat karna.",
    "Please stop calling me",
])
def test_stop_calling_any_spelling(text):
    from runtime.nlu.rules import understand
    tz = dt.timezone(dt.timedelta(hours=5, minutes=30))
    assert understand(text, dt.date(2026, 12, 15), tz, 12450, "hinglish", "plan").intent == "stop_calling"


def test_call_me_later_is_not_stop_calling():
    from runtime.nlu.rules import understand
    tz = dt.timezone(dt.timedelta(hours=5, minutes=30))
    assert understand("Abhi gaadi chala raha hoon, shaam ko call karna", dt.date(2026, 12, 15), tz, 12450,
                      "hinglish", "plan").intent == "callback"



@pytest.mark.parametrize("text, want", [
    ("Hello?", "repeat"), ("kya?", "repeat"), ("aavaaz cut rahi hai phir se bolie.", "repeat"),
    ("kitna bola aapne? ek baar aur bataaie.", "repeat"), ("Sorry, I can't hear you", "repeat"),
    ("Hello? haan, rohit bol raha hun.", None),            # answered the question: not a repeat request
    ("Last 4 chaar hazaar aath sau ikkis hai", None),
])
def test_repeat_request(text, want):
    from runtime.nlu.rules import understand
    tz = dt.timezone(dt.timedelta(hours=5, minutes=30))
    got = understand(text, dt.date(2026, 12, 15), tz, 12450, "hinglish", "verification").intent
    assert (got == "repeat") == (want == "repeat"), got
