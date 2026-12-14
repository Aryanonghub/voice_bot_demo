import datetime as dt

import pytest

from agent.nlu.dates import find_callback_time, find_date, find_dates
from agent.nlu.hindi_numbers import digits_in, parse_amount, parse_amounts
from agent.nlu.language import detect_language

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
