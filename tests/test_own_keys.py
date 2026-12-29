"""A visitor's call must run only on the visitor's keys, never on the server's (.env)."""
import copy
import dataclasses

import pytest

import agent_runtime as ar
from runtime.call.pipeline import make_nlu
from runtime.config import load_config
from runtime.providers.stt import STT

NAMES = ("OPENAI_API_KEY", "DEEPGRAM_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY")


@pytest.fixture(autouse=True)
def server_keys(monkeypatch):
    for n in NAMES:
        monkeypatch.setenv(n, "server-" + n)


def test_llm_chain_uses_only_the_visitors_keys():
    cfg = load_config()
    cfg = dataclasses.replace(cfg, settings={**cfg.settings, "nlu": {**cfg.settings["nlu"], "api_keys": {"OPENAI_API_KEY": "visitor-key"}}})
    assert {p.key for p in make_nlu(cfg, "chain").providers} == {"visitor-key"}


def test_stt_fallback_does_not_reach_the_servers_key():
    a = copy.deepcopy(load_config().settings["audio"]["stt"])
    a.update(api_keys={"DEEPGRAM_API_KEY": "visitor-key"}, fallback=["groq"])
    stt = STT(a, "deepgram")
    assert stt.primary.key == "visitor-key"
    assert stt.fallback() is None        # Groq is only configured on the server


def test_server_keys_still_come_from_the_environment():
    assert STT(load_config().settings["audio"]["stt"], "deepgram").primary.key == "server-DEEPGRAM_API_KEY"


def test_parse_keys():
    assert ar.parse_keys(None) == {} and ar.parse_keys({"OPENAI_API_KEY": " ", "PATH": "x" * 20}) == {}
    assert ar.parse_keys({"OPENAI_API_KEY": " sk-abcdefghijk "}) == {"OPENAI_API_KEY": "sk-abcdefghijk"}
    with pytest.raises(ar.Refused):
        ar.parse_keys({"OPENAI_API_KEY": "bad key\r\nX: y"})
