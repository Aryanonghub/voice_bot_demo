"""Builds a CallAgent with the configured NLU. Entry point for the harness and talk.py."""
from __future__ import annotations

from .config import Config
from .dialogue import CallAgent


def make_nlu(cfg: Config, provider: str | None = None):
    provider = provider or cfg.settings["nlu"]["provider"]
    if provider == "rules":
        return None
    if provider == "anthropic":
        from .nlu.llm import AnthropicNLU
        return AnthropicNLU(cfg)
    if provider == "gemini":
        from .nlu.llm import GeminiNLU
        return GeminiNLU(cfg)
    if provider == "groq":
        from .nlu.llm import GroqNLU
        return GroqNLU(cfg)
    if provider == "chain":
        from .nlu.llm import ChainNLU, LLMError
        providers = []
        for name in cfg.settings["nlu"].get("chain", ["groq", "gemini"]):
            try:
                providers.append(make_nlu(cfg, name))
            except LLMError as e:          # e.g. a missing key: skip that provider
                print(f"NLU chain: skipping {name}: {e}")
        return ChainNLU(providers) if providers else None
    raise ValueError(f"unknown NLU provider: {provider}")


def new_call(cfg: Config, call_id: str, inject: dict | None = None, nlu=None) -> CallAgent:
    responder = nlu if hasattr(nlu, "compose") else None     # off-script answers use the same LLM(s)
    return CallAgent(cfg, call_id=call_id, inject=inject, primary_nlu=nlu, responder=responder)
