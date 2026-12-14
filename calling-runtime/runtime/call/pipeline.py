"""Builds a CallAgent with the configured NLU. Used by the harness and the live clients."""
from __future__ import annotations

from runtime.config import Config
from runtime.call.dialogue import CallAgent


def make_nlu(cfg: Config, provider: str | None = None):
    provider = provider or cfg.settings["nlu"]["provider"]
    if provider == "rules":
        return None
    if provider == "gemini":
        from runtime.nlu.llm import GeminiNLU
        return GeminiNLU(cfg)
    if provider == "openai" or provider.startswith("openai:"):
        from runtime.nlu.llm import OpenAINLU
        return OpenAINLU(cfg, model=provider.split(":", 1)[1] if ":" in provider else None)
    if provider == "groq" or provider.startswith("groq:"):
        from runtime.nlu.llm import GroqNLU
        # "groq:<model>": each Groq model has its own free daily quota, so several models = more calls
        return GroqNLU(cfg, model=provider.split(":", 1)[1] if ":" in provider else None)
    if provider == "chain":
        from runtime.nlu.llm import ChainNLU, LLMError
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
