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
    raise ValueError(f"unknown NLU provider: {provider}")


def new_call(cfg: Config, call_id: str, inject: dict | None = None, nlu=None) -> CallAgent:
    return CallAgent(cfg, call_id=call_id, inject=inject, primary_nlu=nlu)
