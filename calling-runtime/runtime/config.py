"""Loads config/ (customer record, settings, lender policy) and calling-runtime/prompts/ (LLM prompts, every fixed
agent line). Nothing else reads these files."""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

RUNTIME_DIR = Path(__file__).resolve().parent.parent          # calling-runtime/
ROOT = RUNTIME_DIR.parent                                      # repo root
CONFIG_DIR = ROOT / "config"
PROMPTS_DIR = RUNTIME_DIR / "prompts"


@dataclass(frozen=True)
class Customer:
    borrower_name: str
    borrower_first_name: str
    loan_account_last4: str
    year_of_birth: int
    emi_amount_inr: int
    emi_due_date: dt.date
    lender: str
    agent_name: str
    call_date: dt.date
    timezone_offset: str

    @property
    def tz(self) -> dt.timezone:
        sign = 1 if self.timezone_offset[0] == "+" else -1
        hh, mm = self.timezone_offset[1:].split(":")
        return dt.timezone(sign * dt.timedelta(hours=int(hh), minutes=int(mm)))


@dataclass(frozen=True)
class Config:
    customer: Customer
    settings: dict
    replies: dict
    nlu_system_prompt: str
    responder_prompt: str = ""
    policy: dict | None = None        # config/policy.yaml: dispositions, extra fields, plain-text rules


def _read_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=1)
def load_config(config_dir: str | None = None) -> Config:
    d = Path(config_dir) if config_dir else CONFIG_DIR
    raw = _read_yaml(d / "customer.yaml")
    raw["loan_account_last4"] = str(raw["loan_account_last4"])
    customer = Customer(**raw)
    return Config(
        customer=customer,
        settings=_read_yaml(d / "settings.yaml"),
        replies=_read_yaml(PROMPTS_DIR / "replies.yaml"),
        nlu_system_prompt=(PROMPTS_DIR / "nlu_system.md").read_text(encoding="utf-8"),
        responder_prompt=(PROMPTS_DIR / "responder_system.md").read_text(encoding="utf-8"),
        policy=_read_yaml(d / "policy.yaml") if (d / "policy.yaml").exists() else None,
    )
