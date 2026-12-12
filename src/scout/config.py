"""Configuration: environment loading and the tunable constants of the agent.

Every threshold the agent uses lives here so it can be explained (and changed) in one place.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------- models
# Provider: "anthropic", "openai" or "google". Empty = auto-detect from whichever API key is set.
def _detect_provider() -> str:
    explicit = os.getenv("LLM_PROVIDER", "").strip().lower()
    if explicit:
        return explicit
    for prov, key in (("anthropic", "ANTHROPIC_API_KEY"), ("openai", "OPENAI_API_KEY"), ("google", "GOOGLE_API_KEY")):
        if os.getenv(key):
            return prov
    return "anthropic"


LLM_PROVIDER = _detect_provider()
LLM_KEY_SET = any(os.getenv(k) for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY"))
# Per provider: (primary model for judgement, cheaper model for bulk extraction)
DEFAULT_MODELS = {
    "anthropic": ("claude-sonnet-5-5", "claude-haiku-5-5"),
    "openai": ("gpt-5.4-mini", "gpt-5.4-nano"),
    "google": ("gemini-3.5-flash", "gemini-3.5-flash-lite"),
}
PRIMARY_MODEL = os.getenv("PRIMARY_MODEL", "") or DEFAULT_MODELS.get(LLM_PROVIDER, DEFAULT_MODELS["anthropic"])[0]
EXTRACTION_MODEL = os.getenv("EXTRACTION_MODEL", "") or DEFAULT_MODELS.get(LLM_PROVIDER, DEFAULT_MODELS["anthropic"])[1]
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "") or None
ANTHROPIC_BASE_URL = os.getenv("SCOUT_ANTHROPIC_BASE_URL", "") or "https://api.anthropic.com"

# ---------------------------------------------------------------- Adzuna
ADZUNA_APP_ID = os.getenv("ADZUNA_APP_ID", "")
ADZUNA_APP_KEY = os.getenv("ADZUNA_APP_KEY", "")
ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
ADZUNA_CACHE_DIR = Path(os.getenv("ADZUNA_CACHE_DIR", ".cache/adzuna"))
ADZUNA_CACHE_TTL_HOURS = float(os.getenv("ADZUNA_CACHE_TTL_HOURS", "24"))
ADZUNA_RESULTS_PER_PAGE = 50
ADZUNA_TIMEOUT_S = 15.0

# Adzuna country code -> local currency. Adzuna only covers these markets.
COUNTRY_CURRENCY: dict[str, str] = {
    "gb": "GBP", "us": "USD", "in": "INR", "au": "AUD", "ca": "CAD", "de": "EUR",
    "fr": "EUR", "nl": "EUR", "it": "EUR", "es": "EUR", "pl": "PLN", "at": "EUR",
    "be": "EUR", "br": "BRL", "ch": "CHF", "mx": "MXN", "nz": "NZD", "sg": "SGD",
    "za": "ZAR",
}
SUPPORTED_COUNTRIES = set(COUNTRY_CURRENCY)

# ---------------------------------------------------------------- routing limits
MAX_CLARIFY_ROUNDS = 2          # pauses for clarification before we proceed on assumptions
MAX_BROADEN_RETRIES = 2         # "broaden and fetch again, at most twice"
MAX_TOOL_CALLS_PER_FETCH = 8    # cap on tool calls per fetch round (stops runaway loops)
MIN_RELEVANT_POSTINGS = 30      # "enough postings?" threshold
MAX_BRIEF_ATTEMPTS = 2          # write_brief retries after validation errors

# ---------------------------------------------------------------- analysis
BATCH_SIZE = 40                 # postings per LLM extraction call (parallel via Send)
MAX_ANALYSED_POSTINGS = 400     # cost cap; anything above is noted in run notes
MIN_SALARIES_FOR_BAND = 5       # below this we don't recommend a salary band

# Confidence thresholds (see analysis/confidence.py for the reasoning)
HIGH_MIN_EVIDENCE = 30
MEDIUM_MIN_EVIDENCE = 10

AUTO_APPROVE_PLAN_DEFAULT = True
