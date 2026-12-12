"""Central configuration. Everything tunable lives here so thresholds are easy to explain and change."""

import os

from dotenv import load_dotenv

load_dotenv()

# --- LLM ---------------------------------------------------------------
PRIMARY_MODEL = os.getenv("PRIMARY_MODEL", "openai/gpt-oss-120b")
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "openai/gpt-oss-20b")

# --- Clarification loop ------------------------------------------------
MAX_CLARIFY_ROUNDS = 2  # after 2 rounds of questions we proceed with stated assumptions

# --- Markets -----------------------------------------------------------
# Countries our jobs data source (Adzuna) covers -> local currency.
# Used at intake: a location outside these markets cannot be searched, so we ask.
ADZUNA_COUNTRIES: dict[str, str] = {
    "gb": "GBP", "us": "USD", "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL",
    "ca": "CAD", "ch": "CHF", "de": "EUR", "es": "EUR", "fr": "EUR", "in": "INR",
    "it": "EUR", "mx": "MXN", "nl": "EUR", "nz": "NZD", "pl": "PLN", "sg": "SGD",
    "za": "ZAR",
}
