"""Central configuration. Everything tunable lives here so thresholds are easy to explain and change."""

import os

from dotenv import load_dotenv

load_dotenv()

# --- LLM ---------------------------------------------------------------
PRIMARY_MODEL = os.getenv("PRIMARY_MODEL", "openai/gpt-oss-120b")
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "openai/gpt-oss-20b")

# --- Clarification loop ------------------------------------------------
MAX_CLARIFY_ROUNDS = 2  # after 2 rounds of questions we proceed with stated assumptions

# --- Search plan -------------------------------------------------------
DEFAULT_MAX_DAYS_OLD = 30  # only look at postings from the last 30 days by default
MAX_TITLE_VARIANTS = 3  # at most 3 job titles per search (also limits API calls)

# --- Enough postings? / broadening -------------------------------------
# ~30 data points is the common statistical rule of thumb for a usable sample:
# at 30 a percentage is accurate to about +-18 points, at 10 only about +-31.
# Same number as HIGH_CONFIDENCE_MIN below, so "enough postings" = enough for High confidence.
MIN_RELEVANT_POSTINGS = int(os.getenv("MIN_RELEVANT_POSTINGS", "30"))
MAX_BROADEN_RETRIES = 2  # spec: broaden at most twice, then continue with what we have
BROADENED_MAX_DAYS_OLD = 60  # retry 1: look further back in time (pay barely changes in a month)
MAX_PEER_CITIES = 3  # retry 2: search up to 3 cities of the same tier

# --- Analysis ------------------------------------------------------------
SKILLS_MODEL = FALLBACK_MODEL  # skill extraction is simple, so the smaller, faster model is enough

# small talk: the smaller model replies, with the last few messages of the chat as memory
CHAT_MODEL = FALLBACK_MODEL
CHAT_MEMORY_MESSAGES = 10   # user and agent messages together
MAX_CHAT_REPLY_CHARS = 700  # a longer small-talk reply is replaced by the fixed intro
SKILL_BATCH_SIZE = 10  # postings per LLM call; batches run in parallel (LangGraph Send API)
TOP_SKILLS = 10
TOP_COMPANIES = 5
FRESH_DAYS = 7  # "posted recently" = in the last 7 days
# confidence of each insight, from how many data points it was calculated from
HIGH_CONFIDENCE_MIN = 30
MEDIUM_CONFIDENCE_MIN = 10
# the brief may only call a skill a "must-have" if at least this % of postings ask for it
MUST_HAVE_SKILL_SHARE = 20

# --- Run logs ------------------------------------------------------------
# Every run writes a readable log (steps, prompts, LLM answers, searches) to logs/. Set to false to turn off.
SAVE_RUN_LOGS = os.getenv("SAVE_RUN_LOGS", "true").lower() == "true"
LOG_DIR = "logs"

# --- Jobs data ---------------------------------------------------------
# "sample" = read saved postings from tests/fixtures (free, for development)
# "adzuna" = real API calls (we only have a few, use for final testing)
JOBS_SOURCE = os.getenv("JOBS_SOURCE", "sample")
SAMPLE_FILE = "tests/fixtures/adzuna_in_data_analyst_bangalore.json"

ADZUNA_APP_ID = os.getenv("ADZUNA_APP_ID", "")
ADZUNA_APP_KEY = os.getenv("ADZUNA_APP_KEY", "")
ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
ADZUNA_RESULTS_PER_PAGE = 50  # maximum Adzuna allows per call
ADZUNA_TIMEOUT = 20  # seconds
ADZUNA_MAX_ATTEMPTS = 2  # retry once on timeout / rate limit / server error
CACHE_DIR = ".data/cache"  # saved API responses, so the same search within a day costs no second call
# Job postings change daily, so a saved search is only reused for 24 hours. 0 = never use the cache.
CACHE_TTL_HOURS = float(os.getenv("CACHE_TTL_HOURS", "24"))

# --- Markets -----------------------------------------------------------
# Countries our jobs data source (Adzuna) covers -> local currency.
# Used at intake: a location outside these markets cannot be searched, so we ask.
ADZUNA_COUNTRIES: dict[str, str] = {
    "gb": "GBP", "us": "USD", "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL",
    "ca": "CAD", "ch": "CHF", "de": "EUR", "es": "EUR", "fr": "EUR", "in": "INR",
    "it": "EUR", "mx": "MXN", "nl": "EUR", "nz": "NZD", "pl": "PLN", "sg": "SGD",
    "za": "ZAR",
}
