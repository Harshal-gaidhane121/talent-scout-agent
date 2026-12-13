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
# Below 25 postings, medians and skill percentages are too easy to swing by a few postings.
MIN_RELEVANT_POSTINGS = int(os.getenv("MIN_RELEVANT_POSTINGS", "25"))
MAX_BROADEN_RETRIES = 2  # spec: broaden at most twice, then continue with what we have
BROADENED_MAX_DAYS_OLD = 60  # retry 1: look further back in time (pay barely changes in a month)
MAX_PEER_CITIES = 3  # retry 2: search up to 3 cities of the same tier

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
CACHE_DIR = ".data/cache"  # saved API responses, so the same search never costs a second call

# --- Markets -----------------------------------------------------------
# Countries our jobs data source (Adzuna) covers -> local currency.
# Used at intake: a location outside these markets cannot be searched, so we ask.
ADZUNA_COUNTRIES: dict[str, str] = {
    "gb": "GBP", "us": "USD", "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL",
    "ca": "CAD", "ch": "CHF", "de": "EUR", "es": "EUR", "fr": "EUR", "in": "INR",
    "it": "EUR", "mx": "MXN", "nl": "EUR", "nz": "NZD", "pl": "PLN", "sg": "SGD",
    "za": "ZAR",
}
