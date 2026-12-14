"""Central configuration. Everything tunable lives here so thresholds are easy to explain and change."""

import os

from dotenv import load_dotenv

load_dotenv()

# --- LLM ---------------------------------------------------------------
PRIMARY_MODEL = os.getenv("PRIMARY_MODEL", "openai/gpt-oss-120b")
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "openai/gpt-oss-20b")
REASONING_EFFORT = os.getenv("REASONING_EFFORT", "low")  # low / medium / high, for the gpt-oss models
MAX_ANSWER_TOKENS = 2000  # cap on each LLM answer; our answers are short, and Groq counts the cap
                          # towards its per-minute limit, so a smaller cap means fewer refusals
SKILL_TEXT_CHARS = 500    # description characters sent per posting to the skill step
SALARY_OUTLIER_FACTOR = 10  # a salary under 1/10 or over 10x the median is treated as a typo, not real pay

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
TITLE_SHARE = 20  # % of postings that must use a title before the brief suggests it

# hiring outlook, decided by Python so the same data always gets the same label.
# Based on demand only: the job data has no numbers on how many candidates there are.
HARD_TO_FILL_MIN_JOBS = 300        # at least this many open jobs ...
HARD_TO_FILL_MIN_RECENT = 40       # ... and at least this % posted in the last 7 days
COMPETITIVE_MIN_COMPANIES = 10     # or this many different companies hiring
COMPETITIVE_MIN_RECENT = 25        # or this % posted in the last 7 days

# --- Run logs ------------------------------------------------------------
# Every run writes a readable log (steps, prompts, LLM answers, searches) to logs/. Set to false to turn off.
SAVE_RUN_LOGS = os.getenv("SAVE_RUN_LOGS", "true").lower() == "true"
LOG_DIR = "logs"

# --- Jobs data ---------------------------------------------------------
# "sample" = read saved postings from tests/fixtures (free, for development)
# "adzuna" = real API calls (we only have a few, use for final testing)
JOBS_SOURCE = os.getenv("JOBS_SOURCE", "sample")
SAMPLE_FILE = "tests/fixtures/adzuna_in_data_analyst_bangalore.json"
# the sample file is one saved search, so it only answers searches for that place
SAMPLE_COUNTRY = "in"
SAMPLE_CITY_NAMES = ("bangalore", "bengaluru")

ADZUNA_APP_ID = os.getenv("ADZUNA_APP_ID", "")
ADZUNA_APP_KEY = os.getenv("ADZUNA_APP_KEY", "")
ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
ADZUNA_RESULTS_PER_PAGE = 50  # maximum Adzuna allows per call
ADZUNA_TIMEOUT = 20  # seconds
ADZUNA_MAX_ATTEMPTS = 2  # retry once on timeout / rate limit / server error
CACHE_DIR = ".data/cache"  # saved API responses, so the same search within a day costs no second call
SKILL_CACHE_DIR = ".data/skills"  # skills the LLM found in each posting, so a posting is only read once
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

# names we show to users instead of codes
COUNTRY_NAMES: dict[str, str] = {
    "gb": "United Kingdom", "us": "United States", "at": "Austria", "au": "Australia", "be": "Belgium",
    "br": "Brazil", "ca": "Canada", "ch": "Switzerland", "de": "Germany", "es": "Spain", "fr": "France",
    "in": "India", "it": "Italy", "mx": "Mexico", "nl": "Netherlands", "nz": "New Zealand", "pl": "Poland",
    "sg": "Singapore", "za": "South Africa",
}
MAX_SIDE_QUESTIONS = 3  # questions the user may ask us while we wait for answers, without using up a round
