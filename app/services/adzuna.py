"""Talks to the Adzuna jobs API: one search call, with retry and a local cache."""

import hashlib
import json
import time
from pathlib import Path

import httpx

from app import config


class AdzunaError(Exception):
    pass


def cache_file_for(country, params):
    # same search (country + params) -> same file name
    key = json.dumps({"country": country, **params}, sort_keys=True)
    name = hashlib.md5(key.encode()).hexdigest() + ".json"
    return Path(config.CACHE_DIR) / name


def call_adzuna(country, params):
    """Call the Adzuna search API once (plus one retry if it's a temporary problem).

    Responses are saved to a cache file, so repeating the same search costs no API call.
    """
    if not config.ADZUNA_APP_ID or not config.ADZUNA_APP_KEY:
        raise AdzunaError("ADZUNA_APP_ID / ADZUNA_APP_KEY missing in .env")

    cache_file = cache_file_for(country, params)
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    url = f"{config.ADZUNA_BASE_URL}/{country}/search/1"
    full_params = {
        **params,
        "app_id": config.ADZUNA_APP_ID,
        "app_key": config.ADZUNA_APP_KEY,
        "content-type": "application/json",
    }

    last_error = ""
    for attempt in range(1, config.ADZUNA_MAX_ATTEMPTS + 1):
        try:
            response = httpx.get(url, params=full_params, timeout=config.ADZUNA_TIMEOUT)
        except (httpx.TimeoutException, httpx.ConnectError) as e:
            last_error = type(e).__name__
            time.sleep(2 * attempt)
            continue

        if response.status_code == 200:
            data = response.json()
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(data), encoding="utf-8")
            return data

        if response.status_code in (429, 500, 502, 503, 504):
            # rate limit or server problem: wait a bit and try again
            last_error = f"HTTP {response.status_code}"
            time.sleep(2 * attempt)
            continue

        # anything else (e.g. 401 wrong key) won't fix itself, so don't retry
        raise AdzunaError(f"HTTP {response.status_code}: {response.text[:200]}")

    raise AdzunaError(f"failed after {config.ADZUNA_MAX_ATTEMPTS} attempts ({last_error})")


def load_sample():
    with open(config.SAMPLE_FILE, encoding="utf-8") as f:
        return json.load(f)
