"""Adzuna jobs API: HTTP client (retry + disk cache + normalisation) and the LangChain tool.

Design notes
* Errors never propagate into the graph. The tool returns an "ERROR: ..." string to the model,
  so the fetch agent can adapt (simpler query, stop) and the run never crashes.
* The tool uses response_format="content_and_artifact": the model only sees a short summary,
  while the full normalised postings travel in ToolMessage.artifact straight into graph state.
  Postings never pass through the LLM, so it cannot alter or invent them.
* Every response is cached on disk (keyed by request params) to save the free-tier quota and
  make demos repeatable.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from langchain_core.tools import tool
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from scout import config
from scout.schemas import Posting


_rate_lock = threading.Lock()
_last_call = 0.0
_MIN_GAP_S = 0.4


class AdzunaError(Exception):
    """A non-retryable or exhausted Adzuna failure, with a message safe to show the model."""


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return False


class AdzunaClient:
    def __init__(
        self,
        app_id: str | None = None,
        app_key: str | None = None,
        cache_dir: Path | None = None,
        cache_ttl_hours: float | None = None,
        http: httpx.Client | None = None,
    ) -> None:
        self.app_id = app_id if app_id is not None else config.ADZUNA_APP_ID
        self.app_key = app_key if app_key is not None else config.ADZUNA_APP_KEY
        self.cache_dir = cache_dir or config.ADZUNA_CACHE_DIR
        self.cache_ttl_s = 3600 * (cache_ttl_hours if cache_ttl_hours is not None else config.ADZUNA_CACHE_TTL_HOURS)
        self.http = http or httpx.Client(timeout=config.ADZUNA_TIMEOUT_S)

    # ------------------------------------------------------------ cache
    def _cache_path(self, country: str, page: int, params: dict[str, Any]) -> Path:
        key = json.dumps({"c": country, "p": page, **params}, sort_keys=True)
        return Path(self.cache_dir) / f"{hashlib.sha1(key.encode()).hexdigest()}.json"

    def _cache_get(self, path: Path) -> dict | None:
        if not path.exists() or self.cache_ttl_s <= 0:
            return None
        if time.time() - path.stat().st_mtime > self.cache_ttl_s:
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def _cache_put(self, path: Path, data: dict) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data), encoding="utf-8")
        except OSError:
            pass  # cache is best-effort

    # ------------------------------------------------------------ http
    @retry(
        retry=retry_if_exception(_is_retryable),
        stop=stop_after_attempt(5),
        wait=wait_exponential_jitter(initial=2, max=15),
        reraise=True,
    )
    def _get(self, url: str, params: dict[str, Any]) -> dict:
        # The fetch agent's tool calls run in parallel; Adzuna answers bursts with 503s, so space calls out.
        global _last_call
        with _rate_lock:
            gap = _MIN_GAP_S - (time.monotonic() - _last_call)
            if gap > 0:
                time.sleep(gap)
            _last_call = time.monotonic()
        resp = self.http.get(url, params=params)
        if resp.status_code == 429:
            retry_after = resp.headers.get("Retry-After")
            if retry_after and retry_after.isdigit():
                time.sleep(min(int(retry_after), 10))
        resp.raise_for_status()
        return resp.json()

    def search(
        self,
        what: str,
        where: str,
        country: str,
        page: int = 1,
        max_days_old: int = 30,
        title_only: bool = False,
        exclude: str | None = None,
    ) -> dict:
        country = (country or "").lower().strip()
        if country not in config.SUPPORTED_COUNTRIES:
            raise AdzunaError(
                f"country '{country}' is not covered by Adzuna. Supported: {', '.join(sorted(config.SUPPORTED_COUNTRIES))}"
            )
        if not self.app_id or not self.app_key:
            raise AdzunaError("Adzuna credentials missing: set ADZUNA_APP_ID and ADZUNA_APP_KEY in .env")

        params: dict[str, Any] = {
            "results_per_page": config.ADZUNA_RESULTS_PER_PAGE,
            "max_days_old": max_days_old,
            # Default (relevance) ordering. sort_by=date would make page 1 the newest postings only and bias
            # every recency statistic ("94% posted in the last 7 days").
            "content-type": "application/json",
        }
        params["title_only" if title_only else "what"] = what
        if where:
            params["where"] = where
        if exclude:
            # Adzuna excludes any posting containing ANY of these words, so never exclude a word of the query itself
            # (excluding "data engineer" would otherwise remove every "data analyst").
            query_words = {w.lower() for w in what.split()}
            words = [w for w in exclude.replace(",", " ").split() if w.lower() not in query_words]
            if words:
                params["what_exclude"] = " ".join(dict.fromkeys(words))

        return self._fetch(country, page, params)

    def count(self, title: str, where: str, country: str, phrase: str | None = None, max_days_old: int = 30) -> int:
        """Market-wide number of postings whose TITLE matches `title` and whose FULL TEXT contains `phrase`.

        Adzuna searches the complete description server-side, while the API only returns 500-character
        snippets. A count query (1 result per page) therefore measures skill demand across the whole
        market instead of guessing from truncated text.
        """
        country = (country or "").lower().strip()
        if country not in config.SUPPORTED_COUNTRIES:
            raise AdzunaError(f"country '{country}' is not covered by Adzuna")
        if not self.app_id or not self.app_key:
            raise AdzunaError("Adzuna credentials missing")
        params: dict[str, Any] = {"results_per_page": 1, "max_days_old": max_days_old,
                                  "title_only": title, "content-type": "application/json"}
        if phrase:
            params["what_phrase"] = phrase
        if where:
            params["where"] = where
        return int(self._fetch(country, 1, params).get("count") or 0)

    def _fetch(self, country: str, page: int, params: dict[str, Any]) -> dict:
        cache_path = self._cache_path(country, page, params)
        cached = self._cache_get(cache_path)
        if cached is not None:
            return cached

        url = f"{config.ADZUNA_BASE_URL}/{country}/search/{page}"
        try:
            data = self._get(url, {**params, "app_id": self.app_id, "app_key": self.app_key})
        except httpx.HTTPStatusError as e:
            code = e.response.status_code
            hint = {401: "invalid Adzuna credentials", 403: "access denied or quota exhausted", 429: "rate limited"}.get(code, "")
            raise AdzunaError(f"Adzuna HTTP {code} {hint}".strip()) from e
        except (httpx.TimeoutException, httpx.TransportError) as e:
            raise AdzunaError(f"Adzuna unreachable after retries: {type(e).__name__}") from e
        except ValueError as e:
            raise AdzunaError("Adzuna returned invalid JSON") from e

        self._cache_put(cache_path, data)
        return data


def _to_float(v: Any) -> float | None:
    try:
        f = float(v)
        return f if f > 0 else None
    except (TypeError, ValueError):
        return None


def normalise(raw: dict, source_query: str = "") -> Posting:
    """Map one Adzuna result to our Posting model; tolerant of missing fields."""
    created = None
    if raw.get("created"):
        try:
            created = datetime.fromisoformat(str(raw["created"]).replace("Z", "+00:00"))
        except ValueError:
            created = None
    loc = raw.get("location") or {}
    return Posting(
        id=str(raw.get("id") or raw.get("adref") or hashlib.sha1(json.dumps(raw, sort_keys=True).encode()).hexdigest()[:12]),
        title=(raw.get("title") or "").strip(),
        company=((raw.get("company") or {}).get("display_name") or None),
        location=loc.get("display_name") or "",
        area=[str(a) for a in (loc.get("area") or [])],
        created=created,
        description=(raw.get("description") or "").strip(),
        url=(raw.get("redirect_url") or "").split("?")[0],  # drop utm params (they embed our Adzuna app id)
        salary_min=_to_float(raw.get("salary_min")),
        salary_max=_to_float(raw.get("salary_max")),
        salary_is_predicted=str(raw.get("salary_is_predicted", "0")) == "1",
        contract_time=raw.get("contract_time"),
        contract_type=raw.get("contract_type"),
        category=(raw.get("category") or {}).get("label"),
        source="adzuna",
        source_query=source_query,
    )


# Module-level client; tests swap it with set_client().
_client: AdzunaClient | None = None


def get_client() -> AdzunaClient:
    global _client
    if _client is None:
        _client = AdzunaClient()
    return _client


def set_client(client: Any) -> None:
    global _client
    _client = client


@tool(response_format="content_and_artifact")
def search_jobs(
    what: str,
    where: str,
    country: str,
    max_days_old: int = 30,
    page: int = 1,
    title_only: bool = False,
    exclude: str | None = None,
) -> tuple[str, list[dict]]:
    """Search live job postings on Adzuna.

    Args:
        what: ONE job title or keyword phrase, e.g. "data analyst".
        where: location string, e.g. "Bangalore", "Austin", "Texas". Use "" for the whole country.
        country: Adzuna 2-letter lowercase country code, e.g. "us", "in", "gb".
        max_days_old: only postings newer than this many days.
        page: result page (50 per page). Ask for page 2+ only if page 1 was full and relevant.
        title_only: match the phrase in the job title only (more precise, fewer results).
        exclude: comma-separated title phrases to drop, e.g. "civil engineer, mechanical engineer".
            Applied to job TITLES only (Adzuna's own exclude matches the whole description and
            would remove almost everything).

    Returns a short summary for you. The full postings are stored automatically; do not repeat them.
    """
    query = f"{what} | where={where or '(all)'} | {country} | {max_days_old}d | p{page}" + (" | title_only" if title_only else "")
    try:
        data = get_client().search(
            what=what, where=where, country=country, page=page,
            max_days_old=max_days_old, title_only=title_only,
        )
    except AdzunaError as e:
        return f"ERROR for [{query}]: {e}. Try a simpler or different query, or stop if this keeps failing.", []
    except Exception as e:  # last-resort guard: a tool must never crash the graph
        return f"ERROR for [{query}]: unexpected {type(e).__name__}. Stop or try a different query.", []

    results = data.get("results") or []
    postings = []
    for r in results:
        try:
            postings.append(normalise(r, source_query=query))
        except Exception:
            continue
    if exclude:
        role_words = {w.lower() for w in what.split()}
        phrases = [x.strip().lower() for x in exclude.split(",") if x.strip()]
        phrases = [ph for ph in phrases if not set(ph.split()) <= role_words]
        if phrases:
            postings = [p for p in postings if not any(ph in p.title.lower() for ph in phrases)]
    titles = list(dict.fromkeys(p.title for p in postings))[:10]
    total = int(data.get("count") or 0)
    summary = (
        f"[{query}] returned {len(postings)} postings on this page (total matching in market: {total}). "
        f"Sample titles: {titles}"
    )
    return summary, [p.model_dump(mode="json") | {"_market_count": total} for p in postings]
