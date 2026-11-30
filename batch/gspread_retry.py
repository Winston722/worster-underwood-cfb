"""
batch/gspread_retry.py — bounded retries for transient Google Sheets API errors

gspread raises on the first failed request. The Sheets API occasionally
returns a 500 "Internal error encountered" (or a 502/503, or a rate-limit
429) that succeeds moments later, and one of those was enough to fail the
whole daily job.

RetryingHTTPClient retries only errors that are plausibly transient, a
bounded number of times with exponential backoff, and re-raises the original
exception once it gives up. Everything else — 400 bad request, 403 permission
denied, 404 not found — is raised immediately, because retrying a genuine
client error only delays the failure.

gspread ships its own BackOffHTTPClient, but it is documented as not
production ready: its retry counter is class-wide and is never reset after a
request finally fails, it can sleep for minutes, and it keys off
APIError.code, which is -1 whenever the error body isn't JSON (e.g. an HTML
502 page from Google's front end) — so it would not retry those.

Every request the batch job makes to Sheets is safe to repeat: reading
metadata, clearing a tab, and overwriting a range all produce the same end
state however many times they run. add_worksheet is the one exception — if a
retried create already succeeded server-side, the retry fails loudly with
"already exists" rather than doing anything wrong.

Usage:
    gspread.authorize(creds, http_client=RetryingHTTPClient)
"""
from __future__ import annotations

import time
from http import HTTPStatus
from typing import Any, Callable

import requests
from gspread.exceptions import APIError
from gspread.http_client import HTTPClient

# HTTP statuses worth retrying: timeouts, rate limits and server-side errors.
RETRYABLE_STATUSES = frozenset(
    {
        HTTPStatus.REQUEST_TIMEOUT,  # 408
        HTTPStatus.TOO_MANY_REQUESTS,  # 429
        HTTPStatus.INTERNAL_SERVER_ERROR,  # 500
        HTTPStatus.BAD_GATEWAY,  # 502
        HTTPStatus.SERVICE_UNAVAILABLE,  # 503
        HTTPStatus.GATEWAY_TIMEOUT,  # 504
    }
)

# Google reports some quota errors as 403 rather than 429. These reasons mean
# "slow down", not "you lack permission".
_RATE_LIMIT_REASONS = frozenset(
    {"rateLimitExceeded", "userRateLimitExceeded", "quotaExceeded"}
)


def _status_code(err: APIError) -> int:
    """The real HTTP status. APIError.code is -1 when the body isn't JSON."""
    response = getattr(err, "response", None)
    status = getattr(response, "status_code", None)
    return status if isinstance(status, int) else err.code


def is_transient(err: BaseException) -> bool:
    """True if a failed request is worth retrying."""
    if isinstance(err, (requests.ConnectionError, requests.Timeout)):
        return True
    if not isinstance(err, APIError):
        return False

    status = _status_code(err)
    if status in RETRYABLE_STATUSES:
        return True

    if status == HTTPStatus.FORBIDDEN:
        error = err.error if isinstance(err.error, dict) else {}
        if error.get("status") == "RESOURCE_EXHAUSTED":
            return True
        details = error.get("errors") or []
        return any(
            isinstance(d, dict) and d.get("reason") in _RATE_LIMIT_REASONS
            for d in details
        )

    return False


class RetryingHTTPClient(HTTPClient):
    """gspread HTTP client that retries transient failures with backoff.

    gspread.authorize() takes a client *class*, so the policy is configured
    with class attributes. With the defaults a request is tried up to 5 times,
    waiting 2, 4, 8 and 16 seconds between attempts (30s at most).
    """

    max_attempts: int = 5
    base_delay: float = 2.0
    max_delay: float = 30.0
    # (connect, read) seconds. gspread's default is no timeout at all, so a
    # hung connection would otherwise stall the job until Actions kills it.
    request_timeout: tuple[float, float] = (10.0, 120.0)
    # Indirection so tests can run without actually sleeping.
    sleep: Callable[[float], None] = staticmethod(time.sleep)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.timeout = self.request_timeout

    def _delay(self, attempt: int) -> float:
        return min(self.base_delay * 2 ** (attempt - 1), self.max_delay)

    def request(self, *args: Any, **kwargs: Any) -> requests.Response:
        for attempt in range(1, self.max_attempts + 1):
            try:
                return super().request(*args, **kwargs)
            except (APIError, requests.ConnectionError, requests.Timeout) as err:
                if attempt == self.max_attempts or not is_transient(err):
                    raise
                delay = self._delay(attempt)
                print(
                    f"  Sheets API transient error ({_describe(err)}); "
                    f"retry {attempt}/{self.max_attempts - 1} in {delay:g}s"
                )
                self.sleep(delay)
        raise AssertionError("unreachable")  # loop always returns or raises


def _describe(err: BaseException) -> str:
    if isinstance(err, APIError):
        return f"HTTP {_status_code(err)}"
    return type(err).__name__
