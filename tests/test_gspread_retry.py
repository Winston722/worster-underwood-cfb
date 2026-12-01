import json

import gspread
import pytest
import requests
from gspread.exceptions import APIError

from batch.gspread_retry import RetryingHTTPClient, is_transient

URL = "https://sheets.googleapis.com/v4/spreadsheets/abc"


def _response(status: int, body: str | dict = "") -> requests.Response:
    r = requests.Response()
    r.status_code = status
    r._content = (json.dumps(body) if isinstance(body, dict) else body).encode()
    r.url = URL
    return r


def _api_error(http_status: int, message: str = "x", **extra) -> requests.Response:
    # **extra holds Google error fields such as status="INTERNAL" or errors=[...]
    return _response(
        http_status,
        {"error": {"code": http_status, "message": message, **extra}},
    )


class FakeSession:
    """Stands in for google-auth's AuthorizedSession. Each request consumes the
    next scripted outcome: a Response is returned, an exception is raised."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def request(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


@pytest.fixture
def sleeps(monkeypatch):
    recorded = []
    monkeypatch.setattr(RetryingHTTPClient, "sleep", staticmethod(recorded.append))
    return recorded


def _client(*outcomes) -> tuple[RetryingHTTPClient, FakeSession]:
    session = FakeSession(*outcomes)
    return RetryingHTTPClient(auth=None, session=session), session


def test_retries_500_then_succeeds(sleeps):
    # The failure that took down the Nov 29 run.
    client, session = _client(
        _api_error(500, "Internal error encountered.", status="INTERNAL"),
        _response(200, {"ok": True}),
    )
    assert client.request("get", URL).json() == {"ok": True}
    assert len(session.calls) == 2
    assert sleeps == [2.0]


def test_retries_non_json_502(sleeps):
    # Google's front end can return an HTML error page, for which gspread's
    # APIError.code is -1. The real HTTP status must still drive the decision.
    client, session = _client(
        _response(502, "<html>Bad Gateway</html>"),
        _response(200, {}),
    )
    client.request("get", URL)
    assert len(session.calls) == 2


@pytest.mark.parametrize("status", [408, 429, 500, 502, 503, 504])
def test_retryable_statuses(status, sleeps):
    client, session = _client(_api_error(status), _response(200, {}))
    client.request("get", URL)
    assert len(session.calls) == 2


@pytest.mark.parametrize("status", [400, 401, 404])
def test_client_errors_are_not_retried(status, sleeps):
    client, session = _client(_api_error(status), _response(200, {}))
    with pytest.raises(APIError):
        client.request("get", URL)
    assert len(session.calls) == 1
    assert sleeps == []


def test_permission_denied_is_not_retried(sleeps):
    client, session = _client(
        _api_error(403, "The caller does not have permission",
                   status="PERMISSION_DENIED"),
        _response(200, {}),
    )
    with pytest.raises(APIError):
        client.request("get", URL)
    assert len(session.calls) == 1


@pytest.mark.parametrize(
    "extra",
    [
        {"errors": [{"reason": "rateLimitExceeded", "domain": "usageLimits"}]},
        {"errors": [{"reason": "userRateLimitExceeded"}]},
        {"status": "RESOURCE_EXHAUSTED"},
    ],
)
def test_rate_limit_403_is_retried(extra, sleeps):
    client, session = _client(_api_error(403, **extra), _response(200, {}))
    client.request("get", URL)
    assert len(session.calls) == 2


@pytest.mark.parametrize(
    "exc", [requests.ConnectionError("reset"), requests.Timeout("slow")]
)
def test_network_errors_are_retried(exc, sleeps):
    client, session = _client(exc, _response(200, {}))
    client.request("get", URL)
    assert len(session.calls) == 2


def test_gives_up_after_max_attempts_with_bounded_backoff(sleeps):
    client, session = _client(*[_api_error(503) for _ in range(5)])
    with pytest.raises(APIError) as excinfo:
        client.request("get", URL)
    assert excinfo.value.response.status_code == 503
    assert len(session.calls) == RetryingHTTPClient.max_attempts == 5
    assert sleeps == [2.0, 4.0, 8.0, 16.0]


def test_backoff_is_capped(monkeypatch, sleeps):
    monkeypatch.setattr(RetryingHTTPClient, "max_attempts", 8)
    client, _ = _client(*[_api_error(500) for _ in range(8)])
    with pytest.raises(APIError):
        client.request("get", URL)
    assert max(sleeps) == RetryingHTTPClient.max_delay


def test_no_state_leaks_between_requests(sleeps):
    # gspread's BackOffHTTPClient keeps its backoff counter after a request
    # finally fails, so later requests start with long waits. Ours must not.
    client, session = _client(
        *[_api_error(500) for _ in range(5)],
        _api_error(500),
        _response(200, {}),
    )
    with pytest.raises(APIError):
        client.request("get", URL)
    sleeps.clear()
    client.request("get", URL)
    assert sleeps == [2.0]


def test_sets_a_request_timeout(sleeps):
    client, session = _client(_response(200, {}))
    client.request("get", URL)
    assert session.calls[0]["timeout"] == RetryingHTTPClient.request_timeout


def test_is_transient_rejects_unrelated_exceptions():
    assert not is_transient(ValueError("nope"))


def test_works_through_real_gspread_client(sleeps):
    # End to end through gspread itself: open_by_key fetches metadata, the
    # first attempt hits a 500, the retry succeeds and a Spreadsheet comes back.
    metadata = {
        "spreadsheetId": "abc",
        "properties": {"title": "WU"},
        "sheets": [{"properties": {"title": "WU Shuttle", "sheetId": 0}}],
    }
    session = FakeSession(_api_error(500), _response(200, metadata))
    client = gspread.Client(auth=None, session=session,
                            http_client=RetryingHTTPClient)
    sheet = client.open_by_key("abc")
    assert sheet.title == "WU"
    assert len(session.calls) == 2
