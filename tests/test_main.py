"""batch.main.run: every destination is attempted even when another fails."""
import pandas as pd
import pytest

from batch import main

DFS = tuple(pd.DataFrame({"a": [1]}) for _ in range(4))


@pytest.fixture
def pipeline(monkeypatch):
    """Stub out data fetching and modelling; record writes in call order."""
    calls = []
    monkeypatch.setattr(main, "load_dotenv", lambda: None)
    monkeypatch.setattr(main, "get_college_football_games",
                        lambda year, force_refresh: (pd.DataFrame(), pd.DataFrame()))
    monkeypatch.setattr(main, "build_all_outputs", lambda df, ly: DFS)
    monkeypatch.setattr(main, "write_to_database",
                        lambda *a, **k: calls.append("database"))
    monkeypatch.setattr(main, "write_to_sheets",
                        lambda *a, **k: calls.append("sheets"))
    monkeypatch.setenv("DATABASE_URL", "postgres://example")
    return calls


def _fail(name, calls):
    def writer(*a, **k):
        calls.append(name)
        raise RuntimeError(f"{name} is down")
    return writer


def test_writes_database_before_sheets(pipeline):
    main.run(year=2026)
    assert pipeline == ["database", "sheets"]


def test_sheets_failure_still_writes_database(pipeline, monkeypatch):
    # The Nov 19 and Nov 29 failures: Sheets erred, and the site never updated.
    monkeypatch.setattr(main, "write_to_sheets", _fail("sheets", pipeline))
    with pytest.raises(main.PublishError) as excinfo:
        main.run(year=2026)
    assert pipeline == ["database", "sheets"]
    assert excinfo.value.failed == ["Google Sheets"]


def test_database_failure_still_writes_sheets(pipeline, monkeypatch):
    monkeypatch.setattr(main, "write_to_database", _fail("database", pipeline))
    with pytest.raises(main.PublishError) as excinfo:
        main.run(year=2026)
    assert pipeline == ["database", "sheets"]
    assert excinfo.value.failed == ["database"]


def test_both_failures_are_reported(pipeline, monkeypatch):
    monkeypatch.setattr(main, "write_to_database", _fail("database", pipeline))
    monkeypatch.setattr(main, "write_to_sheets", _fail("sheets", pipeline))
    with pytest.raises(main.PublishError) as excinfo:
        main.run(year=2026)
    assert excinfo.value.failed == ["database", "Google Sheets"]


def test_failure_traceback_is_printed(pipeline, monkeypatch, capsys):
    monkeypatch.setattr(main, "write_to_sheets", _fail("sheets", pipeline))
    with pytest.raises(main.PublishError):
        main.run(year=2026)
    assert "RuntimeError: sheets is down" in capsys.readouterr().err


def test_without_database_url_only_sheets_is_written(pipeline, monkeypatch):
    monkeypatch.delenv("DATABASE_URL")
    main.run(year=2026)
    assert pipeline == ["sheets"]
