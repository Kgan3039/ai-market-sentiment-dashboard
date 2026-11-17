"""B1 representative SQLite API benchmark tooling."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from tools import phase0_api_benchmark as benchmark  # noqa: E402

NOW = "2026-10-30T20:00:00+00:00"


def ticker_list_payload(tickers=None, *, theme_count=0):
    ticker_items = list(benchmark.TICKER_UNIVERSE.items())
    if tickers is not None:
        ticker_items = [item for item in ticker_items if item[0] in tickers]
    return {
        "data_as_of": NOW,
        "tickers": [
            {
                "ticker": ticker,
                "company_name": company_name,
                "data_as_of": NOW,
                "theme_count": theme_count,
                "is_stale": False,
            }
            for ticker, company_name in ticker_items
        ],
    }


def themes_payload(ticker, *, themes=None):
    return {
        "ticker": ticker,
        "date": "2026-10-30",
        "data_as_of": NOW,
        "themes": themes or [],
        "other_coverage": {"outlet_count": 0, "story_count": 0, "stories": []},
    }


def status_payload():
    return {
        "data_as_of": NOW,
        "is_stale": False,
        "last_runs": [
            {
                "stage": "themes",
                "status": "success",
                "started_at": NOW,
                "completed_at": NOW,
                "duration_ms": 10,
                "error_count": 0,
            }
        ],
    }


def json_response(payload):
    return httpx.Response(200, json=payload)


def valid_remote_get(path):
    if path == "/api/v1/tickers":
        return json_response(ticker_list_payload())
    if path == "/api/v1/meta/status":
        return json_response(status_payload())
    ticker = path.split("/")[4]
    return json_response(themes_payload(ticker))


def test_representative_database_and_all_endpoint_groups(tmp_path):
    database = tmp_path / "benchmark.sqlite3"
    seed = benchmark.build_representative_database(
        database,
        days=2,
        themes=2,
        stories_per_theme=2,
        other_stories=1,
    )

    report = benchmark.benchmark_local(
        database,
        pipeline_version=benchmark.DEFAULT_VERSION,
        requests=5,
        warmup=1,
        max_p95_ms=300,
    )

    assert seed["tickers"] == 5
    assert report["passed"] is True
    assert set(report["endpoints"]) == {"tickers", "themes", "status"}
    assert report["total_measured_requests"] == 15
    assert report["dataset"]["sqlite"]
    assert report["dataset"]["rows"]["stories"] == 50
    assert report["dataset"]["rows"]["themes"] == 20
    assert report["dataset"]["rows"]["summary_artifacts"] == 10
    assert report["contract_validation"] == {
        "passed": True,
        "requests": 7,
        "tickers": 5,
        "theme_payloads": 5,
        "status_stages": 3,
    }
    assert all(result["requests"] == 5 for result in report["endpoints"].values())


def test_representative_builder_refuses_to_replace_a_database(tmp_path):
    database = tmp_path / "existing.sqlite3"
    database.write_bytes(b"already here")

    with pytest.raises(FileExistsError, match="refusing to replace"):
        benchmark.build_representative_database(database, days=1)


def test_cli_prints_machine_readable_evidence(tmp_path, capsys, monkeypatch):
    database = tmp_path / "cli.sqlite3"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "phase0_api_benchmark.py",
            "--database",
            str(database),
            "--seed-representative",
            "--days",
            "1",
            "--themes",
            "1",
            "--stories-per-theme",
            "1",
            "--other-stories",
            "1",
            "--requests",
            "2",
            "--warmup",
            "0",
        ],
    )

    assert benchmark.main(sys.argv[1:]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert payload["seed"]["trading_days"] == 1
    assert payload["environment"]["mode"].startswith("in-process FastAPI")
    assert payload["command"].startswith("python")
    assert str(database) not in payload["command"]
    assert "<sqlite-database>" in payload["command"]


def test_measurement_rejects_html_returned_with_http_200():
    def html_response(_path):
        return httpx.Response(
            200,
            text="<html>private login</html>",
            headers={"content-type": "text/html"},
        )

    with pytest.raises(RuntimeError, match="without JSON content"):
        benchmark._measure(
            html_response,
            ["/api/v1/tickers"],
            requests=2,
            warmup=0,
        )


def test_measurement_rejects_malformed_json_returned_with_http_200():
    def malformed_response(_path):
        return httpx.Response(
            200,
            content=b"{not-json",
            headers={"content-type": "application/json"},
        )

    with pytest.raises(RuntimeError, match="malformed JSON"):
        benchmark._measure(
            malformed_response,
            ["/api/v1/tickers"],
            requests=2,
            warmup=0,
        )


@pytest.mark.parametrize("tickers", [[], ["TSLA", "NVDA", "AMD", "AAPL"]])
def test_ticker_contract_rejects_empty_or_partial_universe(tickers):
    with pytest.raises(RuntimeError, match="exact Phase 0 ticker universe"):
        benchmark._validate_contract_payload(
            "/api/v1/tickers",
            ticker_list_payload(tickers),
        )


def test_contract_preflight_rejects_theme_count_disagreement():
    def mismatched_get(path):
        if path == "/api/v1/tickers":
            return json_response(ticker_list_payload(theme_count=1))
        return valid_remote_get(path)

    with pytest.raises(RuntimeError, match="theme_count is 1"):
        benchmark._validate_endpoint_set(mismatched_get)


def test_remote_report_and_command_redact_private_connection_data(monkeypatch, capsys):
    private_url = "https://pilot.secret.example/internal"
    username = "private-reviewer"
    password = "do-not-record-this"
    monkeypatch.setattr(
        benchmark,
        "_run_measurements",
        lambda *args, **kwargs: (
            {},
            True,
            {"passed": True, "requests": 7},
        ),
    )
    report = benchmark.benchmark_remote(
        private_url,
        requests=2,
        warmup=0,
        max_p95_ms=300,
        basic_auth_user=username,
        basic_auth_password=password,
    )
    serialized_report = json.dumps(report)
    assert private_url not in serialized_report
    assert username not in serialized_report
    assert password not in serialized_report
    assert report["target"] == {
        "kind": "remote_http",
        "base_url_redacted": True,
        "basic_auth": True,
    }

    monkeypatch.setattr(
        benchmark,
        "benchmark_remote",
        lambda *args, **kwargs: {"passed": True},
    )
    monkeypatch.setenv("PHASE0_BENCHMARK_PASSWORD", password)
    argv = [
        "--base-url",
        private_url,
        "--requests",
        "2",
        "--warmup",
        "0",
        "--basic-auth-user",
        username,
    ]
    assert benchmark.main(argv) == 0
    cli_report = capsys.readouterr().out
    assert private_url not in cli_report
    assert username not in cli_report
    assert password not in cli_report
    assert "<private-url>" in cli_report
    assert "<redacted-user>" in cli_report
