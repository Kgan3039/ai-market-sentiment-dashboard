"""B1 representative SQLite API benchmark tooling."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from tools import phase0_api_benchmark as benchmark  # noqa: E402
from app.phase0.repository import FixtureNarrativeRepository  # noqa: E402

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
                "stage": stage,
                "status": "success",
                "started_at": NOW,
                "completed_at": NOW,
                "duration_ms": 10,
                "error_count": 0,
            }
            for stage in ("fetch_yahoo", "stories", "themes", "summaries")
        ],
    }


def json_response(payload):
    return httpx.Response(200, json=payload)


def valid_remote_get(path):
    if path == "/api/v1/tickers":
        payload = ticker_list_payload()
        payload["tickers"][0]["theme_count"] = 1
        return json_response(payload)
    if path == "/api/v1/meta/status":
        return json_response(status_payload())
    ticker = path.split("/")[4]
    story = {
        "id": "story:1",
        "headline": "Example coverage",
        "outlet": "Example",
        "url": "https://publisher.example/story",
        "published_at": NOW,
    }
    theme = {
        "id": "theme:1",
        "label": "Example theme",
        "rank": 1,
        "stories": [story],
        "citations": [story],
        "story_count": 1,
        "outlet_count": 1,
        "degraded": False,
        "sentences": [
            {"text": text, "citation_ids": ["story:1"]}
            for text in ("First sentence.", "Second sentence.")
        ],
    }
    return json_response(
        themes_payload(ticker, themes=[theme] if ticker == "TSLA" else [])
    )


@pytest.fixture
def host_preflight(tmp_path):
    return tmp_path / "private-preflight.json"


def write_host_preflight(path, get=valid_remote_get, *, source="sqlite"):
    status = get("/api/v1/meta/status").json()
    tickers = {}
    for ticker in benchmark.TICKER_UNIVERSE:
        payload = get(f"/api/v1/tickers/{ticker}/themes").json()
        tickers[ticker] = {
            "themes_route": "ok",
            "date": payload["date"],
            "themes": len(payload["themes"]),
            "current_summaries": sum(
                not theme["degraded"] for theme in payload["themes"]
            ),
            "other_coverage_stories": payload["other_coverage"]["story_count"],
        }
    path.write_text(
        json.dumps(
            {
                "configuration": {
                    "narrative_source_env": source,
                    "database": "/private/pilot/host.sqlite",
                    "pipeline_version": "private-pipeline-version",
                },
                "infrastructure_ready": True,
                "failed_checks": [],
                "infrastructure": [
                    {"check": key, "ok": True, "detail": "/private/pilot/host.sqlite"}
                    for key in benchmark.SQLITE_PREFLIGHT_CHECKS
                ],
                "availability": {
                    "completed_run": True,
                    "status_route": "ok",
                    "tickers": tickers,
                },
                "freshness": {"data_as_of": status["data_as_of"]},
            }
        )
    )


def mock_http(monkeypatch, get):
    original = httpx.Client
    transport = httpx.MockTransport(lambda req: get(req.url.path))
    monkeypatch.setattr(
        benchmark.httpx,
        "Client",
        lambda **kwargs: original(transport=transport, **kwargs),
    )


def run_remote(path, *, warmup=0):
    return benchmark.benchmark_remote(
        "https://pilot.secret.example",
        preflight_path=path,
        requests=5,
        warmup=warmup,
        max_p95_ms=300,
    )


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
        "tickers_with_coverage": 5,
        "quiet_tickers": 0,
        "current_summaries": 10,
    }
    assert all(result["requests"] == 5 for result in report["endpoints"].values())


def test_representative_builder_refuses_to_replace_a_database(tmp_path):
    database = tmp_path / "existing.sqlite3"
    database.write_bytes(b"already here")

    with pytest.raises(FileExistsError, match="refusing to replace"):
        benchmark.build_representative_database(database, days=1)


def test_cli_prints_machine_readable_evidence(tmp_path, capsys, monkeypatch):
    database = tmp_path / "cli.sqlite3"
    original_seed = benchmark.build_representative_database

    def seed_with_private_metadata(*args, **kwargs):
        return {**original_seed(*args, **kwargs), "debug_detail": "private-seed-extra"}

    monkeypatch.setattr(
        benchmark, "build_representative_database", seed_with_private_metadata
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "phase0_api_benchmark.py",
            "--database",
            str(database),
            "--seed-representative",
            "--pipeline-version",
            "private-seeded-version",
            "--days",
            "1",
            "--themes",
            "1",
            "--stories-per-theme",
            "1",
            "--other-stories",
            "1",
            "--requests",
            "5",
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
    assert payload["seed"] == {
        "synthetic": True,
        "tickers": 5,
        "trading_days": 1,
        "themes_per_ticker_day": 1,
        "stories_per_theme": 1,
        "other_stories_per_ticker_day": 1,
        "latest_day": "2026-10-30",
    }
    assert "private-seeded-version" not in json.dumps(payload)
    assert "private-seed-extra" not in json.dumps(payload)
    assert str(database) not in json.dumps(payload)
    assert set(payload) == {
        "command",
        "contract_validation",
        "dataset",
        "endpoints",
        "environment",
        "passed",
        "seed",
        "total_measured_requests",
    }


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
            validate=benchmark._validate_response,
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
            validate=benchmark._validate_response,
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


def test_remote_report_and_command_redact_private_connection_data(
    monkeypatch, capsys, host_preflight
):
    private_url = "https://pilot.secret.example"
    username = "private-reviewer"
    password = "do-not-record-this"
    write_host_preflight(host_preflight)
    mock_http(monkeypatch, valid_remote_get)
    monkeypatch.setenv("PHASE0_BENCHMARK_PASSWORD", password)
    argv = [
        "--base-url",
        private_url,
        "--sqlite-preflight",
        str(host_preflight),
        "--requests",
        "5",
        "--warmup",
        "0",
        "--basic-auth-user",
        username,
    ]
    assert benchmark.main(argv) == 0
    cli_report = capsys.readouterr().out
    for secret in (
        private_url,
        username,
        password,
        str(host_preflight),
        "/private/pilot/host.sqlite",
        "private-pipeline-version",
        "https://publisher.example/story",
    ):
        assert secret not in cli_report
    assert "<private-url>" in cli_report
    assert "<redacted-user>" in cli_report
    report = json.loads(cli_report)
    assert report["target"] == {
        "kind": "remote_http",
        "base_url_redacted": True,
        "basic_auth": True,
        "sqlite_preflight_matched": True,
    }
    assert report["contract_validation"]["quiet_tickers"] == 4
    assert report["contract_validation"]["current_summaries"] == 1


def test_remote_requires_private_preflight_file(host_preflight, capsys):
    with pytest.raises(SystemExit):
        benchmark.main(["--base-url", "https://pilot.secret.example"])
    assert "--sqlite-preflight must be used together" in capsys.readouterr().err
    with pytest.raises(RuntimeError, match="successful SQLite host preflight"):
        run_remote(host_preflight)
    write_host_preflight(host_preflight, source="fixture")
    with pytest.raises(RuntimeError, match="successful SQLite host preflight"):
        run_remote(host_preflight)


def test_remote_rejects_empty_deployment(monkeypatch, host_preflight):
    def empty_get(path):
        if path == "/api/v1/tickers":
            return json_response(ticker_list_payload())
        if path.endswith("/themes"):
            return json_response(themes_payload(path.split("/")[4]))
        return valid_remote_get(path)

    write_host_preflight(host_preflight, empty_get)
    mock_http(monkeypatch, empty_get)
    with pytest.raises(RuntimeError, match="populated coverage"):
        run_remote(host_preflight)


def test_remote_rejects_actual_fixture_even_with_sqlite_preflight(
    monkeypatch, host_preflight
):
    write_host_preflight(host_preflight)
    app = benchmark.create_app(serving_profile="phase0")
    app.dependency_overrides[
        benchmark.phase0_routes.repository_dependency
    ] = FixtureNarrativeRepository.from_default_fixture
    with TestClient(app) as client:
        # Rewrap to keep the mock transport's response/request lifecycle separate.
        mock_http(monkeypatch, lambda path: json_response(client.get(path).json()))
        with pytest.raises(RuntimeError, match="missing completed pipeline stages"):
            run_remote(host_preflight)


@pytest.mark.parametrize(
    "failure", ["missing", "running", "failed", "no_completion", "no_ingestion"]
)
def test_remote_rejects_incomplete_stage(monkeypatch, host_preflight, failure):
    def partial_get(path):
        if path != "/api/v1/meta/status":
            return valid_remote_get(path)
        payload = status_payload()
        if failure == "missing":
            payload["last_runs"].pop()
        elif failure == "no_ingestion":
            payload["last_runs"].pop(0)
        elif failure == "no_completion":
            payload["last_runs"][-1]["completed_at"] = None
        else:
            payload["last_runs"][-1]["status"] = failure
        return json_response(payload)

    write_host_preflight(host_preflight)
    mock_http(monkeypatch, partial_get)
    reason = (
        "requires a completed ingestion stage"
        if failure == "no_ingestion"
        else "missing completed pipeline stages: summaries"
    )
    with pytest.raises(RuntimeError, match=reason):
        run_remote(host_preflight)


@pytest.mark.parametrize("mismatch", ["timestamp", "coverage"])
def test_remote_rejects_mismatched_sqlite_preflight(
    monkeypatch, host_preflight, mismatch
):
    write_host_preflight(host_preflight)
    payload = json.loads(host_preflight.read_text())
    if mismatch == "timestamp":
        payload["freshness"]["data_as_of"] = "2020-01-02T00:00:00Z"
    else:
        payload["availability"]["tickers"]["TSLA"]["themes"] = 2
    host_preflight.write_text(json.dumps(payload))
    mock_http(monkeypatch, valid_remote_get)
    with pytest.raises(RuntimeError, match="do not match the SQLite host preflight"):
        run_remote(host_preflight)


@pytest.mark.parametrize("when", ["warmup", "timed"])
@pytest.mark.parametrize(
    "change", ["empty_themes", "zero_count", "failed_stage", "degraded"]
)
def test_remote_rejects_workload_drift(monkeypatch, host_preflight, when, change):
    paths = {
        "empty_themes": "/api/v1/tickers/TSLA/themes",
        "zero_count": "/api/v1/tickers",
        "failed_stage": "/api/v1/meta/status",
        "degraded": "/api/v1/tickers/TSLA/themes",
    }
    write_host_preflight(host_preflight)
    warmup = 1
    target_calls = 0
    drift_after = 1 if when == "warmup" else 1 + warmup

    def drifting_get(path):
        nonlocal target_calls
        response = valid_remote_get(path)
        if path != paths[change]:
            return response
        target_calls += 1
        if target_calls <= drift_after:
            return response
        payload = response.json()
        if change == "empty_themes":
            payload["themes"] = []
        elif change == "zero_count":
            payload["tickers"][0]["theme_count"] = 0
        elif change == "failed_stage":
            payload["last_runs"][-1]["status"] = "failed"
        else:
            payload["themes"][0].update(degraded=True, sentences=[])
        return json_response(payload)

    mock_http(monkeypatch, drifting_get)
    reason = (
        "missing completed pipeline stages: summaries"
        if change == "failed_stage"
        else "workload changed after benchmark preflight"
    )
    with pytest.raises(RuntimeError, match=reason):
        run_remote(host_preflight, warmup=warmup)
    assert target_calls == drift_after + 1


def test_remote_allows_quiet_tickers_and_clock_driven_staleness(
    monkeypatch, host_preflight
):
    write_host_preflight(host_preflight)
    checked = set()

    def clock_changes(path):
        payload = valid_remote_get(path).json()
        if path not in checked:
            checked.add(path)
            return json_response(payload)
        if path == "/api/v1/tickers":
            for ticker in payload["tickers"]:
                ticker["is_stale"] = True
        elif path == "/api/v1/meta/status":
            payload["is_stale"] = True
        return json_response(payload)

    mock_http(monkeypatch, clock_changes)
    report = run_remote(host_preflight, warmup=5)
    assert report["passed"]
    assert report["contract_validation"]["quiet_tickers"] == 4
