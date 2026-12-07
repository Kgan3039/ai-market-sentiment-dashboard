"""Loopback-only test server for the built frontend and the real narrative API."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import socket
import sys
import tempfile
import traceback
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import Request

ROOT = Path(__file__).resolve().parents[1]


def block_outbound(event, args):
    if event in {
        "socket.connect",
        "socket.getaddrinfo",
        "socket.gethostbyname",
        "socket.gethostbyaddr",
        "socket.sendto",
    }:
        # Uvicorn may resolve its *numeric local bind address*, but no
        # network client is needed inside this server (including at seed time).
        if event == "socket.getaddrinfo" and args[0] == "127.0.0.1":
            return
        if event == "socket.connect" and args[0].family == socket.AF_UNIX:
            # asyncio uses a local socketpair on some event loops.
            return
        raise RuntimeError(f"Browser QA server refused outbound networking: {event}")


def block_native_transport(*args, **kwargs):
    raise RuntimeError("Browser QA server refused an outbound curl request")


@dataclass
class Gate:
    arrived: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)
    sent: asyncio.Event = field(default_factory=asyncio.Event)


class HoldResponse:
    """Hold a real, already-computed response before ASGI sends its headers."""

    def __init__(self, app, *, gates):
        self.app = app
        self.gates = gates

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope["path"].startswith("/api/v1/tickers"):
            return await self.app(scope, receive, send)
        key = dict(scope["headers"]).get(b"x-browser-qa-gate", b"").decode("ascii")
        if not key:
            return await self.app(scope, receive, send)
        gate = self.gates.setdefault(key, Gate())

        async def gated_send(message):
            if message["type"] == "http.response.start":
                gate.arrived.set()
                await asyncio.wait_for(gate.release.wait(), timeout=20)
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body"):
                gate.sent.set()

        return await self.app(scope, receive, gated_send)


def serve(port: int, unavailable: bool, scratch: Path) -> None:
    # Run outside the checkout so pydantic-settings cannot load its .env.
    # Drop inherited settings/credentials, not just the provider keys we know.
    keep = {"PATH", "LANG", "LC_ALL", "SYSTEMROOT"}
    for name in tuple(os.environ):
        if name not in keep:
            del os.environ[name]
    os.environ.update(
        HOME=str(scratch),
        TMPDIR=str(scratch),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PHASE0_NARRATIVE_SOURCE="sqlite",
    )
    os.chdir(scratch)
    sys.addaudithook(block_outbound)
    # -I excludes the script directory. Add only these checkout paths;
    # keep the selected interpreter's installed dependencies available.
    sys.path[:0] = [str(ROOT / "backend"), str(ROOT), str(ROOT / "tests")]

    import uvicorn
    from curl_cffi.requests import AsyncSession, Session
    from fastapi.staticfiles import StaticFiles

    from phase0_narrative_seed import NOW, VERSION, seed_frontend_world

    # yfinance uses native curl; it does not use Python socket audit hooks.
    Session.request = AsyncSession.request = block_native_transport

    db = scratch / "narratives.sqlite3"
    os.environ.update(PHASE0_DATABASE_PATH=str(db), PHASE0_PIPELINE_VERSION=VERSION)

    from app.phase0.routes import repository_dependency
    from app.phase0.sqlite_repository import SqliteNarrativeRepository
    from main import app

    if not unavailable:
        seed_frontend_world(db)
    repository = SqliteNarrativeRepository(
        database_path=db, pipeline_version=VERSION, now_provider=lambda: NOW
    )
    missing_repository = SqliteNarrativeRepository(
        database_path=scratch / "missing.sqlite3",
        pipeline_version=VERSION,
        now_provider=lambda: NOW,
    )

    def select_repository(request: Request):
        # Opt in per request. The real route and SQLite reader still own
        # the error and serialization; no other browser request is affected.
        ticker = request.path_params.get("ticker")
        if (
            ticker
            and request.url.path == f"/api/v1/tickers/{ticker}/themes"
            and request.headers.get("x-browser-qa-missing-db") == "1"
        ):
            return missing_repository
        return repository

    app.dependency_overrides[repository_dependency] = select_repository
    gates: dict[str, Gate] = {}
    app.add_middleware(HoldResponse, gates=gates)

    @app.get("/__browser_gate/{key}/arrived", include_in_schema=False)
    async def arrived(key: str):
        gate = gates.setdefault(key, Gate())
        await asyncio.wait_for(gate.arrived.wait(), timeout=10)
        return {"arrived": True}

    @app.post("/__browser_gate/{key}/release", include_in_schema=False)
    async def release(key: str):
        gate = gates.setdefault(key, Gate())
        gate.release.set()
        if gate.arrived.is_set():
            await asyncio.wait_for(gate.sent.wait(), timeout=5)
        return {"released": True}

    app.mount("/", StaticFiles(directory=ROOT / "frontend/dist", html=True))
    # Current main's only startup work prewarms legacy prediction artifacts.
    # Browser QA does not exercise that path or register a substitute startup.
    uvicorn.run(
        app, host="127.0.0.1", port=port, lifespan="off", loop="asyncio", ws="none"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--unavailable", action="store_true")
    args = parser.parse_args()
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open("w", encoding="utf-8", buffering=1) as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try:
                with tempfile.TemporaryDirectory(prefix="phase0-browser-") as scratch:
                    serve(args.port, args.unavailable, Path(scratch))
            except Exception:
                traceback.print_exc()
                raise


if __name__ == "__main__":
    main()
