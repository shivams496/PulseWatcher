"""Same-origin HTTP interface for the static research workspace."""

import asyncio
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect
import torch

from pulsewatcher.engine import Engine, ModelKey, Population
from pulsewatcher.inputs import MAX_BYTES, parse_csv
from pulsewatcher.report import research_pdf

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger("pulsewatcher")


def create_app(artifacts: Path = ROOT / "artifacts", frontend: Path = ROOT / "frontend/dist"):

    @asynccontextmanager
    async def lifespan(app):
        torch.set_num_threads(int(os.environ.get("PULSEWATCHER_THREADS", "1")))
        app.state.engine = Engine(artifacts)
        app.state.slots = asyncio.Semaphore(2)
        LOG.info("Loaded research release %s", app.state.engine.study["version"])
        yield

    app = FastAPI(title="PulseWatcher", lifespan=lifespan, docs_url=None, redoc_url=None,
                  openapi_url=None)

    @app.middleware("http")
    async def protect_responses(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; "
            "form-action 'self'"
        )
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(RequestValidationError)
    async def bad_parameters(_request, _exc):
        return JSONResponse({"detail": "The requested model, sample or parameter is unsupported."},
                            status_code=422)

    @app.get("/api/health")
    def health(request: Request):
        return {"status": "ok", "release": request.app.state.engine.study["version"]}

    @app.get("/api/study")
    def study(request: Request):
        return request.app.state.engine.catalog()

    @asynccontextmanager
    async def slot(request: Request):
        slots = request.app.state.slots
        if slots.locked():
            raise HTTPException(503, "The analysis service is busy. Try again shortly.",
                                headers={"Retry-After": "2"})
        async with slots:
            yield request.app.state.engine

    async def read_csv(request: Request):
        if request.headers.get("content-type", "").split(";")[0].strip().lower() != "text/csv":
            raise HTTPException(415, "Send a UTF-8 CSV with the text/csv content type.")
        encoding = request.headers.get("content-encoding", "identity").lower()
        if encoding != "identity":
            raise HTTPException(415, "Compressed uploads are unsupported.")
        length = request.headers.get("content-length")
        if length is not None and (not length.isascii() or not length.isdecimal()):
            raise HTTPException(400, "Invalid content length.")
        if length is not None and (len(length) > 10 or int(length) > MAX_BYTES):
            raise HTTPException(413, "The CSV exceeds 2 MiB.")
        body = bytearray()
        try:
            async with asyncio.timeout(20):
                async for chunk in request.stream():
                    if len(body) + len(chunk) > MAX_BYTES:
                        raise HTTPException(413, "The CSV exceeds 2 MiB.")
                    body.extend(chunk)
        except ClientDisconnect:
            raise HTTPException(400, "The upload connection closed.") from None
        except TimeoutError:
            raise HTTPException(408, "The upload timed out.") from None
        return bytes(body)

    def pdf_response(engine, result, index):
        if index >= len(result["beats"]):
            raise HTTPException(404, "That beat is unavailable.")
        return Response(
            research_pdf(result, index, engine.study), media_type="application/pdf",
            headers={"Content-Disposition": 'attachment; filename="pulsewatcher-research.pdf"'},
        )

    @app.get("/api/examples/{group}/{index}")
    async def example(request: Request, group: Population, index: int, model: ModelKey,
                      report: bool = False):
        async with slot(request) as engine:
            try:
                result = await run_in_threadpool(engine.example, model, group, index)
            except IndexError as exc:
                raise HTTPException(404, str(exc)) from None
            if report:
                return await run_in_threadpool(pdf_response, engine, result, 0)
            return result

    @app.post("/api/analyze")
    async def analyze(request: Request, model: ModelKey, rate: int | None = Query(None, ge=100, le=1000),
                      report: int | None = Query(None, ge=0, le=199)):
        async with slot(request) as engine:
            body = await read_csv(request)
            try:
                batch = await run_in_threadpool(parse_csv, body, rate)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from None
            result = await run_in_threadpool(engine.analyze, model, batch)
            if report is not None:
                return await run_in_threadpool(pdf_response, engine, result, report)
            return result

    if frontend.is_dir():
        app.mount("/", StaticFiles(directory=frontend, html=True), name="workspace")

    return app


app = create_app()
