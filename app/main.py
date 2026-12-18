"""MailSentry FastAPI application.

Start with:  uvicorn app.main:app --reload
The model is loaded lazily on first request, never trained at startup.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.deps import ModelUnavailableError
from app.api.routes import analyze, history, model, mutations, notebook, urls
from app.config import BASE_DIR, settings
from app.ml.model_loader import registry
from app.schemas.common import HealthResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("mailsentry")

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
STATIC_DIR = Path(__file__).resolve().parent / "static"

@asynccontextmanager
async def lifespan(_: FastAPI):
    bundle = registry.try_load()
    if bundle is None:
        logger.warning("Starting without a model artifact: %s", registry.unavailable_reason())
    else:
        logger.info("Model ready: %s", bundle.version)
    yield


app = FastAPI(
    title="MailSentry",
    version=settings.version,
    description=(
        "Explainable spam email analysis: calibrated classification with a Needs Review band, "
        "static URL inspection, an overall risk summary, and controlled mutation testing."
    ),
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
    lifespan=lifespan,
)


# --------------------------------------------------------------------------- #
# Error handling: clean JSON, never a stack trace
# --------------------------------------------------------------------------- #
@app.exception_handler(ModelUnavailableError)
async def _model_unavailable(request: Request, exc: ModelUnavailableError) -> JSONResponse:
    logger.warning("Model unavailable: %s", exc.message)
    return JSONResponse(
        status_code=503,
        content={
            "error": {
                "code": "model_unavailable",
                "message": "The spam model is not available.",
                "hint": "Train it with `python -m app.ml.train --data data/enron_spam_data.csv`.",
            }
        },
    )


@app.exception_handler(RequestValidationError)
async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    problems = []
    for err in exc.errors():
        location = ".".join(str(p) for p in err.get("loc", ()) if p not in ("body", "query"))
        problems.append(f"{location or 'request'}: {err.get('msg', 'invalid value')}")
    return JSONResponse(
        status_code=422,
        content={
            "error": {
                "code": "invalid_request",
                "message": "; ".join(problems) or "The request could not be validated.",
                "hint": "Send JSON with 'subject' and/or 'body' strings within the size limits.",
            }
        },
    )


@app.exception_handler(HTTPException)
async def _http_error(request: Request, exc: HTTPException) -> JSONResponse:
    detail = exc.detail
    if isinstance(detail, dict) and "code" in detail:
        payload = detail
    else:
        payload = {"code": f"http_{exc.status_code}", "message": str(detail)}
    return JSONResponse(status_code=exc.status_code, content={"error": payload})


@app.exception_handler(Exception)
async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
    # Log the type only; request bodies may contain email content.
    logger.exception("Unhandled error on %s (%s)", request.url.path, exc.__class__.__name__)
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "code": "internal_error",
                "message": "Something went wrong while processing this request.",
                "hint": "Try again. If it keeps failing, check the server log.",
            }
        },
    )


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
app.include_router(analyze.router, prefix="/api")
app.include_router(urls.router, prefix="/api")
app.include_router(mutations.router, prefix="/api")
app.include_router(model.router, prefix="/api")
app.include_router(notebook.router, prefix="/api")
app.include_router(history.router, prefix="/api")

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/api/health", response_model=HealthResponse, tags=["meta"])
def health() -> dict:
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.version,
        "build": settings.build_stamp,
        "model": registry.status(),
        "history_enabled": settings.history_enabled,
    }


@app.get("/", include_in_schema=False)
def index() -> HTMLResponse:
    page = (TEMPLATES_DIR / "index.html").read_text(encoding="utf-8")
    rendered = page.replace("{{BUILD_STAMP}}", settings.build_stamp).replace(
        "{{VERSION}}", settings.version
    )
    return HTMLResponse(rendered)
