"""FastAPI app entrypoint.

Composition root: configure logging, mount routers, register lifespan
hooks (model warm-up + DB engine disposal), enforce body-size limits, and
install a global exception handler so malformed requests never crash the
service.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from memory_service.api.health import router as health_router
from memory_service.api.routes import router as api_router
from memory_service.config import settings
from memory_service.embed import embedder
from memory_service.llm.anthropic_client import validate_credentials
from memory_service.storage.db import dispose

MAX_BODY_BYTES = 10 * 1024 * 1024  # 10MB body cap; 413 above

log = structlog.get_logger()


def _configure_logging() -> None:
    logging.basicConfig(
        format="%(message)s",
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
    )
    structlog.configure(
        processors=[
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.JSONRenderer(),
        ]
    )


def _check_required_env() -> None:
    """Hard-fail on missing API key — README documents this as deliberate.

    The eval team is told to provide ANTHROPIC_API_KEY in `.env.example`. If
    they forgot, a 503 from /health is louder than a service that silently
    serves degraded results.
    """
    if not settings.anthropic_api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is required. Set it in .env or the environment "
            "before starting the service. See .env.example for details."
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    _configure_logging()
    _check_required_env()
    log.info("startup_warming_embedder", model=settings.embed_model)
    embedder.warm_up()
    # Probe Anthropic with a tiny request so a bad key fails fast at boot
    # rather than after a 3-retry, ~3s delay on the first /turns request.
    # Connection errors (vs auth errors) are downgraded to a warning so a
    # transient upstream blip doesn't hold the service down. The probe is
    # skippable for tests (which run with a fake key); MEMORY_SKIP_ANTHROPIC_VALIDATION=1.
    if settings.skip_anthropic_validation:
        log.info("startup_skipping_anthropic_validation")
    else:
        log.info("startup_validating_anthropic")
        ok, msg = await validate_credentials()
        if not ok:
            raise RuntimeError(msg or "anthropic credentials invalid")
        if msg:
            log.warning("anthropic_validation_degraded", reason=msg)
    log.info("startup_complete")
    yield
    await dispose()
    log.info("shutdown_complete")


app = FastAPI(title="memory-service", version="0.1.0", lifespan=lifespan)
app.include_router(health_router)
app.include_router(api_router)


@app.middleware("http")
async def body_size_limit(request: Request, call_next):
    """Reject oversized payloads before they hit Pydantic.

    `Content-Length` is best-effort — we additionally rely on Uvicorn's own
    limits for chunked uploads. 10 MB is more than any realistic conversation
    turn but small enough to bound memory usage.
    """
    cl = request.headers.get("content-length")
    if cl and cl.isdigit() and int(cl) > MAX_BODY_BYTES:
        return JSONResponse(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            content={"detail": "payload too large"},
        )
    return await call_next(request)


@app.exception_handler(RequestValidationError)
async def _validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Normalize validation errors to 422 with a concise body.

    Default FastAPI shape is fine; we override only to scrub raw payload
    echoes (which can be huge) from the response.
    """
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content={"detail": [{"loc": e["loc"], "msg": e["msg"]} for e in exc.errors()]},
    )


@app.exception_handler(Exception)
async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
    """Last-resort handler so unexpected errors never leak as 500-with-stack.

    Spec: service stays up; errors are 4xx/5xx, not crashes.
    """
    log.error("unhandled_exception", path=request.url.path, error=str(exc), exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, content={"detail": "internal error"}
    )
