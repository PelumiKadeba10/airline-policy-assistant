"""FastAPI app for the Airline Policy Assistant."""
import logging
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from slowapi import Limiter, _rate_limit_exceeded_handler  # noqa: F401  (see handler below)
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app import rag
from app.config import get_settings
from app.models import AskRequest, AskResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("airline-policy-assistant")

settings = get_settings()
BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

# NOTE: behind a reverse proxy, get_remote_address sees the proxy's IP.
# TODO: configure uvicorn --proxy-headers / forwarded-allow-ips if you deploy behind one.
limiter = Limiter(key_func=get_remote_address)

app = FastAPI(title="Airline Policy Assistant", docs_url=None, redoc_url=None)
app.state.limiter = limiter

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,  # empty list => no cross-origin access
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ---- Error handling: generic messages to clients, details in server logs ----
@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    logger.warning("Rate limit exceeded for %s", get_remote_address(request))
    return JSONResponse(status_code=429, content={"detail": "Too many requests. Please slow down."})


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    logger.info("Invalid request to %s: %s", request.url.path, exc.errors())
    return JSONResponse(
        status_code=422,
        content={"detail": "Invalid request. 'question' must be 3-500 characters."},
    )


@app.exception_handler(rag.LLMQuotaExceeded)
async def llm_quota_handler(request: Request, exc: rag.LLMQuotaExceeded) -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={"detail": "The assistant has reached its usage limit for now. Please try again later."},
        headers={"Retry-After": "3600"},
    )


@app.exception_handler(Exception)
async def unhandled_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error on %s", request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Something went wrong. Please try again."})


# ---- Routes ----
@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
@limiter.limit(settings.rate_limit)
async def ask(request: Request, payload: AskRequest) -> AskResponse:  # `request` required by slowapi
    try:
        return rag.generate_answer(payload.question)
    except NotImplementedError:
        # Placeholder until you implement rag.generate_answer()
        return AskResponse(answer="RAG pipeline not implemented yet.", sources=[])


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
