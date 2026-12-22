"""One error shape for the whole API, and readable messages for failures.

Every error response is JSON: {"detail": <sentence for a person>,
"code": <stable machine code>, "request_id": <id>}. "detail" stays a plain
string, so clients that only read `detail` keep working.

Raw exception text (OpenCV, SQLAlchemy, HTTP client errors) never goes in
`detail`: it's logged with the request/job id instead, and the person gets
a sentence that says what went wrong and what to do about it.
"""

import json
import logging
import re
import uuid

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger("vie.errors")


class APIError(Exception):
    """Raise from a route to return a specific status, code and message."""

    def __init__(self, status_code: int, code: str, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


class PipelineError(Exception):
    """Raise inside a pipeline stage when the cause is known and the person
    can act on it (e.g. a malformed sensor log). The message is shown as-is."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


# What each pipeline stage failing means for the person who uploaded the clip.
STAGE_MESSAGES = {
    "quality_gate": (
        "The clip couldn't be prepared for analysis. It may be corrupt or use an unusual codec. "
        "Re-export it as an H.264 MP4 and upload it again."
    ),
    "event_detection": "The moment of the incident couldn't be located in this clip.",
    "segment": "The accident window couldn't be cut out of the clip. It may be corrupt or use an unusual codec.",
    "detect_and_track": "Detecting and tracking road users in the clip failed.",
    "kinematics": "Estimating the speeds of tracked road users failed.",
    "claim_verification": "The generated narrative couldn't be checked against the tracking data.",
    "report_generation": "The PDF report couldn't be generated.",
}
GENERIC_STAGE_MESSAGE = "The investigation stopped because of an internal error."


def stage_failure(stage: str, exc: BaseException) -> dict:
    """State fields describing a failed stage: a message for people, a code
    for programs, and the technical detail for logs."""
    if isinstance(exc, PipelineError):
        return {"error": exc.message, "error_code": exc.code, "error_stage": stage, "error_detail": exc.message}
    return {
        "error": STAGE_MESSAGES.get(stage, GENERIC_STAGE_MESSAGE),
        "error_code": f"{stage}_failed",
        "error_stage": stage,
        "error_detail": f"{type(exc).__name__}: {exc}"[:2000],
    }


# Why there is no written account, for the person who uploaded the clip.
LLM_MESSAGES = {
    "llm_bad_output": "The model's answer wasn't in the expected format, even after asking it to correct it.",
    "llm_auth": "The model provider rejected the API key. Check the key in the server's .env file.",
    "llm_forbidden": "The API key isn't allowed to use this model. Check the account's model access.",
    "llm_out_of_budget": (
        "The budget or credit of the AI account is used up. Raise it on the provider's website, then run the investigation again."
    ),
    "llm_rate_limited": "The model provider is getting too many requests right now. Try again in a few minutes.",
    "llm_timeout": "The model provider didn't answer in time. Try again, or use a shorter clip.",
    "llm_unreachable": "The model provider couldn't be reached. Check the base URL and the server's network.",
    "llm_model_not_found": "The provider doesn't recognise the configured model name. Check the model setting.",
    "llm_request_too_large": "The video sent to the model was larger than the provider accepts. Try a shorter accident window.",
    "llm_rejected": "The model provider rejected the request (for example, too many images or a context limit).",
    "llm_provider_error": "The model provider had an internal error. Try again later.",
    "llm_failed": "The narrative step failed because of an internal error.",
}
_NO_BUDGET = re.compile(r"insufficient[ _](?:quota|credit|balance|fund)|budget|out of credits?|billing", re.IGNORECASE)


def _llm_error_code(exc: BaseException) -> str:
    try:
        import openai
    except ImportError:  # pragma: no cover - openai is a hard dependency
        return "llm_failed"

    if isinstance(exc, (json.JSONDecodeError, ValidationError)):
        return "llm_bad_output"
    if isinstance(exc, openai.APITimeoutError):
        return "llm_timeout"
    if isinstance(exc, openai.APIConnectionError):
        return "llm_unreachable"
    if not isinstance(exc, openai.APIStatusError):
        return "llm_failed"
    status, text = exc.status_code, str(exc)
    # Providers and gateways answer an empty account with 402, 403 or 429.
    if status == 402 or (status in (403, 429) and _NO_BUDGET.search(text)):
        return "llm_out_of_budget"
    if status == 413 or (status == 400 and "too large" in text.lower()):
        return "llm_request_too_large"
    known = {401: "llm_auth", 403: "llm_forbidden", 404: "llm_model_not_found", 429: "llm_rate_limited"}
    if status in known:
        return known[status]
    return "llm_provider_error" if status >= 500 else "llm_rejected"


def describe_llm_error(exc: BaseException) -> tuple[str, str]:
    """(code, message) for a failed narrative request. The investigation still
    completes without a narrative, so the message explains the gap and the fix."""
    code = _llm_error_code(exc)
    return code, LLM_MESSAGES[code]


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", None) or "-"


def _body(request: Request, code: str, detail: str) -> dict:
    return {"detail": detail, "code": code, "request_id": _request_id(request)}


_STATUS_CODES = {400: "bad_request", 404: "not_found", 405: "method_not_allowed", 413: "too_large", 422: "invalid_input"}


def _validation_message(exc: RequestValidationError) -> str:
    parts = []
    for err in exc.errors():
        field = ".".join(str(p) for p in err.get("loc", ()) if p not in ("body", "query", "path"))
        if err.get("type") == "missing":
            parts.append(f"{field or 'a required field'} is required")
        else:
            parts.append(f"{field}: {err.get('msg', 'is invalid')}" if field else err.get("msg", "invalid input"))
    return "; ".join(parts).capitalize() + "." if parts else "The request is invalid."


def install_error_handling(app: FastAPI) -> None:
    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        request.state.request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        try:
            response = await call_next(request)
        except Exception:  # noqa: BLE001 - last line of defence, logged with the request id
            logger.exception("unhandled error [%s] %s %s", request.state.request_id, request.method, request.url.path)
            response = JSONResponse(
                _body(request, "internal_error", "Something went wrong on the server. Try again; if it keeps happening, check the server logs."),
                status_code=500,
            )
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    @app.exception_handler(APIError)
    async def api_error_handler(request: Request, exc: APIError):
        if exc.status_code >= 500:
            logger.error("[%s] %s: %s", _request_id(request), exc.code, exc.message)
        return JSONResponse(_body(request, exc.code, exc.message), status_code=exc.status_code)

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(request: Request, exc: StarletteHTTPException):
        code = _STATUS_CODES.get(exc.status_code, f"http_{exc.status_code}")
        return JSONResponse(_body(request, code, str(exc.detail)), status_code=exc.status_code, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        return JSONResponse(_body(request, "invalid_input", _validation_message(exc)), status_code=422)
