"""Custom error types.

Each error has:
- a stable `code` (for logs, metrics and API clients),
- an HTTP `status` for the API,
- a `user_message` that is safe to show (no stack traces or secrets),
- `retryable`, telling callers whether trying again may help.
"""

from typing import Optional


class AnalystError(Exception):
    code = "internal_error"
    status = 500
    retryable = False
    user_message = "Something went wrong while answering. Please try again."

    def __init__(self, detail: str = "", *, user_message: Optional[str] = None):
        super().__init__(detail or self.code)
        self.detail = detail
        if user_message:
            self.user_message = user_message

    def to_dict(self) -> dict:
        return {"code": self.code, "message": self.user_message, "retryable": self.retryable}


class InvalidInputError(AnalystError):
    code = "invalid_input"
    status = 400
    user_message = "The question is empty or too long."


class GuardrailError(AnalystError):
    code = "guardrail_blocked"
    status = 400
    user_message = "I can only help with questions about companies and their financial filings."


class RateLimitedError(AnalystError):
    code = "rate_limited"
    status = 429
    retryable = True
    user_message = "Too many requests right now. Please wait a moment and try again."


class LLMUnavailableError(AnalystError):
    code = "llm_unavailable"
    status = 503
    retryable = True
    user_message = "The language model is unavailable right now (all fallbacks failed). Please try again shortly."


class LLMConfigError(AnalystError):
    code = "llm_config"
    status = 500
    user_message = "The language model isn't configured. Check LLM_MODEL and the API key in .env."


class RetrievalError(AnalystError):
    code = "retrieval_failed"
    status = 503
    retryable = True
    user_message = "Searching the filings failed. Please try again."


class AgentLoopError(AnalystError):
    code = "agent_step_limit"
    status = 422
    user_message = "This question needed too many steps. Try asking something more specific."


def classify_llm_exception(exc: BaseException) -> AnalystError:
    """Map provider SDK errors (Groq, OpenAI, Anthropic...) onto our types.

    Providers raise different classes, so we match on names and messages
    instead of importing every SDK.
    """
    if isinstance(exc, AnalystError):
        return exc
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    if "ratelimit" in name or "429" in text or "rate limit" in text:
        return RateLimitedError(str(exc))
    if "authentication" in name or "api key" in text or "api_key" in text or "401" in text:
        return LLMConfigError(str(exc))
    if isinstance(exc, ImportError):
        return LLMConfigError(str(exc))
    return LLMUnavailableError(f"{type(exc).__name__}: {exc}")
