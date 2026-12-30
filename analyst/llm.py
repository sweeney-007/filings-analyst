"""Chat model factory: any provider, with retries, timeouts and fallbacks.

`build_llm()` returns a Runnable that:
1. retries each model on transient errors (exponential backoff + jitter),
2. falls back to the next model in LLM_FALLBACK_MODELS if one keeps failing,
3. optionally has tools bound or a structured-output schema applied.

Tools and schemas must be applied to each model *before* wrapping it in
retries/fallbacks, because the wrappers don't have `bind_tools`.
"""

from typing import Any, Callable, List, Optional, Sequence, Type

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from .config import Settings, get_settings
from .errors import LLMConfigError
from .log import get_logger

log = get_logger(__name__)

def transient_exception_types() -> tuple:
    """Exceptions worth retrying: rate limits, timeouts, connection and server errors.

    Auth and bad-request errors are left out, because retrying won't fix a
    wrong API key. Classes are collected from whichever provider SDKs are
    installed, so no SDK is required.
    """
    import importlib

    names = ("RateLimitError", "APITimeoutError", "APIConnectionError", "InternalServerError",
             "ServiceUnavailableError", "OverloadedError")
    types = [TimeoutError, ConnectionError]
    for module in ("groq", "openai", "anthropic", "httpx"):
        try:
            mod = importlib.import_module(module)
        except ImportError:
            continue
        types += [getattr(mod, n) for n in names if isinstance(getattr(mod, n, None), type)]
        if module == "httpx":
            types += [mod.TimeoutException, mod.NetworkError]
    return tuple(dict.fromkeys(types))


ModelFactory = Callable[[str], BaseChatModel]


def default_model_factory(model: str, settings: Optional[Settings] = None) -> BaseChatModel:
    from langchain.chat_models import init_chat_model

    s = settings or get_settings()
    try:
        # max_retries=0: we handle retries ourselves, uniformly across providers.
        return init_chat_model(model, temperature=s.llm_temperature, timeout=s.llm_timeout_s, max_retries=0)
    except Exception as exc:  # missing package or API key
        raise LLMConfigError(f"cannot create model {model!r}: {exc}") from exc


class LLMProvider:
    """Builds configured chat runnables. Tests inject a fake factory."""

    def __init__(self, settings: Optional[Settings] = None, factory: Optional[ModelFactory] = None):
        self.settings = settings or get_settings()
        self._factory = factory or (lambda m: default_model_factory(m, self.settings))
        self._cache: dict = {}

    def model_names(self) -> List[str]:
        return [self.settings.llm_model, *self.settings.llm_fallback_models]

    def _base(self, name: str) -> BaseChatModel:
        if name not in self._cache:
            self._cache[name] = self._factory(name)
        return self._cache[name]

    def build(
        self,
        tools: Optional[Sequence[Any]] = None,
        schema: Optional[Type[BaseModel]] = None,
        tool_choice: Optional[str] = None,
    ) -> Runnable:
        chain: List[Runnable] = []
        errors = []
        for name in self.model_names():
            try:
                m: Runnable = self._base(name)
            except LLMConfigError as exc:
                errors.append(exc)
                log.warning("skipping model %s: %s", name, exc.detail)
                continue
            if tools:
                m = m.bind_tools(tools, **({"tool_choice": tool_choice} if tool_choice else {}))
            if schema is not None:
                m = m.with_structured_output(schema)
            m = m.with_retry(
                retry_if_exception_type=transient_exception_types(),
                wait_exponential_jitter=True,
                stop_after_attempt=self.settings.llm_max_retries,
            ) if self.settings.llm_max_retries > 1 else m
            chain.append(m)
        if not chain:
            raise errors[0] if errors else LLMConfigError("no models configured")
        primary, *fallbacks = chain
        return primary.with_fallbacks(fallbacks) if fallbacks else primary
