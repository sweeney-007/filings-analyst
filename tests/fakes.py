"""A scripted chat model, so the whole agent can be tested without an API key.

The script holds queues of responses:
    script.agent         AIMessages returned by the tool-calling agent, in order
    script.structured    {schema name: [objects or callables]} for structured output
Any item that is an Exception is raised instead of returned, to test error paths.
"""

from collections import defaultdict
from typing import Any, List, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda


class Script:
    def __init__(self):
        self.agent: List[Any] = []
        self.structured = defaultdict(list)
        self.tool_choices: List[Any] = []  # what each agent call was forced to use
        self.calls = defaultdict(int)  # how often each purpose was called

    @staticmethod
    def _next(queue: list, inp: Any):
        if not queue:
            raise AssertionError("fake LLM script ran out of responses")
        item = queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item(inp) if callable(item) and not isinstance(item, type) else item


class ScriptedChatModel(BaseChatModel):
    script: Any
    name_: str = "fake"

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.script.calls["agent"] += 1
        msg = Script._next(self.script.agent, messages)
        if isinstance(msg, str):
            msg = AIMessage(msg)
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def bind_tools(self, tools, tool_choice=None, **kwargs):
        def run(messages):
            self.script.tool_choices.append(tool_choice)
            return self.invoke(messages)

        return RunnableLambda(run)

    def with_structured_output(self, schema, **kwargs):
        name = schema.__name__

        def run(inp):
            self.script.calls[name] += 1
            return Script._next(self.script.structured[name], inp)

        return RunnableLambda(run)


class FailingChatModel(ScriptedChatModel):
    """Every call raises `exc`, to test retries and fallbacks."""

    exc: Any = None

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.script.calls[f"fail:{self.name_}"] += 1
        raise self.exc

    def with_structured_output(self, schema, **kwargs):
        def run(inp):
            self.script.calls[f"fail:{self.name_}"] += 1
            raise self.exc

        return RunnableLambda(run)


def tool_call(name: str, args: dict, call_id: Optional[str] = None) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id or f"call_{name}"}])
