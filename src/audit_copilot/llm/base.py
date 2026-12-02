"""One small chat interface for every model the agents can use.

Production uses Azure OpenAI; tests use a fake model that answers offline. Agents only ever
see this interface, so swapping the provider never touches agent code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from pydantic import BaseModel


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Message:
    role: Literal["user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None  # tool name, for role="tool"


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON schema of the arguments


@dataclass
class ChatRequest:
    agent: str  # which agent is asking: used for telemetry and by the fake models
    system: str
    messages: list[Message]
    tools: list[ToolSpec] = field(default_factory=list)
    response_model: type[BaseModel] | None = None
    # The same inputs that are written into the prompt, as data. Real providers ignore it;
    # the fake model reads it instead of parsing prompt text.
    context: dict[str, Any] = field(default_factory=dict)


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.prompt_tokens + other.prompt_tokens,
            self.completion_tokens + other.completion_tokens,
        )


@dataclass
class ChatResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    parsed: BaseModel | None = None
    usage: Usage = field(default_factory=Usage)


class LLMOutputError(Exception):
    """The model answered, but not in the requested schema."""

    def __init__(self, content: str, error: str) -> None:
        super().__init__(error)
        self.content = content
        self.error = error


class LLM(Protocol):
    name: str

    def chat(self, request: ChatRequest) -> ChatResponse: ...
