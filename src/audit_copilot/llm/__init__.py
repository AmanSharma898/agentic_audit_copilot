"""Model providers behind one interface."""

from audit_copilot.llm.base import (
    LLM,
    ChatRequest,
    ChatResponse,
    LLMOutputError,
    Message,
    ToolCall,
    ToolSpec,
    Usage,
)


def make_llm(kind: str) -> LLM:
    """``fake`` (offline, default for tests) or ``azure`` (Azure OpenAI, needs env vars)."""
    if kind == "fake":
        from audit_copilot.llm.fake import FakeLLM

        return FakeLLM()
    if kind == "azure":
        from audit_copilot.llm.azure import AzureOpenAILLM

        return AzureOpenAILLM()
    raise ValueError(f"unknown LLM {kind!r}; use 'fake' or 'azure'")


__all__ = ["LLM", "ChatRequest", "ChatResponse", "LLMOutputError", "Message", "ToolCall",
           "ToolSpec", "Usage", "make_llm"]
