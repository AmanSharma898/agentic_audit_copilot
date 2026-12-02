"""Tools the agents may call. Each tool is a plain Python function with a JSON schema.

Agents never write SQL or read files themselves: they call narrow, parameterised tools, and
every tool result passes the input guardrail before the model sees it.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from audit_copilot.guardrails.input import SanitizeReport, sanitize
from audit_copilot.llm.base import ToolCall, ToolSpec


@dataclass
class Tool:
    spec: ToolSpec
    fn: Callable[..., Any]


def _default(o: Any) -> Any:
    if isinstance(o, datetime | date):
        return o.isoformat()
    if hasattr(o, "item"):  # numpy scalars
        return o.item()
    return str(o)


def to_json(value: Any) -> str:
    return json.dumps(value, default=_default, ensure_ascii=False)


@dataclass
class ToolBox:
    tools: list[Tool]
    report: SanitizeReport = field(default_factory=SanitizeReport)

    @property
    def specs(self) -> list[ToolSpec]:
        return [t.spec for t in self.tools]

    def run(self, call: ToolCall) -> str:
        tool = next((t for t in self.tools if t.spec.name == call.name), None)
        if tool is None:
            return to_json({"error": f"unknown tool {call.name!r}"})
        try:
            result = tool.fn(**call.arguments)
        except TypeError as e:
            return to_json({"error": f"bad arguments for {call.name}: {e}"})
        except ValueError as e:
            return to_json({"error": str(e)})
        return to_json(sanitize(result, self.report))
