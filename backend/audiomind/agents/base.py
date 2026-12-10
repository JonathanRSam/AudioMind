"""Agent base classes. Agents receive a `Ctx` (shared state access + traced tools + logging) and return a structured result."""
from __future__ import annotations

from typing import Any, Callable

from .. import db
from ..llm.base import LLM
from ..tools.registry import ToolBox


class TaskError(Exception):
    """A task failed. `retriable` tells the orchestrator whether re-running could help."""

    def __init__(self, msg: str, retriable: bool = False, hint: str | None = None):
        super().__init__(msg)
        self.retriable = retriable
        self.hint = hint


class Ctx:
    def __init__(self, run_id: int, task: dict, rec_id: str, llm: LLM, tools: ToolBox, logger: Callable[..., None], progress: Callable[[float], None] | None = None):
        self.run_id, self.task, self.rec_id, self.llm, self.tools = run_id, task, rec_id, llm, tools
        self._log = logger
        self._progress = progress or (lambda f: None)
        self.params: dict = task.get("params") or {}
        self.warnings: list[str] = []

    # -- shared state ------------------------------------------------
    @property
    def rec(self) -> dict:
        r = db.get_recording(self.rec_id)
        if not r:
            raise TaskError("The recording no longer exists.")
        return r

    def segments(self) -> list[dict]:
        return db.get_segments(self.rec_id)

    def analysis_lang(self) -> str:
        r = self.rec
        return self.params.get("lang") or (r.get("options") or {}).get("output_language") or r.get("language") or "en"

    # -- tracing -----------------------------------------------------
    def log(self, kind: str, message: str, **data: Any) -> None:
        self._log(kind, message, **data)

    def progress(self, frac: float) -> None:
        self._progress(max(0.0, min(1.0, frac)))

    def handoff(self, src: str, dst: str, what: str) -> None:
        """Visible agent-to-agent message (structured output consumed from another agent)."""
        self._log("handoff", f"{src} → {dst}: {what}", from_agent=src, to_agent=dst)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)
        self._log("warning", msg, level="warn")


class Agent:
    id = "agent"
    name = "Agent"
    role = ""
    handlers: dict[str, str] = {}

    def run(self, ctx: Ctx) -> dict:
        h = self.handlers.get(ctx.task["type"])
        if not h:
            raise TaskError(f"{self.name} cannot handle task type {ctx.task['type']}")
        return getattr(self, h)(ctx) or {}
