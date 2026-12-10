"""Tool registry + traced invocation. Agents call tools through a `ToolBox`, which logs each call, applies the
retry policy for transient failures and supports fault injection (used to *demonstrate* error recovery)."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Callable


class ToolError(Exception):
    def __init__(self, msg: str, transient: bool = False):
        super().__init__(msg)
        self.transient = transient


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[..., Any]
    category: str = "general"


REGISTRY: dict[str, Tool] = {}


def register(name: str, description: str, category: str = "general"):
    def deco(fn):
        REGISTRY[name] = Tool(name, description, fn, category)
        return fn
    return deco


class Faults:
    """Armed failures: {tool: [remaining, mode, message]}.  Used by the resilience tests / demo UI."""
    def __init__(self) -> None:
        self._f: dict[str, list] = {}
        self._lock = threading.Lock()

    def arm(self, tool: str, times: int = 1, mode: str = "transient", message: str = "Simulated outage") -> None:
        with self._lock:
            self._f[tool] = [times, mode, message]

    def clear(self) -> None:
        with self._lock:
            self._f.clear()

    def snapshot(self) -> dict:
        with self._lock:
            return {k: {"remaining": v[0], "mode": v[1]} for k, v in self._f.items() if v[0] > 0}

    def check(self, tool: str) -> None:
        with self._lock:
            f = self._f.get(tool)
            if not f or f[0] <= 0:
                return
            f[0] -= 1
            mode, msg = f[1], f[2]
        raise ToolError(f"{msg} ({tool})", transient=(mode == "transient"))


FAULTS = Faults()


def summarize(v: Any, n: int = 160) -> str:
    try:
        if isinstance(v, dict):
            return ", ".join(f"{k}={_short(x)}" for k, x in list(v.items())[:6])[:n]
        if isinstance(v, (list, tuple)):
            return f"{len(v)} items"
        return _short(v, n)
    except Exception:
        return "?"


def _short(x: Any, n: int = 60) -> str:
    if isinstance(x, (list, tuple, set)):
        return f"[{len(x)}]"
    if isinstance(x, dict):
        return f"{{{len(x)}}}"
    s = str(x)
    return s if len(s) <= n else s[: n - 1] + "…"


class ToolBox:
    """Per-task facade. `log(kind, message, **data)` is provided by the orchestrator runtime."""

    def __init__(self, log: Callable[..., None] | None = None, allowed: set[str] | None = None, retries: int = 2):
        self.log = log or (lambda *a, **k: None)
        self.allowed = allowed
        self.retries = retries
        self.used: list[dict] = []

    def call(self, name: str, **kwargs: Any) -> Any:
        if name not in REGISTRY:
            raise ToolError(f"unknown tool {name}")
        if self.allowed is not None and name not in self.allowed:
            raise ToolError(f"tool {name} is not available to this agent")
        tool = REGISTRY[name]
        shown = {k: _short(v) for k, v in kwargs.items() if k not in ("pcm", "blob", "segments", "blocks")}
        delay = 1.0
        for attempt in range(1, self.retries + 2):
            t0 = time.time()
            self.log("tool_call", f"{name}({summarize(shown, 120)})", tool=name, args=shown, attempt=attempt)
            try:
                FAULTS.check(name)
                res = tool.fn(**kwargs)
                ms = int((time.time() - t0) * 1000)
                self.used.append({"tool": name, "ok": True, "ms": ms})
                self.log("tool_result", f"{name} ✓ {summarize(res)}", tool=name, ms=ms, ok=True)
                return res
            except ToolError as e:
                ms = int((time.time() - t0) * 1000)
                self.used.append({"tool": name, "ok": False, "ms": ms})
                self.log("tool_result", f"{name} ✗ {e}", tool=name, ms=ms, ok=False, transient=e.transient, level="warn")
                if not e.transient or attempt > self.retries:
                    raise
            except Exception as e:  # noqa: BLE001 - wrap provider errors, retry the transient ones
                from ..llm.base import TransientError
                ms = int((time.time() - t0) * 1000)
                transient = isinstance(e, TransientError)
                self.used.append({"tool": name, "ok": False, "ms": ms})
                self.log("tool_result", f"{name} ✗ {type(e).__name__}: {e}"[:300], tool=name, ms=ms, ok=False, transient=transient, level="warn")
                if not transient or attempt > self.retries:
                    raise ToolError(str(e), transient=transient) from e
            self.log("retry", f"Retrying {name} in {delay:.0f}s (attempt {attempt + 1})", tool=name, level="warn")
            time.sleep(delay)
            delay *= 2
        raise ToolError(f"{name} failed")
