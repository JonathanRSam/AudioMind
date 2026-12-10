"""Provider abstraction. Agents only ever talk to `LLM` – never to a vendor SDK directly."""
from __future__ import annotations

import threading
from typing import Any, Callable

from ..utils import parse_json_loose


class ProviderUnavailable(Exception):
    """The configured provider cannot perform this capability (e.g. translation in offline mode)."""


class TransientError(Exception):
    """Recoverable provider problem (rate limit, 5xx, timeout)."""


class LLMError(Exception):
    pass


class LLM:
    kind = "base"
    chat_model = ""
    stt_model = ""
    has_llm = True
    has_stt = True
    label = "base"

    def __init__(self) -> None:
        self.stats = {"llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "stt_calls": 0, "stt_seconds": 0.0, "retries": 0}
        self._lock = threading.Lock()
        self.observers: list[Callable[[dict], None]] = []  # run-trace hooks

    # -- to be implemented by providers
    def _complete(self, task: str, system: str, user: str, payload: Any, json_mode: bool, max_tokens: int, temperature: float) -> str | Any:
        raise NotImplementedError

    def transcribe(self, path: str, language: str | None = None, prompt: str | None = None, hint: dict | None = None) -> dict:
        raise NotImplementedError

    def info(self) -> dict:
        return {"kind": self.kind, "label": self.label, "chat_model": self.chat_model, "stt_model": self.stt_model,
                "llm": self.has_llm, "stt": self.has_stt, "translation": self.has_llm and self.kind != "offline"}

    def bump(self, **kw: float) -> None:
        with self._lock:
            for k, v in kw.items():
                self.stats[k] = self.stats.get(k, 0) + v

    def emit(self, ev: dict) -> None:
        for o in list(self.observers):
            try:
                o(ev)
            except Exception:
                pass

    # -- public API used by agents
    def text(self, task: str, system: str, user: str, payload: Any = None, max_tokens: int = 3000, temperature: float = 0.3) -> str:
        out = self._complete(task, system, user, payload, False, max_tokens, temperature)
        return out if isinstance(out, str) else str(out)

    def json(self, task: str, system: str, user: str, payload: Any = None, max_tokens: int = 4096, temperature: float = 0.1) -> Any:
        last: Exception | None = None
        for attempt in range(3):
            sys_p = system if attempt == 0 else system + "\n\nIMPORTANT: your previous reply was not valid JSON. Reply with ONE valid JSON value only, no prose, no code fences."
            out = self._complete(task, sys_p, user, payload, True, max_tokens, temperature)
            if not isinstance(out, str):
                return out
            try:
                return parse_json_loose(out)
            except Exception as e:  # noqa: BLE001
                last = e
                self.bump(retries=1)
                self.emit({"kind": "llm_retry", "task": task, "reason": f"invalid JSON ({e})"[:160]})
        raise LLMError(f"model did not return valid JSON for task '{task}': {last}")
