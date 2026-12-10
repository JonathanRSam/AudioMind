from __future__ import annotations

import threading

from .. import config
from .base import LLM, LLMError, ProviderUnavailable, TransientError  # noqa: F401

_llm: LLM | None = None
_lock = threading.Lock()


def get_llm() -> LLM:
    global _llm
    with _lock:
        if _llm is None:
            s = config.settings
            if s.provider_kind == "offline":
                from .offline import OfflineLLM
                _llm = OfflineLLM()
            else:
                from .openai_compat import OpenAICompatLLM
                _llm = OpenAICompatLLM(s)
        return _llm


def set_llm(obj: LLM | None) -> None:
    """Tests / embedding applications can inject their own provider."""
    global _llm
    with _lock:
        _llm = obj
