"""OpenAI-compatible provider (Groq by default; works with OpenAI and any compatible endpoint)."""
from __future__ import annotations

import mimetypes
import os
import re
import time
from typing import Any

import httpx

from .. import config
from ..utils import norm_lang
from .base import LLM, LLMError, ProviderUnavailable, TransientError


class OpenAICompatLLM(LLM):
    kind = "openai_compat"

    def __init__(self, s: config.Settings) -> None:
        super().__init__()
        self.s = s
        self.base = s.base_url
        self.http = httpx.Client(timeout=httpx.Timeout(s.llm_timeout_s, connect=15), headers={"Authorization": f"Bearer {s.api_key}"})
        self.label = {"groq": "Groq", "openai": "OpenAI"}.get(s.provider_kind, "OpenAI-compatible")
        self.chat_model, self.stt_model = s.chat_model, s.stt_model
        self._models_checked = False
        self._json_mode_ok = True
        self._drop_params: set[str] = set()
        self._swap_max_tokens = False

    # ---------------------------------------------------------------- model discovery
    def resolve_models(self) -> None:
        if self._models_checked:
            return
        self._models_checked = True
        available: list[str] = []
        try:
            r = self.http.get(f"{self.base}/models", timeout=15)
            if r.status_code == 200:
                available = [m["id"] for m in r.json().get("data", [])]
        except Exception:
            pass
        pk = self.s.provider_kind
        if not self.chat_model:
            prefs = config.CHAT_PREFS.get(pk, [])
            self.chat_model = next((m for m in prefs if m in available), None) or (prefs[0] if prefs else "")
            if not self.chat_model and available:
                self.chat_model = next((m for m in available if not re.search(r"whisper|embed|tts|guard|moderation|audio|image", m)), available[0])
        if not self.stt_model:
            prefs = config.STT_PREFS.get(pk, [])
            self.stt_model = next((m for m in prefs if m in available), None) or (prefs[0] if prefs else "whisper-1")

    # ---------------------------------------------------------------- HTTP with backoff
    def _request(self, method: str, url: str, attempts: int = 6, **kw: Any) -> httpx.Response:
        delay = 1.5
        last = ""
        for i in range(attempts):
            try:
                r = self.http.request(method, url, **kw)
            except (httpx.TimeoutException, httpx.TransportError) as e:
                last = f"network error: {type(e).__name__}"
                r = None
            if r is not None:
                if r.status_code < 400:
                    return r
                last = f"HTTP {r.status_code}: {r.text[:300]}"
                if r.status_code in (401, 403):
                    raise LLMError(f"The provider rejected the API key ({r.status_code}). Check your key in .env. {r.text[:160]}")
                if r.status_code == 404:
                    raise LLMError(f"Model or endpoint not found: {r.text[:200]}")
                if r.status_code not in (408, 409, 425, 429, 500, 502, 503, 504):
                    return r  # let caller adapt on 4xx
                wait = None
                ra = r.headers.get("retry-after")
                if ra and ra.replace(".", "", 1).isdigit():
                    wait = float(ra)
                m = re.search(r"try again in ([\d.]+)(ms|s|m)", r.text)
                if m and wait is None:
                    wait = float(m.group(1)) * {"ms": 0.001, "s": 1, "m": 60}[m.group(2)]
                if wait is not None:
                    delay = wait + 0.5
            if i == attempts - 1:
                break
            self.bump(retries=1)
            self.emit({"kind": "llm_retry", "reason": last[:140], "wait": round(min(delay, 60), 1)})
            time.sleep(min(delay, 60))
            delay = min(delay * 2, 60)
        raise TransientError(f"provider unavailable after {attempts} attempts ({last})")

    # ---------------------------------------------------------------- chat
    def _complete(self, task, system, user, payload, json_mode, max_tokens, temperature):
        self.resolve_models()
        if not self.chat_model:
            raise ProviderUnavailable("No chat model could be resolved for this provider; set AUDIOMIND_CHAT_MODEL.")
        t0 = time.time()
        for _ in range(4):  # parameter adaptation loop (models differ in what they accept)
            body: dict[str, Any] = {"model": self.chat_model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
            if "temperature" not in self._drop_params:
                body["temperature"] = temperature
            body["max_completion_tokens" if self._swap_max_tokens else "max_tokens"] = max_tokens
            if json_mode and self._json_mode_ok:
                body["response_format"] = {"type": "json_object"}
            r = self._request("POST", f"{self.base}/chat/completions", json=body)
            if r.status_code == 200:
                data = r.json()
                usage = data.get("usage") or {}
                self.bump(llm_calls=1, prompt_tokens=usage.get("prompt_tokens", 0), completion_tokens=usage.get("completion_tokens", 0))
                self.emit({"kind": "llm", "task": task, "ms": int((time.time() - t0) * 1000), "tokens_in": usage.get("prompt_tokens"), "tokens_out": usage.get("completion_tokens"), "model": self.chat_model})
                msg = data["choices"][0]["message"]
                content = msg.get("content") or ""
                return re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
            err = r.text.lower()
            if "response_format" in err or "json_object" in err or "json mode" in err:
                if json_mode and self._json_mode_ok:
                    self._json_mode_ok = False
                    continue
            if "max_tokens" in err and "max_completion_tokens" in err and not self._swap_max_tokens:
                self._swap_max_tokens = True
                continue
            if "temperature" in err and "temperature" not in self._drop_params:
                self._drop_params.add("temperature")
                continue
            if "json_validate_failed" in err or "failed to generate json" in err:
                raise TransientError("model produced malformed JSON")  # caller-level retry
            raise LLMError(f"chat request failed: HTTP {r.status_code} {r.text[:300]}")
        raise LLMError("chat request failed after parameter adaptation")

    # ---------------------------------------------------------------- speech-to-text
    def transcribe(self, path, language=None, prompt=None, hint=None):
        self.resolve_models()
        mime = mimetypes.guess_type(path)[0] or "application/octet-stream"
        size = os.path.getsize(path)
        if size > 24.5 * 1024 * 1024:
            raise LLMError("chunk too large for the transcription API; lower AUDIOMIND_CHUNK_SECONDS")
        data = {"model": self.stt_model, "response_format": "verbose_json", "temperature": "0", "timestamp_granularities[]": "segment"}
        if language:
            data["language"] = language
        if prompt:
            data["prompt"] = prompt[:800]
        t0 = time.time()
        with open(path, "rb") as f:
            blob = f.read()
        r = self._request("POST", f"{self.base}/audio/transcriptions", data=data, files={"file": (os.path.basename(path), blob, mime)})
        if r.status_code != 200:
            raise LLMError(f"transcription failed: HTTP {r.status_code} {r.text[:300]}")
        j = r.json()
        segs = []
        for s in j.get("segments") or []:
            segs.append({"start": float(s.get("start", 0)), "end": float(s.get("end", 0)), "text": (s.get("text") or "").strip(),
                         "avg_logprob": s.get("avg_logprob"), "no_speech_prob": s.get("no_speech_prob"), "compression_ratio": s.get("compression_ratio")})
        if not segs and j.get("text"):
            segs = [{"start": 0.0, "end": float(j.get("duration") or 0), "text": j["text"].strip()}]
        self.bump(stt_calls=1, stt_seconds=float(j.get("duration") or 0))
        self.emit({"kind": "stt", "ms": int((time.time() - t0) * 1000), "model": self.stt_model, "segments": len(segs)})
        return {"language": norm_lang(j.get("language")) or language, "duration": j.get("duration"), "segments": segs}
