"""Central configuration. Everything is read from environment variables / a .env file."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

GROQ_BASE = "https://api.groq.com/openai/v1"
OPENAI_BASE = "https://api.openai.com/v1"

# Preference lists: the first model that the provider actually serves is used.
# (The provider's /models endpoint is queried at start-up, so renamed/retired models are skipped.)
CHAT_PREFS = {
    "groq": ["llama-3.3-70b-versatile", "openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.1-8b-instant"],
    "openai": ["gpt-4.1", "gpt-4o", "gpt-4.1-mini", "gpt-4o-mini"],
    "other": [],
}
STT_PREFS = {
    "groq": ["whisper-large-v3", "whisper-large-v3-turbo"],
    "openai": ["whisper-1"],
    "other": ["whisper-1"],
}


def _env(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


def _flag(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    return default if v is None or v == "" else v.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(_env("AUDIOMIND_DATA_DIR", str(ROOT / "data"))))
    host: str = field(default_factory=lambda: _env("AUDIOMIND_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(_env("AUDIOMIND_PORT", "8000")))

    # --- model provider -------------------------------------------------
    api_key: str = ""
    base_url: str = ""
    provider_kind: str = "offline"  # groq | openai | other | offline
    chat_model: str = ""
    stt_model: str = ""
    embed_provider: str = field(default_factory=lambda: _env("AUDIOMIND_EMBEDDINGS", "auto"))  # auto|local|hash

    # --- limits ---------------------------------------------------------
    max_upload_mb: int = field(default_factory=lambda: int(_env("AUDIOMIND_MAX_UPLOAD_MB", "500")))
    max_duration_s: int = field(default_factory=lambda: int(_env("AUDIOMIND_MAX_DURATION_S", str(4 * 3600))))
    chunk_seconds: int = field(default_factory=lambda: int(_env("AUDIOMIND_CHUNK_SECONDS", "600")))
    parallel_tasks: int = field(default_factory=lambda: int(_env("AUDIOMIND_PARALLEL_TASKS", "2")))
    task_retries: int = field(default_factory=lambda: int(_env("AUDIOMIND_TASK_RETRIES", "2")))
    llm_timeout_s: int = field(default_factory=lambda: int(_env("AUDIOMIND_LLM_TIMEOUT_S", "120")))
    window_chars: int = field(default_factory=lambda: int(_env("AUDIOMIND_WINDOW_CHARS", "9000")))
    debug_faults: bool = field(default_factory=lambda: _flag("AUDIOMIND_FAULT_INJECTION", True))

    def __post_init__(self) -> None:
        explicit_base = _env("AUDIOMIND_BASE_URL")
        key = _env("AUDIOMIND_API_KEY")
        if _env("GROQ_API_KEY") and not key:
            key, explicit_base = _env("GROQ_API_KEY"), explicit_base or GROQ_BASE
        if _env("OPENAI_API_KEY") and not key:
            key, explicit_base = _env("OPENAI_API_KEY"), explicit_base or OPENAI_BASE
        forced = _env("AUDIOMIND_PROVIDER").lower()  # optional: offline
        if forced == "offline" or not key:
            self.provider_kind, self.api_key, self.base_url = "offline", "", ""
        else:
            self.api_key = key
            self.base_url = (explicit_base or GROQ_BASE).rstrip("/")
            self.provider_kind = "groq" if "groq.com" in self.base_url else "openai" if "openai.com" in self.base_url else "other"
        self.chat_model = _env("AUDIOMIND_CHAT_MODEL")
        self.stt_model = _env("AUDIOMIND_STT_MODEL")
        for sub in ("uploads", "chunks", "exports", "chroma", "peaks", "tmp"):
            (self.data_dir / sub).mkdir(parents=True, exist_ok=True)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "audiomind.sqlite3"


settings = Settings()


def reload_settings() -> Settings:
    """Used by tests to rebuild settings after changing the environment."""
    global settings
    settings = Settings()
    return settings
