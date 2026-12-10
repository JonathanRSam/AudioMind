#!/usr/bin/env python3
"""One-command launcher:  python run.py

Creates a private virtualenv, installs dependencies, creates .env on first run, checks ffmpeg and starts AudioMind
at http://127.0.0.1:8000 (opens your browser). Options: --no-browser, --port N, --extras (semantic embeddings), --test.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import venv
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
PY = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def say(m: str) -> None:
    print(f"\033[1;33m[AudioMind]\033[0m {m}", flush=True)


def ensure_env() -> None:
    if not (VENV.exists() and PY.exists()):
        say("Creating a private Python environment (first run only)…")
        venv.create(VENV, with_pip=True)
    stamp = VENV / ".req-stamp"
    want = (ROOT / "requirements.txt").read_text() + (ROOT / "requirements-extra.txt").read_text() * ("--extras" in sys.argv)
    if not stamp.exists() or stamp.read_text() != want:
        say("Installing dependencies (a few minutes the first time)…")
        subprocess.check_call([str(PY), "-m", "pip", "install", "-q", "--upgrade", "pip"])
        subprocess.check_call([str(PY), "-m", "pip", "install", "-q", "-r", str(ROOT / "requirements.txt")])
        if "--extras" in sys.argv:
            r = subprocess.call([str(PY), "-m", "pip", "install", "-q", "-r", str(ROOT / "requirements-extra.txt")])
            if r:
                say("Optional semantic embeddings could not be installed – continuing with the built-in fallback.")
        stamp.write_text(want)


def main() -> int:
    if sys.version_info < (3, 10):
        print("AudioMind needs Python 3.10 or newer.")
        return 1
    if "--in-venv" not in sys.argv:
        ensure_env()
        return subprocess.call([str(PY), str(ROOT / "run.py"), "--in-venv", *sys.argv[1:]], cwd=ROOT)

    if not (ROOT / ".env").exists() and (ROOT / ".env.example").exists():
        shutil.copy(ROOT / ".env.example", ROOT / ".env")
        say("Created .env – add your free GROQ_API_KEY there for real transcription (the app works offline on the bundled samples without it).")
    if not shutil.which("ffmpeg"):
        say("WARNING: ffmpeg was not found. Install it (Windows: winget install ffmpeg · macOS: brew install ffmpeg · Linux: apt install ffmpeg) – audio processing needs it.")
    if "--test" in sys.argv:
        subprocess.call([sys.executable, "-m", "pip", "install", "-q", "pytest"])
        return subprocess.call([sys.executable, "-m", "pytest", "-q", "backend/tests"], cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "backend")})

    port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else int(os.environ.get("AUDIOMIND_PORT", "8000"))
    url = f"http://127.0.0.1:{port}"
    if not (ROOT / "frontend" / "dist" / "index.html").exists():
        say("The built UI (frontend/dist) is missing. Run `cd frontend && npm install && npm run build`; the API still works.")
    if "--no-browser" not in sys.argv:
        import threading
        threading.Timer(2.5, lambda: webbrowser.open(url)).start()
    say(f"Starting at {url}  (Ctrl+C to stop)")
    sys.path.insert(0, str(ROOT / "backend"))
    import uvicorn
    uvicorn.run("audiomind.api.app:app", host=os.environ.get("AUDIOMIND_HOST", "127.0.0.1"), port=port, log_level="warning")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        pass
