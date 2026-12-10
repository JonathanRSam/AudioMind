# AudioMind — agentic audio understanding

Upload a lecture, interview, meeting or song. A team of cooperating agents transcribes it, finds its structure, extracts what matters,
translates it, and answers questions with **timestamped, verified citations** — and shows every step it takes.

> University submission "THA 3 – LLM: Design and Development of an Agentic AI Application".
> **Technical report (PDF): [`docs/AudioMind_Technical_Report.pdf`](docs/AudioMind_Technical_Report.pdf)** · evaluation data: `docs/evaluation_results.json` · traces: `docs/traces/`

## Run it (one command)

Requirements: **Python 3.10+** and **ffmpeg** on your PATH (`winget install ffmpeg` · `brew install ffmpeg` · `sudo apt install ffmpeg`).

```bash
python run.py
```

That creates a private virtual-env, installs dependencies, creates `.env`, starts the server and opens <http://127.0.0.1:8000>.
The React UI is pre-built in `frontend/dist`, so Node is **not** needed to run it.

### Add a model key (free) for real transcription & translation

1. Create a free key at <https://console.groq.com/keys>.
2. Put it in `.env`:  `GROQ_API_KEY=gsk_...`   (never commit this file — it is git-ignored)
3. Restart `python run.py`.

Without a key AudioMind runs in **offline mode**: the five bundled sample recordings work end-to-end (extractive analysis; their transcripts come from
generated ground truth), but your own audio cannot be transcribed and translation is unavailable — the UI says so instead of faking it.
OpenAI or any OpenAI-compatible server also works (`OPENAI_API_KEY` or `AUDIOMIND_API_KEY` + `AUDIOMIND_BASE_URL`, see `.env.example`).

Optional better multilingual search: `python run.py --extras` (downloads a ~220 MB embedding model on first use).
Docker: `docker compose up --build` (reads `.env`, data in a volume).

## 60-second demo

1. Dashboard → **Load** on *Introduction to Machine Learning*. You land on **Agent activity**: watch the orchestrator's plan, the task graph, tool calls and the live trace.
2. When it finishes: **Overview** (summaries, QA score) → **Transcript** (click timestamps, double-click to correct) → **Topics** → **Insights** → **Ask AI** ("What accuracy did the spam filter reach?", then an unanswerable one).
3. Try agentic behaviour: tick *Pause for my review* when loading a sample; add an instruction mid-run in **Agent activity**; arm a failure under *Resilience testing* and start a new request.
4. **Export** → preview → untick/edit blocks → approve → PDF/DOCX/TXT. Load *Echo (song)* to see the music path, *La fotosíntesis* for language detection.

## What's inside

| Requirement | Implementation |
|---|---|
| Multi-agent (≥3) | Orchestrator + Audio/Transcription, Topic Structure, Insight & Summary, Translation, Knowledge & QA agents (`backend/audiomind/agents`) |
| ≥3 tools chosen by agents | 19 registered tools (`backend/audiomind/tools`), JSON-action ReAct loop for custom analysis & retrieval |
| Dynamic planning | LangGraph plan → dispatch → reflect → finalize; DAG, parallelism, reuse/skip, retries, re-planning on amendments/music/QA findings, self-evaluation (`orchestrator/`) |
| RAG with references | Chroma + SQLite FTS5 hybrid (RRF), query rewriting, `[n]` citations verified against evidence, abstention |
| Human-in-the-loop | Review checkpoint, transcript corrections with incremental re-analysis, approval-gated exports, feedback that shapes later answers |
| Evaluation | 11 scenarios (`scripts/evaluate.py`), 44 pytest tests, saved traces and screenshots, PDF report |

Features: chunked upload of long audio with absolute timestamps · language detection · speech/music/mixed classification · diarisation (experimental) · `[unintelligible audio]` gaps ·
quick/detailed/sectioned/takeaway summaries (level, focus, language) · topic hierarchy, transitions, recurrence · concepts, arguments, examples, Q&A incl. unanswered, statistics, action items ·
synced player with topic regions · cited multilingual chat · translation of transcript/structure/selections with side-by-side view · music tempo/key/structure/lyrics ·
library with folders, tags, filters · cross-recording search and questions · PDF/DOCX/TXT export (Arabic, Hindi, CJK verified) · light/dark, responsive UI.

## Evaluate & reproduce the report

```bash
python run.py --test                     # automated tests
python scripts/evaluate.py               # 11 scenarios; uses your key if set, else offline
python scripts/evaluate.py --offline     # force offline
node scripts/capture_screenshots.mjs     # needs a running server + `npm i playwright`
pip install -r requirements-dev.txt && python scripts/build_report.py
```

**Honest note on the shipped report:** it was generated in a sandbox without LLM access, so its numbers are from the offline provider
(they validate planning, tools, grounding, recovery, exports — *not* model quality). Run `evaluate.py` with a key and rebuild the report for live figures.

## Configuration & safety

* Keys only via environment variables / `.env`; none are in the repository. `.env.example` lists every option.
* Uploads are validated (extension, size ≤ 500 MB, decodable, duration ≤ 4 h) and stored privately under `data/`; they are never served from a public path. Deleting a recording removes audio, vectors and derived data.
* Single-user, local-first design. Put an authentication layer in front before exposing it on a network.
* Fault injection (resilience panel) is a demo/testing aid: `AUDIOMIND_FAULT_INJECTION=0` disables it.

## Development

```bash
cd frontend && npm install && npm run dev      # UI on :5173, proxies /api to :8000
cd frontend && npm run build                   # refresh frontend/dist
python scripts/make_samples.py                 # regenerate samples (needs espeak-ng + ffmpeg)
```

Layout: `backend/audiomind/{api,orchestrator,agents,tools,llm}` · `backend/tests` · `frontend/src` · `samples/` (synthetic, with ground truth) · `docs/`.

## Limitations (see report §14)

Diarisation is experimental · music key/instrument estimates are approximate · translation quality depends on your model · no user accounts · real-model metrics need your key.

## Acknowledgements

Groq / Whisper large-v3 / Llama / GPT-OSS (via your key), LangGraph, ChromaDB, FastAPI, fastembed (MiniLM), fpdf2, python-docx, React/Vite, Fontsource (Fraunces, Inter),
DejaVu Sans & GNU FreeSans fonts, eSpeak-NG (sample generation), ReportLab/Pillow/Playwright (report tooling). Details and licences: report §16.
