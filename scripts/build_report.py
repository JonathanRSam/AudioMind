#!/usr/bin/env python3
"""Builds docs/AudioMind_Technical_Report.pdf from the live code (agents, tools), docs/evaluation_results.json, docs/traces and docs/screenshots.

    python scripts/evaluate.py && node scripts/capture_screenshots.mjs && python scripts/build_report.py
Needs: pip install -r requirements-dev.txt
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
os.environ.setdefault("AUDIOMIND_DATA_DIR", tempfile.mkdtemp(prefix="am_rep_"))
os.environ["AUDIOMIND_PROVIDER"] = "offline"

from PIL import Image as PILImage  # noqa: E402
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle, Preformatted  # noqa: E402

from audiomind.agents import AGENT_INFO  # noqa: E402
from audiomind.tools import builtin  # noqa: E402,F401
from audiomind.tools.registry import REGISTRY  # noqa: E402

DOCS = ROOT / "docs"
SHOTS = DOCS / "screenshots"
FONTS = ROOT / "backend" / "audiomind" / "assets" / "fonts"
pdfmetrics.registerFont(TTFont("DV", str(FONTS / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DV-B", str(FONTS / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV", boldItalic="DV-B")

ACC, INK, MUT, SOFT = colors.HexColor("#b4532a"), colors.HexColor("#2b2520"), colors.HexColor("#6b6258"), colors.HexColor("#f5dfd2")
st = {
    "title": ParagraphStyle("t", fontName="DV-B", fontSize=26, leading=32, textColor=INK, spaceAfter=6),
    "sub": ParagraphStyle("s", fontName="DV", fontSize=12, leading=17, textColor=MUT, spaceAfter=14),
    "h1": ParagraphStyle("h1", fontName="DV-B", fontSize=16, leading=20, textColor=ACC, spaceBefore=16, spaceAfter=7),
    "h2": ParagraphStyle("h2", fontName="DV-B", fontSize=11.5, leading=15, textColor=INK, spaceBefore=9, spaceAfter=4),
    "p": ParagraphStyle("p", fontName="DV", fontSize=9, leading=13.2, textColor=INK, spaceAfter=5),
    "small": ParagraphStyle("sm", fontName="DV", fontSize=7.6, leading=10.4, textColor=MUT),
    "cell": ParagraphStyle("c", fontName="DV", fontSize=7.6, leading=10.2, textColor=INK),
    "cellb": ParagraphStyle("cb", fontName="DV-B", fontSize=7.6, leading=10.2, textColor=INK),
    "cap": ParagraphStyle("cap", fontName="DV", fontSize=7.8, leading=10.5, textColor=MUT, alignment=TA_CENTER, spaceAfter=8),
    "code": ParagraphStyle("code", fontName="DV", fontSize=6.6, leading=8.6, textColor=INK),
    "bul": ParagraphStyle("b", fontName="DV", fontSize=9, leading=13, leftIndent=12, bulletIndent=2, spaceAfter=2),
}
P = lambda t, s="p": Paragraph(t, st[s])  # noqa: E731
H1 = lambda t: Paragraph(t, st["h1"])  # noqa: E731
H2 = lambda t: Paragraph(t, st["h2"])  # noqa: E731
B = lambda items: [Paragraph(i, st["bul"], bulletText="•") for i in items]  # noqa: E731
esc = lambda s: str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")  # noqa: E731

R = json.loads((DOCS / "evaluation_results.json").read_text()) if (DOCS / "evaluation_results.json").exists() else None
MODE = (R or {}).get("mode", "offline")


def table(rows, widths, head=True, zebra=True, fs=None):
    data = [[c if not isinstance(c, str) else Paragraph(c, st["cellb"] if (head and i == 0) else st["cell"]) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if head else 0)
    ts = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#e3d9c7")), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if head:
        ts.append(("BACKGROUND", (0, 0), (-1, 0), SOFT))
    if zebra:
        ts += [("BACKGROUND", (0, i), (-1, i), colors.HexColor("#fbf8f2")) for i in range(2, len(rows), 2)]
    t.setStyle(TableStyle(ts))
    return t


def shot(name, width=16.5 * cm, max_h=21 * cm, caption=""):
    f = SHOTS / f"{name}.png"
    if not f.exists():
        return [P(f"<i>(screenshot {name} not available)</i>", "small")]
    im = PILImage.open(f)
    w, h = im.size
    ratio = h / w
    if ratio * width > max_h:  # crop tall full-page captures to the most informative top part
        keep = int(w * max_h / width)
        tmp = Path(tempfile.mkdtemp()) / f"{name}.png"
        im.crop((0, 0, w, keep)).save(tmp)
        f, ratio = tmp, keep / w
    out = [Image(str(f), width=width, height=width * ratio)]
    if caption:
        out.append(P(caption, "cap"))
    return [KeepTogether(out)]


# ---------------------------------------------------------------------------------------------- architecture diagram
def architecture():
    d = Drawing(17 * cm, 11.2 * cm)
    box = lambda x, y, w, h, t, fill, tc=INK, fs=7.6, sub=None: (d.add(Rect(x, y, w, h, rx=5, ry=5, fillColor=fill, strokeColor=colors.HexColor("#8a7f73"), strokeWidth=.6)), d.add(String(x + w / 2, y + h / 2 + (2 if sub else -2.5), t, fontName="DV-B", fontSize=fs, fillColor=tc, textAnchor="middle")), sub and d.add(String(x + w / 2, y + h / 2 - 7, sub, fontName="DV", fontSize=5.6, fillColor=MUT, textAnchor="middle")))  # noqa: E731
    arrow = lambda x1, y1, x2, y2: (d.add(Line(x1, y1, x2, y2, strokeColor=MUT, strokeWidth=.8)), d.add(Polygon([x2, y2, x2 - 3 * (1 if x2 >= x1 else -1) if y1 == y2 else x2 - 2, y2 + 2 if y1 == y2 else y2 - 3 * (1 if y2 >= y1 else -1), x2 - 3 * (1 if x2 >= x1 else -1) if y1 == y2 else x2 + 2, y2 - 2 if y1 == y2 else y2 - 3 * (1 if y2 >= y1 else -1)], fillColor=MUT, strokeColor=MUT)))  # noqa: E731
    W = 17 * cm
    box(0, 9.6 * cm, W, 1.4 * cm, "React + TypeScript UI", colors.HexColor("#dbe8f7"), sub="Upload · synced player · transcript editor · topics · insights · RAG chat · agent-trace panel · approvals · report designer")
    arrow(W / 2, 9.6 * cm, W / 2, 8.9 * cm)
    box(0, 7.55 * cm, W, 1.3 * cm, "FastAPI  (REST + range-streamed audio)", colors.HexColor("#ece3f5"), sub="validation · limits · SQLite state · run polling · fault injection (test only)")
    arrow(W / 2, 7.55 * cm, W / 2, 6.95 * cm)
    box(0, 5.1 * cm, W, 1.8 * cm, "", colors.HexColor("#f5dfd2"))
    d.add(String(W / 2, 6.45 * cm, "ORCHESTRATOR  ·  LangGraph  plan → dispatch → reflect → finalize", fontName="DV-B", fontSize=8.4, fillColor=ACC, textAnchor="middle"))
    d.add(String(W / 2, 5.95 * cm, "LLM planner (rule-planner fallback) · repair(): prerequisites, deps, reuse · parallel batches · retries · approvals · amendments · self-evaluation", fontName="DV", fontSize=5.9, fillColor=INK, textAnchor="middle"))
    d.add(String(W / 2, 5.45 * cm, "state persisted in SQLite: runs · tasks · events  →  pause for humans, survive restarts, resume", fontName="DV", fontSize=5.9, fillColor=MUT, textAnchor="middle"))
    ag = [("Audio &\nTranscription", "#dbe8f7"), ("Topic\nStructure", "#dcefe2"), ("Insight &\nSummary", "#fbecc8"), ("Translation\n& Language", "#f8dcd8"), ("Knowledge\n& QA (RAG)", "#d9ebe8")]
    gw, gap = 3.1 * cm, 0.375 * cm
    for i, (t, c) in enumerate(ag):
        x = i * (gw + gap)
        arrow(x + gw / 2, 5.1 * cm, x + gw / 2, 4.55 * cm)
        a, b = t.split("\n")
        d.add(Rect(x, 3.55 * cm, gw, 1.0 * cm, rx=5, ry=5, fillColor=colors.HexColor(c), strokeColor=colors.HexColor("#8a7f73"), strokeWidth=.6))
        d.add(String(x + gw / 2, 4.2 * cm, a, fontName="DV-B", fontSize=7.2, fillColor=INK, textAnchor="middle"))
        d.add(String(x + gw / 2, 3.78 * cm, b, fontName="DV-B", fontSize=7.2, fillColor=INK, textAnchor="middle"))
        arrow(x + gw / 2, 3.55 * cm, x + gw / 2, 3.0 * cm)
    d.add(Rect(0, 1.75 * cm, W, 1.2 * cm, rx=5, ry=5, fillColor=colors.HexColor("#fbf8f2"), strokeColor=colors.HexColor("#8a7f73"), strokeWidth=.6))
    d.add(String(W / 2, 2.52 * cm, "TOOL LAYER  (ToolBox: tracing · retry/backoff · fault injection)", fontName="DV-B", fontSize=7.4, fillColor=INK, textAnchor="middle"))
    d.add(String(W / 2, 2.05 * cm, "audio_probe/check/profile/split/extract · speech_to_text · speaker_cluster · music_features · translate_text · find_numbers · calculator · vector_index/search · db_* · report_generate", fontName="DV", fontSize=5.6, fillColor=MUT, textAnchor="middle"))
    stores = [("SQLite + FTS5", "recordings · segments · artifacts · runs"), ("ChromaDB", "dense chunk index"), ("LLM / STT provider", "Groq · OpenAI-compatible"), ("Files", "audio · exports (private)")]
    sw = 4.0 * cm; sg = (W - 4 * sw) / 3
    for i, (a, b) in enumerate(stores):
        x = i * (sw + sg)
        d.add(Rect(x, 0.1 * cm, sw, 1.2 * cm, rx=5, ry=5, fillColor=colors.HexColor("#efe8da"), strokeColor=colors.HexColor("#8a7f73"), strokeWidth=.6))
        d.add(String(x + sw / 2, 0.82 * cm, a, fontName="DV-B", fontSize=7, fillColor=INK, textAnchor="middle"))
        d.add(String(x + sw / 2, 0.4 * cm, b, fontName="DV", fontSize=5.6, fillColor=MUT, textAnchor="middle"))
        arrow(x + sw / 2, 1.3 * cm, x + sw / 2, 1.75 * cm)
    return d


def trace_text(name, kinds=None, limit=34):
    f = DOCS / "traces" / f"{name}.json"
    if not f.exists():
        return ""
    d = json.loads(f.read_text())
    t0 = d["created_at"]
    lines = []
    for e in d["events"]:
        if kinds and e["kind"] not in kinds:
            continue
        lines.append(f"[{e['ts'] - t0:5.1f}s] {(e.get('agent') or 'system')[:12]:<12} {e['kind']:<13} {e['message'][:112]}")
    if len(lines) > limit:
        lines = lines[: limit - 1] + [f"… ({len(lines) - limit + 1} more events)"]
    return "\n".join(lines)


def build():
    out = DOCS / "AudioMind_Technical_Report.pdf"
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm, title="AudioMind – Technical Report", author="AudioMind")
    S = []
    # ---------------------------------------------------------------- title
    S += [Spacer(1, 2.2 * cm), P("AudioMind", "title"), P("An agentic AI application for understanding, structuring, translating and interrogating audio", "sub"),
          P("THA 3 – LLM: Design and Development of an Agentic AI Application · Technical Report", "small"), Spacer(1, .5 * cm)]
    S += [table([["Orchestrated agents", "6 (orchestrator + 5 specialists)"], ["Functional tools", f"{len(REGISTRY)} registered (agents choose them at run time)"], ["Evaluation", f"{R['summary']['scenarios']} scenarios · {R['summary']['checks']} automated checks" if R else "—"],
                ["Evaluation mode of this document", ("OFFLINE (no LLM key in the build environment) – see §12" if MODE == "offline" else f"LIVE – {R['provider']['label']}") if R else "—"], ["Source / run", "python run.py  → http://127.0.0.1:8000"]],
               [5 * cm, 12 * cm], head=False)]
    S += [Spacer(1, .6 * cm), H2("Abstract"),
          P("AudioMind turns an uploaded recording – a lecture, interview, meeting or song – into a searchable, structured, multilingual knowledge object. Rather than a fixed chain of model calls, a LangGraph "
            "<b>orchestrator</b> interprets the user's request, builds a <b>dependency graph of tasks</b>, delegates them to five specialised agents that choose among registered tools, watches progress, "
            "<b>re-plans</b> when the audio turns out to be music, when a tool fails, when QA finds a problem or when the user changes their mind, and finally <b>evaluates its own result</b>. "
            "Every extracted fact is tied to a verbatim transcript quote and every answer to a timestamped citation; unsupported claims are removed or flagged. People stay in control: they can review and correct the "
            "transcript before analysis continues, approve consequential actions such as exports, and give feedback that shapes later answers."),
          P("<b>Honesty note.</b> The sandbox in which this project was built could not reach any LLM or speech-to-text API. All numbers in this document therefore come from AudioMind's built-in <b>offline provider</b> "
            "(extractive heuristics; speech-to-text served only for the bundled samples from their ground-truth sidecars) unless the Evaluation section says otherwise. They validate the <i>agentic machinery</i> – planning, tools, grounding, "
            "recovery, exports – not the language-model quality. Running <font face='DV-B'>python scripts/evaluate.py</font> with a Groq key and then <font face='DV-B'>python scripts/build_report.py</font> regenerates this report with live-model figures.")]
    S.append(PageBreak())

    # ---------------------------------------------------------------- 1 problem
    S += [H1("1  Problem, motivation and users"),
          P("Hours of spoken content – lectures, interviews, town-halls, podcasts, voice memos – are effectively opaque: they cannot be skimmed, searched, quoted, cross-referenced or shared with people who speak another language. "
            "Generic transcription tools stop at a wall of text; a general chatbot can summarise pasted text but cannot hear audio, cannot prove where an answer came from and cannot take actions on files."),
          table([["User", "What they need", "What AudioMind provides"],
                 ["Students", "Revise a 90-minute lecture quickly; find where a concept was explained", "Sectioned summaries, topic timeline, concept/definition list, click-to-seek transcript, cited Q&A"],
                 ["Researchers / journalists", "Quote interviews exactly; compare several recordings", "Speaker-labelled transcript, verbatim-quote verification, cross-recording search and multi-recording questions"],
                 ["Teams", "Action items and decisions from a meeting", "Action-item extraction with owners and timestamps, approved PDF/DOCX export"],
                 ["Non-native listeners", "Understand content in another language", "Transcript, topics, insights and summaries translated with structure and timestamps preserved"],
                 ["Musicians / fans", "Understand a song's structure, mood, lyrics", "Music path: tempo, key estimate, repeated-section structure, lyrics, hedged mood description"]],
                [3.3 * cm, 5.7 * cm, 8 * cm])]
    # ---------------------------------------------------------------- 2 requirements
    S += [H1("2  Requirement understanding and clarifying questions"),
          P("Before designing, the brief was decomposed into testable requirements. The questions below were raised, and the decision taken (the project had to proceed without waiting for answers, so each has an explicit default that is visible in the product)."),
          table([["Question raised", "Decision / default adopted"],
                 ["Which LLM/STT provider may be used, and at what cost?", "OpenAI-compatible client; Groq free tier by default (Whisper large-v3 + Llama/GPT-OSS). Models auto-selected from the key's <i>/models</i> list. Keys only via environment variables."],
                 ["What if no key or no internet is available?", "An offline provider keeps the whole pipeline demonstrable on bundled samples and states plainly what it cannot do (e.g. translation)."],
                 ["How long may recordings be?", "Up to 4 h / 500 MB by default (configurable); audio is split into overlapping chunks with preserved absolute timestamps; chunk size adapts if a provider rejects a payload."],
                 ["How is 'unsupported claim' defined?", "Any extracted item or answer sentence whose quote / evidence cannot be found in the transcript. These are removed, flagged 'not verified', or trigger a one-shot revision."],
                 ["Is speaker diarisation reliable?", "Not with signal-only methods. Offered as <b>experimental</b>: clustering is accepted only when silhouette ≥ 0.35 and the UI shows the method and confidence; users can rename speakers."],
                 ["Should voice-preserving dubbing be built?", "No – out of scope and explicitly not claimed. The translation output is structured so a TTS stage could be attached later."],
                 ["Who owns the data?", "Single-user, local. Uploads are private files under the data directory, never served publicly; delete removes audio, vectors and derived data."],
                 ["What counts as a consequential action needing approval?", "Creating exports and the optional transcript-review checkpoint. Corrections and approvals feed back into later runs."]],
                [5.2 * cm, 11.8 * cm])]
    S.append(P("Mapping of the mandatory requirements to this implementation:", "h2"))
    S += [table([["Mandatory requirement", "Where it lives"], ["RAG with references", "§7 – hybrid retrieval, [n] citations verified against evidence, abstention"], ["≥3 collaborating agents", "§5 – orchestrator + 5 agents with typed hand-offs"],
                 ["≥3 functional tools chosen by agents", f"§6 – {len(REGISTRY)} tools, ReAct tool loop for custom analysis and QA retrieval"], ["Dynamic planning & execution", "§8 – DAG, progress, retries, skipping, adaptation, self-evaluation"],
                 ["Human-in-the-loop", "§9 – review checkpoint, corrections, approvals, feedback"], ["Evaluation with metrics, limitations, screenshots/traces", "§11–§13"]], [6 * cm, 11 * cm])]

    # ---------------------------------------------------------------- 3 architecture
    S += [H1("3  System architecture"), architecture(), P("Figure 1 – Layered architecture. All agent work flows through the ToolBox, so every call is traced, retried and fault-injectable.", "cap"),
          table([["Layer", "Technology", "Why"], ["UI", "React 18 + TypeScript + Vite, hand-written CSS (light/dark, responsive, RTL aware)", "Small bundle (~73 kB gz), no component-library lock-in, keyboard accessible"],
                 ["API", "FastAPI, uvicorn, range-streamed audio", "Typed, async-friendly, easy local deployment"],
                 ["Orchestration", "LangGraph StateGraph (plain-Python fallback loop)", "Explicit nodes/edges for plan → dispatch → reflect; state in SQLite so runs survive restarts"],
                 ["Persistence", "SQLite (WAL) + FTS5; ChromaDB for dense vectors", "Zero-install, transactional; hybrid keyword + semantic retrieval"],
                 ["Models", "Groq: Whisper large-v3 (STT), Llama 3.3 70B / GPT-OSS (chat); any OpenAI-compatible endpoint", "Free tier, fast; provider-agnostic JSON-action tool loop"],
                 ["Embeddings", "fastembed multilingual MiniLM (optional) → hashed lexical fallback", "Works offline; multilingual when installed"],
                 ["Signal processing", "numpy only: speech/music profiling, SNR, speaker clustering, tempo/key/self-similarity structure", "No heavy audio stack to install"],
                 ["Reports", "fpdf2 (Unicode shaping, bundled DejaVu/FreeSans), python-docx, TXT", "Arabic, Hindi, Malayalam and CJK verified"]], [2.4 * cm, 7.6 * cm, 7 * cm])]

    # ---------------------------------------------------------------- 4 workflow
    S += [H1("4  End-to-end workflow"),
          *B(["<b>Upload</b> – extension, size and decodability are validated; audio is probed (duration, codec, loudness, SNR, clipping) and stored privately.",
              "<b>Plan</b> – the orchestrator turns the request (default: <i>Analyze fully</i> + any custom instruction and target language) into a task graph.",
              "<b>Execute</b> – ready tasks run in parallel batches; each agent chooses tools, writes artifacts to SQLite and logs every decision to the trace.",
              "<b>Reflect</b> – after every batch the orchestrator inspects results: classification surprises, QA issues, failures, user amendments.",
              "<b>Finalise</b> – an evaluation step compares what was done with what was asked, and the recording becomes searchable.",
              "<b>Interact</b> – the user reads, corrects, asks, translates, searches across recordings and exports with approval."])]

    # ---------------------------------------------------------------- 5 agents
    S += [H1("5  The agents and how they collaborate")]
    detail = {
        "orchestrator": "Plans, delegates, monitors, re-plans, evaluates. Never touches audio itself.",
        "audio": "Tools: audio_probe, audio_check, audio_profile, audio_split, audio_extract, speech_to_text, speaker_cluster, music_features. Classifies speech/music/mixed, chunk-splits, detects language once and reuses it, marks <i>[unintelligible audio]</i> gaps, clusters speakers.",
        "structure": "Finds topics/subtopics (TextTiling + LLM merge), transitions, recurring topics and relations; every topic carries timestamps and segment ranges.",
        "insight": "Extracts concepts, arguments, examples, Q&A (incl. unanswered), references/statistics, action items; writes four summary levels in any target language; runs free-form analyses with a ReAct tool loop (search_transcript, find_numbers, calculator, get_topics).",
        "translation": "Translates transcripts, topic/insight artifacts, labels, selections and queries while preserving ids, timestamps and verbatim quotes; validates item counts and script; flags uncertain passages; translates only changed lines after corrections.",
        "retrieval": "Indexes transcript chunks and analysis items, rewrites follow-ups, retrieves with hybrid search, answers with citations, verifies grounding, runs QA over all artifacts and assembles reports.",
    }
    S += [table([["Agent", "Responsibility and tools"]] + [[f"<b>{v['name']}</b>", detail.get(k, v["role"])] for k, v in AGENT_INFO.items()], [4 * cm, 13 * cm])]
    S += [H2("Evidence of genuine collaboration (not a fixed chain)"),
          *B(["<b>Typed hand-offs</b>: Audio → Structure → Insight consume each other's saved artifacts; the trace shows each delegation (<font face='DV-B'>Orchestrator → Topic Structure Agent</font>).",
              "<b>Cross-agent repair</b>: Retrieval's QA check flags a problem owned by another agent; the orchestrator creates a repair task for that agent and a re-check (<font face='DV-B'>#fix</font>, <font face='DV-B'>qa_check#2</font>).",
              "<b>Context sharing</b>: user corrections, glossary terms and feedback notes are injected into every later agent prompt; translation reuses the transcript's corrections.",
              "<b>Adaptation by one agent changes the others' work</b>: when the Audio agent classifies a recording as music, the orchestrator drops Structure/Insight tasks and adds <i>music_analysis</i>."])]

    # ---------------------------------------------------------------- 6 tools
    S += [H1("6  Tools")]
    S.append(P(f"{len(REGISTRY)} tools are registered in a typed registry. Agents decide when to call them; the ToolBox wraps every call with timing, structured trace events, transient-error retries with back-off and a fault-injection hook used by the resilience tests."))
    S += [table([["Tool", "Group", "Purpose"]] + [[f"<font face='DV-B'>{n}</font>", esc(t.category or ''), esc(t.description)] for n, t in sorted(REGISTRY.items())], [3.7 * cm, 2.2 * cm, 11.1 * cm])]
    S.append(P("Tool use is genuinely agent-driven in two places: the custom-analysis agent and the QA retrieval agent run a provider-agnostic <b>JSON-action ReAct loop</b> (think → choose tool + args → observe → repeat or finish) with a step budget, and the orchestrator's planner chooses which task types (each bound to tools) to run.", "p"))

    # ---------------------------------------------------------------- 7 RAG
    S += [H1("7  Retrieval-augmented generation with references")]
    S += [*B(["<b>Indexing</b> – transcript is chunked at ≈380 characters / 35 s with segment ranges; topics, concepts, Q&A, statistics and actions are indexed as separate 'analysis' documents. Chunks carry recording id, speaker, language and topic. Index signatures make re-indexing incremental after corrections.",
              "<b>Hybrid retrieval</b> – dense search in ChromaDB fused with SQLite FTS5 keyword hits by Reciprocal-Rank Fusion. If the vector store is unavailable the tool degrades to keyword-only and the trace shows the adaptation.",
              "<b>Query understanding</b> – follow-ups ('and what about regression?') are rewritten into standalone queries using chat history; questions in any language are matched against the recording's language.",
              "<b>Agentic evidence gathering</b> – the retrieval agent may call search, range-lookup and topic tools until it judges evidence sufficient.",
              "<b>Grounded answering</b> – the model sees numbered evidence only, must cite <font face='DV-B'>[n]</font> after each claim, and may answer 'not found'. <b>qa_verify</b> then checks each claim against its evidence, triggers one revision, and removes unsupported sentences. The UI shows confidence, any unverified remainder, and the passages with click-to-play timestamps.",
              "<b>Multi-recording questions</b> – evidence is attributed to its recording title; the offline answerer guarantees at least one passage per recording that has any.",
              "<b>Feedback loop</b> – thumbs-down notes are retrieved and prepended to later prompts for the same recording."])]
    S += [H2("Anti-hallucination controls (summary)"),
          table([["Risk", "Control"], ["Invented timestamps", "LLM output refers to segment <i>indices</i>; timestamps are looked up from the database"], ["Invented quotes", "Each extracted item needs a quote verified by fuzzy match; unverified items dropped or flagged"],
                 ["Invented speech in noise", "Audible-but-unintelligible stretches become <i>[unintelligible audio]</i> segments; low-confidence segments are underlined"], ["Over-confident translation", "Item-count and script-ratio validation; model 'uncertainty notes' shown beside the line"],
                 ["Unanswerable questions", "Relevance threshold + 'not found' path + claim verification"]], [4.5 * cm, 12.5 * cm])]

    # ---------------------------------------------------------------- 8 planning
    S += [H1("8  Dynamic planning and execution")]
    S += [P("The orchestrator is a LangGraph state machine whose state lives in SQLite (runs, tasks, events). That makes runs <b>pausable</b> (awaiting approval/clarification), <b>resumable</b> after a server restart, and <b>amendable</b> while executing."),
          table([["Capability required by the brief", "Mechanism in AudioMind"],
                 ["Plan from the request, not a fixed chain", "LLM planner returns task types + params; deterministic <font face='DV-B'>repair()</font> adds prerequisites (e.g. translate ⇒ transcript), canonical ordering and dependency edges. Rule planner is the fallback when no LLM is available."],
                 ["Dependencies & parallelism", "A task runs when all dependencies are done/skipped; independent tasks run in a thread pool (default 2). QA/index tasks wait for dependencies to <i>finish</i> but still run on partial success."],
                 ["Progress tracking", "Per-task status, attempts and fractional progress; run-level progress bar; every tool call and decision logged in <i>run_events</i> and streamed to the UI."],
                 ["Skip unnecessary work", "Tasks whose artifact already exists (same params, not stale) are marked <i>skipped – reusing…</i>; narrow requests only add the missing tasks."],
                 ["Adapt to changed requirements", "Amendments typed mid-run are merged by re-planning: finished tasks stay, obsolete pending ones are cancelled, new ones inserted. Ambiguous requests produce a clarifying question instead of guesses."],
                 ["Retries & failure handling", "Retriable errors get exponential back-off (honouring Retry-After); chunk size shrinks on payload errors; failed tasks block only their dependents; 'Retry failed tasks' reruns just those."],
                 ["Adaptation to discovered facts", "After validation the plan is reshaped for music/mixed audio; QA findings become targeted repair tasks (max one per task, to avoid loops)."],
                 ["Evaluate the final output", "Deterministic QA metrics (coverage, monotonic timestamps, verified-item share, summary spot-check) and an LLM/heuristic evaluation comparing result with request."]],
                [4.6 * cm, 12.4 * cm])]
    S += [P("Excerpt of a real execution trace (clean lecture, offline mode) – planning, delegation and results:", "h2"),
          Preformatted(trace_text("s1_clean_lecture", ("request", "plan", "plan_task", "delegate", "result", "final"), 30), st["code"])]

    # ---------------------------------------------------------------- 9 HITL
    S += [H1("9  Human-in-the-loop")]
    S += [*B(["<b>Review checkpoint</b> – 'Pause for my review' inserts an approval task after transcription. The run waits (surviving restarts) while the user edits any line; later agents use the corrected text.",
              "<b>Corrections</b> – double-click a line to edit; only the analyses that depend on the transcript are marked stale and re-run (incremental translation re-translates only changed lines).",
              "<b>Approvals</b> – report generation in a run needs explicit approval (format selectable); the report designer shows a block-by-block preview where sections can be unticked or edited before export.",
              "<b>Clarification</b> – ambiguous requests ('translate it') pause with a question.",
              "<b>Feedback</b> – 👍/👎 with a note; notes shape later answers for that recording.",
              "<b>Speaker names, tags, folders, titles</b> are all user-editable."])]
    S += shot("03_agents_complete", caption="Figure 2 – Agent-activity panel: orchestrator's understanding, task graph with reasons and dependencies, per-task tool calls, live trace (top part of the page shown).")

    # ---------------------------------------------------------------- 10 UI
    S.append(PageBreak())
    S += [H1("10  User interface (screenshots from the running application)")]
    for name, cap in [("01_dashboard", "Figure 3 – Dashboard: drag-and-drop upload with focus instructions, target language and review checkpoint; one-click bundled samples."),
                      ("05_transcript", "Figure 4 – Transcript synced with the waveform player; topic regions are coloured on the waveform; click any timestamp to seek; double-click to correct."),
                      ("04_overview", "Figure 5 – Overview: summary levels, regeneration controls (type, depth, focus, language), custom instruction box, QA scorecard."),
                      ("06_topics", "Figure 6 – Topic breakdown with timeline, subtopics, related topics and transitions."),
                      ("07_insights", "Figure 7 – Extracted insights; each item is shown with its verified verbatim quote and a timestamp."),
                      ("08_chat", "Figure 8 – Grounded chat: answer, confidence, numbered sources with timestamps, feedback buttons, reasoning trace."),
                      ("10_export", "Figure 9 – Report designer: choose sections, preview blocks, edit/untick, approve and download PDF/DOCX/TXT."),
                      ("12_search", "Figure 10 – Cross-recording search."), ("13_mobile", "Figure 11 – Responsive layout (mobile width).")]:
        S += shot(name, width=15.5 * cm if name != "13_mobile" else 6.2 * cm, max_h=16.5 * cm, caption=cap)

    # ---------------------------------------------------------------- 11 traces
    S += [PageBreak(), H1("11  Execution traces")]
    S += [P("Full JSON traces for every evaluation run are saved in <font face='DV-B'>docs/traces/</font>. Excerpts showing the agentic behaviours the brief asks for:")]
    for name, title, kinds in [("s9_amend_and_review", "Human checkpoint + mid-run amendment (S9): the run pauses, the user adds a request, the orchestrator re-plans, then continues after approval", ("request", "plan", "approval_needed", "amend", "info", "approval", "replan", "final")),
                               ("s10_transient_fault", "Transient tool failure recovered by retry (S10)", ("retry", "tool_error", "error", "warn", "adapt", "result", "final")),
                               ("s10_permanent_fault", "Permanent failure: dependents blocked, honest final status (S10)", ("error", "skip", "retry", "final")),
                               ("s6_music", "Music recording: orchestrator drops speech-only tasks and adds music analysis (S6)", ("plan", "adapt", "replan", "decision", "skip", "result", "final"))]:
        t = trace_text(name, kinds, 22)
        if t:
            S += [H2(title), Preformatted(t, st["code"])]

    # ---------------------------------------------------------------- 12 evaluation
    S += [PageBreak(), H1("12  Evaluation")]
    if R:
        mode_txt = ("<b>Mode: OFFLINE.</b> These results were produced without any LLM or speech-to-text API. Speech-to-text for the bundled samples is served from their generated ground-truth sidecars, so <b>WER and timestamp error are trivially ≈0 and say nothing about Whisper</b>; "
                    "topic/insight/summary quality reflects the extractive heuristics, not an LLM. What the offline run <i>does</i> establish is that planning, tool use, grounding checks, recovery, human checkpoints, exports and search behave correctly end-to-end. "
                    "Re-run <font face='DV-B'>python scripts/evaluate.py</font> with a key to obtain real-model numbers") if MODE == "offline" else \
            f"<b>Mode: LIVE</b> – {R['provider']['label']}; embeddings: {R['embeddings']}."
        S += [P(mode_txt), P(f"Test material: five generated recordings with exact ground truth (clean lecture, noisy lecture with an unintelligible gap, two-speaker interview, Spanish lecture, synthetic song at 100 BPM in A minor) produced by <font face='DV-B'>scripts/make_samples.py</font> using eSpeak-NG. "
                             f"Run on {R['generated']}. <b>{R['summary']['scenarios_passed']}/{R['summary']['scenarios']} scenarios and {R['summary']['checks_passed']}/{R['summary']['checks']} checks passed.</b> In addition, 44 pytest tests cover audio tools, pipeline, agentic behaviour, translation (scripted LLM) and exports.")]
        rows = [["#", "Scenario", "Result", "Key metrics"]]
        for s in R["scenarios"]:
            m = ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in list(s["metrics"].items())[:6] if not isinstance(v, (list, dict)))
            rows.append([str(s["id"]), f"<b>{esc(s['title'])}</b><br/>{esc(s['goal'])}", "PASS" if s["passed"] else "<font color='#b3261e'><b>FAIL</b></font>", esc(m)])
        S += [table(rows, [.9 * cm, 6.3 * cm, 1.5 * cm, 8.3 * cm])]
        S += [H2("Check-level results")]
        rows = [["Scenario", "Check", "OK", "Detail"]]
        for s in R["scenarios"]:
            for c in s["checks"]:
                rows.append([f"S{s['id']}", esc(c["name"]), "✓" if c["ok"] else "✗", esc(c["detail"])[:110]])
        S += [table(rows, [1.0 * cm, 8.2 * cm, .8 * cm, 7 * cm])]
        if R.get("tool_stats"):
            S += [H2("Tool reliability across all evaluation runs"), table([["Tool", "Calls", "Succeeded", "Success rate"]] + [[n, str(v["calls"]), str(v["ok"]), f"{100 * v['ok'] / max(1, v['calls']):.0f} %"] for n, v in sorted(R["tool_stats"].items())], [6 * cm, 3 * cm, 3 * cm, 3 * cm])]
            S += [P("Failures in this table are the <i>deliberately injected</i> faults of scenario 10; the orchestrator retried or degraded as designed.", "small")]
        S += [H2("What the evaluation found during development"),
              *B(["A real deadlock: amending a run that was paused at an approval checkpoint made the dispatch/reflect loop spin until LangGraph's recursion limit. Found by scenario 9, fixed in the dispatcher, locked in by a regression test.",
                  "Speaker clustering falsely split a single-speaker lecture (silhouette 0.22) – the acceptance threshold was raised to 0.35 (interview scores 0.64).",
                  "A transcription run in which every chunk failed was reported as 'completed' because gap markers counted as output – now a retriable error.",
                  "Key estimation reports the relative major (C major) for the A-minor test song – a well-known ambiguity of chroma-profile methods; the check accepts the relative key and the limitation is documented."])]
    S += [H2("Metrics defined")]
    S += [table([["Metric", "Definition"], ["WER", "Word-level Levenshtein distance between ground-truth and produced transcript ÷ reference words (punctuation/case ignored)"], ["Timestamp error", "Mean |start<sub>truth</sub> − start<sub>produced</sub>| over aligned segments"],
                 ["Boundary recall/precision", "Share of true topic starts (resp. found starts) within ±5 s of a found (resp. true) start"], ["Grounded %", "Share of extracted items whose quote occurs in the cited segment"],
                 ["Retrieval hit-rate", "Answerable questions whose citations contain all expected evidence phrases"], ["Correct abstention", "Unanswerable questions answered 'not found' with no citations"],
                 ["Assignment accuracy", "Speaker labels matching ground truth under best cluster→name mapping"], ["Tool success rate", "Successful ÷ total calls recorded in traces (includes injected faults)"]], [4 * cm, 13 * cm])]

    # ---------------------------------------------------------------- 13 comparison
    S += [H1("13  Why this is better than a chatbot or a fixed workflow")]
    S += [table([["Aspect", "Plain chatbot", "Fixed pipeline", "AudioMind"],
                 ["Hears audio", "No", "Yes", "Yes – chunked, timestamped, language-aware"], ["Request-specific work", "Whatever you paste", "Always runs every step", "Plans only what is needed; reuses finished work"],
                 ["Changes of mind mid-run", "Starts over", "Must restart", "Re-plans, keeps finished tasks"], ["Tool failure", "Hallucinates or stops", "Crashes / silent gaps", "Retries, degrades, blocks dependents, says so"],
                 ["Evidence", "Plausible text", "None", "Quote-verified items, [n] citations, abstention"], ["Different audio types", "N/A", "One path", "Music vs speech paths chosen after analysing the signal"],
                 ["Human control", "Chat only", "None", "Review checkpoint, approvals, corrections, feedback"], ["Auditability", "None", "Logs", "Visible plan, per-task tool calls, replayable traces"]], [3.4 * cm, 3.2 * cm, 3.6 * cm, 6.8 * cm])]

    # ---------------------------------------------------------------- 14 limitations
    S += [H1("14  Limitations")]
    S += [*B(["<b>Offline evaluation only in this build environment</b> – real WER, translation and abstractive-summary quality were not measured here (see §12).",
              "Speaker diarisation is signal-based and experimental: overlapping speech, similar voices and more than ~4 speakers degrade it; names are not inferred.",
              "Music analysis (tempo/key/structure) is estimated by DSP; key can be off by relative major/minor; instruments are not identified; sung-lyric recognition by Whisper is error-prone.",
              "Translation depends on the chosen LLM; rare languages and domain terms may be wrong – uncertain lines are flagged, not corrected. No voice-preserving dubbing.",
              "Single user, no authentication; designed for local or private-network use. Uploads are never exposed publicly, but a shared deployment needs an auth layer.",
              "Very long recordings are processed in 10-minute chunks; cross-chunk topic merges use an LLM pass and may miss subtle recurrences.",
              "Free-tier rate limits can slow long recordings (handled by back-off, not eliminated). Fault injection is a testing aid and is enabled by default for demonstration (disable with <font face='DV-B'>AUDIOMIND_FAULT_INJECTION=0</font>)."])]
    S += [H1("15  Future improvements")]
    S += [*B(["Streaming/live transcription and incremental analysis while a meeting is in progress.", "Neural diarisation (e.g. pyannote) behind the same tool interface; speaker-name inference with user confirmation.",
              "TTS dubbing agent consuming the already time-aligned translation (opt-in, with explicit consent for any voice cloning).", "Per-user accounts, sharing and role-based access; encrypted storage.",
              "Calendar/Slack/Notion tools so approved action items can be pushed to external systems (each gated by approval).", "Active learning from feedback: fine-tune retrieval ranking and prompts per user.", "Evaluation set with real recordings and human-rated summaries."])]

    # ---------------------------------------------------------------- 16 ack
    S += [H1("16  Acknowledgements, third-party components and data")]
    S += [table([["Component", "Use", "Licence / note"], ["Groq API; Whisper large-v3 (OpenAI); Llama 3.3 (Meta); GPT-OSS (OpenAI)", "Speech-to-text and chat models (user supplies key)", "Provider terms apply; no keys are shipped"],
                 ["LangGraph / LangChain-core", "Orchestrator state machine", "MIT"], ["ChromaDB", "Vector store", "Apache-2.0"], ["fastembed + paraphrase-multilingual-MiniLM-L12-v2", "Optional multilingual embeddings", "Apache-2.0 (model downloaded on first use)"],
                 ["FastAPI, Uvicorn, Starlette, httpx, python-dotenv", "API server and clients", "MIT / BSD"], ["fpdf2, python-docx", "PDF / DOCX generation", "LGPL-3 / MIT"], ["React, Vite, TypeScript, Fontsource Fraunces & Inter", "UI", "MIT / OFL"],
                 ["DejaVu Sans, GNU FreeSans", "Embedded fonts for multilingual PDF export", "Bitstream Vera-style / GPL-with-font-exception"], ["eSpeak-NG", "Generates the synthetic sample recordings (not a runtime dependency)", "GPL-3 (used as a tool; outputs are the bundled samples)"],
                 ["ReportLab, Pillow, Playwright", "Build-time: this report and screenshots", "BSD / HPND / Apache-2.0"]], [6.2 * cm, 6 * cm, 4.8 * cm])]
    S += [P("The bundled sample recordings are synthetic (speech synthesised by eSpeak-NG, music synthesised with numpy) and contain no third-party recordings. No external datasets were used.", "small")]

    # ---------------------------------------------------------------- 17 reproduce
    S += [H1("17  Reproducing the results")]
    S += [Preformatted("python run.py                       # installs, starts at http://127.0.0.1:8000, opens the browser\n# add GROQ_API_KEY to .env for real transcription/translation, then restart\npython run.py --test               # 44 automated tests (offline)\npython scripts/evaluate.py         # the 11 scenarios (live if a key is set)\nnode scripts/capture_screenshots.mjs\npython scripts/build_report.py     # regenerates this PDF", st["code"])]

    def foot(c, d):
        c.saveState(); c.setFont("DV", 7); c.setFillColor(MUT)
        c.drawString(2 * cm, 1.0 * cm, "AudioMind – Technical Report"); c.drawRightString(A4[0] - 2 * cm, 1.0 * cm, f"{d.page}")
        c.restoreState()
    doc.build(S, onFirstPage=foot, onLaterPages=foot)
    print("wrote", out, out.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    build()
