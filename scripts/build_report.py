#!/usr/bin/env python3
"""Builds docs/AudioMind_Technical_Report.pdf (plain Times report) from docs/evaluation_results.json, docs/traces and docs/screenshots.
    python scripts/evaluate.py && node scripts/capture_screenshots.mjs && python scripts/build_report.py      (needs requirements-dev.txt)"""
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
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle  # noqa: E402

from audiomind.tools import builtin  # noqa: E402,F401
from audiomind.tools.registry import REGISTRY  # noqa: E402

DOCS = ROOT / "docs"
SHOTS = DOCS / "screenshots"
R = json.loads((DOCS / "evaluation_results.json").read_text())
MODE = R.get("mode", "offline")

BLACK = colors.black
base = dict(fontName="Times-Roman", textColor=BLACK)
st = {
    "title": ParagraphStyle("t", fontName="Times-Bold", fontSize=22, leading=28, alignment=TA_CENTER, spaceAfter=8, textColor=BLACK),
    "sub": ParagraphStyle("s", fontSize=12, leading=16, alignment=TA_CENTER, spaceAfter=4, **base),
    "h": ParagraphStyle("h", fontName="Times-Bold", fontSize=15, leading=19, spaceBefore=16, spaceAfter=6, textColor=BLACK, keepWithNext=1),
    "h2": ParagraphStyle("h2", fontName="Times-Bold", fontSize=12, leading=16, spaceBefore=8, spaceAfter=3, textColor=BLACK, keepWithNext=1),
    "p": ParagraphStyle("p", fontSize=12, leading=16.5, alignment=TA_JUSTIFY, spaceAfter=7, **base),
    "b": ParagraphStyle("b", fontSize=12, leading=16.5, leftIndent=18, bulletIndent=4, spaceAfter=3, alignment=TA_JUSTIFY, **base),
    "cell": ParagraphStyle("c", fontSize=10.5, leading=13.5, **base),
    "cellb": ParagraphStyle("cb", fontName="Times-Bold", fontSize=10.5, leading=13.5, textColor=BLACK),
    "cap": ParagraphStyle("cap", fontSize=10.5, leading=13, alignment=TA_CENTER, spaceAfter=10, **base),
    "code": ParagraphStyle("code", fontName="Courier", fontSize=7.4, leading=9.2, textColor=BLACK),
}
P = lambda t: Paragraph(t, st["p"])  # noqa: E731
H = lambda t: Paragraph(t, st["h"])  # noqa: E731
H2 = lambda t: Paragraph(t, st["h2"])  # noqa: E731
BL = lambda items: [Paragraph(i, st["b"], bulletText="•") for i in items]  # noqa: E731
esc = lambda s: str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")  # noqa: E731


def table(rows, widths):
    data = [[Paragraph(str(c), st["cellb"] if i == 0 else st["cell"]) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEABOVE", (0, 0), (-1, 0), 0.8, BLACK), ("LINEBELOW", (0, 0), (-1, 0), 0.5, BLACK), ("LINEBELOW", (0, -1), (-1, -1), 0.8, BLACK),
                           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3), ("LEFTPADDING", (0, 0), (-1, -1), 3)]))
    return [t, Spacer(1, 8)]


def shot(name, caption, width=14.5 * cm, max_h=15 * cm):
    f = SHOTS / f"{name}.png"
    if not f.exists():
        return []
    im = PILImage.open(f)
    w, h = im.size
    ratio = h / w
    if ratio * width > max_h:
        keep = int(w * max_h / width)
        tmp = Path(tempfile.mkdtemp()) / f"{name}.png"
        im.crop((0, 0, w, keep)).save(tmp)
        f, ratio = tmp, keep / w
    return [KeepTogether([Image(str(f), width=width, height=width * ratio), Paragraph(caption, st["cap"])])]


def diagram():
    d = Drawing(15.5 * cm, 9.2 * cm)
    def box(x, y, w, h, text, size=9):
        d.add(Rect(x, y, w, h, fillColor=None, strokeColor=BLACK, strokeWidth=0.8))
        for i, line in enumerate(text.split("\n")):
            d.add(String(x + w / 2, y + h / 2 + (len(text.split("\n")) - 1) * 5 - i * 11 - 3, line, fontName="Times-Roman", fontSize=size, textAnchor="middle"))
    def arrow(x1, y1, x2, y2):
        d.add(Line(x1, y1, x2, y2, strokeColor=BLACK, strokeWidth=0.8))
        d.add(Polygon([x2, y2, x2 - 3, y2 + 5, x2 + 3, y2 + 5], fillColor=BLACK, strokeColor=BLACK))
    W = 15.5 * cm
    box(0, 8.1 * cm, W, 1.0 * cm, "React + TypeScript web interface")
    arrow(W / 2, 8.1 * cm, W / 2, 7.55 * cm)
    box(0, 6.55 * cm, W, 1.0 * cm, "FastAPI server (REST API, audio streaming, file validation)")
    arrow(W / 2, 6.55 * cm, W / 2, 6.0 * cm)
    box(0, 4.7 * cm, W, 1.3 * cm, "Orchestrator agent (LangGraph: plan -> dispatch -> reflect -> finalize)\nstate stored in SQLite so runs can pause, resume and be changed")
    names = ["Audio and\nTranscription", "Topic\nStructure", "Insight and\nSummary", "Translation\nand Language", "Knowledge\nand QA (RAG)"]
    gw, gap = 2.85 * cm, 0.3125 * cm
    for i, n in enumerate(names):
        x = i * (gw + gap)
        arrow(x + gw / 2, 4.7 * cm, x + gw / 2, 4.2 * cm)
        box(x, 3.2 * cm, gw, 1.0 * cm, n, 8.5)
        arrow(x + gw / 2, 3.2 * cm, x + gw / 2, 2.7 * cm)
    box(0, 1.6 * cm, W, 1.1 * cm, "Tool layer (19 tools, each call traced, retried on transient errors)")
    for i, n in enumerate(["SQLite + FTS5", "ChromaDB vectors", "Groq / OpenAI-compatible\nLLM and speech-to-text", "Audio and export files"]):
        sw, sg = 3.5 * cm, (15.5 * cm - 4 * 3.5 * cm) / 3
        x = i * (sw + sg)
        arrow(x + sw / 2, 1.6 * cm, x + sw / 2, 1.1 * cm)
        box(x, 0.0, sw, 1.1 * cm, n, 8.5)
    return d


def trace(name, kinds, limit):
    f = DOCS / "traces" / f"{name}.json"
    if not f.exists():
        return []
    d = json.loads(f.read_text())
    t0 = d["created_at"]
    lines = [f"[{e['ts'] - t0:5.1f}s] {(e.get('agent') or 'system')[:12]:<12} {e['message'][:105]}" for e in d["events"] if e["kind"] in kinds]
    if len(lines) > limit:
        lines = lines[:limit - 1] + [f"... ({len(lines) - limit + 1} more events)"]
    txt = "\n".join(lines)
    for a, b in (("→", "->"), ("←", "<-"), ("✓", "OK"), ("✗", "x"), ("…", "..."), ("“", '"'), ("”", '"'), ("’", "'"), ("–", "-")):
        txt = txt.replace(a, b)
    txt = txt.encode("latin-1", "replace").decode("latin-1")
    return [Preformatted(txt, st["code"]), Spacer(1, 8)]


def build():
    out = DOCS / "AudioMind_Technical_Report.pdf"
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=2.5 * cm, rightMargin=2.5 * cm, topMargin=2.5 * cm, bottomMargin=2.3 * cm, title="AudioMind - Technical Report", author="")
    S = [Spacer(1, 5 * cm), Paragraph("AudioMind", st["title"]), Paragraph("An Agentic AI Application for Understanding, Structuring, Translating and Querying Audio", st["sub"]), Spacer(1, 10),
         Paragraph("Technical Report", st["sub"]), Paragraph("THA 3 - LLM: Design and Development of an Agentic AI Application", st["sub"]), Spacer(1, 12),
         Paragraph("Source code: https://github.com/JonathanRSam/AudioMind", st["sub"]), PageBreak()]

    # 1
    S += [H("1. Problem Statement and Motivation"),
          P("Spoken content such as lectures, interviews, meetings and songs is hard to use once it has been recorded. It cannot be skimmed or searched, it is difficult to quote exactly, and people who speak another language cannot use it. "
            "A plain transcription tool gives one long block of text. A general chatbot can summarise text that is pasted into it, but it cannot hear audio, it cannot show where an answer came from, and it often invents details when it is unsure."),
          P("AudioMind addresses this. The user uploads an audio file, and a team of cooperating AI agents transcribes it, finds its topics, extracts important information, translates it, and answers questions about it. "
            "Every answer points back to the exact timestamp in the recording, and the user can see every step the agents take.")]
    S += [H("2. Target Users")]
    S += table([["User", "Need", "How AudioMind helps"],
                ["Students", "Revise long lectures and find where a concept was explained", "Sectioned summaries, topic timeline, definitions, click-to-seek transcript, cited Q&A"],
                ["Researchers and journalists", "Quote interviews accurately and compare recordings", "Speaker-labelled transcript, verified quotes, search and questions across recordings"],
                ["Teams", "Action items and decisions from meetings", "Action-item extraction and approved PDF/DOCX export"],
                ["Non-native listeners", "Understand content in another language", "Translation of transcript, topics, key information and summaries"],
                ["Music listeners", "Understand a song", "Tempo, key estimate, structure, lyrics and mood"]], [3.4 * cm, 5.4 * cm, 7.2 * cm])

    # 3
    S += [H("3. Requirement Understanding and Follow-up Questions"),
          P("The project guidelines require retrieval with references, at least three collaborating agents, at least three tools, dynamic planning, human-in-the-loop control and a documented evaluation. "
            "Before designing the system, the following clarification questions were raised. Since they could not be answered in advance, each one was given a clear default that is visible in the product.")]
    S += table([["Question", "Decision taken"],
                ["Which model provider and cost is acceptable?", "An OpenAI-compatible client with Groq (free tier) as the default: Whisper large-v3 for speech-to-text and Llama 3.3 / GPT-OSS for text. The API key is read only from environment variables."],
                ["What if no key or internet is available?", "An offline mode runs the bundled samples with simple extractive methods and clearly says what it cannot do (for example translation)."],
                ["How long can a recording be?", "Up to 4 hours or 500 MB by default. Long audio is split into chunks and timestamps are kept absolute."],
                ["What counts as an unsupported claim?", "Any extracted item or answer sentence that cannot be matched to the transcript. These are removed, flagged, or revised once."],
                ["How reliable is speaker separation?", "Not fully. It is offered as an experimental feature, shows its confidence, and users can rename speakers."],
                ["Is voice-preserving dubbing required?", "No. It is not built and not claimed."],
                ["What needs human approval?", "Report export and the optional transcript-review checkpoint."]], [5 * cm, 11 * cm])

    # 4
    S += [H("4. System Architecture"), Spacer(1, 4), diagram(), Paragraph("Figure 1. System architecture", st["cap"]),
          P("The web interface talks to a FastAPI server. The server starts runs of the orchestrator, which is implemented as a LangGraph state machine. The orchestrator hands tasks to five specialist agents, "
            "and the agents do their work only through registered tools. Results are stored in SQLite (data, run state and full-text search) and ChromaDB (vector search).")]
    S += [H2("Technology used")]
    S += table([["Part", "Technology"],
                ["Interface", "React 18, TypeScript, Vite"], ["Server", "Python, FastAPI, Uvicorn"], ["Orchestration", "LangGraph"], ["Storage", "SQLite with FTS5, ChromaDB"],
                ["Models", "Groq API: Whisper large-v3 (speech-to-text), Llama 3.3 70B / GPT-OSS (text); any OpenAI-compatible API also works"],
                ["Embeddings", "fastembed multilingual MiniLM (optional) with a built-in lexical fallback"], ["Audio processing", "ffmpeg and numpy"], ["Reports", "fpdf2, python-docx"]], [4 * cm, 12 * cm])
    S += [H2("Workflow")] + BL(["The user uploads a file. Its type, size and decodability are validated and its quality (loudness, noise, clipping) is measured.",
                                "The orchestrator turns the request into a graph of tasks with dependencies.",
                                "Ready tasks run, in parallel when they are independent. Each agent chooses its tools and saves its results.",
                                "After each step the orchestrator checks the results and changes the plan if needed.",
                                "At the end it evaluates whether the result matches the request. The user can then read, correct, ask, translate, search and export."])

    # 5
    S += [H("5. Agents and How They Collaborate")]
    S += table([["Agent", "Role"],
                ["Orchestrator", "Understands the request, plans the task graph, delegates, monitors, re-plans and evaluates the final result."],
                ["Audio and Transcription", "Validates audio, classifies it as speech, music or mixed, splits long files, transcribes with timestamps, detects language, marks unintelligible parts and separates speakers."],
                ["Topic Structure", "Finds topics and subtopics with timestamps, transitions between topics, and topics that recur."],
                ["Insight and Summary", "Extracts concepts, arguments, examples, questions and answers (including unanswered ones), statistics and action items; writes quick, detailed, sectioned and key-takeaway summaries; handles free-form instructions."],
                ["Translation and Language", "Translates transcripts, topics, insights, summaries and selected passages while keeping timestamps and structure; flags uncertain translations."],
                ["Knowledge Retrieval and QA", "Builds the search index, retrieves evidence, answers with citations, checks the answer against the evidence, runs quality checks and builds reports."]], [4.2 * cm, 11.8 * cm])
    S += [P("The agents genuinely depend on each other. The Topic Structure and Insight agents use the transcript produced by the Audio agent. If the quality check by the Retrieval agent finds a problem in another agent's output, "
            "the orchestrator creates a repair task for that agent and a re-check. If the Audio agent finds that the file is music, the orchestrator removes the speech-only tasks and adds a music-analysis task. "
            "User corrections and feedback are passed into the prompts of all later agents.")]

    # 6
    S += [H("6. Tools")]
    S += [P("The system registers 19 tools. Agents decide which to call, and every call is logged with its duration and result, and retried with back-off on temporary errors. "
            "Two agents choose tools freely in a loop (think, pick a tool, observe, repeat): the custom-analysis agent and the question-answering retrieval agent.")]
    S += table([["Tool", "Purpose"]] + [[n, esc(t.description)] for n, t in sorted(REGISTRY.items())], [4 * cm, 12 * cm])

    # 7
    S += [H("7. Retrieval-Augmented Generation (RAG) with References")]
    S += BL(["<b>Indexing.</b> The transcript is cut into chunks of about 35 seconds that remember their segment range and speaker. Topics, concepts, questions, statistics and action items are indexed too.",
             "<b>Retrieval.</b> Vector search (ChromaDB) and keyword search (SQLite FTS5) are combined with reciprocal-rank fusion. If the vector store fails, the system falls back to keyword search and records this in the trace.",
             "<b>Follow-up questions</b> are rewritten into standalone questions using the chat history, and questions can be asked in any language.",
             "<b>Answering.</b> The model sees only numbered evidence passages and must cite them as [n]. A second step checks every claim against its evidence, revises once, and removes what is unsupported. If nothing relevant is found, the answer says so.",
             "<b>References.</b> Each citation shows the recording, the time range and the original text, and clicking it plays the audio from that point.",
             "<b>No unsupported claims.</b> The model refers to segment numbers rather than inventing timestamps. Each extracted item needs a quote that is verified against the transcript. Unintelligible stretches are marked instead of guessed."])

    # 8
    S += [H("8. Dynamic Planning and Execution")]
    S += [P("The plan is not a fixed sequence of model calls. The orchestrator builds it from the request and changes it while it runs.")]
    S += BL(["<b>Dependencies and progress.</b> A task runs only when its dependencies are finished. Independent tasks run in parallel. Each task has a status, attempt count and progress value, all visible in the interface.",
             "<b>Skipping unnecessary work.</b> If a result already exists and is still valid, the task is marked as reused instead of repeated. A request such as \"extract every statistic\" does not redo transcription.",
             "<b>Changed requirements.</b> The user can type a new instruction while a run is active. The orchestrator re-plans, keeps finished work, cancels what is no longer needed and adds new tasks. Unclear requests produce a clarifying question.",
             "<b>Retries and failures.</b> Temporary errors are retried with increasing delay. If a task fails permanently, only the tasks that depend on it are blocked, the run reports the failure honestly, and \"Retry failed tasks\" repeats only that work.",
             "<b>Adapting to what is discovered.</b> After the audio is analysed, the plan is changed for music. Quality-check problems become targeted repair tasks.",
             "<b>Evaluating the output.</b> Automatic checks measure transcript and topic coverage, timestamp consistency and the share of verified items, and the orchestrator compares the outcome with the original request."])
    S += [H2("Example trace: full analysis of a lecture")] + trace("s1_clean_lecture", ("request", "plan", "delegate", "result", "final"), 24)

    # 9
    S += [H("9. Human-in-the-Loop")]
    S += BL(["<b>Review checkpoint.</b> The user can ask the agents to pause after transcription so the transcript can be reviewed and corrected before analysis continues.",
             "<b>Corrections.</b> Any transcript line can be edited. Only the analyses that depend on that text are marked out of date and re-run, and only the changed lines are re-translated.",
             "<b>Approvals.</b> Exporting a report requires approval. The report preview lets the user untick or edit each block before the file is created.",
             "<b>Feedback.</b> Thumbs up or down with a note on any answer. The notes are used in later answers for that recording.",
             "<b>Other control.</b> Speakers can be renamed, and titles, tags and folders can be edited."])

    # 10 screenshots
    S += [H("10. Screenshots of the Application")]
    S += shot("01_dashboard", "Figure 2. Dashboard with upload, options and sample recordings")
    S += shot("03_agents_complete", "Figure 3. Agent activity: the plan, task dependencies, tool calls and live trace")
    S += shot("05_transcript", "Figure 4. Transcript synchronised with the audio player; topics are shown on the waveform")
    S += shot("04_overview", "Figure 5. Summaries and quality check scores")
    S += shot("07_insights", "Figure 6. Extracted insights, each with a verified quote and timestamp")
    S += shot("08_chat", "Figure 7. Question answering with citations")
    S += shot("10_export", "Figure 8. Report preview and approval before export")

    # 11 traces
    S += [H("11. Execution Traces")]
    S += [P("Complete traces of every evaluation run are included in the project (docs/traces). The excerpts below show planning changes and recovery.")]
    S += [H2("Pause for review, change of request, then approval")] + trace("s9_amend_and_review", ("request", "plan", "approval_needed", "amend", "approval", "final"), 14)
    S += [H2("A tool fails once and is retried")] + trace("s10_transient_fault", ("retry", "error", "result", "final"), 10)
    S += [H2("A tool fails permanently")] + trace("s10_permanent_fault", ("error", "skip", "final"), 10)
    S += [H2("A music file changes the plan")] + trace("s6_music", ("plan", "adapt", "decision", "skip", "final"), 12)

    # 12 evaluation
    S += [H("12. Evaluation")]
    S += [P(f"Eleven test scenarios were run on five audio files with known correct answers (a clean lecture, a noisy lecture with an unintelligible section, a two-speaker interview, a Spanish lecture and a synthetic song), "
            f"plus 44 automated tests. {R['summary']['scenarios_passed']} of {R['summary']['scenarios']} scenarios and {R['summary']['checks_passed']} of {R['summary']['checks']} individual checks passed.")]
    if MODE == "offline":
        S += [P("<b>Important note on how these results were produced.</b> The environment in which the project was built could not reach any language-model or speech-to-text service, so the evaluation ran in the built-in offline mode. "
                "In this mode the transcripts of the sample files are taken from their known correct text, so the word error rate and timestamp error shown below are not a measurement of Whisper. Topics, insights and summaries come from simple extractive methods rather than a language model. "
                "The evaluation therefore shows that the planning, tool use, citation checking, failure recovery, human checkpoints, exports and search work correctly, but it does not measure the quality of the language models. "
                "Running scripts/evaluate.py with a Groq key repeats the same scenarios with the real models.")]
    rows = [["No.", "Scenario", "Result", "Main metrics"]]
    for s in R["scenarios"]:
        m = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in list(s["metrics"].items())[:5] if not isinstance(v, (list, dict)))
        rows.append([s["id"], esc(s["title"]), "Pass" if s["passed"] else "Fail", esc(m)])
    S += table(rows, [1.1 * cm, 4.9 * cm, 1.4 * cm, 8.6 * cm])
    S += [H2("What each scenario checks")] + BL([f"<b>{s['id']}. {esc(s['title'])}:</b> {esc(s['goal'])}" for s in R["scenarios"]])
    S += [H2("Problems found by the evaluation")] + BL(["Changing the request while a run was paused for approval made the orchestrator loop until it crashed. This was fixed and a test was added.",
                                                        "Speaker separation wrongly split a one-speaker lecture into two. The acceptance threshold was raised.",
                                                        "A transcription run in which every chunk failed was reported as completed. It is now reported as failed.",
                                                        "The key estimate for the test song (A minor) came out as C major, its relative major. This is a known weakness of the method and is listed as a limitation."])
    S += [H2("Metrics")] + BL(["Word error rate: word-level edit distance divided by the number of reference words.",
                               "Timestamp error: average difference between true and produced segment start times.",
                               "Topic boundary recall: share of true topic starts found within 5 seconds.",
                               "Retrieval hit rate: share of answerable questions whose citations contain the expected evidence.",
                               "Correct abstention: share of unanswerable questions that were declined without citations.",
                               "Tool success rate: successful calls divided by all calls in the traces (this includes deliberately injected failures)."])

    # 13
    S += [H("13. Why This Is Better Than a Chatbot or a Fixed Workflow")]
    S += table([["Aspect", "Chatbot", "Fixed workflow", "AudioMind"],
                ["Understands audio", "No", "Yes", "Yes, in chunks with timestamps"],
                ["Work done", "Only what is pasted", "Every step every time", "Only what the request needs; finished work is reused"],
                ["User changes request", "Starts again", "Must restart", "Re-plans and keeps finished work"],
                ["A tool fails", "Guesses or stops", "Crashes or leaves gaps", "Retries, falls back, blocks only dependent tasks and says so"],
                ["Evidence", "None", "None", "Verified quotes, citations and refusal when unsure"],
                ["Speech or music", "Not applicable", "One path", "Chooses the path after analysing the audio"],
                ["User control", "Chat only", "None", "Review, corrections, approvals, feedback"],
                ["Transparency", "None", "Logs", "Visible plan, tool calls and traces"]], [3.2 * cm, 3 * cm, 3.6 * cm, 6.2 * cm])

    # 14, 15
    S += [H("14. Limitations")] + BL(["The evaluation in this report was run offline, so real transcription accuracy, translation quality and summary quality are not measured here.",
                                      "Speaker separation is signal-based and experimental. Overlapping speech and similar voices reduce accuracy, and speakers are not named automatically.",
                                      "Music tempo, key and structure are estimates, instruments are not identified, and lyrics recognised from singing can contain errors.",
                                      "Translation depends on the chosen model. Rare languages and technical terms may be wrong, although uncertain lines are flagged.",
                                      "There are no user accounts. A shared password can protect a deployment, but the system is meant for personal or small-team use.",
                                      "The free hosting plan sleeps when idle and does not keep uploads after a restart. Free model tiers have rate limits that can slow long recordings.",
                                      "Voice-preserving dubbing is not implemented."])
    S += [H("15. Possible Improvements")] + BL(["Live transcription and analysis during a meeting.", "Neural speaker separation and optional speaker name suggestions.",
                                                 "Text-to-speech dubbing built on the existing time-aligned translation.", "User accounts, sharing and persistent storage.",
                                                 "Sending approved action items to tools such as calendars or task managers.", "A larger evaluation set of real recordings with human-rated summaries."])

    # 16
    S += [H("16. Acknowledgements and External Resources")]
    S += [P("The following external models, services and libraries were used: Groq API with Whisper large-v3 (OpenAI), Llama 3.3 (Meta) and GPT-OSS (OpenAI) for speech-to-text and language tasks; "
            "the paraphrase-multilingual-MiniLM-L12-v2 embedding model through fastembed (optional); LangGraph, ChromaDB, FastAPI, Uvicorn, httpx and python-dotenv; fpdf2 and python-docx for exports; "
            "React, TypeScript, Vite and the Fraunces and Inter fonts (Fontsource) for the interface; DejaVu Sans and GNU FreeSans fonts for multilingual PDF output; "
            "eSpeak-NG to generate the synthetic sample recordings; and ReportLab, Pillow and Playwright to produce this report and its screenshots. "
            "No external datasets were used. The sample recordings are synthetic and contain no third-party audio. No API keys are included in the source code.")]
    S += [H("17. Running the Application")]
    S += [P("The source code and instructions are at https://github.com/JonathanRSam/AudioMind. To run it locally, install Python 3.10 or newer and ffmpeg, then run \"python run.py\" and open http://127.0.0.1:8000. "
            "A free Groq API key placed in the .env file (GROQ_API_KEY) enables real transcription and translation. The repository also contains a render.yaml file for one-click deployment on Render and a Dockerfile.")]

    def foot(c, d):
        c.saveState(); c.setFont("Times-Roman", 11); c.drawCentredString(A4[0] / 2, 1.3 * cm, str(d.page)); c.restoreState()
    doc.build(S, onFirstPage=lambda c, d: None, onLaterPages=foot)
    print("wrote", out, out.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    build()
