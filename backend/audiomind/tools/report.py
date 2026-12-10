"""Report Generation Tool: builds a structured block model from stored analysis and renders it to PDF / DOCX / TXT."""
from __future__ import annotations

import io
import os
import re
import sys
from pathlib import Path

from .. import db
from ..utils import RTL, fmt_range, fmt_ts, lang_name
from .registry import ToolError, register

FONT_DIR = Path(__file__).resolve().parents[1] / "assets" / "fonts"

# default (English) labels – translated on demand by the Translation agent for other languages
LABELS = {
    "report": "AudioMind Analysis Report", "recording": "Recording", "duration": "Duration", "language": "Language", "generated": "Generated",
    "overview": "Quick summary", "detailed_summary": "Detailed summary", "section_summaries": "Section-by-section summary", "takeaways": "Key takeaways",
    "topics": "Topic breakdown", "concepts": "Key concepts and definitions", "keywords": "Keywords", "arguments": "Arguments and opinions",
    "examples": "Examples and explanations", "qa": "Questions and answers", "references": "Important references", "actions": "Action items and recommendations",
    "transcript": "Transcript", "translated_transcript": "Translated transcript", "music": "Music analysis", "custom": "Custom analysis",
    "answered": "Answered", "unanswered": "Unanswered", "question": "Question", "answer": "Answer", "subtopics": "Subtopics", "unverified": "unverified in transcript",
    "tempo": "Tempo", "key": "Key", "mood": "Mood", "structure": "Song structure", "lyrics": "Lyrics", "meaning": "Meaning", "uncertain": "[unclear]",
    "conclusions": "Conclusions", "purpose": "Purpose", "subject": "Subject",
}
SECTION_IDS = ["overview", "detailed_summary", "section_summaries", "takeaways", "topics", "concepts", "keywords", "arguments", "examples", "qa",
               "references", "actions", "music", "custom", "transcript", "translated_transcript"]


def _art(rid: str, kind: str, lang: str, variant: str = ""):
    a = db.get_artifact(rid, kind, lang, variant)
    if a:
        return a, False
    a = db.get_artifact(rid, kind, None, variant)
    return (a, True) if a else (None, False)


def available_sections(rid: str) -> list[dict]:
    rec = db.get_recording(rid)
    arts = {(a["kind"], a["variant"]) for a in db.list_artifacts(rid, with_data=False)}
    has_seg = bool(db.q1("SELECT 1 AS x FROM segments WHERE recording_id=? LIMIT 1", [rid]))
    out = []
    for s in SECTION_IDS:
        ok = {"overview": ("summary", "quick") in arts, "detailed_summary": ("summary", "detailed") in arts, "section_summaries": ("summary", "sections") in arts or ("topics", "") in arts,
              "takeaways": ("summary", "takeaways") in arts or ("insights", "") in arts, "topics": ("topics", "") in arts,
              "concepts": ("insights", "") in arts, "keywords": ("insights", "") in arts, "arguments": ("insights", "") in arts, "examples": ("insights", "") in arts,
              "qa": ("insights", "") in arts, "references": ("insights", "") in arts, "actions": ("insights", "") in arts, "music": ("music", "") in arts,
              "custom": any(k == "custom" for k, _ in arts), "transcript": has_seg, "translated_transcript": bool(db.translation_langs(rid))}[s]
        out.append({"id": s, "available": bool(ok)})
    return out


def build_blocks(rid: str, sections: list[str], lang: str | None = None, labels: dict | None = None, translated_lang: str | None = None) -> list[dict]:
    rec = db.get_recording(rid)
    L = {**LABELS, **(labels or {})}
    lang = lang or rec.get("language") or "en"
    B: list[dict] = []
    add = lambda t, **k: B.append({"id": f"b{len(B)}", "type": t, "include": True, **k})  # noqa: E731
    add("title", text=rec["title"])
    add("meta", items=[(L["report"], ""), (L["duration"], fmt_ts(rec.get("duration") or 0)), (L["language"], lang_name(rec.get("language"))),
                       (L["generated"], __import__("time").strftime("%Y-%m-%d %H:%M"))])
    notes: list[str] = []

    def get(kind, variant=""):
        a, fell = _art(rid, kind, lang, variant)
        if a and fell and lang != a["lang"]:
            notes.append(f"{kind}/{variant or '-'} is only available in {lang_name(a['lang'])}")
        return a["data"] if a else None

    def ts(sec): return fmt_ts(sec)  # noqa: E731

    for s in sections:
        if s == "overview" and (d := get("summary", "quick")):
            add("h1", text=L["overview"])
            if d.get("headline"): add("h3", text=d["headline"])
            add("p", text=d.get("overview", ""))
            if d.get("subject"): add("kv", items=[(L["subject"], d["subject"]), (L["purpose"], d.get("purpose", ""))])
            if d.get("key_points"): add("bullets", items=[f"{p['text']}  [{ts(p.get('start', 0))}]" if p.get("start") is not None else p["text"] for p in d["key_points"]])
        elif s == "detailed_summary" and (d := get("summary", "detailed")):
            add("h1", text=L["detailed_summary"])
            if d.get("overview"): add("p", text=d["overview"])
            for sec in d.get("sections", []):
                add("h2", text=sec.get("heading", ""), ts=sec.get("start"))
                add("p", text=sec.get("body", ""))
            if d.get("conclusions"):
                add("h2", text=L["conclusions"])
                add("bullets", items=d["conclusions"])
        elif s == "section_summaries":
            d = get("summary", "sections")
            if d:
                add("h1", text=L["section_summaries"])
                for sec in d.get("sections", []):
                    add("h2", text=f"{sec.get('title', '')}  ({fmt_range(sec.get('start', 0), sec.get('end', 0))})", ts=sec.get("start"))
                    add("p", text=sec.get("summary", ""))
        elif s == "takeaways":
            d = get("summary", "takeaways")
            items = d.get("takeaways") if d else None
            if items:
                add("h1", text=L["takeaways"])
                add("numbered", items=[f"{t['text']}" + (f" — {t['why']}" if t.get("why") else "") + (f"  [{ts(t['start'])}]" if t.get("start") is not None else "") for t in items])
        elif s == "topics" and (d := get("topics")):
            add("h1", text=L["topics"])
            for i, t in enumerate(d.get("topics", []), 1):
                add("h2", text=f"{i}. {t['title']}  ({fmt_range(t['start'], t['end'])})", ts=t["start"])
                if t.get("summary"): add("p", text=t["summary"])
                if t.get("description"): add("p", text=t["description"])
                if t.get("subtopics"): add("bullets", title=L["subtopics"], items=[st["title"] + (f" — {st['summary']}" if st.get("summary") else "") for st in t["subtopics"]])
                for key in ("concepts", "arguments", "examples"):
                    if t.get(key): add("bullets", title=L.get(key, key), items=t[key])
        elif s in ("concepts", "keywords", "arguments", "examples", "qa", "references", "actions"):
            d = get("insights")
            if not d:
                continue
            if s == "concepts" and d.get("concepts"):
                add("h1", text=L["concepts"])
                add("defs", items=[(c["term"], c.get("definition", ""), c.get("start")) for c in d["concepts"]])
            elif s == "keywords" and d.get("keywords"):
                add("h1", text=L["keywords"])
                add("p", text=", ".join(k["term"] for k in d["keywords"]))
            elif s == "arguments" and d.get("arguments"):
                add("h1", text=L["arguments"])
                add("bullets", items=[f"{a['claim']}" + (f" — {a['support']}" if a.get("support") else "") + f"  [{ts(a['start'])}]" for a in d["arguments"]])
            elif s == "examples" and d.get("examples"):
                add("h1", text=L["examples"])
                add("bullets", items=[f"{e['example']}" + (f" ({e['illustrates']})" if e.get("illustrates") else "") + f"  [{ts(e['start'])}]" for e in d["examples"]])
            elif s == "qa" and d.get("qa"):
                add("h1", text=L["qa"])
                for q in d["qa"]:
                    add("qa", q=q["question"], a=q.get("answer") or "", status=q.get("status", "answered"), ts=q.get("asked_at") if q.get("asked_at") is not None else q.get("start"))
            elif s == "references" and d.get("references"):
                add("h1", text=L["references"])
                add("table", header=["Type", "Reference", "Context", "Time"], rows=[[r.get("type", ""), r["text"], r.get("context", ""), ts(r["start"]) if r.get("start") is not None else ""] for r in d["references"]])
            elif s == "actions" and d.get("actions"):
                add("h1", text=L["actions"])
                add("bullets", items=[f"[{a.get('type', '')}] {a['text']}" + (f" ({a['owner']})" if a.get("owner") else "") + f"  [{ts(a['start'])}]" for a in d["actions"]])
        elif s == "music" and (d := get("music")):
            add("h1", text=L["music"])
            f = d.get("features", {})
            add("kv", items=[(L["tempo"], f"{f.get('tempo_bpm', '?')} BPM"), (L["key"], f.get("key", "?")), (L["mood"], ", ".join(d.get("mood", {}).get("tags", [])))])
            if d.get("mood", {}).get("summary"): add("p", text=d["mood"]["summary"])
            if d.get("structure"):
                add("h2", text=L["structure"])
                add("table", header=["Section", "Start", "End"], rows=[[x["label"], ts(x["start"]), ts(x["end"])] for x in d["structure"]])
            if d.get("meaning"):
                add("h2", text=L["meaning"])
                add("p", text=d["meaning"].get("interpretation", ""))
        elif s == "custom":
            for a in db.list_artifacts(rid, "custom"):
                if a["lang"] != lang and any(b["lang"] == lang and b["variant"] == a["variant"] for b in db.list_artifacts(rid, "custom")):
                    continue
                d = a["data"]
                add("h1", text=f"{L['custom']}: {d.get('instruction', '')[:80]}")
                for blk in d.get("blocks", []):
                    add("h2", text=blk.get("heading", ""))
                    add("p", text=blk.get("body", ""))
        elif s == "transcript":
            _transcript_blocks(add, rid, L["transcript"], None, L)
        elif s == "translated_transcript":
            tl = translated_lang or lang
            if tl in db.translation_langs(rid):
                _transcript_blocks(add, rid, f"{L['translated_transcript']} ({lang_name(tl)})", tl, L)
    if notes:
        add("note", text="; ".join(sorted(set(notes))))
    return B


def _transcript_blocks(add, rid, title, tl, L):
    segs = db.get_segments(rid)
    tr = db.get_translations(rid, tl) if tl else {}
    add("h1", text=title)
    from .transcript_view import paragraphs
    for para in paragraphs(segs):
        lines = []
        for s in para["segments"]:
            txt = tr.get(s["id"], {}).get("text") if tl else s["text"]
            txt = txt or s["text"]
            if s.get("uncertain"):
                txt += f" {L['uncertain']}"
            lines.append((s["start"], s.get("speaker"), txt))
        add("transcript", ts=para["start"], speaker=para.get("speaker"), lines=lines)


# ------------------------------------------------------------------ rendering
def _plain(b: dict, L: dict) -> list[str]:
    t = b["type"]
    if t == "title": return [b["text"], "=" * min(80, len(b["text"])), ""]
    if t == "meta": return [f"{k}: {v}" if v else k for k, v in b["items"]] + [""]
    if t in ("h1",): return ["", b["text"].upper(), "-" * min(80, len(b["text"]))]
    if t in ("h2", "h3"): return ["", b["text"]]
    if t == "p": return [b["text"], ""]
    if t == "kv": return [f"{k}: {v}" for k, v in b["items"]] + [""]
    if t in ("bullets", "numbered"):
        out = ([b["title"] + ":"] if b.get("title") else [])
        out += [f"{'  ' + str(i) + '.' if t == 'numbered' else '  •'} {x}" for i, x in enumerate(b["items"], 1)]
        return out + [""]
    if t == "defs": return [f"  {k}: {v}" + (f"  [{fmt_ts(s)}]" if s is not None else "") for k, v, s in b["items"]] + [""]
    if t == "qa": return [f"Q{'  [' + fmt_ts(b['ts']) + ']' if b.get('ts') is not None else ''}: {b['q']}", f"A: {b['a'] or '(unanswered in the recording)'}", ""]
    if t == "table": return [" | ".join(b["header"])] + [" | ".join(str(c) for c in r) for r in b["rows"]] + [""]
    if t == "transcript": return [f"[{fmt_ts(ts)}] " + (f"{sp}: " if sp else "") + tx for ts, sp, tx in b["lines"]] + [""]
    if t == "note": return [f"Note: {b['text']}", ""]
    return []


def to_txt(blocks: list[dict]) -> bytes:
    lines: list[str] = []
    for b in blocks:
        if b.get("include", True):
            lines += _plain(b, LABELS)
    return ("\n".join(lines).strip() + "\n").encode("utf-8")


def _set_rtl(p):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    ppr = p._p.get_or_add_pPr()
    ppr.append(OxmlElement("w:bidi"))
    for r in p.runs:
        rpr = r._r.get_or_add_rPr()
        rpr.append(OxmlElement("w:rtl"))
        rf = rpr.find(qn("w:rFonts"))


def to_docx(blocks: list[dict], lang: str = "en") -> bytes:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Pt, RGBColor
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name, st.font.size = "Calibri", Pt(10.5)
    rtl = lang in RTL
    accent = RGBColor(0xC2, 0x41, 0x0C)

    def para(text="", style=None, bold=False, italic=False, color=None, size=None):
        p = doc.add_paragraph(style=style)
        r = p.add_run(text)
        r.bold, r.italic = bold, italic
        if color: r.font.color.rgb = color
        if size: r.font.size = Pt(size)
        if rtl:
            _set_rtl(p)
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        return p

    for b in blocks:
        if not b.get("include", True):
            continue
        t = b["type"]
        if t == "title":
            h = doc.add_heading(b["text"], 0)
            if rtl: _set_rtl(h); h.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        elif t == "meta":
            para(" · ".join(f"{k}: {v}" if v else k for k, v in b["items"]), italic=True, color=RGBColor(0x66, 0x66, 0x66))
        elif t in ("h1", "h2", "h3"):
            h = doc.add_heading(b["text"], int(t[1]))
            if rtl: _set_rtl(h); h.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        elif t == "p":
            para(b["text"])
        elif t == "kv":
            for k, v in b["items"]:
                p = doc.add_paragraph()
                p.add_run(f"{k}: ").bold = True
                p.add_run(v)
                if rtl: _set_rtl(p)
        elif t in ("bullets", "numbered"):
            if b.get("title"): para(b["title"], bold=True)
            for x in b["items"]:
                p = doc.add_paragraph(x, style="List Bullet" if t == "bullets" else "List Number")
                if rtl: _set_rtl(p)
        elif t == "defs":
            for k, v, s in b["items"]:
                p = doc.add_paragraph()
                p.add_run(k).bold = True
                p.add_run(f": {v}" + (f"  [{fmt_ts(s)}]" if s is not None else ""))
                if rtl: _set_rtl(p)
        elif t == "qa":
            p = doc.add_paragraph(); r = p.add_run(f"Q: {b['q']}"); r.bold = True
            if b.get("ts") is not None: p.add_run(f"  [{fmt_ts(b['ts'])}]").font.color.rgb = accent
            para(f"A: {b['a'] or '—'}")
            if rtl: _set_rtl(p)
        elif t == "table":
            tb = doc.add_table(rows=1, cols=len(b["header"]))
            tb.style = "Light List Accent 1"
            for i, h in enumerate(b["header"]): tb.rows[0].cells[i].text = h
            for row in b["rows"]:
                cells = tb.add_row().cells
                for i, c in enumerate(row): cells[i].text = str(c)
            doc.add_paragraph()
        elif t == "transcript":
            for ts, sp, tx in b["lines"]:
                p = doc.add_paragraph()
                r = p.add_run(f"[{fmt_ts(ts)}] "); r.font.color.rgb = accent; r.font.size = Pt(9)
                if sp: p.add_run(f"{sp}: ").bold = True
                p.add_run(tx)
                p.paragraph_format.space_after = Pt(2)
                if rtl: _set_rtl(p)
        elif t == "note":
            para(b["text"], italic=True, color=RGBColor(0x88, 0x55, 0x00))
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _system_fonts() -> dict[str, list[str]]:
    """Find system fonts for scripts that the bundled fonts do not cover (CJK, Thai, ...)."""
    cands = {
        "cjk": ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/YuGothR.ttc", "C:/Windows/Fonts/malgun.ttf", "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
                "/Library/Fonts/Arial Unicode.ttf", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
                "/usr/share/fonts/opentype/unifont/unifont.otf", "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"],
        "thai": ["C:/Windows/Fonts/tahoma.ttf", "/usr/share/fonts/truetype/tlwg/Loma.ttf", "/usr/share/fonts/truetype/freefont/FreeSerif.ttf"],
    }
    return {k: [p for p in v if os.path.exists(p)] for k, v in cands.items()}


def to_pdf(blocks: list[dict], lang: str = "en") -> bytes:
    from fpdf import FPDF
    from fpdf.enums import XPos, YPos

    class Doc(FPDF):
        def footer(self):
            self.set_y(-14)
            self.set_font("DejaVu", "", 8)
            self.set_text_color(130, 130, 130)
            self.cell(0, 8, f"AudioMind · {self.page_no()}", align="C")

    pdf = Doc(format="A4")
    pdf.set_margins(18, 16, 18)
    pdf.set_auto_page_break(True, 18)
    pdf.add_font("DejaVu", "", str(FONT_DIR / "DejaVuSans.ttf"))
    pdf.add_font("DejaVu", "B", str(FONT_DIR / "DejaVuSans-Bold.ttf"))
    pdf.add_font("FreeSans", "", str(FONT_DIR / "FreeSans.ttf"))
    fallbacks = ["FreeSans"]
    for i, p in enumerate(sum(_system_fonts().values(), [])[:2]):
        try:
            pdf.add_font(f"Sys{i}", "", p)
            fallbacks.append(f"Sys{i}")
        except Exception:
            pass
    try:
        pdf.set_fallback_fonts(fallbacks)
        pdf.set_text_shaping(True)
    except Exception:
        pass
    pdf.add_page()
    rtl = lang in RTL
    align = "R" if rtl else "L"
    W = pdf.w - pdf.l_margin - pdf.r_margin
    ink, accent, muted = (28, 25, 23), (194, 65, 12), (120, 113, 108)

    def mc(text, size=10, style="", color=ink, h=5.2, gap=1.5, indent=0):
        pdf.set_font("DejaVu", style, size)
        pdf.set_text_color(*color)
        if indent:
            pdf.set_x(pdf.l_margin + indent)
        pdf.multi_cell(W - indent, h, text, align=align, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(gap)

    for b in blocks:
        if not b.get("include", True):
            continue
        t = b["type"]
        if t == "title":
            pdf.set_fill_color(*accent); pdf.rect(pdf.l_margin, pdf.get_y(), 22, 1.4, "F"); pdf.ln(5)
            mc(b["text"], 20, "B", ink, 9, 2)
        elif t == "meta":
            mc("  ·  ".join(f"{k}: {v}" if v else k for k, v in b["items"]), 8.5, "", muted, 4.5, 4)
        elif t == "h1":
            pdf.ln(4); mc(b["text"], 14, "B", accent, 7, 1)
            pdf.set_draw_color(225, 220, 214); pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y()); pdf.ln(2.5)
        elif t == "h2":
            pdf.ln(1.5); mc(b["text"], 11.5, "B", ink, 6, 1)
        elif t == "h3":
            mc(b["text"], 10.5, "B", muted, 5.5, 1)
        elif t == "p":
            mc(b["text"], 10, "", ink, 5.2, 2.5)
        elif t == "kv":
            for k, v in b["items"]:
                mc(f"{k}: {v}", 10, "", ink, 5.2, 0.5)
            pdf.ln(2)
        elif t in ("bullets", "numbered"):
            if b.get("title"): mc(b["title"], 10, "B", muted, 5, 0.5)
            for i, x in enumerate(b["items"], 1):
                mc(f"{i}.  {x}" if t == "numbered" else f"•  {x}", 10, "", ink, 5.2, 0.8, indent=3)
            pdf.ln(1.5)
        elif t == "defs":
            for k, v, s in b["items"]:
                mc(f"{k}  —  {v}" + (f"  [{fmt_ts(s)}]" if s is not None else ""), 10, "", ink, 5.2, 1)
        elif t == "qa":
            mc(f"Q: {b['q']}" + (f"  [{fmt_ts(b['ts'])}]" if b.get("ts") is not None else ""), 10, "B", ink, 5.2, 0.5)
            mc(f"A: {b['a'] or '—'}", 10, "", ink, 5.2, 2.5, indent=3)
        elif t == "table":
            n = len(b["header"])
            widths = [W * w for w in ([0.16, 0.44, 0.30, 0.10] if n == 4 else [1 / n] * n)]
            pdf.set_font("DejaVu", "B", 9)
            pdf.set_fill_color(245, 240, 234)
            with pdf.table(col_widths=widths, text_align="LEFT", line_height=5, borders_layout="HORIZONTAL_LINES") as table:
                row = table.row()
                for h in b["header"]:
                    row.cell(h)
                for r in b["rows"]:
                    row = table.row()
                    for c in r:
                        row.cell(str(c))
            pdf.ln(3)
        elif t == "transcript":
            pdf.set_font("DejaVu", "", 9)
            for ts, sp, tx in b["lines"]:
                pdf.set_text_color(*accent)
                pdf.set_font("DejaVu", "B", 8.5)
                pdf.cell(14, 5, fmt_ts(ts))
                pdf.set_text_color(*ink)
                pdf.set_font("DejaVu", "", 9.5)
                pdf.multi_cell(W - 14, 5, (f"{sp}: " if sp else "") + tx, align=align, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.ln(2)
        elif t == "note":
            mc(b["text"], 8.5, "", muted, 4.5, 2)
    return bytes(pdf.output())


@register("report_generate", "Render a structured report (blocks) to PDF, DOCX or TXT and write it to disk.", "output")
def report_generate(blocks: list[dict], fmt: str, filename: str, lang: str = "en", out_dir: str = "") -> dict:
    fmt = fmt.lower()
    try:
        data = {"txt": lambda: to_txt(blocks), "docx": lambda: to_docx(blocks, lang), "pdf": lambda: to_pdf(blocks, lang)}[fmt]()
    except KeyError:
        raise ToolError(f"unsupported format {fmt}")
    except Exception as e:  # noqa: BLE001
        raise ToolError(f"could not render {fmt}: {e}") from e
    safe = re.sub(r"[^\w\-. ]+", "_", filename).strip()[:80] or "report"
    path = Path(out_dir) / f"{safe}.{fmt}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {"path": str(path), "bytes": len(data), "format": fmt}
