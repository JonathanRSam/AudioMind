import { useEffect, useState } from "react";
import { api, Any } from "../api";
import { Empty, ErrorBox, download, Spinner, useApp } from "../ui";
import { langName } from "./helpers";

const LABEL: Record<string, string> = {
  overview: "Overview (quick summary)", detailed_summary: "Detailed summary", section_summaries: "Section summaries", takeaways: "Key takeaways", topics: "Topic breakdown", concepts: "Concepts & definitions",
  keywords: "Keywords", arguments: "Arguments", examples: "Examples", qa: "Questions & answers", references: "References & statistics", actions: "Action items", music: "Music analysis", custom: "Custom analyses",
  transcript: "Full transcript", translated_transcript: "Translated transcript",
};

export default function ExportTab({ rec, arts }: { rec: Any; arts: Any }) {
  const { languages, toast } = useApp();
  const [avail, setAvail] = useState<Any[]>([]);
  const [chosen, setChosen] = useState<string[]>(["overview", "detailed_summary", "topics", "takeaways", "qa", "actions"]);
  const [fmt, setFmt] = useState("pdf");
  const [lang, setLang] = useState("");
  const [blocks, setBlocks] = useState<Any[] | null>(null);
  const [warn, setWarn] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const langs = Array.from(new Set([rec.language, ...Object.keys(arts.topics || {}), ...Object.keys(arts.insights || {}), ...Object.keys(arts.summary?.quick || {})].filter(Boolean)));

  useEffect(() => { api.reportSections(rec.id).then((a) => { setAvail(a); setChosen((c) => c.filter((x) => a.find((y: Any) => y.id === x && y.available))); }).catch(() => {}); }, [rec.id]);
  const toggle = (id: string) => setChosen((c) => (c.includes(id) ? c.filter((x) => x !== id) : [...c, id]));
  const preview = async () => {
    setBusy(true); setErr(null); setWarn(null);
    try { const r = await api.reportPreview(rec.id, { sections: chosen, lang: lang || rec.language, translated_lang: lang || undefined }); setBlocks(r.blocks); setWarn(r.warning); } catch (e: Any) { setErr(e.message); } finally { setBusy(false); }
  };
  const approve = async () => {
    if (!blocks) return; setBusy(true); setErr(null);
    try { const { blob, filename } = await api.reportExport(rec.id, { blocks, format: fmt, lang: lang || rec.language }); download(blob, filename); toast(`Exported ${filename}`); } catch (e: Any) { setErr(e.message); } finally { setBusy(false); }
  };
  const edit = (id: string, patch: Any) => setBlocks((bs) => (bs || []).map((b) => (b.id === id ? { ...b, ...patch } : b)));

  return (
    <div className="col" style={{ gap: "1rem" }}>
      <ErrorBox error={err} />
      <article className="card">
        <h2>1 · Choose what goes into the report</h2>
        <div className="grid g3">{avail.map((s) => <label className="check" key={s.id} style={{ opacity: s.available ? 1 : 0.45 }}><input type="checkbox" disabled={!s.available} checked={chosen.includes(s.id)} onChange={() => toggle(s.id)} />{LABEL[s.id] || s.id}{!s.available && <span className="tiny muted"> (not generated)</span>}</label>)}</div>
        <div className="row wrap mt" style={{ marginTop: ".8rem" }}>
          <label className="row small"><b>Format</b><select style={{ width: "auto" }} value={fmt} onChange={(e) => setFmt(e.target.value)}><option value="pdf">PDF</option><option value="docx">Word (.docx)</option><option value="txt">Plain text</option></select></label>
          <label className="row small"><b>Language</b><select style={{ width: "auto" }} value={lang} onChange={(e) => setLang(e.target.value)}><option value="">Recording language</option>{langs.map((l: string) => <option key={l} value={l}>{langName(languages, l)}</option>)}</select></label>
          <button className="btn primary" disabled={busy || !chosen.length} onClick={preview}>{busy && !blocks ? <Spinner /> : "Preview report"}</button>
        </div>
      </article>
      {blocks ? (
        <article className="card">
          <h2>2 · Review and approve</h2>
          <p className="small muted">Nothing is exported until you approve. Untick any block to leave it out, or edit the text directly.</p>
          {warn && <div className="note">{warn}</div>}
          <div style={{ maxHeight: 520, overflow: "auto", border: "1px solid var(--line)", borderRadius: 12, padding: ".4rem" }} dir={["ar", "he", "fa", "ur"].includes(lang || rec.language) ? "rtl" : undefined}>
            {blocks.map((b) => (
              <div className={`report-block ${b.include ? "" : "off"}`} key={b.id}>
                <input type="checkbox" checked={b.include} onChange={(e) => edit(b.id, { include: e.target.checked })} aria-label="Include block" />
                <div><BlockView b={b} onEdit={(patch: Any) => edit(b.id, patch)} /></div>
              </div>
            ))}
          </div>
          <div className="row mt" style={{ marginTop: "1rem" }}><button className="btn primary" disabled={busy} onClick={approve}>{busy ? <Spinner /> : `Approve & download ${fmt.toUpperCase()}`}</button><button className="btn" onClick={() => setBlocks(null)}>Discard</button></div>
        </article>
      ) : <Empty>Preview the report to review it before exporting.</Empty>}
      {(arts.exports || []).length > 0 && <article className="card"><h2>Previously exported</h2>{arts.exports.map((e: Any) => <div className="small" key={e.id}>{e.format.toUpperCase()} · {e.lang} · {Math.round(e.bytes / 1024)} KB · {new Date(e.created_at * 1000).toLocaleString()}</div>)}</article>}
    </div>
  );
}

const TEXT_TYPES = ["title", "h1", "h2", "h3", "p", "note"];
const mmss = (t: number) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;

function BlockView({ b, onEdit }: { b: Any; onEdit: (p: Any) => void }) {
  if (TEXT_TYPES.includes(b.type)) {
    const big = b.type === "title" ? "1.25rem" : b.type === "h1" ? "1.1rem" : undefined;
    return <textarea dir="auto" rows={Math.min(6, Math.max(1, Math.ceil((b.text || "").length / 90)))} value={b.text || ""} onChange={(e) => onEdit({ text: e.target.value })}
      style={{ fontWeight: b.type === "p" || b.type === "note" ? 400 : 700, fontSize: big, minHeight: 0 }} />;
  }
  const small = (children: React.ReactNode) => <div className="small">{children}</div>;
  switch (b.type) {
    case "meta": case "kv": return small((b.items || []).map((i: string[], k: number) => <div key={k}><span className="muted">{i[0]}</span>{i[1] ? `: ${i[1]}` : ""}</div>));
    case "bullets": case "numbered": return small(<>{b.title && <b>{b.title}</b>}{(b.items || []).map((x: string, k: number) => <div key={k}>{b.type === "numbered" ? `${k + 1}.` : "•"} {x}</div>)}</>);
    case "defs": return small((b.items || []).map((x: Any, k: number) => <div key={k}><b>{x[0]}</b>: {x[1]}{x[2] != null && <span className="muted"> [{mmss(x[2])}]</span>}</div>));
    case "qa": return small(<><b>Q{b.ts != null ? ` [${mmss(b.ts)}]` : ""}: {b.q}</b><div>A: {b.a || <i>unanswered in the recording</i>}</div></>);
    case "table": return small(<><div className="muted">{(b.header || []).join(" | ")}</div>{(b.rows || []).slice(0, 12).map((r: Any[], k: number) => <div key={k}>{r.join(" | ")}</div>)}{(b.rows || []).length > 12 && <div className="muted">… {(b.rows || []).length - 12} more rows</div>}</>);
    case "transcript": return small(<>{(b.lines || []).map((l: Any, k: number) => <div key={k}><span className="muted">[{mmss(l[0])}]</span> {l[1] ? <b>{l[1]}: </b> : ""}{l[2]}</div>)}</>);
    default: return <span className="muted small">({b.type})</span>;
  }
}
