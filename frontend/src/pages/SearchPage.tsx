import { useState } from "react";
import { api, Any, fmtTime } from "../api";
import { Empty, ErrorBox, Highlight, MiniMd, Pill, Spinner, useApp, useAsync } from "../ui";

export default function SearchPage() {
  const { languages } = useApp();
  const preset = new URLSearchParams((window.location.hash.split("?")[1] || "")).get("ids");
  const recs = useAsync(() => api.recordings({ status: "ready" }), []);
  const [sel, setSel] = useState<string[]>(preset ? preset.split(",") : []);
  const [q, setQ] = useState("");
  const [res, setRes] = useState<Any[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [question, setQuestion] = useState("");
  const [ans, setAns] = useState<Any>(null);
  const [lang, setLang] = useState("");

  const search = async () => {
    if (!q.trim()) return;
    setBusy(true); setErr(null);
    try { setRes((await api.search(q, sel.length ? sel : undefined)).results); } catch (e: Any) { setErr(e.message); } finally { setBusy(false); }
  };
  const ask = async () => {
    if (!question.trim() || sel.length < 1) return;
    setBusy(true); setErr(null); setAns(null);
    try { setAns(await api.ask({ recording_ids: sel, question, answer_language: lang || undefined })); } catch (e: Any) { setErr(e.message); } finally { setBusy(false); }
  };
  const tog = (id: string) => setSel((s) => (s.includes(id) ? s.filter((x) => x !== id) : [...s, id]));

  return (
    <>
      <h1>Search &amp; compare</h1>
      <p className="muted">Search every recording at once, or pick several and ask one question across them. Answers cite the recording and timestamp of every claim.</p>
      <ErrorBox error={err} />
      <div className="grid" style={{ gridTemplateColumns: "minmax(0,300px) 1fr", alignItems: "start" }}>
        <div className="card">
          <div className="row between"><h3 style={{ margin: 0 }}>Scope</h3>{sel.length > 0 && <button className="btn sm ghost" onClick={() => setSel([])}>All recordings</button>}</div>
          <p className="tiny muted">{sel.length ? `${sel.length} selected` : "Searching all recordings. Tick some to narrow down."}</p>
          <div className="col" style={{ maxHeight: 380, overflow: "auto", gap: ".2rem" }}>
            {recs.loading && <Spinner />}
            {(recs.data || []).map((r: Any) => <label className="check" key={r.id}><input type="checkbox" checked={sel.includes(r.id)} onChange={() => tog(r.id)} /><span>{r.title}<br /><span className="tiny muted">{r.language_name} · {fmtTime(r.duration)}</span></span></label>)}
          </div>
        </div>
        <div className="col">
          <div className="card">
            <h2>Search</h2>
            <form className="row" onSubmit={(e) => { e.preventDefault(); search(); }}><input type="search" value={q} onChange={(e) => setQ(e.target.value)} placeholder="e.g. neural networks, mentoring new hires…" aria-label="Search query" /><button className="btn primary" disabled={busy}>Search</button></form>
            {busy && !ans && <div className="mt"><Spinner /></div>}
            {res && res.length === 0 && <div className="mt"><Empty>No matches.</Empty></div>}
            {res?.map((r) => (
              <div key={r.recording_id} className="card flat mt">
                <div className="row between"><a href={`#/r/${r.recording_id}`}><b>{r.title}</b></a><Pill>{Math.round(r.score * 100) / 100} match</Pill></div>
                {r.summary && <div className="small muted">{r.summary}</div>}
                {r.matches.slice(0, 4).map((m: Any, i: number) => (
                  <div className="row small" key={i} style={{ alignItems: "flex-start", marginTop: ".35rem" }}>
                    <a className="ts" href={`#/r/${r.recording_id}/transcript?t=${m.start}`} style={{ textDecoration: "none" }}>{fmtTime(m.start)}</a>
                    <span><Highlight text={m.text} q={q} />{m.topic && <span className="tiny muted"> · {m.topic}</span>}</span>
                  </div>
                ))}
              </div>
            ))}
          </div>
          <div className="card">
            <h2>Ask across {sel.length > 1 ? `${sel.length} recordings` : sel.length === 1 ? "the selected recording" : "recordings"}</h2>
            {sel.length === 0 && <p className="small muted">Tick one or more recordings on the left first.</p>}
            <textarea value={question} onChange={(e) => setQuestion(e.target.value)} placeholder="e.g. Compare what each recording says about…" aria-label="Question" />
            <div className="row mt" style={{ marginTop: ".6rem" }}>
              <select style={{ width: "auto" }} value={lang} onChange={(e) => setLang(e.target.value)} aria-label="Answer language"><option value="">Answer in the recording's language</option>{languages.map((l: Any) => <option key={l.code} value={l.code}>{l.name}</option>)}</select>
              <button className="btn primary" disabled={busy || !sel.length || !question.trim()} onClick={ask}>{busy ? <Spinner /> : "Ask"}</button>
            </div>
            {ans && (
              <div className="mt">
                <MiniMd text={ans.answer} />
                {ans.citations?.length > 0 && <div className="sources">{ans.citations.map((c: Any) => <div className="source" key={c.n}><b>[{c.n}]</b> {c.recording_title} · <a href={`#/r/${c.recording_id}/transcript?t=${c.start}`}>{fmtTime(c.start)}</a> — {c.text.slice(0, 160)}</div>)}</div>}
                {ans.notes && <div className="note mt">{ans.notes}</div>}
              </div>
            )}
          </div>
        </div>
      </div>
    </>
  );
}
