import { useEffect, useRef, useState } from "react";
import { api, Any, fmtTime } from "../api";
import { ErrorBox, MiniMd, Pill, Spinner, useApp, usePlayer } from "../ui";
import { isRtl } from "./helpers";

export default function ChatTab({ rec }: { rec: Any }) {
  const { languages } = useApp();
  const p = usePlayer();
  const conv = `rec:${rec.id}`;
  const [msgs, setMsgs] = useState<Any[]>([]);
  const [sugg, setSugg] = useState<string[]>([]);
  const [q, setQ] = useState("");
  const [lang, setLang] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [open, setOpen] = useState<{ mid: number; n: number } | null>(null);
  const end = useRef<HTMLDivElement>(null);

  useEffect(() => { api.chat(conv).then(setMsgs).catch(() => {}); api.suggestions(rec.id).then(setSugg).catch(() => {}); }, [conv, rec.id]);
  useEffect(() => { end.current?.scrollIntoView({ behavior: "smooth", block: "end" }); }, [msgs.length, busy]);

  const ask = async (text: string) => {
    if (!text.trim() || busy) return;
    setBusy(true); setErr(null); setQ("");
    setMsgs((m) => [...m, { id: `tmp${Date.now()}`, role: "user", content: text }]);
    try { await api.ask({ recording_id: rec.id, question: text, answer_language: lang || undefined, conversation_id: conv }); setMsgs(await api.chat(conv)); }
    catch (e: Any) { setErr(e.message); setMsgs(await api.chat(conv).catch(() => [])); } finally { setBusy(false); }
  };
  const fb = async (m: Any, v: number) => {
    let note = "";
    if (v < 0) note = prompt("What was wrong with this answer? (optional — the agents will use it to improve later answers)") || "";
    await api.feedback(m.id, v, note); setMsgs((ms) => ms.map((x) => (x.id === m.id ? { ...x, feedback: v } : x)));
  };

  return (
    <div className="card" style={{ minHeight: 420 }}>
      <div className="row between wrap mb">
        <div><h2 style={{ margin: 0 }}>Ask about this recording</h2><div className="small muted">Answers use only what was said, with a timestamped source for each claim.</div></div>
        <div className="row"><select style={{ width: "auto" }} value={lang} onChange={(e) => setLang(e.target.value)} aria-label="Answer language"><option value="">Answer in: recording language</option>{languages.map((l: Any) => <option key={l.code} value={l.code}>Answer in {l.name}</option>)}</select>
          {msgs.length > 0 && <button className="btn sm" onClick={async () => { await api.clearChat(conv); setMsgs([]); }}>Clear</button>}</div>
      </div>
      <div className="chat" aria-live="polite">
        {msgs.length === 0 && <div className="col"><div className="muted small">Try one of these:</div><div className="row wrap">{sugg.map((s) => <button key={s} className="btn sm" onClick={() => ask(s)}>{s}</button>)}</div></div>}
        {msgs.map((m) => (
          <div key={m.id} className={`msg ${m.role === "user" ? "user" : "ai"}`} dir={m.role === "user" ? "auto" : isRtl(m.meta?.language) ? "rtl" : undefined}>
            {m.role === "user" ? m.content : (
              <>
                <MiniMd text={m.content} onCite={(n) => { setOpen({ mid: m.id, n }); const c = m.citations?.find((x: Any) => x.n === n); if (c) p.seek(c.start, true); }} />
                <div className="row wrap" style={{ marginTop: ".5rem" }}>
                  {m.meta?.confidence && <Pill kind={m.meta.confidence === "high" ? "ok" : m.meta.confidence === "medium" ? "warn" : "bad"}>{m.meta.confidence} confidence</Pill>}
                  {m.meta?.found === false && <Pill kind="warn">not found in recording</Pill>}
                  {m.meta?.grounding && m.meta.grounding.ratio < 1 && <Pill kind="warn">some claims could not be verified</Pill>}
                </div>
                {m.citations?.length > 0 && (
                  <div className="sources">
                    {m.citations.map((c: Any) => (
                      <div className="source" key={c.n} style={open && open.mid === m.id && open.n === c.n ? { background: "var(--teal-soft)" } : undefined}>
                        <b>[{c.n}]</b> <button className="ts" onClick={() => p.seek(c.start, true)}>{fmtTime(c.start)}–{fmtTime(c.end)}</button>{c.speaker && <b> {c.speaker}</b>}{c.uncertain && <Pill kind="warn">unclear audio</Pill>}
                        <div className="muted">{c.text.length > 220 ? c.text.slice(0, 220) + "…" : c.text}</div>
                      </div>
                    ))}
                  </div>
                )}
                {m.meta?.notes && <div className="tiny muted" style={{ marginTop: ".4rem" }}>{m.meta.notes}</div>}
                {m.meta?.trace?.length > 0 && <details className="tiny"><summary>How this was answered</summary>{m.meta.trace.map((t: Any, i: number) => <div key={i} className="mono">{t.step}: {t.standalone || t.reason || t.verdict || JSON.stringify(t).slice(0, 120)}</div>)}</details>}
                <div className="row tiny" style={{ marginTop: ".3rem" }}>
                  <button className="icon-btn" aria-label="Helpful" title="Helpful" style={m.feedback > 0 ? { color: "var(--ok)" } : undefined} onClick={() => fb(m, 1)}>👍</button>
                  <button className="icon-btn" aria-label="Not helpful" title="Not helpful" style={m.feedback < 0 ? { color: "var(--bad)" } : undefined} onClick={() => fb(m, -1)}>👎</button>
                </div>
              </>
            )}
          </div>
        ))}
        {busy && <div className="msg ai"><Spinner /> <span className="muted small">Retrieving evidence and checking the answer…</span></div>}
        <div ref={end} />
      </div>
      <ErrorBox error={err} />
      <form className="row mt" onSubmit={(e) => { e.preventDefault(); ask(q); }} style={{ marginTop: "1rem" }}>
        <input type="text" dir="auto" value={q} onChange={(e) => setQ(e.target.value)} placeholder="Ask a question… (any language)" aria-label="Your question" />
        <button className="btn primary" disabled={busy || !q.trim()}>Ask</button>
      </form>
    </div>
  );
}
