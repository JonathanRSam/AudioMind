import { useState } from "react";
import { api, Any } from "../api";
import { Empty, ErrorBox, nav, Pill, Spinner, useApp } from "../ui";
import TranscriptTab from "./TranscriptTab";
import { isRtl, langName } from "./helpers";

export default function TranslationTab({ rec, arts, tr, reload }: { rec: Any; arts: Any; tr: Any; reload: () => void }) {
  const { languages, toast, health } = useApp();
  const [lang, setLang] = useState("");
  const [what, setWhat] = useState({ transcript: true, topics: true, info: true, summary: true });
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [text, setText] = useState("");
  const [from, setFrom] = useState("");
  const [to, setTo] = useState("");
  const [sel, setSel] = useState<Any[] | null>(null);
  const [selLang, setSelLang] = useState("");
  const [view, setView] = useState<string>(tr?.translations?.[0] || "");

  const noLLM = health && !health.provider?.translation;
  const start = async () => {
    if (!lang) return;
    const parts = [what.transcript && "the transcript", what.topics && "topics", what.info && "key information", what.summary && "summary"].filter(Boolean) as string[];
    if (!parts.length) { setErr("Choose at least one thing to translate."); return; }
    setBusy(true); setErr(null);
    try { await api.newRun(rec.id, `Translate ${parts.join(", ").replace(/, ([^,]*)$/, " and $1")} into ${langName(languages, lang)}`); toast("Translation planned — watch progress in Agent activity."); nav(`/r/${rec.id}/agents`); }
    catch (e: Any) { setErr(e.message); } finally { setBusy(false); }
  };
  const translateSel = async () => {
    if (!selLang) { setErr("Choose a language for the selection."); return; }
    setBusy(true); setErr(null); setSel(null);
    try {
      const body: Any = { lang: selLang };
      if (text.trim()) body.texts = [text.trim()];
      else if (from) { const a = parseInt(from, 10) - 1, b = (parseInt(to || from, 10) || a + 1) - 1; body.seg_idxs = Array.from({ length: Math.max(1, b - a + 1) }, (_, i) => a + i); }
      else { setErr("Paste some text or choose a range of transcript lines."); setBusy(false); return; }
      const r = await api.translateSelection(rec.id, body); setSel(r.items); reload();
    } catch (e: Any) { setErr(e.message); } finally { setBusy(false); }
  };
  const done = tr?.translations || [];
  const topicsT = Object.keys(arts.topics || {}).filter((l) => l !== rec.language);
  const insT = Object.keys(arts.insights || {}).filter((l) => l !== rec.language);

  return (
    <div className="col" style={{ gap: "1rem" }}>
      <ErrorBox error={err} />
      {noLLM && <div className="banner">Translation needs an AI provider. Add a free <code>GROQ_API_KEY</code> to <code>.env</code> and restart — offline mode cannot translate (it will tell you rather than fake it).</div>}
      <article className="card">
        <h2>Translate this recording</h2>
        <p className="small muted">Timestamps, speakers, structure and verbatim quotes stay intact. Passages the model is unsure about are flagged. Only changed lines are re-translated after you correct the transcript.</p>
        <div className="row wrap">
          <select style={{ width: "auto" }} value={lang} onChange={(e) => setLang(e.target.value)} aria-label="Target language"><option value="">Target language…</option>{languages.filter((l: Any) => l.code !== rec.language).map((l: Any) => <option key={l.code} value={l.code}>{l.name}</option>)}</select>
          {([["transcript", "Transcript"], ["topics", "Topics"], ["info", "Key information"], ["summary", "Summary"]] as const).map(([k, l]) => <label className="check" key={k}><input type="checkbox" checked={what[k]} onChange={(e) => setWhat({ ...what, [k]: e.target.checked })} />{l}</label>)}
          <button className="btn primary" disabled={!lang || busy} onClick={start}>{busy ? <Spinner /> : "Translate"}</button>
        </div>
        {done.length > 0 && <div className="mt small">Transcript available in: {done.map((l: string) => <Pill key={l} kind="teal">{langName(languages, l)}</Pill>)}{topicsT.length > 0 && <> · topics: {topicsT.join(", ")}</>}{insT.length > 0 && <> · key information: {insT.join(", ")}</>}</div>}
      </article>

      <article className="card">
        <h2>Translate just a passage</h2>
        <div className="grid g2">
          <label className="field">Paste text<textarea dir="auto" value={text} onChange={(e) => setText(e.target.value)} placeholder="Any text — or leave empty and pick transcript lines →" /></label>
          <div className="col"><span className="small"><b>Or transcript lines</b></span><div className="row"><input type="number" min={1} max={tr?.segments?.length || 1} placeholder="from" value={from} onChange={(e) => setFrom(e.target.value)} aria-label="From line" /><span>–</span><input type="number" min={1} max={tr?.segments?.length || 1} placeholder="to" value={to} onChange={(e) => setTo(e.target.value)} aria-label="To line" /></div><span className="tiny muted">{tr?.segments?.length || 0} lines in total</span></div>
        </div>
        <div className="row mt" style={{ marginTop: ".6rem" }}><select style={{ width: "auto" }} value={selLang} onChange={(e) => setSelLang(e.target.value)} aria-label="Selection language"><option value="">Language…</option>{languages.map((l: Any) => <option key={l.code} value={l.code}>{l.name}</option>)}</select><button className="btn" disabled={busy} onClick={translateSel}>Translate selection</button></div>
        {sel && <div className="mt col">{sel.map((s, i) => <div key={i} className="source" dir={isRtl(selLang) ? "rtl" : undefined}>{s.text}{s.note && <div className="tiny muted">⚠ {s.note}</div>}</div>)}</div>}
      </article>

      {done.length > 0 ? (
        <article>
          <div className="row mb"><h2 style={{ margin: 0 }}>Side by side</h2><select style={{ width: "auto" }} value={view} onChange={(e) => setView(e.target.value)} aria-label="Language to show">{done.map((l: string) => <option key={l} value={l}>{langName(languages, l)}</option>)}</select></div>
          <TranscriptTab key={view} rec={rec} tr={tr} reload={reload} translateLang={view || done[0]} />
        </article>
      ) : <Empty>No full translations yet.</Empty>}
    </div>
  );
}
