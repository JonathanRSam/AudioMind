import { useState } from "react";
import { api, Any, fmtTime } from "../api";
import { Empty, nav, Pill, Ts, useApp } from "../ui";
import { langName } from "./helpers";

const COL: Record<string, string> = { Intro: "#6b4e9b", Verse: "#2f6f6a", "Pre-Chorus": "#a76a06", Chorus: "#b4532a", Bridge: "#1f4f86", Instrumental: "#8a7f73", Outro: "#6b4e9b", Section: "#8a7f73" };

export default function MusicTab({ rec, arts }: { rec: Any; arts: Any }) {
  const { languages, toast } = useApp();
  const art = Object.values(arts.music || {})[0] as Any;
  const [lang, setLang] = useState("");
  if (!art) return <Empty>No music analysis yet. It runs automatically for music recordings.</Empty>;
  const d = art.data, f = d.features || {};
  const total = rec.duration || 1;
  const translate = async () => { await api.newRun(rec.id, `Translate the lyrics into ${langName(languages, lang)}`); toast("Translating lyrics…"); nav(`/r/${rec.id}/agents`); };
  const facts: [string, string][] = [["Tempo", f.tempo_bpm ? `${Math.round(f.tempo_bpm)} BPM` : ""], ["Key (estimate)", f.key || ""], ["Duration", fmtTime(rec.duration)], ["Vocals", d.has_vocals ? "detected" : "none / instrumental"]].filter(([, v]) => v) as [string, string][];
  const energy: number[] = d.energy_curve || [];
  const maxE = Math.max(...energy, 0.0001);

  return (
    <div className="col" style={{ gap: "1rem" }}>
      <div className="grid g3">{facts.map(([k, v]) => <div className="metric" key={k}><b style={{ fontSize: "1.3rem" }}>{v}</b><span className="small muted">{k}</span></div>)}</div>
      <article className="card">
        <h2>Structure</h2>
        <div className="sections">{(d.structure || []).map((s: Any, i: number) => <div key={i} title={`${s.label} ${fmtTime(s.start)}–${fmtTime(s.end)}`} style={{ width: `${((s.end - s.start) / total) * 100}%`, background: COL[s.label] || COL.Section }} onClick={() => nav(`/r/${rec.id}/music`)}>{s.label}</div>)}</div>
        {energy.length > 0 && <div className="bars mt" title="Energy over time" style={{ marginTop: ".8rem" }}>{energy.slice(0, 200).map((e, i) => <i key={i} style={{ height: `${(e / maxE) * 100}%` }} />)}</div>}
        <div className="col mt" style={{ marginTop: ".8rem", gap: ".3rem" }}>{(d.structure || []).map((s: Any, i: number) => <div key={i} className="row small"><Ts t={s.start} label={`${fmtTime(s.start)}–${fmtTime(s.end)}`} /><Pill>{s.label}</Pill><span className="muted">{s.description || (s.cluster ? `repeats pattern ${s.cluster}` : "")}</span></div>)}</div>
      </article>
      {(d.mood?.summary || d.mood?.tags?.length > 0 || d.characteristics?.length > 0) && (
        <article className="card"><h2>Mood &amp; character</h2>{d.mood?.summary && <p>{d.mood.summary}</p>}<div>{(d.mood?.tags || []).map((t: string) => <span className="kw" key={t}>{t}</span>)}</div>{d.characteristics?.length > 0 && <ul>{d.characteristics.map((c: string, i: number) => <li key={i}>{c}</li>)}</ul>}{d.instrument_cues?.length > 0 && <div className="small muted">Timbral cues (hedged): {d.instrument_cues.join(", ")}</div>}</article>
      )}
      <article className="card">
        <div className="row between wrap"><h2 style={{ margin: 0 }}>Lyrics</h2>
          {d.lyrics?.length > 0 && <div className="row"><select style={{ width: "auto" }} value={lang} onChange={(e) => setLang(e.target.value)} aria-label="Translate lyrics into"><option value="">Translate lyrics…</option>{languages.filter((l: Any) => l.code !== rec.language).map((l: Any) => <option key={l.code} value={l.code}>{l.name}</option>)}</select><button className="btn sm" disabled={!lang} onClick={translate}>Go</button></div>}</div>
        {d.lyrics?.length ? <div className="mt">{d.lyrics.map((l: Any) => <div className="seg" key={l.idx}><div><Ts t={l.start} /></div><div>{l.text}</div></div>)}<div className="note mt small">Lyrics are machine-recognised from the singing and may contain errors.</div></div> : <p className="muted">{d.has_vocals ? "No lyrics were recognised." : "No vocals detected — this looks instrumental."}</p>}
      </article>
      {d.meaning && (d.meaning.literal_summary || d.meaning.interpretation) && (
        <article className="card"><h2>Meaning</h2>{d.meaning.literal_summary && <p><b>What the words say:</b> {d.meaning.literal_summary}</p>}{d.meaning.interpretation && <p><b>Interpretation</b> <Pill kind="warn">subjective</Pill><br />{d.meaning.interpretation}</p>}{d.meaning.themes?.length > 0 && d.meaning.themes.map((t: string) => <span className="kw" key={t}>{t}</span>)}</article>
      )}
      {d.limitations?.length > 0 && <div className="note"><b>Limitations:</b> {d.limitations.join(" ")}</div>}
    </div>
  );
}
