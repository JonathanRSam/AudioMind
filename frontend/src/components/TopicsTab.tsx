import { useState } from "react";
import { Any, fmtTime } from "../api";
import { Empty, Pill, Ts, useApp, usePlayer } from "../ui";
import { isRtl, langName } from "./helpers";

const COLORS = ["#b4532a", "#2f6f6a", "#6b4e9b", "#a76a06", "#2f7a49", "#9a2a20", "#1f4f86"];

export default function TopicsTab({ rec, arts }: { rec: Any; arts: Any }) {
  const { languages } = useApp();
  const p = usePlayer();
  const langs = Object.keys(arts.topics || {});
  const [lang, setLang] = useState(langs.includes(rec.language) ? rec.language : langs[0]);
  const art = arts.topics?.[lang];
  if (!art) return <Empty>No topic breakdown yet.</Empty>;
  const d = art.data, topics: Any[] = d.topics || [];
  const total = rec.duration || 1;
  const byId: Record<string, Any> = Object.fromEntries(topics.map((t) => [t.id, t]));
  const occ = topics.flatMap((t, i) => (t.occurrences || []).map((o: Any, j: number) => ({ ...o, t, i, k: `${t.id}-${j}` }))).sort((a, b) => a.start - b.start);

  return (
    <div className="col" style={{ gap: "1rem" }} dir={isRtl(lang) ? "rtl" : undefined}>
      <div className="row between wrap">
        <div className="muted small">{topics.length} topic(s) · timeline shows where each is discussed. Click to jump.</div>
        {langs.length > 1 && <select style={{ width: "auto" }} value={lang} onChange={(e) => setLang(e.target.value)} aria-label="Language">{langs.map((l) => <option key={l} value={l}>{langName(languages, l)}</option>)}</select>}
      </div>
      <div className="sections" role="img" aria-label="Topic timeline">
        {occ.map((o) => <div key={o.k} title={`${o.t.title} · ${fmtTime(o.start)}–${fmtTime(o.end)}`} style={{ width: `${((o.end - o.start) / total) * 100}%`, background: COLORS[o.i % COLORS.length] }} onClick={() => p.seek(o.start, true)}>{(o.end - o.start) / total > 0.08 ? o.t.title.slice(0, 14) : ""}</div>)}
      </div>
      {art.stale && <Pill kind="warn">Out of date — transcript corrected</Pill>}
      {topics.map((t, i) => (
        <article className="card" key={t.id} style={{ borderInlineStart: `5px solid ${COLORS[i % COLORS.length]}` }}>
          <div className="row between wrap"><h2 style={{ margin: 0 }}>{i + 1}. {t.title}</h2><span className="row wrap">{(t.occurrences || []).map((o: Any, j: number) => <Ts key={j} t={o.start} label={`${fmtTime(o.start)}–${fmtTime(o.end)}`} />)}</span></div>
          <p className="mt">{t.summary}</p>
          {t.subtopics?.length > 0 && <div><b className="small">Subtopics</b><ul style={{ margin: ".2rem 0", paddingInlineStart: "1.2rem" }}>{t.subtopics.map((s: Any, j: number) => <li key={j}><b>{s.title}</b> {s.start !== undefined && <Ts t={s.start} />}<span className="small muted"> — {s.summary}</span></li>)}</ul></div>}
          <div className="row wrap" style={{ marginTop: ".4rem" }}>
            {(t.concepts || []).slice(0, 8).map((c: string) => <span className="kw" key={c}>{c}</span>)}
          </div>
          {t.examples?.length > 0 && <div className="small mt"><b>Examples:</b> {t.examples.slice(0, 2).join(" · ")}</div>}
          {t.arguments?.length > 0 && <div className="small mt"><b>Arguments:</b> {t.arguments.slice(0, 2).join(" · ")}</div>}
          {t.related?.length > 0 && <div className="small mt"><b>Related:</b> {t.related.map((r: Any) => <Pill key={r.id}>{r.title} — {r.relation}</Pill>)}</div>}
        </article>
      ))}
      {d.transitions?.length > 0 && (
        <article className="card"><h2>Transitions</h2>
          {d.transitions.map((tr: Any, i: number) => <div className="row small" key={i} style={{ alignItems: "flex-start", marginTop: ".4rem" }}><Ts t={tr.at} /><span><b>{byId[tr.from]?.title ?? tr.from}</b> → <b>{byId[tr.to]?.title ?? tr.to}</b>{tr.cue && <span className="muted"> · {tr.cue}</span>}</span></div>)}
        </article>
      )}
      {d.recurring?.length > 0 && (
        <article className="card"><h2>Recurring topics</h2>
          {d.recurring.map((r: Any, i: number) => <div key={i} className="small" style={{ marginTop: ".3rem" }}><b>{r.title}</b> returns {r.count ?? (r.occurrences || []).length} time(s)</div>)}
        </article>
      )}
    </div>
  );
}
