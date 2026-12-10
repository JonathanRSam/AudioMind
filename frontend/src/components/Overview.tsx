import { useState } from "react";
import { api, Any, fmtTime } from "../api";
import { Empty, ErrorBox, nav, Pill, Spinner, Ts, useApp } from "../ui";
import { allSummaryLangs, isRtl, langName, pickSummary } from "./helpers";

export default function Overview({ rec, arts }: { rec: Any; arts: Any; reload: () => void }) {
  const { languages, toast } = useApp();
  const langs = allSummaryLangs(arts);
  const [lang, setLang] = useState<string>(langs.includes(rec.language) ? rec.language : langs[0] || rec.language || "en");
  const [level, setLevel] = useState("standard");
  const [focus, setFocus] = useState("");
  const [kind, setKind] = useState("detailed");
  const [instr, setInstr] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const quick = pickSummary(arts, "quick", lang), detailed = pickSummary(arts, "detailed", lang), sections = pickSummary(arts, "sections", lang), take = pickSummary(arts, "takeaways", lang);
  const qa = arts.qa_report?.data;
  const rtl = isRtl(lang);
  const run = async (req: string) => { setBusy(true); setErr(null); try { await api.newRun(rec.id, req); toast("Plan created — see Agent activity."); nav(`/r/${rec.id}/agents`); } catch (e: Any) { setErr(e.message); } finally { setBusy(false); } };
  const regenerate = () => {
    const l = lang !== rec.language ? ` in ${langName(languages, lang)}` : "";
    const lv = level === "brief" ? "brief" : level === "deep" ? "detailed, thorough" : "";
    const k = kind === "quick" ? "quick" : kind === "detailed" ? "detailed" : kind === "sections" ? "section-by-section" : "key takeaways";
    run(`Give me a ${lv ? lv + " " : ""}${k} summary${l}${focus ? `, focusing on ${focus}` : ""}`);
  };
  const stale = (a: Any) => a?.stale && <Pill kind="warn">Out of date — transcript corrected</Pill>;

  if (!quick && !detailed && !sections && !take && !arts.custom?.length) {
    return <><ErrorBox error={err} /><Empty>No summaries yet. {rec.status === "processing" ? <><Spinner /> The agents are still working — see the Agent activity tab.</> : <>Ask the agents to create one below.</>}</Empty><div className="mt"><Controls {...{ rec, instr, setInstr, run, busy }} /></div></>;
  }
  return (
    <div className="col" style={{ gap: "1rem" }}>
      <ErrorBox error={err} />
      <div className="card flat row wrap">
        {langs.length > 1 && <label className="row small"><b>Language</b><select style={{ width: "auto" }} value={lang} onChange={(e) => setLang(e.target.value)}>{langs.map((l) => <option key={l} value={l}>{langName(languages, l)}</option>)}</select></label>}
        <span className="grow" />
        <label className="row small"><b>Regenerate</b>
          <select style={{ width: "auto" }} value={kind} onChange={(e) => setKind(e.target.value)} aria-label="Summary type"><option value="quick">Quick</option><option value="detailed">Detailed</option><option value="sections">Section-by-section</option><option value="takeaways">Key takeaways</option></select>
          <select style={{ width: "auto" }} value={level} onChange={(e) => setLevel(e.target.value)} aria-label="Detail level"><option value="brief">Brief</option><option value="standard">Standard</option><option value="deep">In depth</option></select>
        </label>
        <input type="text" style={{ width: 200 }} placeholder="Focus on… (optional)" value={focus} onChange={(e) => setFocus(e.target.value)} aria-label="Focus" />
        <button className="btn sm primary" disabled={busy} onClick={regenerate}>Generate</button>
      </div>

      {quick && (
        <article className="card" dir={rtl ? "rtl" : undefined}>
          <div className="row between"><h2 style={{ margin: 0 }}>{quick.data.headline || "Quick summary"}</h2>{stale(quick)}</div>
          <p style={{ fontSize: "1.05rem", marginTop: ".6rem" }}>{quick.data.overview}</p>
          {quick.data.purpose && <p className="muted small"><b>Purpose:</b> {quick.data.purpose}</p>}
          <ul style={{ paddingInlineStart: "1.2rem" }}>{(quick.data.key_points || []).map((k: Any, i: number) => <li key={i}>{k.text} {k.start !== undefined && <Ts t={k.start} />}</li>)}</ul>
        </article>
      )}
      {detailed && (
        <article className="card" dir={rtl ? "rtl" : undefined}>
          <div className="row between"><h2 style={{ margin: 0 }}>Detailed summary</h2><span className="row">{detailed.meta?.level && <Pill>{detailed.meta.level}</Pill>}{detailed.meta?.focus && <Pill kind="accent">focus: {detailed.meta.focus}</Pill>}{stale(detailed)}</span></div>
          {detailed.data.overview && <p className="mt">{detailed.data.overview}</p>}
          {(detailed.data.sections || []).map((s: Any, i: number) => <div key={i} style={{ marginTop: ".9rem" }}><h3>{s.heading} {s.start !== undefined && <Ts t={s.start} />}</h3><p>{s.body}</p></div>)}
          {(detailed.data.conclusions || []).length > 0 && <><h3 className="mt">Conclusions</h3><ul>{detailed.data.conclusions.map((c: string, i: number) => <li key={i}>{c}</li>)}</ul></>}
        </article>
      )}
      <div className="grid g2">
        {sections && (
          <article className="card" dir={rtl ? "rtl" : undefined}>
            <h2>By section</h2>
            {(sections.data.sections || []).map((s: Any, i: number) => <div key={i} style={{ marginTop: ".7rem" }}><div className="row"><b>{s.title}</b><Ts t={s.start} label={`${fmtTime(s.start)}–${fmtTime(s.end)}`} /></div><div className="small">{s.summary}</div></div>)}
          </article>
        )}
        {take && (
          <article className="card" dir={rtl ? "rtl" : undefined}>
            <h2>Key takeaways</h2>
            <ol style={{ paddingInlineStart: "1.2rem" }}>{(take.data.takeaways || []).map((t: Any, i: number) => <li key={i} style={{ marginBottom: ".5rem" }}>{t.text} {t.start !== undefined && <Ts t={t.start} />}{t.why && <div className="small muted">{t.why}</div>}</li>)}</ol>
          </article>
        )}
      </div>
      {(arts.custom || []).map((c: Any, i: number) => (
        <article className="card" key={i}>
          <div className="row between"><h2 style={{ margin: 0 }}>{c.data.title}</h2><Pill kind="accent">custom analysis</Pill></div>
          <div className="small muted">Instruction: “{c.data.instruction}”</div>
          {c.data.blocks.map((b: Any, j: number) => <div key={j} style={{ marginTop: ".8rem" }}>{b.heading && <h3>{b.heading} {b.start !== undefined && b.start !== null && <Ts t={b.start} />}</h3>}<div style={{ whiteSpace: "pre-wrap" }}>{b.body}</div></div>)}
          {c.data.notes && <div className="note mt">{c.data.notes}</div>}
          {c.data.tool_trace?.length > 0 && <details className="mt small"><summary>How the agent got there ({c.data.tool_trace.length} tool call(s))</summary>{c.data.tool_trace.map((t: Any, k: number) => <div key={k} className="mono">{t.tool}({JSON.stringify(t.args || {}).slice(0, 100)}) → {String(t.result || t.error || "").slice(0, 100)}</div>)}</details>}
        </article>
      ))}
      <Controls {...{ rec, instr, setInstr, run, busy }} />
      {qa && (
        <article className="card">
          <div className="row between wrap"><h2 style={{ margin: 0 }}>Quality assurance</h2><Pill kind={qa.score >= 0.9 ? "ok" : qa.score >= 0.7 ? "warn" : "bad"}>Score {Math.round(qa.score * 100)}%</Pill></div>
          <p className="small muted">Checks the agents ran on their own output before presenting it: is every quote traceable to the transcript, are timestamps consistent, do topics cover the recording.</p>
          <div className="grid g3">
            {[["Transcript coverage", qa.metrics.transcript_coverage], ["Topic coverage", qa.metrics.topic_coverage], ["Items verified", 1 - (qa.metrics.insight_unverified_share || 0)]].map(([l, v]: Any) => <div className="metric" key={l}><b>{Math.round((v ?? 0) * 100)}%</b><span className="small muted">{l}</span></div>)}
            <div className="metric"><b>{qa.metrics.insight_items ?? 0}</b><span className="small muted">insight items checked</span></div>
          </div>
          {qa.issues?.map((is: Any, i: number) => <div key={i} className="note mt"><Pill kind={is.severity === "error" ? "bad" : is.severity === "warn" ? "warn" : ""}>{is.severity}</Pill> {is.message}</div>)}
        </article>
      )}
    </div>
  );
}

function Controls({ rec, instr, setInstr, run, busy }: Any) {
  return (
    <article className="card">
      <h2>Ask the agents for something specific</h2>
      <p className="small muted">Free-form instructions are planned dynamically — e.g. “Extract every statistic mentioned”, “Explain this in simple language”, “Make study notes focusing on neural networks”.</p>
      <textarea value={instr} onChange={(e) => setInstr(e.target.value)} placeholder="Describe what you want…" aria-label="Custom instruction" />
      <div className="row mt" style={{ marginTop: ".6rem" }}><button className="btn primary" disabled={busy || !instr.trim()} onClick={() => run(instr.trim())}>{busy ? <Spinner /> : "Plan & run"}</button><span className="muted small">for “{rec.title}”</span></div>
    </article>
  );
}
