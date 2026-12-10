import { useState } from "react";
import { Any } from "../api";
import { Empty, Pill, Ts, useApp } from "../ui";
import { isRtl, langName } from "./helpers";

const Verified = ({ v }: { v?: boolean }) => (v === false ? <Pill kind="warn">not verified</Pill> : <span title="The quoted text was found in the transcript" className="tiny" style={{ color: "var(--ok)" }}>✓ verified</span>);

export default function InsightsTab({ rec, arts }: { rec: Any; arts: Any }) {
  const { languages } = useApp();
  const langs = Object.keys(arts.insights || {});
  const [lang, setLang] = useState(langs.includes(rec.language) ? rec.language : langs[0]);
  const [view, setView] = useState("all");
  const art = arts.insights?.[lang];
  if (!art) return <Empty>No extracted information yet.</Empty>;
  const d = art.data;
  const sections: [string, string, Any[]][] = [
    ["concepts", "Concepts & definitions", d.concepts || []], ["arguments", "Arguments & claims", d.arguments || []], ["examples", "Examples & case studies", d.examples || []],
    ["qa", "Questions & answers", d.qa || []], ["references", "References, figures & statistics", d.references || []], ["actions", "Action items & recommendations", d.actions || []], ["conclusions", "Conclusions", d.conclusions || []],
  ];
  const quote = (x: Any) => x.quote && <div className="source small" style={{ marginTop: ".3rem" }}>“{x.quote}” <Ts t={x.start} /> <Verified v={x.verified} /></div>;
  const body = (k: string, x: Any, i: number) => {
    switch (k) {
      case "concepts": return <div key={i}><b>{x.term}</b>{x.topic && <span className="tiny muted"> · {x.topic}</span>}<div>{x.definition}</div>{quote(x)}</div>;
      case "arguments": return <div key={i}><b>{x.claim}</b> {x.stance && <Pill kind={x.stance === "for" ? "ok" : x.stance === "against" ? "bad" : ""}>{x.stance}</Pill>}{x.speaker && <Pill>{x.speaker}</Pill>}{x.support && <div className="small">Support: {x.support}</div>}{quote(x)}</div>;
      case "examples": return <div key={i}><b>{x.example}</b>{x.illustrates && <div className="small muted">Illustrates: {x.illustrates}</div>}{quote(x)}</div>;
      case "qa": return <div key={i} className="q"><b>Q: {x.question}</b> {x.status === "unanswered" ? <Pill kind="warn">unanswered in the recording</Pill> : <Pill kind="ok">answered</Pill>}<div>{x.answer ? `A: ${x.answer}` : <span className="muted">No answer was given in this recording.</span>}</div><div className="small row"><span className="muted">asked</span><Ts t={x.asked_at ?? x.start} />{x.answered_at != null && <><span className="muted">answered</span><Ts t={x.answered_at} /></>}</div></div>;
      case "references": return <div key={i}><Pill kind="teal">{x.type}</Pill> <b>{x.text}</b><div className="small muted">{x.context}</div>{quote(x)}</div>;
      case "actions": return <div key={i}><Pill kind="accent">{x.type}</Pill> {x.text}{x.owner && <Pill>{x.owner}</Pill>}{quote(x)}</div>;
      default: return <div key={i}>{x.text}{quote(x)}</div>;
    }
  };
  return (
    <div className="col" style={{ gap: "1rem" }} dir={isRtl(lang) ? "rtl" : undefined}>
      <div className="row wrap">
        <div className="row wrap grow" role="tablist" style={{ gap: ".3rem" }}>
          <button className={`btn sm ${view === "all" ? "primary" : ""}`} onClick={() => setView("all")}>All</button>
          {sections.filter(([, , a]) => a.length).map(([k, l, a]) => <button key={k} className={`btn sm ${view === k ? "primary" : ""}`} onClick={() => setView(k)}>{l.split(" ")[0]} ({a.length})</button>)}
        </div>
        {langs.length > 1 && <select style={{ width: "auto" }} value={lang} onChange={(e) => setLang(e.target.value)} aria-label="Language">{langs.map((l) => <option key={l} value={l}>{langName(languages, l)}</option>)}</select>}
      </div>
      <div className="note">Every item below is tied to a verbatim quote from the transcript. Items whose quote could not be found are removed or flagged “not verified”.{art.meta?.unverified ? ` ${art.meta.unverified} flagged.` : ""}{art.translated_from ? "" : ""}</div>
      {d.keywords?.length > 0 && (view === "all") && <article className="card"><h2>Keywords</h2><div>{d.keywords.map((k: Any) => <span className="kw" key={k.term}>{k.term}<small className="muted">×{k.count}</small></span>)}</div></article>}
      {sections.filter(([k, , a]) => a.length && (view === "all" || view === k)).map(([k, label, items]) => (
        <article className="card" key={k}><h2>{label}</h2><div className="col" style={{ gap: ".9rem" }}>{items.map((x, i) => body(k, x, i))}</div></article>
      ))}
      {d.uncertainties?.length > 0 && <article className="card"><h2>Uncertain or unclear passages</h2>{d.uncertainties.map((u: Any, i: number) => <div key={i} className="small row"><Ts t={u.start} /> {u.text || u.note}</div>)}</article>}
      {sections.every(([, , a]) => !a.length) && <Empty>Nothing was extracted from this recording.</Empty>}
    </div>
  );
}
