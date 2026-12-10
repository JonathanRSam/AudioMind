import { useEffect, useMemo, useRef, useState } from "react";
import { api, Any, fmtTime } from "../api";
import { Empty, ErrorBox, Highlight, Pill, Ts, useApp, usePlayer } from "../ui";
import { isRtl } from "./helpers";

export default function TranscriptTab({ rec, tr, reload, translateLang }: { rec: Any; tr: Any; reload: () => void; translateLang?: string }) {
  const p = usePlayer();
  const { toast } = useApp();
  const [q, setQ] = useState("");
  const [follow, setFollow] = useState(true);
  const [editing, setEditing] = useState<number | null>(null);
  const [draft, setDraft] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [onlyUncertain, setOnlyUncertain] = useState(false);
  const [side, setSide] = useState<Any>(null);
  const [lang, setLang] = useState<string>(translateLang || "");
  const refs = useRef<Record<number, HTMLDivElement | null>>({});

  useEffect(() => { if (lang) api.transcript(rec.id, lang).then(setSide).catch(() => setSide(null)); else setSide(null); }, [lang, rec.id, tr]);
  const segs: Any[] = (side?.segments || tr?.segments) ?? [];
  const topicStarts = tr?.topic_starts || {};
  const activeIdx = useMemo(() => { let a = -1; for (const s of segs) { if (s.start <= p.time + 0.15) a = s.idx; else break; } return a; }, [segs, p.time]);
  useEffect(() => { if (follow && p.playing && activeIdx >= 0) refs.current[activeIdx]?.scrollIntoView({ block: "center", behavior: "smooth" }); }, [activeIdx, follow, p.playing]);
  if (!tr || !segs.length) return <Empty>No transcript yet.</Empty>;

  const needle = q.trim().toLowerCase();
  const matches = needle ? segs.filter((s) => s.text.toLowerCase().includes(needle) || (s.translation || "").toLowerCase().includes(needle)) : [];
  const shown = onlyUncertain ? segs.filter((s) => s.uncertain) : segs;
  const rtl = isRtl(rec.language);
  const save = async (idx: number) => {
    try { const r = await api.correct(rec.id, idx, draft); setEditing(null); toast(r.changed ? "Correction saved. Dependent analyses are marked out of date." : "No change."); reload(); } catch (e: Any) { setErr(e.message); }
  };
  const rename = async (from: string) => { const to = prompt(`Rename “${from}” to`, from); if (to?.trim() && to !== from) { await api.renameSpeaker(rec.id, from, to.trim()); reload(); } };

  return (
    <div>
      <div className="card flat row wrap" style={{ marginBottom: "1rem" }}>
        <input type="search" className="grow" style={{ minWidth: 180 }} placeholder="Search this transcript…" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Search transcript" />
        {needle && <><span className="small muted">{matches.length} match(es)</span>{matches[0] && <button className="btn sm" onClick={() => p.seek(matches[0].start, true)}>Jump to first</button>}</>}
        <label className="check"><input type="checkbox" checked={follow} onChange={(e) => setFollow(e.target.checked)} />Follow playback</label>
        <label className="check"><input type="checkbox" checked={onlyUncertain} onChange={(e) => setOnlyUncertain(e.target.checked)} />Uncertain only</label>
        {tr.translations?.length > 0 && <select style={{ width: "auto" }} value={lang} onChange={(e) => setLang(e.target.value)} aria-label="Side-by-side translation"><option value="">No translation</option>{tr.translations.map((l: string) => <option key={l} value={l}>Show {l.toUpperCase()}</option>)}</select>}
      </div>
      <ErrorBox error={err} />
      <div className="row wrap small muted" style={{ marginBottom: ".6rem" }}>
        <span>Click a line to play · double-click the text to correct it.</span>
        {tr.speakers?.map((s: string) => <button key={s} className="pill teal" style={{ cursor: "pointer" }} title="Rename speaker" onClick={() => rename(s)}>{s} ✎</button>)}
      </div>
      <div className="card" dir={rtl ? "rtl" : undefined}>
        {shown.map((s) => (
          <div key={s.idx}>
            {topicStarts[String(s.idx)] && !onlyUncertain && <div className="topic-head"><Pill kind="accent">Topic</Pill><h3>{topicStarts[String(s.idx)].title}</h3></div>}
            <div ref={(el) => { refs.current[s.idx] = el; }} className={`seg ${activeIdx === s.idx ? "active" : ""} ${s.uncertain ? "uncertain" : ""} ${s.kind === "gap" ? "gap" : ""}`}>
              <div><Ts t={s.start} /></div>
              <div>
                {s.speaker && <div className="spk">{s.speaker}</div>}
                {editing === s.idx ? (
                  <div className="col"><textarea autoFocus value={draft} onChange={(e) => setDraft(e.target.value)} dir="auto" /><div className="row"><button className="btn sm primary" onClick={() => save(s.idx)}>Save correction</button><button className="btn sm" onClick={() => setEditing(null)}>Cancel</button></div></div>
                ) : (
                  <div className="txt" onDoubleClick={() => { setEditing(s.idx); setDraft(s.text); }} onClick={() => p.seek(s.start, true)} title={s.uncertain ? "Low confidence – please check" : undefined}>
                    <Highlight text={s.text} q={q} />
                    {s.corrected && <Pill kind="ok">corrected</Pill>} {s.uncertain && s.kind !== "gap" && <Pill kind="warn">unclear</Pill>}
                  </div>
                )}
                {s.translation && <div className="tr" dir={isRtl(lang) ? "rtl" : "ltr"}><Highlight text={s.translation} q={q} />{s.translation_note && <div className="tiny muted">⚠ {s.translation_note}</div>}</div>}
              </div>
            </div>
          </div>
        ))}
      </div>
      <div className="tiny muted mt">Ends at {fmtTime(segs[segs.length - 1]?.end)}.</div>
    </div>
  );
}
