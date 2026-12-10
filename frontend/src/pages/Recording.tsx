import { useCallback, useEffect, useState } from "react";
import { api, Any, fmtBytes, fmtDate, fmtDuration } from "../api";
import PlayerProvider from "../components/Player";
import { ErrorBox, nav, Pill, Spinner, STATUS_KIND, useApp, useInterval } from "../ui";
import Overview from "../components/Overview";
import TranscriptTab from "../components/TranscriptTab";
import TopicsTab from "../components/TopicsTab";
import InsightsTab from "../components/InsightsTab";
import ChatTab from "../components/ChatTab";
import TranslationTab from "../components/TranslationTab";
import MusicTab from "../components/MusicTab";
import AgentsTab from "../components/AgentsTab";
import ExportTab from "../components/ExportTab";

const ACTIVE = ["planning", "running", "awaiting_input", "awaiting_approval", "cancelling"];

export default function Recording({ id, tab }: { id: string; tab: string }) {
  const { toast } = useApp();
  const [rec, setRec] = useState<Any>(null);
  const [arts, setArts] = useState<Any>(null);
  const [tr, setTr] = useState<Any>(null);
  const [error, setError] = useState<string | null>(null);
  const [editing, setEditing] = useState(false);
  const [title, setTitle] = useState("");

  const load = useCallback(async () => {
    try {
      const r = await api.recording(id); setRec(r);
      const [a, t] = await Promise.all([api.artifacts(id), r.segment_count ? api.transcript(id) : Promise.resolve(null)]);
      setArts(a); setTr(t); setError(null);
    } catch (e: Any) { setError(e.message); }
  }, [id]);
  useEffect(() => { load(); }, [load]);
  const busy = rec && (rec.status === "processing" || ACTIVE.includes(rec.latest_run?.status));
  useInterval(load, busy ? 2500 : null);

  if (error && !rec) return <><ErrorBox error={error} /><a href="#/library">← Back to library</a></>;
  if (!rec || !arts) return <Spinner />;

  const music = rec.audio_type === "music" || Object.keys(arts.music || {}).length > 0;
  const tabs: [string, string][] = [["overview", "Overview"], ["transcript", "Transcript"], ["topics", "Topics"], ["insights", "Insights"], ["chat", "Ask AI"], ["translation", "Translation"], ...(music ? [["music", "Music"] as [string, string]] : []), ["agents", "Agent activity"], ["export", "Export"]];
  const topics = (arts.topics?.[rec.language] || Object.values(arts.topics || {})[0] as Any)?.data?.topics || [];
  const stale = rec.stale;

  const saveTitle = async () => { await api.patchRecording(id, { title }); setEditing(false); load(); };
  const del = async () => { if (confirm("Delete this recording and everything derived from it? This cannot be undone.")) { await api.deleteRecording(id); toast("Recording deleted"); nav("/library"); } };
  const addTag = async () => { const t = prompt("Add a tag"); if (t?.trim()) { await api.patchRecording(id, { tags: [...(rec.tags || []), t.trim()] }); load(); } };

  return (
    <PlayerProviderWrap rec={rec} topics={topics}>
      <div className="row between wrap" style={{ alignItems: "flex-start" }}>
        <div className="grow">
          {editing ? (
            <form className="row" onSubmit={(e) => { e.preventDefault(); saveTitle(); }}><input type="text" autoFocus value={title} onChange={(e) => setTitle(e.target.value)} /><button className="btn primary sm">Save</button><button type="button" className="btn sm" onClick={() => setEditing(false)}>Cancel</button></form>
          ) : <h1 style={{ marginBottom: ".3rem" }}>{rec.title} <button className="icon-btn" title="Rename" onClick={() => { setTitle(rec.title); setEditing(true); }}>✎</button></h1>}
          <div className="row wrap small muted">
            <Pill kind={STATUS_KIND[rec.status]}>{rec.status === "ready" ? "Ready" : rec.status}</Pill>
            <Pill>{rec.audio_type === "music" ? "♪ Music" : rec.audio_type === "mixed" ? "Speech + music" : "Speech"}</Pill>
            {rec.language && <Pill>{rec.language_name}</Pill>}
            <span>{fmtDuration(rec.duration || 0)} · {rec.format?.toUpperCase()} · {fmtBytes(rec.size_bytes || 0)} · {fmtDate(rec.created_at)}</span>
            {(rec.tags || []).map((t: string) => <Pill key={t} kind="teal">#{t} <button className="icon-btn" style={{ padding: 0 }} aria-label={`Remove tag ${t}`} onClick={async () => { await api.patchRecording(id, { tags: rec.tags.filter((x: string) => x !== t) }); load(); }}>×</button></Pill>)}
            <button className="btn sm ghost" onClick={addTag}>＋ tag</button>
          </div>
          {rec.status !== "ready" && rec.status_detail && <div className="note mt small">{rec.status_detail}</div>}
        </div>
        <button className="btn sm danger" onClick={del}>Delete</button>
      </div>
      {(rec.options?.quality_issues || []).length > 0 && <div className="banner mt small"><b>Audio quality notes:</b> {(rec.options.quality_issues as string[]).join(" · ")}</div>}
      {stale && <div className="banner mt small row wrap"><span className="grow"><b>You corrected the transcript.</b> Some analyses were built from the old text.</span><button className="btn sm primary" onClick={async () => { await api.reanalyze(id); toast("Re-analysing affected parts only…"); nav(`/r/${id}/agents`); }}>Re-analyse affected parts</button></div>}

      <div className="tabs" role="tablist">{tabs.map(([k, l]) => <button key={k} role="tab" aria-selected={tab === k} className={`tab ${tab === k ? "on" : ""}`} onClick={() => nav(`/r/${id}/${k}`)}>{l}{k === "agents" && busy ? " ●" : ""}</button>)}</div>

      {tab === "overview" && <Overview rec={rec} arts={arts} reload={load} />}
      {tab === "transcript" && <TranscriptTab rec={rec} tr={tr} reload={load} />}
      {tab === "topics" && <TopicsTab rec={rec} arts={arts} />}
      {tab === "insights" && <InsightsTab rec={rec} arts={arts} />}
      {tab === "chat" && <ChatTab rec={rec} />}
      {tab === "translation" && <TranslationTab rec={rec} arts={arts} tr={tr} reload={load} />}
      {tab === "music" && <MusicTab rec={rec} arts={arts} />}
      {tab === "agents" && <AgentsTab rec={rec} reload={load} />}
      {tab === "export" && <ExportTab rec={rec} arts={arts} />}
    </PlayerProviderWrap>
  );
}

function PlayerProviderWrap({ rec, topics, children }: { rec: Any; topics: Any[]; children: React.ReactNode }) {
  if (!rec.has_audio) return <>{children}</>;
  return <PlayerProvider rec={rec} topics={topics}>{children}</PlayerProvider>;
}
