import { useState } from "react";
import { api, Any } from "../api";
import RecCard from "../components/RecCard";
import UploadForm from "../components/UploadForm";
import { Empty, ErrorBox, Modal, nav, Spinner, useApp, useAsync } from "../ui";

export default function Library() {
  const { languages, toast } = useApp();
  const [f, setF] = useState<Any>({ q: "", folder: "", language: "", audio_type: "", status: "", tag: "", min_duration: "", max_duration: "" });
  const [sel, setSel] = useState<string[]>([]);
  const [upload, setUpload] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const folders = useAsync(() => api.folders(), []);
  const recs = useAsync(() => api.recordings({ ...f, min_duration: f.min_duration ? Number(f.min_duration) * 60 : "", max_duration: f.max_duration ? Number(f.max_duration) * 60 : "" }), [JSON.stringify(f)]);
  const set = (k: string, v: string) => setF((o: Any) => ({ ...o, [k]: v }));
  const all: Any[] = recs.data || [];
  const tags = Array.from(new Set(all.flatMap((r) => r.tags || [])));

  const newFolder = async () => { const n = prompt("Folder name"); if (n?.trim()) { try { await api.createFolder(n.trim()); folders.reload(); } catch (e: Any) { setErr(e.message); } } };
  const renameFolder = async (fo: Any) => { const n = prompt("Rename folder", fo.name); if (n?.trim()) { await api.renameFolder(fo.id, n.trim()); folders.reload(); } };
  const delFolder = async (fo: Any) => { if (confirm(`Delete folder “${fo.name}”? Recordings inside are kept.`)) { await api.deleteFolder(fo.id); if (f.folder === fo.id) set("folder", ""); folders.reload(); recs.reload(); } };
  const move = async (folder_id: string) => { await Promise.all(sel.map((id) => api.patchRecording(id, { folder_id }))); toast(`Moved ${sel.length} recording(s)`); setSel([]); recs.reload(); };
  const delSel = async () => { if (!confirm(`Permanently delete ${sel.length} recording(s), including audio, transcripts and analyses?`)) return; await Promise.all(sel.map((id) => api.deleteRecording(id))); setSel([]); recs.reload(); };
  const tog = (id: string, v: boolean) => setSel((s) => (v ? [...s, id] : s.filter((x) => x !== id)));

  return (
    <>
      <div className="row between wrap"><h1 style={{ margin: 0 }}>Library</h1><div className="row"><button className="btn primary" onClick={() => setUpload(true)}>＋ Upload</button></div></div>
      <ErrorBox error={err} />
      <div className="grid mt" style={{ gridTemplateColumns: "minmax(0,220px) 1fr", alignItems: "start" }}>
        <aside className="col" aria-label="Folders">
          <div className="row between"><b className="small">Folders</b><button className="icon-btn" onClick={newFolder} title="New folder">＋</button></div>
          <button className={`btn sm ${f.folder === "" ? "primary" : ""}`} onClick={() => set("folder", "")}>All recordings</button>
          {(folders.data || []).map((fo: Any) => (
            <div className="row" key={fo.id}>
              <button className={`btn sm grow ${f.folder === fo.id ? "primary" : ""}`} style={{ justifyContent: "flex-start" }} onClick={() => set("folder", fo.id)}>▤ {fo.name}</button>
              <button className="icon-btn" title="Rename" onClick={() => renameFolder(fo)}>✎</button><button className="icon-btn" title="Delete" onClick={() => delFolder(fo)}>🗑</button>
            </div>
          ))}
        </aside>
        <div>
          <div className="card flat row wrap" style={{ marginBottom: "1rem" }}>
            <input type="search" className="grow" style={{ minWidth: 200 }} placeholder="Search titles, transcripts, tags…" value={f.q} onChange={(e) => set("q", e.target.value)} aria-label="Search recordings" />
            <select style={{ width: "auto" }} value={f.audio_type} onChange={(e) => set("audio_type", e.target.value)} aria-label="Type"><option value="">Any type</option><option value="speech">Speech</option><option value="music">Music</option><option value="mixed">Mixed</option></select>
            <select style={{ width: "auto" }} value={f.language} onChange={(e) => set("language", e.target.value)} aria-label="Language"><option value="">Any language</option>{languages.map((l: Any) => <option key={l.code} value={l.code}>{l.name}</option>)}</select>
            <select style={{ width: "auto" }} value={f.status} onChange={(e) => set("status", e.target.value)} aria-label="Status"><option value="">Any status</option><option value="ready">Ready</option><option value="processing">Processing</option><option value="failed">Failed</option></select>
            {tags.length > 0 && <select style={{ width: "auto" }} value={f.tag} onChange={(e) => set("tag", e.target.value)} aria-label="Tag"><option value="">Any tag</option>{tags.map((t: Any) => <option key={t}>{t}</option>)}</select>}
            <input type="number" style={{ width: 90 }} min={0} placeholder="Min min" value={f.min_duration} onChange={(e) => set("min_duration", e.target.value)} aria-label="Minimum minutes" />
            <input type="number" style={{ width: 90 }} min={0} placeholder="Max min" value={f.max_duration} onChange={(e) => set("max_duration", e.target.value)} aria-label="Maximum minutes" />
          </div>
          {sel.length > 0 && (
            <div className="card flat row wrap" style={{ marginBottom: "1rem", background: "var(--accent-soft)" }}>
              <b>{sel.length} selected</b>
              <select style={{ width: "auto" }} value="" onChange={(e) => e.target.value !== "" && move(e.target.value === "__none" ? "" : e.target.value)} aria-label="Move to folder"><option value="">Move to folder…</option><option value="__none">(no folder)</option>{(folders.data || []).map((fo: Any) => <option key={fo.id} value={fo.id}>{fo.name}</option>)}</select>
              {sel.length >= 2 && <button className="btn sm" onClick={() => nav(`/search?ids=${sel.join(",")}`)}>Compare / ask across</button>}
              <button className="btn sm danger" onClick={delSel}>Delete</button><button className="btn sm ghost" onClick={() => setSel([])}>Clear</button>
            </div>
          )}
          {recs.loading && <Spinner />}
          <div className="grid g3">{all.map((r) => <RecCard key={r.id} r={r} selected={sel.includes(r.id)} onSelect={(v) => tog(r.id, v)} />)}</div>
          {!recs.loading && all.length === 0 && <Empty>No recordings match. Clear the filters or upload a new file.</Empty>}
        </div>
      </div>
      {upload && <Modal title="Upload a recording" onClose={() => setUpload(false)}><UploadForm folderId={f.folder || undefined} /></Modal>}
    </>
  );
}
