import { useRef, useState } from "react";
import { api, Any } from "../api";
import { ErrorBox, nav, Spinner, useApp } from "../ui";

export default function UploadForm({ folderId }: { folderId?: string }) {
  const { health, languages, toast } = useApp();
  const input = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [over, setOver] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [opts, setOpts] = useState<Any>({ title: "", instructions: "", target_language: "", pause_for_review: false, language: "" });
  const [adv, setAdv] = useState(false);
  const exts: string[] = health?.extensions || [];
  const maxMb = health?.limits?.max_upload_mb;
  const set = (k: string, v: Any) => setOpts((o: Any) => ({ ...o, [k]: v }));

  const pick = (f: File | undefined | null) => {
    setError(null);
    if (!f) return;
    const ext = "." + (f.name.split(".").pop() || "").toLowerCase();
    if (exts.length && !exts.includes(ext)) { setError(`“${ext}” isn't supported. Please use: ${exts.join(", ")}`); return; }
    if (maxMb && f.size > maxMb * 1048576) { setError(`That file is ${(f.size / 1048576).toFixed(0)} MB; the limit is ${maxMb} MB.`); return; }
    setFile(f);
  };
  const submit = async () => {
    if (!file) return;
    setBusy(true); setError(null);
    const fd = new FormData();
    fd.append("file", file);
    Object.entries(opts).forEach(([k, v]) => { if (v !== "" && v !== false) fd.append(k, String(v)); });
    if (folderId) fd.append("folder_id", folderId);
    try {
      const res = await api.upload(fd);
      toast("Uploaded — the agents are planning the analysis.");
      nav(`/r/${res.recording.id}/agents`);
    } catch (e: Any) { setError(e.message); } finally { setBusy(false); }
  };

  return (
    <div className="card">
      <div className={`drop ${over ? "over" : ""}`} role="button" tabIndex={0} aria-label="Choose an audio file"
        onClick={() => input.current?.click()} onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && input.current?.click()}
        onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
        onDrop={(e) => { e.preventDefault(); setOver(false); pick(e.dataTransfer.files[0]); }}>
        <input ref={input} type="file" hidden accept={exts.join(",") || "audio/*"} onChange={(e) => pick(e.target.files?.[0])} />
        {file ? <><strong>{file.name}</strong><div className="muted small">{(file.size / 1048576).toFixed(1)} MB · click to choose another</div></> :
          <><strong>Drop an audio file here</strong><div className="muted small">or click to browse · {exts.map((e) => e.slice(1)).join(", ") || "mp3, wav, m4a…"}{maxMb ? ` · up to ${maxMb} MB` : ""}</div></>}
      </div>
      <ErrorBox error={error} />
      {file && (
        <div className="col mt">
          <label className="field">What should the agents focus on? (optional)
            <textarea value={opts.instructions} onChange={(e) => set("instructions", e.target.value)} placeholder="e.g. “Focus on the statistics and give me study notes”, “Extract every action item”" />
          </label>
          <div className="row wrap">
            <label className="field grow" style={{ minWidth: 180 }}>Also translate into
              <select value={opts.target_language} onChange={(e) => set("target_language", e.target.value)}>
                <option value="">— no translation —</option>
                {languages.map((l: Any) => <option key={l.code} value={l.code}>{l.name}</option>)}
              </select>
            </label>
            <label className="check grow" style={{ minWidth: 220 }}><input type="checkbox" checked={opts.pause_for_review} onChange={(e) => set("pause_for_review", e.target.checked)} />
              <span><b>Pause for my review</b><br /><span className="muted small">Let me correct the transcript before analysis continues.</span></span></label>
          </div>
          <button className="btn sm ghost" style={{ alignSelf: "flex-start" }} onClick={() => setAdv(!adv)}>{adv ? "▾" : "▸"} More options</button>
          {adv && (
            <div className="row wrap">
              <label className="field grow" style={{ minWidth: 180 }}>Title<input type="text" value={opts.title} onChange={(e) => set("title", e.target.value)} placeholder="Defaults to the file name" /></label>
              <label className="field grow" style={{ minWidth: 180 }}>Spoken language (skip auto-detect)
                <select value={opts.language} onChange={(e) => set("language", e.target.value)}><option value="">Auto-detect</option>{languages.map((l: Any) => <option key={l.code} value={l.code}>{l.name}</option>)}</select></label>
            </div>
          )}
          <div className="row"><button className="btn primary" disabled={busy} onClick={submit}>{busy ? <><Spinner /> Uploading…</> : "Analyse with agents →"}</button></div>
        </div>
      )}
    </div>
  );
}
