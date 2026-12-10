import { useState } from "react";
import { api, Any } from "../api";
import UploadForm from "../components/UploadForm";
import RecCard from "../components/RecCard";
import { Empty, ErrorBox, nav, Pill, Spinner, useApp, useAsync, useInterval } from "../ui";

export default function Dashboard({ active }: { active: Any[] }) {
  const { toast } = useApp();
  const recs = useAsync(() => api.recordings(), []);
  const samples = useAsync(() => api.samples(), []);
  const [busy, setBusy] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useInterval(() => recs.reload(), active.length ? 4000 : null);

  const load = async (name: string) => {
    setBusy(name); setErr(null);
    try { const r = await api.loadSample(name); toast("Sample loaded — watch the agents plan and work."); nav(`/r/${r.recording.id}/agents`); }
    catch (e: Any) { setErr(e.message); } finally { setBusy(null); }
  };
  const list = (recs.data || []).slice(0, 6);

  return (
    <>
      <section className="hero">
        <h1>Turn any recording into something you can search, question and trust.</h1>
        <p>A team of cooperating agents transcribes your audio, finds its structure, extracts what matters and answers questions with timestamped citations — and shows you every step it takes.</p>
      </section>
      <div className="grid g2" style={{ alignItems: "start" }}>
        <UploadForm />
        <div className="card">
          <h2>No audio at hand? Try a sample</h2>
          <p className="muted small">One click loads a bundled recording and starts the full agent pipeline. Each exercises a different path.</p>
          <ErrorBox error={err} />
          {samples.loading && <Spinner />}
          <div className="col">
            {(samples.data || []).map((s: Any) => (
              <div key={s.name} className="row card flat" style={{ padding: ".6rem .8rem" }}>
                <div className="grow"><div className="row wrap"><b>{s.title}</b><Pill kind="teal">{s.kind}</Pill></div><div className="small muted">{s.description}</div></div>
                <button className="btn sm primary" disabled={!!busy} onClick={() => load(s.name)}>{busy === s.name ? <Spinner /> : "Load"}</button>
              </div>
            ))}
          </div>
        </div>
      </div>
      <div className="row between mt" style={{ marginTop: "2rem" }}><h2 style={{ margin: 0 }}>Recent recordings</h2><a href="#/library" className="small">View library →</a></div>
      <div className="grid g3 mt">
        {list.map((r: Any) => <RecCard key={r.id} r={r} />)}
      </div>
      {!recs.loading && list.length === 0 && <Empty>Nothing here yet. Upload a file or load a sample to begin.</Empty>}
    </>
  );
}
