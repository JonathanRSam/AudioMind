import { Any, fmtDate, fmtDuration } from "../api";
import { Pill, STATUS_KIND } from "../ui";

export default function RecCard({ r, selected, onSelect }: { r: Any; selected?: boolean; onSelect?: (v: boolean) => void }) {
  return (
    <a className="card rec-card" href={`#/r/${r.id}`} style={selected ? { borderColor: "var(--accent)" } : undefined}>
      <div className="row between">
        <div className="row wrap" style={{ gap: ".3rem" }}>
          <Pill kind={STATUS_KIND[r.status] || ""}>{r.status === "ready" ? "Ready" : r.status}</Pill>
          <Pill>{r.audio_type === "music" ? "♪ Music" : r.audio_type === "mixed" ? "Mixed" : "Speech"}</Pill>
          {r.language && <Pill>{r.language_name || r.language}</Pill>}
        </div>
        {onSelect && <input type="checkbox" aria-label="Select for comparison" checked={!!selected} onClick={(e) => e.stopPropagation()} onChange={(e) => onSelect(e.target.checked)} />}
      </div>
      <h3>{r.title}</h3>
      {r.headline && <div className="small muted" style={{ display: "-webkit-box", WebkitLineClamp: 2, WebkitBoxOrient: "vertical", overflow: "hidden" }}>{r.headline}</div>}
      {!r.headline && r.status_detail && r.status !== "ready" && <div className="small muted">{r.status_detail}</div>}
      <div className="row wrap tiny muted"><span>{fmtDuration(r.duration || 0)}</span><span>·</span><span>{fmtDate(r.created_at)}</span>{(r.tags || []).map((t: string) => <Pill key={t} kind="teal">#{t}</Pill>)}</div>
    </a>
  );
}
