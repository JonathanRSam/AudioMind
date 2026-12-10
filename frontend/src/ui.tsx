import { ReactNode, createContext, useContext, useEffect, useRef, useState } from "react";
import { Any, fmtTime } from "./api";

// ------------------------------------------------------------------ global app context (health, toasts, theme)
export interface AppCtx { health: Any; refreshHealth: () => void; toast: (m: string) => void; languages: Any[]; }
export const AppContext = createContext<AppCtx>({ health: null, refreshHealth() {}, toast() {}, languages: [] });
export const useApp = () => useContext(AppContext);

export const nav = (to: string) => { window.location.hash = to; };

export function Spinner() { return <span className="spin" aria-label="Loading" />; }
export function Pill({ children, kind = "" }: { children: ReactNode; kind?: string }) { return <span className={`pill ${kind}`}>{children}</span>; }
export function ErrorBox({ error }: { error: string | null }) { return error ? <div className="err" role="alert">{error}</div> : null; }
export function Empty({ children }: { children: ReactNode }) { return <div className="empty">{children}</div>; }

export function Modal({ title, onClose, children }: { title: string; onClose: () => void; children: ReactNode }) {
  useEffect(() => { const h = (e: KeyboardEvent) => e.key === "Escape" && onClose(); window.addEventListener("keydown", h); return () => window.removeEventListener("keydown", h); }, [onClose]);
  return (
    <div className="modal-bg" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal" role="dialog" aria-modal="true" aria-label={title}>
        <div className="row between mb"><h2 style={{ margin: 0 }}>{title}</h2><button className="icon-btn" onClick={onClose} aria-label="Close">✕</button></div>
        {children}
      </div>
    </div>
  );
}

export const AGENT_LABEL: Record<string, string> = { orchestrator: "Orchestrator", audio: "Audio", structure: "Structure", insight: "Insight", translation: "Translation", retrieval: "Knowledge & QA", system: "System" };
export function AgentTag({ agent }: { agent: string }) { return <span className={`agent-tag ag-${agent}`}>{AGENT_LABEL[agent] || agent}</span>; }

// ------------------------------------------------------------------ audio player context shared by transcript / citations / topics
export interface PlayerCtx { time: number; playing: boolean; seek: (t: number, play?: boolean) => void; toggle: () => void; recId: string | null; }
export const PlayerContext = createContext<PlayerCtx>({ time: 0, playing: false, seek() {}, toggle() {}, recId: null });
export const usePlayer = () => useContext(PlayerContext);

export function Ts({ t, label }: { t: number | null | undefined; label?: string }) {
  const p = usePlayer();
  if (t === null || t === undefined) return null;
  return <button className="ts" title="Play from here" onClick={() => p.seek(t, true)}>{label ?? fmtTime(t)}</button>;
}

// A deliberately small, safe markdown subset (bold, bullet lists, [n] citations). Never uses innerHTML.
export function MiniMd({ text, onCite }: { text: string; onCite?: (n: number) => void }) {
  const lines = (text || "").split("\n");
  const inline = (s: string, k: number) => {
    const parts: ReactNode[] = [];
    const re = /(\*\*[^*]+\*\*|\[\d+\])/g;
    let last = 0, m: RegExpExecArray | null, i = 0;
    while ((m = re.exec(s))) {
      if (m.index > last) parts.push(s.slice(last, m.index));
      const tok = m[0];
      if (tok.startsWith("**")) parts.push(<strong key={`${k}-${i++}`}>{tok.slice(2, -2)}</strong>);
      else { const n = parseInt(tok.slice(1, -1), 10); parts.push(<button key={`${k}-${i++}`} className="cite" onClick={() => onCite?.(n)} title={`Show source ${n}`}>{n}</button>); }
      last = m.index + tok.length;
    }
    parts.push(s.slice(last));
    return parts;
  };
  return <div className="md">{lines.map((l, i) => (/^\s*[-•]\s+/.test(l) ? <div key={i} style={{ paddingLeft: "1rem", textIndent: "-0.8rem" }}>• {inline(l.replace(/^\s*[-•]\s+/, ""), i)}</div> : <div key={i}>{l ? inline(l, i) : <br />}</div>))}</div>;
}

export function Highlight({ text, q }: { text: string; q: string }) {
  if (!q || q.length < 2) return <>{text}</>;
  const esc = q.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const parts = text.split(new RegExp(`(${esc})`, "ig"));
  return <>{parts.map((p, i) => (p.toLowerCase() === q.toLowerCase() ? <mark key={i}>{p}</mark> : p))}</>;
}

export function useInterval(fn: () => void, ms: number | null) {
  const ref = useRef(fn); ref.current = fn;
  useEffect(() => { if (ms === null) return; const id = setInterval(() => ref.current(), ms); return () => clearInterval(id); }, [ms]);
}

export function useAsync<T>(fn: () => Promise<T>, deps: Any[]) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [tick, setTick] = useState(0);
  useEffect(() => {
    let live = true; setLoading(true);
    fn().then((d) => { if (live) { setData(d); setError(null); } }).catch((e) => live && setError(e.message)).finally(() => live && setLoading(false));
    return () => { live = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, tick]);
  return { data, error, loading, reload: () => setTick((t) => t + 1), setData };
}

export function download(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a"); a.href = url; a.download = filename; document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

export const STATUS_KIND: Record<string, string> = { ready: "ok", completed: "ok", done: "ok", processing: "accent", running: "accent", failed: "bad", completed_with_errors: "warn", awaiting_approval: "warn", awaiting_input: "warn", cancelled: "" };
export const STATUS_ICON: Record<string, string> = { done: "✓", running: "●", pending: "○", skipped: "↷", failed: "!", blocked: "⊘", cancelled: "✕", awaiting_approval: "?" };
