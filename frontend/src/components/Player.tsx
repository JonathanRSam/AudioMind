import { useEffect, useMemo, useRef, useState } from "react";
import { api, Any, fmtTime } from "../api";
import { PlayerContext } from "../ui";

const PALETTE = ["#b4532a", "#2f6f6a", "#6b4e9b", "#a76a06", "#2f7a49", "#9a2a20", "#1f4f86"];

export default function PlayerProvider({ rec, topics, children }: { rec: Any; topics: Any[]; children: React.ReactNode }) {
  const audio = useRef<HTMLAudioElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const wrap = useRef<HTMLDivElement>(null);
  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [peaks, setPeaks] = useState<number[]>([]);
  const [rate, setRate] = useState(1);
  const [audioErr, setAudioErr] = useState(false);
  const dur = rec.duration || 0;

  useEffect(() => { api.waveform(rec.id).then((w) => setPeaks(w.peaks)).catch(() => setPeaks([])); }, [rec.id]);

  const ctx = useMemo(() => ({
    time, playing, recId: rec.id,
    seek: (t: number, play = false) => { const a = audio.current; if (!a) return; a.currentTime = Math.max(0, t); setTime(a.currentTime); if (play) a.play().catch(() => {}); },
    toggle: () => { const a = audio.current; if (!a) return; a.paused ? a.play().catch(() => {}) : a.pause(); },
  }), [time, playing, rec.id]);

  // allow deep links like #/r/ID/transcript?t=123
  useEffect(() => {
    const t = new URLSearchParams(window.location.hash.split("?")[1] || "").get("t");
    if (t && audio.current) { const n = parseFloat(t); const go = () => { if (audio.current) audio.current.currentTime = n; setTime(n); }; audio.current.readyState > 0 ? go() : audio.current.addEventListener("loadedmetadata", go, { once: true }); }
  }, [rec.id]);

  useEffect(() => {
    const c = canvas.current, w = wrap.current; if (!c || !w) return;
    const draw = () => {
      const dpr = window.devicePixelRatio || 1, W = w.clientWidth, H = w.clientHeight;
      c.width = W * dpr; c.height = H * dpr; const g = c.getContext("2d")!; g.scale(dpr, dpr); g.clearRect(0, 0, W, H);
      const cs = getComputedStyle(document.documentElement); const ink = cs.getPropertyValue("--ink-3").trim() || "#999"; const acc = cs.getPropertyValue("--accent").trim() || "#b4532a";
      const n = Math.max(1, Math.floor(W / 3)); const prog = dur ? time / dur : 0;
      for (let i = 0; i < n; i++) {
        const v = peaks.length ? peaks[Math.min(peaks.length - 1, Math.floor((i / n) * peaks.length))] : 0.05;
        const h = Math.max(2, v * (H - 8)); g.fillStyle = i / n <= prog ? acc : ink; g.globalAlpha = i / n <= prog ? 1 : 0.55;
        g.fillRect(i * 3, (H - h) / 2, 2, h);
      }
    };
    draw(); const ro = new ResizeObserver(draw); ro.observe(w); return () => ro.disconnect();
  }, [peaks, time, dur]);

  const onWave = (e: React.PointerEvent) => {
    const r = (e.currentTarget as HTMLElement).getBoundingClientRect();
    ctx.seek(((e.clientX - r.left) / r.width) * dur);
  };
  const regions = (topics || []).flatMap((t: Any, i: number) => (t.occurrences || []).map((o: Any, j: number) => ({ key: `${t.id}-${j}`, title: t.title, start: o.start, end: o.end, color: PALETTE[i % PALETTE.length] })));
  const cur = regions.find((r) => time >= r.start && time <= r.end);

  const key = (e: React.KeyboardEvent) => {
    if (e.key === "ArrowLeft") { ctx.seek(time - 5); e.preventDefault(); } else if (e.key === "ArrowRight") { ctx.seek(time + 5); e.preventDefault(); }
  };

  return (
    <PlayerContext.Provider value={ctx}>
      <div className="player" onKeyDown={key}>
        <audio ref={audio} src={rec.has_audio ? api.audioUrl(rec.id) : undefined} preload="metadata" onTimeUpdate={(e) => setTime(e.currentTarget.currentTime)}
          onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} onEnded={() => setPlaying(false)} onError={() => setAudioErr(true)} />
        <div className="row">
          <button className="btn primary" onClick={ctx.toggle} aria-label={playing ? "Pause" : "Play"} style={{ width: 44, height: 44, borderRadius: 99, padding: 0 }}>{playing ? "❚❚" : "▶"}</button>
          <div className="grow">
            <div ref={wrap} className="wave" onPointerDown={onWave} role="slider" tabIndex={0} aria-label="Audio position" aria-valuemin={0} aria-valuemax={Math.round(dur)} aria-valuenow={Math.round(time)} aria-valuetext={fmtTime(time)}>
              {regions.map((r) => <div key={r.key} className="region" title={r.title} style={{ left: `${(r.start / dur) * 100}%`, width: `${((r.end - r.start) / dur) * 100}%`, background: r.color }} />)}
              <canvas ref={canvas} />
              <div className="cursor" style={{ left: `${dur ? (time / dur) * 100 : 0}%` }} />
            </div>
            <div className="row between tiny muted" style={{ marginTop: ".2rem" }}>
              <span className="mono">{fmtTime(time)} / {fmtTime(dur)}</span>
              <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{cur ? `Now: ${cur.title}` : ""}</span>
              <span className="row" style={{ gap: ".2rem" }}>
                <button className="icon-btn" onClick={() => ctx.seek(time - 10)} title="Back 10 s">⟲10</button>
                <button className="icon-btn" onClick={() => ctx.seek(time + 10)} title="Forward 10 s">10⟳</button>
                <select aria-label="Speed" value={rate} style={{ width: "auto", padding: ".1rem .3rem", fontSize: ".75rem" }} onChange={(e) => { const v = Number(e.target.value); setRate(v); if (audio.current) audio.current.playbackRate = v; }}>
                  {[0.75, 1, 1.25, 1.5, 2].map((v) => <option key={v} value={v}>{v}×</option>)}</select>
              </span>
            </div>
          </div>
        </div>
        {audioErr && <div className="err mt small">The audio could not be loaded in this browser (the format may not be supported for playback).</div>}
      </div>
      {children}
    </PlayerContext.Provider>
  );
}
