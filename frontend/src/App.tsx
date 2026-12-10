import { useCallback, useEffect, useMemo, useState } from "react";
import { api, Any } from "./api";
import { AppContext, Pill, Spinner, nav, useInterval } from "./ui";
import Dashboard from "./pages/Dashboard";
import Library from "./pages/Library";
import SearchPage from "./pages/SearchPage";
import Recording from "./pages/Recording";

function useRoute() {
  const [h, setH] = useState(window.location.hash || "#/");
  useEffect(() => { const f = () => setH(window.location.hash || "#/"); window.addEventListener("hashchange", f); return () => window.removeEventListener("hashchange", f); }, []);
  const parts = h.replace(/^#\/?/, "").split("?")[0].split("/").filter(Boolean);
  return parts;
}

export default function App() {
  const [health, setHealth] = useState<Any>(null);
  const [languages, setLanguages] = useState<Any[]>([]);
  const [toastMsg, setToastMsg] = useState<string | null>(null);
  const [theme, setTheme] = useState<string>(() => localStorage.getItem("am-theme") || (window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState<Any[]>([]);
  const parts = useRoute();

  useEffect(() => { document.documentElement.dataset.theme = theme; localStorage.setItem("am-theme", theme); }, [theme]);
  const refreshHealth = useCallback(() => { api.health().then(setHealth).catch(() => setHealth({ offline_server: true })); }, []);
  useEffect(() => { refreshHealth(); api.languages().then(setLanguages).catch(() => {}); }, [refreshHealth]);
  useInterval(() => api.activeRuns().then(setActive).catch(() => {}), 2500);
  useEffect(() => { setOpen(false); window.scrollTo(0, 0); }, [parts.join("/")]);
  useEffect(() => { if (!toastMsg) return; const t = setTimeout(() => setToastMsg(null), 4500); return () => clearTimeout(t); }, [toastMsg]);

  const ctx = useMemo(() => ({ health, refreshHealth, toast: setToastMsg, languages }), [health, refreshHealth, languages]);
  const route = parts[0] || "";
  const p = health?.provider;

  let page;
  if (route === "r" && parts[1]) page = <Recording key={parts[1]} id={parts[1]} tab={parts[2] || "overview"} />;
  else if (route === "library") page = <Library />;
  else if (route === "search") page = <SearchPage />;
  else page = <Dashboard active={active} />;

  return (
    <AppContext.Provider value={ctx}>
      <div className="app">
        <aside className={`sidebar ${open ? "open" : ""}`}>
          <a className="brand" href="#/"><span className="logo"><svg width="20" height="20" viewBox="0 0 32 32"><path d="M7 16v0M11 11v10M15 7v18M19 12v8M23 14v4" stroke="#fff" strokeWidth="2.6" strokeLinecap="round" /></svg></span>AudioMind</a>
          <nav className="nav col" style={{ gap: ".15rem" }} aria-label="Main">
            <a href="#/" className={route === "" ? "on" : ""}>＋ New &amp; overview</a>
            <a href="#/library" className={route === "library" ? "on" : ""}>▤ Library</a>
            <a href="#/search" className={route === "search" ? "on" : ""}>⌕ Search &amp; compare</a>
          </nav>
          {active.length > 0 && (
            <div className="col">
              <div className="tiny muted" style={{ textTransform: "uppercase", letterSpacing: ".06em", fontWeight: 700 }}>Agents working</div>
              {active.slice(0, 4).map((r) => (
                <a key={r.id} href={`#/r/${r.recording_id}/agents`} style={{ textDecoration: "none", color: "inherit" }} className="card flat">
                  <div className="row small"><span className="dot pulse" /><b className="grow" style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{r.title}</b></div>
                  <div className="progress mt" style={{ marginTop: ".4rem" }}><i style={{ width: `${Math.round((r.progress || 0) * 100)}%` }} /></div>
                  <div className="tiny muted" style={{ marginTop: ".3rem" }}>{r.status === "awaiting_approval" || r.status === "awaiting_input" ? "⚠ Needs your input" : r.current || r.status}</div>
                </a>
              ))}
            </div>
          )}
          <div className="grow" />
          <div className="provider" aria-live="polite">
            {!health ? <Spinner /> : health.offline_server ? <span><span className="dot bad" /> Backend not reachable</span> : (
              <div className="col" style={{ gap: ".25rem" }}>
                <div className="row"><span className={`dot ${p?.llm ? "ok" : "warn"}`} /><b>{p?.llm ? "AI provider connected" : "Offline mode"}</b></div>
                <div className="muted tiny">{p?.llm ? `${p.label || ""} · ${p.chat_model || ""}` : "No API key: extractive analysis only."}</div>
                <div className="muted tiny">Search: {health.embeddings}{health.ffmpeg ? "" : " · ffmpeg missing!"}</div>
              </div>
            )}
          </div>
          <button className="btn sm" onClick={() => setTheme(theme === "dark" ? "light" : "dark")}>{theme === "dark" ? "☀ Light mode" : "☾ Dark mode"}</button>
        </aside>
        <main className="main">
          <button className="btn sm menu-btn" onClick={() => setOpen(!open)} aria-label="Menu">☰ Menu</button>
          {health && !health.offline_server && !health.provider?.llm && (
            <div className="banner" role="status">
              <b>Running without an AI provider.</b> Transcription of your own audio, translation, abstractive summaries and answers in other languages need a free Groq key — add <code>GROQ_API_KEY</code> to the <code>.env</code> file and restart. Bundled samples still work with extractive analysis.
            </div>
          )}
          {health?.offline_server && <div className="banner">The AudioMind backend is not reachable. Start it with <code>python run.py</code>.</div>}
          {page}
        </main>
      </div>
      {toastMsg && <div className="toast" role="status">{toastMsg}</div>}
    </AppContext.Provider>
  );
}
export { Pill, nav };
