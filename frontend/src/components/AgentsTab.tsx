import { useCallback, useEffect, useState } from "react";
import { api, Any, fmtDate, fmtTime } from "../api";
import { AgentTag, Empty, ErrorBox, nav, Pill, Spinner, STATUS_ICON, STATUS_KIND, useApp, useInterval } from "../ui";

const LIVE = ["planning", "running", "awaiting_input", "awaiting_approval", "cancelling"];
const RUN_LABEL: Record<string, string> = { planning: "Planning", running: "Working", awaiting_input: "Waiting for your answer", awaiting_approval: "Waiting for your approval", completed: "Completed", completed_with_errors: "Completed with problems", failed: "Failed", cancelled: "Cancelled", cancelling: "Cancelling" };

export default function AgentsTab({ rec, reload }: { rec: Any; reload: () => void }) {
  const { health } = useApp();
  const [runs, setRuns] = useState<Any[]>([]);
  const [sel, setSel] = useState<number | null>(null);
  const [run, setRun] = useState<Any>(null);
  const [err, setErr] = useState<string | null>(null);
  const [text, setText] = useState("");
  const [answer, setAnswer] = useState("");
  const [open, setOpen] = useState<Record<string, boolean>>({});
  const [filter, setFilter] = useState("all");

  const loadRuns = useCallback(async () => { try { const r = await api.runs(rec.id); setRuns(r); setSel((s) => s ?? r[0]?.id ?? null); } catch (e: Any) { setErr(e.message); } }, [rec.id]);
  useEffect(() => { loadRuns(); }, [loadRuns, rec.latest_run?.id]);
  const loadRun = useCallback(async () => { if (sel == null) return; try { setRun(await api.run(sel)); } catch (e: Any) { setErr(e.message); } }, [sel]);
  useEffect(() => { setRun(null); loadRun(); }, [loadRun]);
  const live = run && LIVE.includes(run.status);
  useInterval(() => { loadRun(); loadRuns(); if (live) reload(); }, live ? 1200 : null);
  // jump to a newer run automatically when one starts
  useEffect(() => { if (runs[0] && sel !== null && runs[0].id > sel && LIVE.includes(runs[0].status)) setSel(runs[0].id); }, [runs, sel]);

  const act = async (fn: () => Promise<Any>) => { setErr(null); try { await fn(); await loadRun(); await loadRuns(); reload(); } catch (e: Any) { setErr(e.message); } };
  if (!runs.length && !run) return <Empty>No agent runs yet for this recording.<div className="mt"><a href={`#/r/${rec.id}/overview`}>Ask for something on the Overview tab →</a></div></Empty>;

  const tasks: Any[] = run?.tasks || [];
  const waiting = tasks.filter((t) => t.status === "awaiting_approval");
  const failedAny = tasks.some((t) => t.status === "failed" || t.status === "blocked");
  const events: Any[] = (run?.events || []).filter((e: Any) => filter === "all" || (filter === "decisions" ? ["plan", "replan", "adapt", "delegate", "handoff", "approval", "approval_needed", "amend", "retry", "info", "request", "evaluate"].includes(e.kind) : filter === "tools" ? ["tool", "tool_error", "llm"].includes(e.kind) : e.level !== "info"));
  const counts = tasks.reduce((a: Any, t) => ({ ...a, [t.status]: (a[t.status] || 0) + 1 }), {});

  return (
    <div className="col" style={{ gap: "1rem" }}>
      <ErrorBox error={err} />
      <div className="row wrap">
        <select style={{ width: "auto", maxWidth: "100%" }} value={sel ?? ""} onChange={(e) => setSel(Number(e.target.value))} aria-label="Run">
          {runs.map((r) => <option key={r.id} value={r.id}>#{r.id} · {fmtDate(r.created_at)} · {r.request.slice(0, 60)} · {RUN_LABEL[r.status] || r.status}</option>)}
        </select>
        {run && <Pill kind={STATUS_KIND[run.status] || (live ? "accent" : "")}>{live && <span className="dot pulse" />}{RUN_LABEL[run.status] || run.status}</Pill>}
        {run && live && <button className="btn sm danger" onClick={() => act(() => api.cancel(run.id))}>Cancel run</button>}
        {run && !live && failedAny && <button className="btn sm primary" onClick={() => act(() => api.retry(rec.id))}>Retry failed tasks</button>}
      </div>

      {!run ? <Spinner /> : (
        <>
          <article className="card">
            <div className="row between wrap"><div><div className="tiny muted" style={{ textTransform: "uppercase", letterSpacing: ".06em", fontWeight: 700 }}>Orchestrator's understanding</div><h2 style={{ margin: ".2rem 0" }}>{run.understanding || "Planning…"}</h2><div className="small muted">Request: “{run.request}”</div></div>
              <div style={{ minWidth: 170 }}><div className="small muted">{Math.round((run.progress || 0) * 100)}% · {counts.done || 0} done{counts.skipped ? ` · ${counts.skipped} reused/skipped` : ""}{counts.failed ? ` · ${counts.failed} failed` : ""}</div><div className="progress"><i style={{ width: `${Math.round((run.progress || 0) * 100)}%` }} /></div>{run.replans > 0 && <div className="tiny muted" style={{ marginTop: ".3rem" }}>Re-planned {run.replans}×</div>}</div></div>
            {run.summary?.text && <div className="note mt"><b>Result:</b> {run.summary.text}{run.summary.evaluation?.comment ? ` — ${run.summary.evaluation.comment}` : ""}</div>}
          </article>

          {run.status === "awaiting_input" && run.question && (
            <article className="approval"><h3>The orchestrator needs a decision from you</h3><p>{run.question}</p>
              <form className="row" onSubmit={(e) => { e.preventDefault(); if (answer.trim()) act(async () => { await api.amend(run.id, answer.trim(), true); setAnswer(""); }); }}><input type="text" autoFocus value={answer} onChange={(e) => setAnswer(e.target.value)} placeholder="Your answer…" aria-label="Your answer" /><button className="btn primary">Answer</button></form></article>
          )}
          {waiting.map((t) => <Approval key={t.key} run={run} task={t} rec={rec} act={act} />)}

          <article className="card">
            <h2>Plan &amp; task graph</h2>
            <p className="small muted">Tasks run when their dependencies are done; independent ones run in parallel. Finished work is reused, never repeated.</p>
            {tasks.map((t) => {
              const deps: string[] = t.deps || [];
              return (
                <div key={t.key} className={`task ${t.status}`}>
                  <span className={`stat ${t.status}`} title={t.status}>{t.status === "running" ? <Spinner /> : STATUS_ICON[t.status] || "·"}</span>
                  <div style={{ minWidth: 0 }}>
                    <div className="row wrap" style={{ gap: ".4rem" }}><b>{t.title}</b><AgentTag agent={t.agent} />{t.origin && t.origin !== "plan" && <Pill kind={t.origin === "repair" ? "warn" : "teal"}>{t.origin === "prerequisite" ? "added: prerequisite" : t.origin === "repair" ? "added: repair" : t.origin}</Pill>}{t.attempts > 1 && <Pill kind="warn">{t.attempts} attempts</Pill>}{t.approval === "approved" && <Pill kind="ok">you approved</Pill>}</div>
                    {t.reason && <div className="tiny muted">Why: {t.reason}</div>}
                    {deps.length > 0 && <div className="tiny muted">After: {deps.join(", ")}</div>}
                    {t.result?.summary && <div className="small">{t.result.summary}</div>}
                    {t.error && <div className="small" style={{ color: "var(--bad)" }}>{t.error}</div>}
                    {t.result?.path && <a className="small" href={api.downloadUrl(run.id, t.key)}>⬇ Download result</a>}
                    {t.status === "running" && t.progress > 0 && <div className="progress" style={{ marginTop: ".3rem", maxWidth: 260 }}><i style={{ width: `${Math.round(t.progress * 100)}%` }} /></div>}
                    {t.tools?.length > 0 && <>
                      <button className="btn sm ghost" style={{ padding: 0 }} onClick={() => setOpen({ ...open, [t.key]: !open[t.key] })}>{open[t.key] ? "▾" : "▸"} {t.tools.length} tool call(s)</button>
                      {open[t.key] && <div className="mono tiny">{t.tools.map((c: Any, i: number) => <div key={i} style={{ color: c.ok ? undefined : "var(--bad)" }}>{c.ok ? "✓" : "✗"} {c.tool} · {c.ms} ms{c.error ? ` · ${c.error}` : ""}{c.attempt > 1 ? ` · attempt ${c.attempt}` : ""}</div>)}</div>}
                    </>}
                  </div>
                  <span className="tiny muted">{t.started_at && t.finished_at ? `${(t.finished_at - t.started_at).toFixed(1)}s` : ""}</span>
                </div>
              );
            })}
          </article>

          {live && (
            <article className="card"><h3>Change your mind mid-run</h3><p className="small muted">The orchestrator will re-plan: finished tasks stay, unneeded ones are dropped, new ones are added.</p>
              <form className="row" onSubmit={(e) => { e.preventDefault(); if (text.trim()) act(async () => { await api.amend(run.id, text.trim()); setText(""); }); }}><input type="text" value={text} onChange={(e) => setText(e.target.value)} placeholder="e.g. “Also translate everything into French” or “Skip the summary”" aria-label="Amend request" /><button className="btn">Update plan</button></form></article>
          )}

          <article className="card">
            <div className="row between wrap"><h2 style={{ margin: 0 }}>Live trace</h2>
              <div className="row" role="tablist">{[["all", "Everything"], ["decisions", "Decisions & handoffs"], ["tools", "Tools & models"], ["problems", "Warnings"]].map(([k, l]) => <button key={k} className={`btn sm ${filter === k ? "primary" : ""}`} onClick={() => setFilter(k)}>{l}</button>)}</div></div>
            <div className="events mt" style={{ marginTop: ".7rem" }} role="log" aria-live="off">
              {events.length === 0 && <div className="small muted" style={{ padding: ".8rem" }}>No events.</div>}
              {events.map((e) => (
                <div key={e.id} className={`ev ${e.level} ${e.kind}`}>
                  <span className="mono muted">{fmtTime(e.ts - (run.created_at || e.ts))}</span><span><AgentTag agent={e.agent || "system"} /></span><span>{e.message}</span>
                </div>
              ))}
            </div>
          </article>
        </>
      )}
      {health?.faults_enabled && <Faults />}
    </div>
  );
}

function Approval({ run, task, rec, act }: { run: Any; task: Any; rec: Any; act: (f: () => Promise<Any>) => void }) {
  const [fmt, setFmt] = useState(task.params?.format || "pdf");
  const isReview = task.type === "review_transcript";
  return (
    <article className="approval">
      <h3>{isReview ? "Checkpoint — please review the transcript" : `Approval needed: ${task.title}`}</h3>
      {isReview ? <p>The agents paused before analysing so you can fix transcription errors. Open the transcript, double-click any line to correct it, then continue. Your corrections are used by every later step.</p>
        : <p>This will create a file from the analysis results. Nothing is produced until you approve.{task.params?.lang ? ` Language: ${task.params.lang}.` : ""}</p>}
      <div className="row wrap">
        {isReview && <a className="btn" href={`#/r/${rec.id}/transcript`}>Open transcript</a>}
        {!isReview && <select style={{ width: "auto" }} value={fmt} onChange={(e) => setFmt(e.target.value)} aria-label="Format"><option value="pdf">PDF</option><option value="docx">Word</option><option value="txt">Text</option></select>}
        <button className="btn primary" onClick={() => act(() => api.approve(run.id, task.key, "approve", isReview ? undefined : { format: fmt }))}>{isReview ? "Continue analysis" : "Approve"}</button>
        <button className="btn danger" onClick={() => act(() => api.approve(run.id, task.key, "reject"))}>{isReview ? "Skip the rest" : "Reject"}</button>
        {!isReview && <button className="btn ghost" onClick={() => nav(`/r/${rec.id}/export`)}>Use the report designer instead</button>}
      </div>
    </article>
  );
}

function Faults() {
  const [d, setD] = useState<Any>(null);
  const [tool, setTool] = useState("");
  const [mode, setMode] = useState("transient");
  const [times, setTimes] = useState(2);
  const load = () => api.faults().then((f) => { setD(f); setTool((t) => t || f.tools?.[0] || ""); }).catch(() => {});
  useEffect(() => { load(); }, []);
  if (!d?.enabled) return null;
  const armed = Object.entries(d.armed || {});
  return (
    <article className="card">
      <h3>Resilience testing</h3>
      <p className="small muted">Arm a simulated tool failure, then start a run to watch retries, fallbacks and re-planning. <b>Transient</b> failures recover after a retry; <b>permanent</b> ones force the agents to adapt or report the problem honestly.</p>
      <div className="row wrap"><select style={{ width: "auto" }} value={tool} onChange={(e) => setTool(e.target.value)} aria-label="Tool to break">{(d.tools || []).map((t: string) => <option key={t}>{t}</option>)}</select>
        <select style={{ width: "auto" }} value={mode} onChange={(e) => setMode(e.target.value)} aria-label="Failure mode"><option value="transient">transient</option><option value="permanent">permanent</option></select>
        <input type="number" style={{ width: 80 }} min={1} max={20} value={times} onChange={(e) => setTimes(Number(e.target.value))} aria-label="Number of failures" />
        <button className="btn" onClick={() => api.armFault(tool, times, mode).then(load)}>Arm failure</button><button className="btn" onClick={() => api.clearFaults().then(load)}>Clear all</button></div>
      {armed.length > 0 && <div className="mt">{armed.map(([k, v]: Any) => <Pill key={k} kind="warn">{k}: {JSON.stringify(v)}</Pill>)}</div>}
    </article>
  );
}
