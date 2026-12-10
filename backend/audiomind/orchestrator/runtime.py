"""Orchestrator runtime: a LangGraph state machine (plan → dispatch → reflect → … → finalize) whose state lives in SQLite,
so a run can pause for human input/approval, survive restarts and be amended while it is executing."""
from __future__ import annotations

import json
import logging
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypedDict

from .. import config, db
from ..agents import AGENTS, AGENT_INFO
from ..agents.base import Ctx, TaskError
from ..llm import get_llm
from ..llm.base import LLMError, ProviderUnavailable, TransientError
from ..tools.audio import AudioError
from ..tools import builtin  # noqa: F401  (registers all tools)
from ..tools.registry import ToolBox, ToolError
from ..utils import fmt_ts
from . import planner, tasks as T

log = logging.getLogger("audiomind.orchestrator")
EXEC = ThreadPoolExecutor(max_workers=4, thread_name_prefix="run")
_tls = threading.local()
_driving: set[int] = set()
_dlock = threading.Lock()
ACTIVE = ("planning", "running", "awaiting_input", "awaiting_approval")


# ====================================================================== persistence helpers
def log_event(run_id: int, kind: str, message: str, agent: str | None = None, task_key: str | None = None, level: str = "info", **data: Any) -> None:
    run = db.q1("SELECT recording_id FROM runs WHERE id=?", [run_id])
    db.x("INSERT INTO run_events (run_id, recording_id, ts, level, agent, kind, task_key, message, data) VALUES (?,?,?,?,?,?,?,?,?)",
         [run_id, run["recording_id"] if run else None, time.time(), level, agent, kind, task_key, message[:1200], db.jd(data) if data else None])


def get_run(run_id: int) -> dict | None:
    r = db.q1("SELECT * FROM runs WHERE id=?", [run_id])
    if r:
        r["options"] = db.jl(r["options"], {})
        r["amendments"] = db.jl(r["amendments"], [])
        r["summary"] = db.jl(r["summary"], None) if r.get("summary") and str(r["summary"]).startswith("{") else r.get("summary")
    return r


def set_run(run_id: int, **f: Any) -> None:
    for k in ("options", "amendments", "summary"):
        if k in f and not isinstance(f[k], str) and f[k] is not None:
            f[k] = db.jd(f[k])
    db.x(f"UPDATE runs SET {','.join(k + '=?' for k in f)} WHERE id=?", list(f.values()) + [run_id])


def run_tasks(run_id: int) -> list[dict]:
    rows = db.q("SELECT * FROM run_tasks WHERE run_id=? ORDER BY id", [run_id])
    for r in rows:
        r["params"] = db.jl(r["params"], {})
        r["deps"] = db.jl(r["deps"], [])
        r["result"] = db.jl(r["result"], None)
        r["tools"] = db.jl(r["tools"], [])
        r["requires_approval"] = bool(r["requires_approval"])
    return rows


def set_task(task_id: int, **f: Any) -> None:
    for k in ("params", "deps", "result", "tools"):
        if k in f and not isinstance(f[k], str) and f[k] is not None:
            f[k] = db.jd(f[k])
    db.x(f"UPDATE run_tasks SET {','.join(k + '=?' for k in f)} WHERE id=?", list(f.values()) + [task_id])


def insert_tasks(run_id: int, new: list[dict]) -> None:
    for t in new:
        db.x("INSERT INTO run_tasks (run_id,key,type,agent,title,params,deps,status,result,requires_approval,reason,origin,finished_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
             [run_id, t["key"], t["type"], t["agent"], t["title"], db.jd(t["params"]), db.jd(t["deps"]), t["status"], db.jd(t["result"]) if t.get("result") else None,
              int(t.get("requires_approval", False)), t.get("reason", ""), t.get("origin", "plan"), time.time() if t["status"] == "skipped" else None])
        if t["status"] == "skipped":
            log_event(run_id, "reuse", f"{t['title']}: {t['result']['summary']}", agent=t["agent"], task_key=t["key"])


# ====================================================================== public API
def start_run(rec_id: str, request: str, options: dict | None = None) -> dict:
    options = options or {}
    active = db.q1(f"SELECT id FROM runs WHERE recording_id=? AND status IN ({','.join('?' * len(ACTIVE))}) ORDER BY id DESC", [rec_id, *ACTIVE])
    if active:
        amend(active["id"], request)
        return {"run_id": active["id"], "amended": True}
    rid = db.x("INSERT INTO runs (recording_id, request, status, options, amendments, created_at) VALUES (?,?,?,?,?,?)", [rec_id, request, "planning", db.jd(options), "[]", time.time()])
    db.update_recording(rec_id, status="processing", status_detail="Orchestrator is planning…")
    log_event(rid, "request", f"User request: {request}", agent="orchestrator")
    _submit(rid)
    return {"run_id": rid, "amended": False}


def amend(run_id: int, text: str, kind: str = "amendment") -> None:
    run = get_run(run_id)
    if not run:
        raise KeyError("run not found")
    ams = run["amendments"] + [{"text": text, "ts": time.time(), "consumed": False, "kind": kind}]
    set_run(run_id, amendments=ams)
    log_event(run_id, "amend", f"User changed the request while the run was active: “{text}”" if kind == "amendment" else f"User answered: “{text}”", agent="orchestrator")
    if run["status"] in ("awaiting_input", "awaiting_approval"):
        set_run(run_id, status="running", question=None)
        _submit(run_id)


def approve(run_id: int, task_key: str, decision: str, edits: dict | None = None) -> None:
    t = next((x for x in run_tasks(run_id) if x["key"] == task_key), None)
    if not t or t["status"] != "awaiting_approval":
        raise ValueError("This task is not waiting for approval.")
    if decision == "approve":
        params = {**t["params"], **(edits or {})}
        set_task(t["id"], status="pending", approval="approved", params=params)
        log_event(run_id, "approval", f"User approved “{t['title']}”" + (" with edits" if edits else ""), agent="orchestrator", task_key=task_key)
    else:
        set_task(t["id"], status="cancelled", approval="rejected", result={"summary": "Rejected by the user"}, finished_at=time.time())
        log_event(run_id, "approval", f"User rejected “{t['title']}” – dependent tasks will be skipped", agent="orchestrator", task_key=task_key, level="warn")
    set_run(run_id, status="running")
    _submit(run_id)


def cancel(run_id: int) -> None:
    run = get_run(run_id)
    if not run or run["status"] not in ACTIVE:
        return
    set_run(run_id, status="cancelling")
    log_event(run_id, "cancel", "Cancellation requested by the user", agent="orchestrator", level="warn")
    with _dlock:
        driving = run_id in _driving
    if not driving:
        _submit(run_id)


def recover() -> None:
    """After a server restart: resume interrupted runs (state is persisted)."""
    for r in db.q("SELECT id FROM runs WHERE status IN ('planning','running')"):
        db.x("UPDATE run_tasks SET status='pending' WHERE run_id=? AND status='running'", [r["id"]])
        log_event(r["id"], "info", "Server restarted – resuming this run", agent="orchestrator")
        _submit(r["id"])


def _submit(run_id: int) -> None:
    with _dlock:
        if run_id in _driving:
            return
        _driving.add(run_id)
    EXEC.submit(_drive, run_id)


def _drive(run_id: int) -> None:
    try:
        _attach_observer()
        graph = build_graph()
        graph({"run_id": run_id, "route": "plan"})
    except Exception as e:  # noqa: BLE001
        log.error("run %s crashed: %s", run_id, traceback.format_exc())
        log_event(run_id, "error", f"Orchestrator error: {e}", agent="orchestrator", level="error")
        set_run(run_id, status="failed", finished_at=time.time(), summary={"text": f"The run stopped unexpectedly: {e}"})
        run = get_run(run_id)
        if run:
            db.update_recording(run["recording_id"], status="failed" if not db.get_segments(run["recording_id"]) else "needs_attention", status_detail=str(e)[:200])
    finally:
        with _dlock:
            _driving.discard(run_id)
        # an amendment may have arrived just as the graph ended
        run = get_run(run_id)
        if run and run["status"] in ("running",) and any(not a["consumed"] for a in run["amendments"]):
            _submit(run_id)


# ====================================================================== LLM trace observer
_observed: set[int] = set()


def _attach_observer() -> None:
    llm = get_llm()
    if id(llm) in _observed:
        return
    _observed.add(id(llm))

    def obs(ev: dict) -> None:
        cur = getattr(_tls, "cur", None)
        if not cur:
            return
        run_id, key, agent = cur
        if ev["kind"] == "llm":
            log_event(run_id, "llm", f"{ev.get('task')} · {ev.get('model')} · {ev.get('ms')} ms · {ev.get('tokens_in')}→{ev.get('tokens_out')} tokens", agent=agent, task_key=key, level="debug", **{k: v for k, v in ev.items() if k != "kind"})
        elif ev["kind"] == "stt":
            log_event(run_id, "llm", f"speech-to-text · {ev.get('model')} · {ev.get('ms')} ms · {ev.get('segments')} segments", agent=agent, task_key=key, level="debug")
        elif ev["kind"] == "llm_retry":
            log_event(run_id, "retry", f"Provider hiccup ({ev.get('reason')}); waiting {ev.get('wait', 0)} s and retrying", agent=agent, task_key=key, level="warn")

    llm.observers.append(obs)


# ====================================================================== graph nodes
class S(TypedDict, total=False):
    run_id: int
    route: str


def node_plan(state: S) -> S:
    run_id = state["run_id"]
    run = get_run(run_id)
    rec = db.get_recording(run["recording_id"])
    if run["status"] == "cancelling":
        return {"route": "finalize"}
    existing = run_tasks(run_id)
    pending_am = [a for a in run["amendments"] if not a["consumed"]]
    if existing and not pending_am:
        return {"route": "dispatch"}
    set_run(run_id, status="planning")
    opts = run["options"]
    texts = [a["text"] for a in pending_am]
    if opts.get("preplanned") and not existing:
        plan = {"understanding": opts.get("understanding") or run["request"], "clarification": None, "tasks": opts["preplanned"], "cancel": [], "source": "user-selected"}
    else:
        log_event(run_id, "info", "Planning: asking the planner which tasks are needed" + (f" (adapting to {len(texts)} new instruction(s))" if existing else ""), agent="orchestrator")
        plan = planner.make_plan(rec, run["request"], existing, texts, fresh_upload=bool(opts.get("fresh")) and not existing)
    if plan.get("fallback_reason"):
        log_event(run_id, "adapt", plan["fallback_reason"], agent="orchestrator", level="warn")
    am = [{**a, "consumed": True} if not a["consumed"] else a for a in run["amendments"]]
    if plan.get("clarification"):
        set_run(run_id, status="awaiting_input", question=plan["clarification"], understanding=plan.get("understanding"), amendments=am)
        log_event(run_id, "clarify", f"I need more information: {plan['clarification']}", agent="orchestrator", level="warn")
        db.update_recording(rec["id"], status_detail="Waiting for your answer…")
        return {"route": "end"}
    for k in plan.get("cancel") or []:
        for t in existing:
            if t["key"] == k and t["status"] == "pending":
                set_task(t["id"], status="skipped", result={"summary": "Cancelled when the plan changed"}, finished_at=time.time())
    new = planner.repair(rec, plan.get("tasks") or [], existing, checkpoint=bool(opts.get("checkpoint")) and not existing)
    # drop tasks that already exist in this run
    have = {t["key"] for t in existing}
    new = [t for t in new if t["key"] not in have]
    insert_tasks(run_id, new)
    set_run(run_id, status="running", understanding=plan.get("understanding"), amendments=am, replans=(run.get("replans") or 0) + (1 if existing else 0), question=None)
    log_event(run_id, "plan", f"Plan ({plan.get('source')}): {plan.get('understanding')}", agent="orchestrator", tasks=[{"key": t["key"], "title": t["title"], "deps": t["deps"], "status": t["status"], "reason": t.get("reason")} for t in new])
    for t in new:
        if t["status"] != "skipped":
            log_event(run_id, "plan_task", f"+ {t['title']}" + (f" ← needs {', '.join(t['deps'])}" if t["deps"] else "") + (f"  ({t['origin']})" if t["origin"] == "prerequisite" else ""), agent="orchestrator", task_key=t["key"])
    return {"route": "dispatch"}


def _friendly(e: Exception) -> tuple[str, bool]:
    """(message, retriable)"""
    if isinstance(e, TaskError):
        return str(e), e.retriable
    if isinstance(e, ToolError):
        return f"A tool failed: {e}", e.transient
    if isinstance(e, ProviderUnavailable):
        return str(e), False
    if isinstance(e, TransientError):
        return f"The AI provider is temporarily unavailable ({e})", True
    if isinstance(e, LLMError):
        return str(e), False
    if isinstance(e, AudioError):
        return str(e), False
    return f"{type(e).__name__}: {e}", False


def execute_task(run_id: int, t: dict) -> None:
    spec = T.SPECS[t["type"]]
    run = get_run(run_id)
    rec_id = run["recording_id"]
    agent_id = spec.agent
    ainfo = AGENT_INFO[agent_id]
    attempts = (t["attempts"] or 0) + 1
    set_task(t["id"], status="running", attempts=attempts, started_at=time.time(), progress=0.0, error=None)
    log_event(run_id, "delegate", f"Orchestrator → {ainfo['name']}: {t['title']}" + (f" (attempt {attempts})" if attempts > 1 else ""), agent=agent_id, task_key=t["key"], reason=t.get("reason"))
    _tls.cur = (run_id, t["key"], agent_id)

    def tlog(kind: str, message: str, **data: Any) -> None:
        level = data.pop("level", "info")
        log_event(run_id, kind, message, agent=agent_id, task_key=t["key"], level=level, **data)

    tools = ToolBox(log=tlog, retries=2)
    ctx = Ctx(run_id, {**t, "params": t["params"]}, rec_id, get_llm(), tools, tlog, lambda f: set_task(t["id"], progress=f))
    try:
        if t["type"] == "review_transcript":
            result = {"summary": "Transcript reviewed and approved by the user"}
        else:
            result = AGENTS[agent_id].run(ctx)
        result = {**result, "warnings": ctx.warnings}
        set_task(t["id"], status="done", result=result, tools=tools.used, finished_at=time.time(), progress=1.0)
        tlog("result", f"✓ {t['title']}: {result.get('summary', 'done')}")
    except Exception as e:  # noqa: BLE001
        msg, retriable = _friendly(e)
        if not isinstance(e, (TaskError, ToolError, ProviderUnavailable, TransientError, LLMError, AudioError)):
            log.error("task %s crashed: %s", t["key"], traceback.format_exc())
        if retriable and attempts <= config.settings.task_retries:
            wait = min(2 ** attempts, 8)
            tlog("retry", f"{t['title']} failed ({msg[:140]}). Retrying in {wait}s (attempt {attempts + 1}/{config.settings.task_retries + 1})", level="warn")
            set_task(t["id"], status="pending", error=msg, tools=tools.used)
            time.sleep(wait)
        else:
            hint = getattr(e, "hint", None)
            set_task(t["id"], status="failed", error=msg, tools=tools.used, finished_at=time.time(), result={"summary": msg, "hint": hint, "warnings": ctx.warnings})
            tlog("error", f"✗ {t['title']} failed: {msg}", level="error")
    finally:
        _tls.cur = None


def node_dispatch(state: S) -> S:
    run_id = state["run_id"]
    run = get_run(run_id)
    if run["status"] == "cancelling":
        return {"route": "finalize"}
    tasks = run_tasks(run_id)
    status = {t["key"]: t["status"] for t in tasks}
    types = {t["key"]: t["type"] for t in tasks}
    SOFT = ("qa_check", "index")  # these only wait for their dependencies to *finish*; they still run on whatever succeeded
    TERMINAL = ("done", "skipped", "failed", "blocked", "cancelled")
    for t in tasks:  # cascade: dependents of failed/blocked/cancelled tasks cannot run
        if t["status"] == "pending":
            bad = [d for d in t["deps"] if status.get(d) in ("failed", "blocked", "cancelled") and (t["type"] not in SOFT or types.get(d) in ("validate_audio", "transcribe"))]
            if bad:
                set_task(t["id"], status="blocked", result={"summary": f"Not run because “{bad[0]}” did not complete"}, finished_at=time.time())
                status[t["key"]] = "blocked"
                log_event(run_id, "skip", f"{t['title']} skipped: it depends on “{bad[0]}” which did not complete", agent=t["agent"], task_key=t["key"], level="warn")
    ready = [t for t in tasks if status[t["key"]] == "pending" and all(status.get(d) in (TERMINAL if t["type"] in SOFT else ("done", "skipped")) for d in t["deps"])]
    need_approval = [t for t in ready if t["requires_approval"] and t.get("approval") != "approved"]
    runnable = [t for t in ready if t not in need_approval]
    if not runnable:
        if need_approval:
            for t in need_approval:
                set_task(t["id"], status="awaiting_approval")
                log_event(run_id, "approval_needed", f"Waiting for your approval: {t['title']}", agent="orchestrator", task_key=t["key"], level="warn")
            set_run(run_id, status="awaiting_approval")
            db.update_recording(run["recording_id"], status_detail="Waiting for your approval…")
            return {"route": "end"}
        if any(st == "awaiting_approval" for st in status.values()):  # resumed (e.g. after an amendment) while still waiting for the human
            set_run(run_id, status="awaiting_approval")
            return {"route": "end"}
        return {"route": "reflect"}
    n = max(1, config.settings.parallel_tasks)
    if len(runnable) > 1:
        log_event(run_id, "info", f"Running {min(n, len(runnable))} independent task(s) in parallel: " + ", ".join(t["title"] for t in runnable[:n]), agent="orchestrator")
    batch = runnable[:n]
    with ThreadPoolExecutor(max_workers=n) as pool:
        list(pool.map(lambda t: execute_task(run_id, t), batch))
    return {"route": "reflect"}


def node_reflect(state: S) -> S:
    run_id = state["run_id"]
    run = get_run(run_id)
    if run["status"] == "cancelling":
        return {"route": "finalize"}
    rec = db.get_recording(run["recording_id"])
    tasks = run_tasks(run_id)
    opts = run["options"]
    by_type = lambda ty: [t for t in tasks if t["type"] == ty]  # noqa: E731
    changed = False
    # --- 1. adapt to what validation discovered (the plan was made before the audio type was known)
    val = by_type("validate_audio")
    if val and val[0]["status"] in ("done", "skipped") and not opts.get("adapted") and rec.get("audio_type") in ("music", "mixed"):
        opts["adapted"] = True
        music, vocals = rec["audio_type"] == "music", (rec.get("options") or {}).get("has_vocals")
        dropped = []
        if music:
            for t in tasks:
                if t["status"] == "pending" and (t["type"] in ("topics", "insights", "diarize") or (t["type"] == "summary" and (t["params"]["variant"] != "quick" or not vocals))):
                    set_task(t["id"], status="skipped", result={"summary": "Not applicable: this is a music recording"}, finished_at=time.time())
                    dropped.append(t["title"])
        new = planner.repair(rec, [{"type": "music_analysis", "params": {}, "reason": f"Recording classified as {rec['audio_type']}"}], tasks)
        have = {t["key"] for t in tasks}
        new = [t for t in new if t["key"] not in have]
        if new:
            # music analysis must also be covered by QA / indexing ordering: make them wait for it
            for t in tasks:
                if t["type"] in ("index", "qa_check") and t["status"] == "pending":
                    set_task(t["id"], deps=t["deps"] + [n["key"] for n in new if n["type"] == "music_analysis"])
            insert_tasks(run_id, new)
        log_event(run_id, "adapt", f"Audio classified as {rec['audio_type']} → " + (f"dropped speech-only tasks ({', '.join(dropped)}); " if dropped else "") + "added the music-analysis path" + (" (instrumental – no lyrics)" if music and vocals is False else ""),
                  agent="orchestrator", level="warn", decision=(rec.get("options") or {}).get("type_decision"))
        set_run(run_id, options=opts)
        changed = True
    # --- 2. nothing to analyse after transcription?
    tr = by_type("transcribe")
    if tr and tr[0]["status"] == "done" and (tr[0]["result"] or {}).get("instrumental") and not opts.get("instr_adapted"):
        opts["instr_adapted"] = True
        for t in tasks:
            if t["status"] == "pending" and t["type"] in ("topics", "insights", "diarize", "summary", "translate_transcript", "custom_analysis"):
                set_task(t["id"], status="skipped", result={"summary": "No speech or lyrics to work with"}, finished_at=time.time())
        set_run(run_id, options=opts)
        changed = True
    # --- 3. quality assurance results → repairs (generate → verify → repair → re-verify)
    tasks = run_tasks(run_id)
    for qt in [t for t in tasks if t["type"] == "qa_check" and t["status"] == "done" and not (t["result"] or {}).get("reflected")]:
        res = qt["result"] or {}
        set_task(qt["id"], result={**res, "reflected": True})
        repairs = opts.setdefault("repairs", {})
        added: list[dict] = []
        for iss in res.get("issues", []):
            if iss["severity"] != "error" or iss["task_type"] not in ("topics", "insights", "summary", "translate_transcript"):
                continue
            ttype, ip = iss["task_type"], iss.get("params") or {}
            orig = next((t for t in tasks if t["type"] == ttype and (ttype != "summary" or t["params"].get("variant") == ip.get("variant")) and (ttype != "translate_transcript" or t["params"].get("lang") == ip.get("lang"))), None)
            base_key = orig["key"] if orig else ttype
            if repairs.get(base_key, 0) >= 1:
                log_event(run_id, "qa", f"Issue remains after one repair attempt ({iss['message']}) – reporting it to the user", agent="retrieval", level="warn")
                continue
            repairs[base_key] = repairs.get(base_key, 0) + 1
            params = {**((orig or {}).get("params") or {}), **{k: v for k, v in ip.items() if k != "variant"}, "feedback": ip.get("feedback") or iss["message"], "force": True}
            key = f"{base_key}#fix"
            added.append({"key": key, "type": ttype, "agent": T.SPECS[ttype].agent, "title": f"Repair: {T.SPECS[ttype].title(params)}", "params": params, "deps": [qt["key"]], "status": "pending",
                          "reason": f"QA found a problem: {iss['message']}", "origin": "repair", "requires_approval": False})
            log_event(run_id, "qa", f"Quality problem → {iss['message']} Scheduling a repair for the {AGENT_INFO[T.SPECS[ttype].agent]['name']}.", agent="retrieval", level="warn", task_key=qt["key"])
        if added:
            added += [{"key": "index#fix", "type": "index", "agent": "retrieval", "title": "Re-index after repair", "params": {"force": True}, "deps": [a["key"] for a in added], "status": "pending", "reason": "Keep knowledge base in sync", "origin": "repair", "requires_approval": False},
                      {"key": "qa_check#2", "type": "qa_check", "agent": "retrieval", "title": "Quality assurance (re-check)", "params": {}, "deps": [a["key"] for a in added], "status": "pending", "reason": "Verify the repair", "origin": "repair", "requires_approval": False}]
            have = {t["key"] for t in tasks}
            insert_tasks(run_id, [a for a in added if a["key"] not in have])
            set_run(run_id, options=opts, replans=(run.get("replans") or 0) + 1)
            changed = True
    # --- 4. new user instructions?
    run = get_run(run_id)
    if any(not a["consumed"] for a in run["amendments"]):
        return {"route": "plan"}
    tasks = run_tasks(run_id)
    live = [t for t in tasks if t["status"] in ("pending", "running", "awaiting_approval")]
    if live:
        return {"route": "dispatch"}
    return {"route": "finalize"}


def node_finalize(state: S) -> S:
    run_id = state["run_id"]
    run = get_run(run_id)
    rec_id = run["recording_id"]
    tasks = run_tasks(run_id)
    cancelled = run["status"] == "cancelling"
    if cancelled:
        for t in tasks:
            if t["status"] in ("pending", "awaiting_approval"):
                set_task(t["id"], status="cancelled", result={"summary": "Cancelled"}, finished_at=time.time())
        tasks = run_tasks(run_id)
    done = [t for t in tasks if t["status"] == "done"]
    failed = [t for t in tasks if t["status"] == "failed"]
    blocked = [t for t in tasks if t["status"] == "blocked"]
    reused = [t for t in tasks if t["status"] == "skipped" and (t.get("result") or {}).get("reused")]
    warnings = [w for t in tasks for w in ((t.get("result") or {}).get("warnings") or [])]
    qa = [t for t in tasks if t["type"] == "qa_check" and t["status"] == "done"]
    score = (qa[-1]["result"] or {}).get("score") if qa else None
    rec = db.get_recording(rec_id)
    has_text = bool(db.q1("SELECT 1 AS x FROM segments WHERE recording_id=? LIMIT 1", [rec_id])) or (rec.get("options") or {}).get("transcribed")
    status = "cancelled" if cancelled else "failed" if failed and not done and not reused else "completed_with_errors" if failed or blocked else "completed"
    evaluation = _evaluate(run, tasks, status)
    text = (f"{len(done)} task(s) completed" + (f", {len(reused)} reused from earlier work" if reused else "") + (f", {len(failed)} failed" if failed else "") + (f", {len(blocked)} skipped" if blocked else "")
            + (f". Quality score {score:.0%}." if score is not None else "."))
    set_run(run_id, status=status, finished_at=time.time(), summary={"text": text, "evaluation": evaluation, "warnings": warnings[:12], "failed": [{"title": t["title"], "error": t["error"]} for t in failed]})
    if not has_text and any(t["type"] in ("validate_audio", "transcribe") and t["status"] == "failed" for t in tasks):
        err = next(t["error"] for t in tasks if t["type"] in ("validate_audio", "transcribe") and t["status"] == "failed")
        db.update_recording(rec_id, status="failed", status_detail=err[:300])
    elif failed or warnings and any("gap" in w.lower() or "could not be transcribed" in w for w in warnings):
        db.update_recording(rec_id, status="needs_attention", status_detail=(failed[0]["error"] if failed else "Some parts need attention")[:300])
    else:
        db.update_recording(rec_id, status="ready" if has_text else rec.get("status", "ready"), status_detail="Ready")
    if cancelled and not has_text:
        db.update_recording(rec_id, status="uploaded", status_detail="Processing cancelled")
    log_event(run_id, "final", f"Run {status}: {text}" + (f" Evaluation: {evaluation.get('comment')}" if evaluation else ""), agent="orchestrator", level="error" if status == "failed" else "info")
    return {"route": "end"}


def _evaluate(run: dict, tasks: list[dict], status: str) -> dict:
    """Orchestrator's own final check: does what was produced satisfy the request?"""
    summary = [{"task": t["title"], "status": t["status"], "result": (t.get("result") or {}).get("summary")} for t in tasks if t["status"] != "pending"]
    try:
        r = get_llm().json("run_eval", "You are the Orchestrator evaluating whether the executed tasks satisfy the user's request. Return JSON {\"satisfied\":bool,\"comment\":str (one sentence, honest, mention anything missing)}.",
                           json.dumps({"request": run["request"], "tasks": summary}, ensure_ascii=False), payload={"request": run["request"], "tasks": summary, "status": status}, max_tokens=300)
        if isinstance(r, dict) and "satisfied" in r:
            return {"satisfied": bool(r["satisfied"]), "comment": str(r.get("comment", ""))[:300]}
    except Exception:  # noqa: BLE001
        pass
    ok = status.startswith("completed") and not any(t["status"] == "failed" for t in tasks)
    return {"satisfied": ok, "comment": "All requested tasks completed." if ok else "Some requested tasks did not complete – see the failed tasks."}


# ====================================================================== graph wiring
def build_graph():
    try:
        from langgraph.graph import END, START, StateGraph
    except Exception:  # noqa: BLE001 – the same state machine without LangGraph
        def run_loop(state: S) -> S:
            nodes = {"plan": node_plan, "dispatch": node_dispatch, "reflect": node_reflect, "finalize": node_finalize}
            cur = state.get("route", "plan")
            for _ in range(400):
                if cur == "end":
                    break
                state = {**state, **nodes[cur](state)}
                cur = state["route"]
            return state
        return run_loop
    g = StateGraph(S)
    g.add_node("plan", node_plan)
    g.add_node("dispatch", node_dispatch)
    g.add_node("reflect", node_reflect)
    g.add_node("finalize", node_finalize)
    g.add_edge(START, "plan")
    route = lambda s: s["route"]  # noqa: E731
    g.add_conditional_edges("plan", route, {"dispatch": "dispatch", "finalize": "finalize", "end": END})
    g.add_conditional_edges("dispatch", route, {"reflect": "reflect", "finalize": "finalize", "end": END})
    g.add_conditional_edges("reflect", route, {"plan": "plan", "dispatch": "dispatch", "finalize": "finalize"})
    g.add_edge("finalize", END)
    app = g.compile()
    return lambda state: app.invoke({"run_id": state["run_id"]}, {"recursion_limit": 400})


def run_detail(run_id: int, after_event: int = 0) -> dict | None:
    run = get_run(run_id)
    if not run:
        return None
    tasks = run_tasks(run_id)
    live = [t for t in tasks if t["status"] != "skipped"]
    prog = (sum(1 for t in live if t["status"] in ("done", "failed", "blocked", "cancelled")) + sum(t["progress"] or 0 for t in live if t["status"] == "running")) / max(1, len(live)) if live else (1.0 if run["status"] not in ACTIVE else 0.0)
    events = db.q("SELECT * FROM run_events WHERE run_id=? AND id>? ORDER BY id LIMIT 800", [run_id, after_event])
    for e in events:
        e["data"] = db.jl(e["data"], None)
    return {**run, "tasks": tasks, "progress": min(1.0, prog), "events": events, "agents": AGENT_INFO}
