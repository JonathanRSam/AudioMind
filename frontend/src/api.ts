// Thin typed-ish client for the AudioMind API. Types are intentionally loose: the backend is the source of truth.
export type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) { super(message); this.status = status; }
}

async function parse(res: Response) {
  if (res.ok) return res.status === 204 ? null : res.json();
  let msg = `${res.status} ${res.statusText}`;
  try { const j = await res.json(); msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail ?? j); } catch { /* not json */ }
  throw new ApiError(msg, res.status);
}

const json = (method: string, body?: Any): RequestInit => ({ method, headers: { "Content-Type": "application/json" }, body: body === undefined ? undefined : JSON.stringify(body) });
const get = (u: string) => fetch(u).then(parse);
const send = (m: string, u: string, b?: Any) => fetch(u, json(m, b)).then(parse);

const qs = (o: Record<string, Any>) => {
  const p = new URLSearchParams();
  Object.entries(o).forEach(([k, v]) => { if (v !== undefined && v !== null && v !== "") p.set(k, String(v)); });
  const s = p.toString();
  return s ? `?${s}` : "";
};

export const api = {
  health: () => get("/api/health"),
  languages: () => get("/api/languages"),
  setPrefs: (b: Any) => send("PUT", "/api/preferences", b),
  recordings: (f: Record<string, Any> = {}) => get(`/api/recordings${qs(f)}`),
  recording: (id: string) => get(`/api/recordings/${id}`),
  patchRecording: (id: string, b: Any) => send("PATCH", `/api/recordings/${id}`, b),
  deleteRecording: (id: string) => send("DELETE", `/api/recordings/${id}`),
  upload: (fd: FormData) => fetch("/api/recordings", { method: "POST", body: fd }).then(parse),
  audioUrl: (id: string) => `/api/recordings/${id}/audio`,
  waveform: (id: string) => get(`/api/recordings/${id}/waveform`),
  transcript: (id: string, lang?: string) => get(`/api/recordings/${id}/transcript${qs({ lang })}`),
  correct: (id: string, idx: number, text: string) => send("PATCH", `/api/recordings/${id}/segments/${idx}`, { text }),
  renameSpeaker: (id: string, from: string, to: string) => send("POST", `/api/recordings/${id}/speakers`, { from, to }),
  artifacts: (id: string) => get(`/api/recordings/${id}/artifacts`),
  translateSelection: (id: string, b: Any) => send("POST", `/api/recordings/${id}/translate-selection`, b),
  newRun: (id: string, request: string, checkpoint = false) => send("POST", `/api/recordings/${id}/runs`, { request, checkpoint }),
  reanalyze: (id: string) => send("POST", `/api/recordings/${id}/reanalyze`),
  retry: (id: string) => send("POST", `/api/recordings/${id}/retry`),
  runs: (id: string) => get(`/api/recordings/${id}/runs`),
  activeRuns: () => get("/api/runs/active"),
  run: (runId: number, after = 0) => get(`/api/runs/${runId}?after=${after}`),
  amend: (runId: number, text: string, answer = false) => send("POST", `/api/runs/${runId}/amend`, { text, answer }),
  approve: (runId: number, task_key: string, decision: "approve" | "reject", edits?: Any) => send("POST", `/api/runs/${runId}/approve`, { task_key, decision, edits }),
  cancel: (runId: number) => send("POST", `/api/runs/${runId}/cancel`),
  downloadUrl: (runId: number, key: string) => `/api/runs/${runId}/download/${encodeURIComponent(key)}`,
  ask: (b: Any) => send("POST", "/api/ask", b),
  chat: (conv: string) => get(`/api/chat/${encodeURIComponent(conv)}`),
  clearChat: (conv: string) => send("DELETE", `/api/chat/${encodeURIComponent(conv)}`),
  feedback: (mid: number, value: number, note = "") => send("POST", `/api/messages/${mid}/feedback`, { value, note }),
  suggestions: (id: string) => get(`/api/recordings/${id}/suggestions`),
  search: (query: string, recording_ids?: string[]) => send("POST", "/api/search", { query, recording_ids }),
  folders: () => get("/api/folders"),
  createFolder: (name: string) => send("POST", "/api/folders", { name }),
  renameFolder: (id: string, name: string) => send("PATCH", `/api/folders/${id}`, { name }),
  deleteFolder: (id: string) => send("DELETE", `/api/folders/${id}`),
  reportSections: (id: string) => get(`/api/recordings/${id}/report/sections`),
  reportPreview: (id: string, b: Any) => send("POST", `/api/recordings/${id}/report/preview`, b),
  reportExport: async (id: string, b: Any): Promise<{ blob: Blob; filename: string }> => {
    const res = await fetch(`/api/recordings/${id}/report/export`, json("POST", b));
    if (!res.ok) await parse(res);
    const cd = res.headers.get("content-disposition") || "";
    const m = /filename\*?=(?:UTF-8'')?"?([^";]+)"?/i.exec(cd);
    return { blob: await res.blob(), filename: m ? decodeURIComponent(m[1]) : `report.${b.format}` };
  },
  faults: () => get("/api/faults"),
  armFault: (tool: string, times: number, mode: string) => send("POST", "/api/faults", { tool, times, mode }),
  clearFaults: () => send("DELETE", "/api/faults"),
  samples: () => get("/api/samples"),
  loadSample: (name: string, b: Any = {}) => send("POST", `/api/samples/${name}/load`, b),
};

// ---------------------------------------------------------------- helpers
export const fmtTime = (s: number | null | undefined) => {
  if (s === null || s === undefined || isNaN(s as number)) return "–";
  const t = Math.max(0, Math.floor(s));
  const h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), sec = t % 60;
  return (h ? `${h}:${String(m).padStart(2, "0")}` : String(m)) + `:${String(sec).padStart(2, "0")}`;
};
export const fmtDuration = (s: number) => (s >= 3600 ? `${(s / 3600).toFixed(1)} h` : s >= 60 ? `${Math.round(s / 60)} min` : `${Math.round(s)} s`);
export const fmtBytes = (n: number) => (n > 1e6 ? `${(n / 1e6).toFixed(1)} MB` : `${Math.round(n / 1e3)} KB`);
export const fmtDate = (ts: number) => new Date(ts * 1000).toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
