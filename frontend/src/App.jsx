import React, { useEffect, useMemo, useState } from "react";
import { Card, CardHeader, CardTitle, CardDescription, CardContent } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Alert, AlertTitle, AlertDescription } from "@/components/ui/alert";

const API_BASE = (
  import.meta.env.VITE_API_BASE_URL || (import.meta.env.DEV ? "http://localhost:8000" : "")
).replace(/\/$/, "");

async function fetchWithTimeout(url, opts = {}, timeoutMs = 90000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(new Error("timeout")), timeoutMs);
  try {
    return await fetch(url, { ...opts, signal: opts.signal || controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

function friendlyFetchError(err) {
  const msg = String(err?.message || err || "");
  if (msg.includes("timeout") || err?.name === "AbortError") {
    return "Request timed out. The backend may be waking up (Render free tier can take ~50s after inactivity). Please retry in a moment.";
  }
  if (msg.includes("Failed to fetch") || msg.includes("NetworkError") || msg.includes("Load failed")) {
    return "Cannot reach backend right now. If this is a free-tier deployment, it may be waking up (can take ~50s). Please retry shortly.";
  }
  return msg || "Request failed.";
}

async function apiFetch(path, opts = {}) {
  if (!API_BASE) throw new Error("VITE_API_BASE_URL is not configured. Set it at build time for production deployments.");
  let res;
  try {
    res = await fetchWithTimeout(`${API_BASE}${path}`, {
      credentials: "include",
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    }, opts.timeoutMs || 90000);
  } catch (err) {
    throw new Error(friendlyFetchError(err));
  }
  let data = null;
  try { data = await res.json(); } catch { data = null; }
  if (!res.ok) {
    const detail = data?.detail || data?.error || `HTTP ${res.status}`;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return data;
}

function parseSseBlock(block) {
  // block is text between blank lines
  let event = "message";
  const dataLines = [];
  for (const line of block.split(/\r?\n/)) {
    if (line.startsWith("event:")) event = line.slice(6).trim();
    else if (line.startsWith("data:")) dataLines.push(line.slice(5).replace(/^ /, ""));
    // ignore comments/other fields
  }
  if (dataLines.length === 0 && event === "message") return null;
  const raw = dataLines.join("\n");
  let data = raw;
  try { data = JSON.parse(raw); } catch { /* keep raw */ }
  return { event, data, raw };
}

async function queryRagStream(question, mode = "gemini", sessionId = null, handlers = {}, signal) {
  if (!API_BASE) throw new Error("VITE_API_BASE_URL is not configured. Set it at build time for production deployments.");
  let res;
  try {
    res = await fetch(`${API_BASE}/query/stream`, {
      method: "POST",
      credentials: "include",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify({ question, mode, session_id: sessionId }),
      signal,
    });
  } catch (err) {
    throw new Error(friendlyFetchError(err));
  }
  if (!res.ok) {
    let data = null;
    try { data = await res.json(); } catch { data = null; }
    const detail = data?.detail || data?.error || `HTTP ${res.status}`;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  const reader = res.body?.getReader();
  if (!reader) throw new Error("Streaming response body unavailable.");
  const decoder = new TextDecoder();
  let buffer = "";
  let finalPayload = null;
  let sawError = null;
  const emit = (evt) => {
    if (!evt) return;
    if (evt.event === "delta") {
      const text = typeof evt.data === "object" && evt.data ? (evt.data.text ?? "") : String(evt.data ?? "");
      if (text && handlers.onDelta) handlers.onDelta(text);
    } else if (evt.event === "status") {
      if (handlers.onStatus) handlers.onStatus(evt.data);
    } else if (evt.event === "final") {
      const d = evt.data;
      if (!d || typeof d !== "object" || (typeof d.answer !== "string" && typeof d.status !== "string")) {
        sawError = { detail: "Malformed final response from stream." };
        if (handlers.onError) handlers.onError(sawError);
        return;
      }
      finalPayload = d;
      if (handlers.onFinal) handlers.onFinal(d);
    } else if (evt.event === "error") {
      sawError = evt.data;
      if (handlers.onError) handlers.onError(evt.data);
    }
  };
  while (true) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
    // split on blank line (\n\n or \r\n\r\n)
    let idx;
    while ((idx = buffer.search(/\r?\n\r?\n/)) !== -1) {
      const block = buffer.slice(0, idx);
      buffer = buffer.slice(idx + (buffer.startsWith("\r\n", idx) ? 4 : 2));
      if (block.trim()) emit(parseSseBlock(block));
    }
    if (done) break;
  }
  if (buffer.trim()) emit(parseSseBlock(buffer));
  if (sawError) {
    const detail = typeof sawError === "object" && sawError ? (sawError.detail || JSON.stringify(sawError)) : String(sawError);
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  if (!finalPayload) throw new Error("Stream ended before final response.");
  return finalPayload;
}

async function queryRag(question, mode = "gemini", sessionId = null) {
  return apiFetch("/query", { method: "POST", body: JSON.stringify({ question, mode, session_id: sessionId }) });
}

function usePath() {
  const [path, setPath] = useState(window.location.pathname || "/");
  useEffect(() => {
    const onPop = () => setPath(window.location.pathname || "/");
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);
  const nav = (to) => { if (to === path) return; window.history.pushState({}, "", to); setPath(to); };
  return [path, nav];
}

function StatusBadge({ status, abstained }) {
  const label = abstained ? "abstained" : status || "unknown";
  const cls =
    label === "answered"
      ? "bg-green-100 text-green-800 border-green-200"
      : label === "abstained" || label === "cancelled"
      ? "bg-amber-100 text-amber-800 border-amber-200"
      : label === "streaming"
      ? "bg-blue-100 text-blue-800 border-blue-200"
      : "bg-red-100 text-red-800 border-red-200";
  return <span className={`inline-flex items-center rounded border px-2 py-0.5 text-xs font-medium ${cls}`}>{label}</span>;
}

function CitationCard({ citation, index }) {
  return (
    <div className="rounded-md border border-slate-200 bg-white p-3 text-sm">
      <div className="flex flex-wrap items-center gap-2 mb-1">
        <span className="font-semibold text-orange-700">{citation.marker || `[${index + 1}]`}</span>
        <span className="text-slate-700">{citation.section ? `Section ${citation.section}` : "Section n/a"}{citation.heading ? ` — ${citation.heading}` : ""}</span>
        <span className="text-xs text-slate-500">p. {citation.start_page}{citation.end_page !== citation.start_page ? `–${citation.end_page}` : ""}</span>
      </div>
      <div className="text-xs text-slate-500 mb-2 break-all">
        <div><span className="font-medium">chunk:</span> {citation.chunk_id}</div>
        <div><span className="font-medium">source:</span> {citation.source} | <span className="font-medium">offsets:</span> {citation.start_offset}–{citation.end_offset}</div>
        {citation.article ? <div><span className="font-medium">article:</span> {citation.article}</div> : null}
      </div>
      {citation.quote ? <pre className="whitespace-pre-wrap text-xs bg-slate-50 border border-slate-200 rounded p-2 text-slate-700">{citation.quote}</pre> : null}
    </div>
  );
}

function Layout({ path, nav, children, admin }) {
  const link = (to, label) => (
    <button onClick={() => nav(to)} className={`px-3 py-2 text-sm rounded-md ${path === to ? "bg-slate-900 text-white" : "text-slate-600 hover:bg-slate-100"}`}>{label}</button>
  );
  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <div className="border-b bg-white">
        <div className="max-w-7xl mx-auto px-4 py-4 flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
          <div>
            <button onClick={() => nav("/")} className="text-left">
              <h1 className="text-xl font-semibold tracking-tight text-slate-900">SATCOM NGP Assistant</h1>
              <p className="text-sm text-slate-500">Grounded answers from the SATCOM NGP policy document</p>
            </button>
          </div>
          <nav className="flex flex-wrap gap-2 items-center">
            {link("/", "Chat")}
            {link("/dashboard", "Dashboard")}
            {link("/admin/traces", "Admin")}
            <span className="text-xs text-slate-400 ml-2">{admin ? `Signed in as ${admin.username}` : "Public view"}</span>
          </nav>
        </div>
      </div>
      <main className="max-w-7xl mx-auto px-4 py-6">{children}</main>
      <footer className="max-w-7xl mx-auto px-4 pb-8 text-xs text-slate-500">
        Answers are evidence-grounded and may abstain when support is insufficient. Citations are validated against retrieved source evidence.
      </footer>
    </div>
  );
}

const SAMPLE_QUESTIONS = [
  { id: "Q08", label: "Authorisations for an Indian satellite system", question: "What authorisations or licenses are required to establish an Indian Satellite System?" },
  { id: "Q13", label: "Domestic satellite service categories", question: "What are the categories of domestic satellite communication services?" },
  { id: "Q15", label: "Foreign satellite operating license", question: "What must be ensured before an operating license is issued for a foreign satellite system?" },
  { id: "Q10", label: "Competing orbit-spectrum applications", question: "What is the procedure when multiple applicants request the same orbit-spectrum in new or unplanned bands?" },
  { id: "UNANS-11", label: "Out-of-scope question (abstention demo)", question: "What is the speed limit on Indian highways?" },
];

function ChatPage() {
  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState("gemini");
  const [loading, setLoading] = useState(false);
  const [streamPhase, setStreamPhase] = useState(null); // connecting | receiving | completed | cancelled | failed
  const [error, setError] = useState(null);
  const [history, setHistory] = useState([]);
  const [sessionId, setSessionId] = useState(() => `sess-${Math.random().toString(36).slice(2, 10)}`);
  const [feedbackNote, setFeedbackNote] = useState({});
  const [backendStatus, setBackendStatus] = useState({ state: "checking", message: "Checking backend..." });
  const abortRef = React.useRef(null);
  const activeIdRef = React.useRef(null);

  useEffect(() => {
    let cancelled = false;
    async function ping() {
      setBackendStatus({ state: "checking", message: "Checking backend..." });
      try {
        const res = await fetchWithTimeout(`${API_BASE}/healthz`, { method: "GET" }, 70000);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        if (!cancelled) setBackendStatus({ state: "ready", message: "Backend connected." });
      } catch (e) {
        if (!cancelled) setBackendStatus({ state: "waking", message: friendlyFetchError(e) });
      }
    }
    if (API_BASE) ping();
    else setBackendStatus({ state: "error", message: "VITE_API_BASE_URL is not configured." });
    return () => { cancelled = true; };
  }, []);

  async function submitQuestion(rawQuestion) {
    const q = (rawQuestion || "").trim();
    if (!q || loading) return;
    setQuestion(q);
    setLoading(true); setError(null); setStreamPhase("connecting");
    const tempId = `pending-${Date.now()}`;
    activeIdRef.current = tempId;
    const controller = new AbortController();
    abortRef.current = controller;
    const placeholder = {
      id: tempId,
      question: q,
      streaming: true,
      result: { status: "streaming", abstained: false, request_id: "", mode, answer: "", citations: [], retrieved: [], selected_evidence_ids: [], timings_ms: {}, citation_validation: null, abstention_reason: null }
    };
    setHistory((prev) => [placeholder, ...prev]);
    try {
      const data = await queryRagStream(q, mode, sessionId, {
        onStatus: () => { if (activeIdRef.current === tempId) setStreamPhase("receiving"); },
        onDelta: (text) => {
          if (activeIdRef.current !== tempId) return;
          setStreamPhase("receiving");
          setHistory((prev) => prev.map((item) => item.id === tempId ? { ...item, result: { ...item.result, answer: (item.result.answer || "") + text } } : item));
        },
        onFinal: (finalData) => {
          if (activeIdRef.current !== tempId) return;
          setHistory((prev) => prev.map((item) => item.id === tempId ? { ...item, id: finalData.request_id || item.id, streaming: false, result: finalData } : item));
        },
      }, controller.signal);
      if (activeIdRef.current === tempId) {
        setStreamPhase("completed");
        setHistory((prev) => prev.map((item) => (item.id === tempId || item.id === data.request_id) ? { ...item, id: data.request_id || item.id, streaming: false, result: data } : item));
        setQuestion("");
      }
    } catch (e) {
      if (e?.name === "AbortError") {
        setStreamPhase("cancelled");
        setHistory((prev) => prev.map((item) => item.id === tempId ? { ...item, streaming: false, cancelled: true, result: { ...item.result, status: "cancelled", abstention_reason: "Generation cancelled by user." } } : item));
      } else {
        setStreamPhase("failed");
        const msg = e?.message || String(e);
        setError(msg);
        setHistory((prev) => prev.map((item) => item.id === tempId ? { ...item, streaming: false, failed: true, result: { ...item.result, status: "error", abstention_reason: msg } } : item));
      }
    } finally {
      if (activeIdRef.current === tempId) {
        setLoading(false);
        abortRef.current = null;
      }
    }
  }

  async function onAsk() {
    await submitQuestion(question);
  }

  function stopGeneration() {
    try { abortRef.current?.abort(); } catch { /* ignore */ }
  }

  function startFreshSession() {
    if (loading) return;
    setHistory([]);
    setQuestion("");
    setError(null);
    setFeedbackNote({});
    setStreamPhase(null);
    setSessionId(`sess-${Math.random().toString(36).slice(2, 10)}`);
  }

  async function sendFeedback(requestId, sentiment, reportType = null) {
    try {
      await apiFetch("/feedback", { method: "POST", body: JSON.stringify({ request_id: requestId, session_id: sessionId, sentiment, report_type: reportType, comment: feedbackNote[requestId] || null }) });
      setFeedbackNote((p) => ({ ...p, [requestId]: "" }));
      alert("Feedback saved. Thank you.");
    } catch (e) { alert(e.message || String(e)); }
  }

  return (
    <div className="grid grid-cols-1 lg:grid-cols-5 gap-6">
      <Card className="lg:col-span-2 bg-white border-slate-200">
        <CardHeader>
          <CardTitle className="text-slate-900">Ask a question</CardTitle>
          <CardDescription>Ask about the SATCOM NGP policy. The assistant retrieves evidence first and cites source clauses/pages.</CardDescription>
        </CardHeader>
        <CardContent className="space-y-3">
          <label className="text-xs font-medium text-slate-600">Question</label>
          <Input value={question} onChange={(e) => setQuestion(e.target.value)} placeholder="e.g. What authorisations are required for providing satellite communication services?" onKeyDown={(e) => e.key === "Enter" && onAsk()} disabled={loading} className="bg-white" />
          <div className="flex items-center gap-2">
            <label className="text-xs text-slate-600">Mode</label>
            <select value={mode} onChange={(e) => setMode(e.target.value)} disabled={loading} className="h-9 rounded-md border border-slate-200 bg-white px-2 text-sm">
              <option value="gemini">Gemini (grounded)</option>
              <option value="extractive">Extractive</option>
            </select>
          </div>
          <div className="flex flex-wrap gap-2">
            <Button onClick={onAsk} disabled={loading || !question.trim()} className="bg-orange-600 hover:bg-orange-700 text-white">{loading ? "Searching..." : "Ask"}</Button>
            <Button variant="outline" onClick={() => setQuestion("")} disabled={loading}>Clear</Button>
            {history.length > 0 ? <Button variant="outline" onClick={startFreshSession} disabled={loading}>New chat</Button> : null}
          </div>
          {loading ? <div className="text-xs text-slate-500" aria-live="polite">{streamPhase === "connecting" ? "Connecting to stream..." : streamPhase === "receiving" ? "Receiving answer..." : "Working..."}</div> : null}
          {backendStatus.state === "checking" ? <div className="text-xs text-slate-500" aria-live="polite">Checking backend connection (free tier may take ~50s to wake up)...</div> : null}
          {backendStatus.state === "waking" ? <Alert className="bg-amber-50 border-amber-200"><AlertTitle className="text-amber-800">Backend is waking up</AlertTitle><AlertDescription className="text-amber-900 text-sm whitespace-pre-wrap">{backendStatus.message}</AlertDescription></Alert> : null}
          {error ? <Alert className="bg-red-50 border-red-200"><AlertTitle className="text-red-800">Request failed</AlertTitle><AlertDescription className="text-red-700 text-sm whitespace-pre-wrap">{error}</AlertDescription></Alert> : null}
          <div className="text-xs text-slate-500">Session: {sessionId} (session-only, not used as evidence). Fresh retrieval runs for every question.</div>
        </CardContent>
      </Card>

      <div className="lg:col-span-3 space-y-4">
        {history.length === 0 ? (
          <Card className="bg-white border-slate-200">
            <CardContent className="p-6 md:p-8">
              <div className="text-center mb-6">
                <div className="text-lg font-medium text-slate-800 mb-2">Ask a SATCOM NGP policy question</div>
                <div className="text-sm text-slate-500 max-w-2xl mx-auto">Get a grounded answer with inspectable citations and evidence. You can start with one of these approved sample questions.</div>
              </div>
              <div className="max-w-3xl mx-auto">
                <div className="text-xs font-semibold tracking-wide uppercase text-slate-500 mb-3">Try asking</div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3" aria-label="Sample questions">
                  {SAMPLE_QUESTIONS.map((item) => (
                    <button
                      key={item.id}
                      type="button"
                      onClick={() => submitQuestion(item.question)}
                      disabled={loading}
                      className="text-left rounded-lg border border-slate-200 bg-slate-50 hover:bg-orange-50 hover:border-orange-200 focus:outline-none focus:ring-2 focus:ring-orange-500 focus:ring-offset-2 px-4 py-3 transition-colors disabled:opacity-60 disabled:cursor-not-allowed"
                    >
                      <div className="text-xs font-medium text-orange-700 mb-1">{item.label}</div>
                      <div className="text-sm text-slate-700 leading-snug">{item.question}</div>
                    </button>
                  ))}
                </div>
                <p className="mt-4 text-xs text-slate-500">Samples are from the approved SATCOM NGP evaluation set. The last question is intentionally out of scope to show safe abstention.</p>
              </div>
            </CardContent>
          </Card>
        ) : history.map((item) => (
          <Card key={item.id} className="bg-white border-slate-200">
            <CardHeader className="pb-3">
              <div className="flex flex-wrap items-center gap-2 justify-between">
                <CardTitle className="text-base text-slate-900">{item.question}</CardTitle>
                <div className="flex items-center gap-2">
                  {item.streaming ? <span className="text-xs text-orange-700">Streaming…</span> : null}
                  <StatusBadge status={item.cancelled ? "cancelled" : item.failed ? "error" : item.result.status} abstained={item.result.abstained} />
                </div>
              </div>
              <CardDescription>Request: {item.result.request_id || "(pending)"} · Mode: {item.result.mode || mode}{item.streaming ? " · receiving" : item.cancelled ? " · cancelled" : item.failed ? " · interrupted" : ""}</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="rounded-md border border-slate-200 bg-slate-50 p-4">
                <div className="text-sm font-semibold text-slate-800 mb-2">Answer</div>
                <div className="whitespace-pre-wrap text-sm text-slate-800">{item.result.answer || (item.streaming ? "Receiving answer..." : "(no answer)")}</div>
              </div>
              {item.cancelled ? <Alert className="bg-amber-50 border-amber-200"><AlertTitle className="text-amber-800">Cancelled</AlertTitle><AlertDescription className="text-amber-900 text-sm">Generation was cancelled. The partial response is not a completed answer. You can ask again.</AlertDescription></Alert> : null}
              {item.failed ? <Alert className="bg-red-50 border-red-200"><AlertTitle className="text-red-800">Interrupted</AlertTitle><AlertDescription className="text-red-700 text-sm">Generation was interrupted before a validated final answer was received. You can retry.</AlertDescription></Alert> : null}
              {item.result.abstained ? <Alert className="bg-amber-50 border-amber-200"><AlertTitle className="text-amber-800">Abstained</AlertTitle><AlertDescription className="text-amber-900 text-sm">{item.result.abstention_reason || "Insufficient supporting evidence."}</AlertDescription></Alert> : null}
              <div>
                <div className="text-sm font-semibold text-slate-800 mb-2">Citations & evidence</div>
                {(item.result.citations || []).length ? <div className="grid grid-cols-1 gap-3">{item.result.citations.map((c, i) => <CitationCard key={`${c.chunk_id}-${i}`} citation={c} index={i} />)}</div> : <div className="text-sm text-slate-500">No citations.</div>}
              </div>
              <details className="rounded-md border border-slate-200 bg-white p-3">
                <summary className="cursor-pointer text-sm font-semibold text-slate-800">Retrieval & validation details</summary>
                <div className="mt-2 text-xs text-slate-600 space-y-2">
                  <div><span className="font-medium">Selected evidence IDs:</span> {(item.result.selected_evidence_ids || []).join(", ") || "none"}</div>
                  <div><span className="font-medium">Timings (ms):</span> {JSON.stringify(item.result.timings_ms || {})}</div>
                  <div><span className="font-medium">Citation validation:</span> {JSON.stringify(item.result.citation_validation || {})}</div>
                  <div><span className="font-medium">Retrieved chunks:</span> {(item.result.retrieved || []).length}</div>
                  {(item.result.retrieved || []).map((r, i) => (
                    <div key={i} className="border border-slate-200 rounded p-2">#{r.rank} {r.chunk_id} {r.section ? `(sec ${r.section})` : ""} p.{r.start_page}{r.end_page !== r.start_page ? `–${r.end_page}` : ""} dist={typeof r.distance === "number" ? r.distance.toFixed(4) : "n/a"}</div>
                  ))}
                </div>
              </details>
              <div className="border-t pt-3">
                <div className="text-xs font-medium text-slate-600 mb-2">Was this helpful?</div>
                <div className="flex flex-wrap gap-2">
                  <Button variant="outline" size="sm" onClick={() => sendFeedback(item.result.request_id, "up")}>👍 Helpful</Button>
                  <Button variant="outline" size="sm" onClick={() => sendFeedback(item.result.request_id, "down")}>👎 Not helpful</Button>
                  <Button variant="outline" size="sm" onClick={() => sendFeedback(item.result.request_id, "down", "incorrect_citation")}>Report citation issue</Button>
                </div>
                <div className="mt-2">
                  <Input value={feedbackNote[item.result.request_id] || ""} onChange={(e) => setFeedbackNote((p) => ({ ...p, [item.result.request_id]: e.target.value }))} placeholder="Optional comment (what was wrong?)" className="bg-white" />
                </div>
              </div>
            </CardContent>
          </Card>
        ))}
      </div>
    </div>
  );
}

function formatRateFraction(numerator, denominator) {
  if (numerator == null || denominator == null || denominator === 0) return null;
  return `${numerator}/${denominator}`;
}

function formatPercent(rate) {
  if (rate == null || Number.isNaN(Number(rate))) return null;
  return `${(Number(rate) * 100).toFixed(1)}%`;
}

function DashboardPage() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  useEffect(() => { apiFetch("/metrics/public").then(setData).catch((e) => setError(e.message)); }, []);
  const rates = data?.rates || {};
  const lat = data?.latency_ms?.total || {};
  const totals = data?.totals || {};
  const failureFrac = formatRateFraction(totals.failures_total, totals.requests_total);
  const abstentionFrac = formatRateFraction(totals.abstentions_total, totals.requests_total);
  const cards = [
    { label: "Requests (total)", value: totals.requests_total ?? "—", note: "Count" },
    { label: "Answered", value: totals.answered_total ?? "—", note: "Count (non-abstained)" },
    { label: "Abstentions", value: abstentionFrac ?? (totals.abstentions_total ?? "—"), note: abstentionFrac ? `Abstained / total requests (${formatPercent(rates.abstention_rate) ?? "—"})` : "Count" },
    { label: "Failures", value: failureFrac ?? (rates.failure_rate ?? "—"), note: failureFrac ? `Failed / total requests (${formatPercent(rates.failure_rate) ?? "—"})` : "Rate" },
    { label: "Citation coverage", value: formatPercent(rates.answered_citation_coverage_rate) ?? "—", note: "Answered requests with >=1 citation (rate; numerator not exposed by public API)" },
    { label: "P50 latency", value: lat.p50 != null ? `${lat.p50} ms` : "—", note: "Median total latency" },
    { label: "P95 latency", value: lat.p95 != null ? `${lat.p95} ms` : "—", note: "95th percentile total latency" },
  ];
  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-semibold text-slate-900">Operational Dashboard</h2>
        <p className="text-sm text-slate-500">Public aggregate metrics only. No prompts, responses, user queries, or trace details are shown here.</p>
      </div>
      {error ? <Alert className="bg-red-50 border-red-200"><AlertTitle className="text-red-800">Could not load metrics</AlertTitle><AlertDescription className="text-red-700 text-sm">{error}</AlertDescription></Alert> : null}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        {cards.map((c) => (
          <Card key={c.label} className="bg-white border-slate-200">
            <CardContent className="p-4">
              <div className="text-xs text-slate-500 mb-1">{c.label}</div>
              <div className="text-2xl font-semibold text-slate-900">{String(c.value)}</div>
              {c.note ? <div className="mt-1 text-[11px] text-slate-500 leading-snug">{c.note}</div> : null}
            </CardContent>
          </Card>
        ))}
      </div>
      <Card className="bg-white border-slate-200">
        <CardHeader><CardTitle className="text-base">Aggregate metrics snapshot</CardTitle><CardDescription>Live in-process metrics from the API. Null means unavailable/not measured.</CardDescription></CardHeader>
        <CardContent><pre className="text-xs bg-slate-50 border border-slate-200 rounded p-3 overflow-auto">{JSON.stringify(data, null, 2)}</pre></CardContent>
      </Card>
    </div>
  );
}

function frac(num, den) {
  if (num == null || den == null) return null;
  return `${num}/${den}`;
}

function EvalSummary({ data }) {
  // Best-effort: support CI report shape (mode_runs[].summary) and baseline-like summaries.
  const modeRuns = Array.isArray(data?.mode_runs) ? data.mode_runs : [];
  const summary = data?.summary && typeof data.summary === 'object' ? data.summary : null;
  const blocks = modeRuns.length ? modeRuns.map((m) => ({ name: m.retrieval_mode || 'run', s: m.summary || {} })) : (summary ? [{ name: data?.retrieval_mode || 'summary', s: summary }] : []);
  if (!blocks.length) return null;
  return (
    <div className="space-y-3 mb-3">
      {blocks.map((b, idx) => {
        const s = b.s || {};
        const ans = s.answerable || {};
        const unans = s.unanswerable || {};
        const qual = s.quality || {};
        const ret = s.retrieval || {};
        const lat = s.latency_ms || {};
        const rows = [
          ["Answered (answerable)", frac(ans.answered, ans.count), `${ans.count ?? "—"} answerable questions`],
          ["Correct abstentions (unanswerable)", frac(unans.correct_abstentions, unans.count), `${unans.count ?? "—"} unanswerable questions`],
          ["Supported answers", frac(ans.supported_answers, ans.count), "Supported / answerable"],
          ["Supported citations", frac(ans.supported_citations, ans.citation_count), "Supported / total citations"],
          ["Supported statements", frac(ans.supported_statements, ans.statement_count), "Supported / total statements"],
          ["Failures", frac(qual.failure_count, s.total_questions), "Failed / total questions"],
        ];
        return (
          <div key={idx} className="rounded border border-slate-200 bg-slate-50 p-3">
            <div className="text-xs font-semibold text-slate-700 mb-2">Summary ({b.name})</div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
              {rows.map(([label, value, note]) => (
                <div key={label} className="bg-white border border-slate-200 rounded p-2">
                  <div className="text-[11px] text-slate-500">{label}</div>
                  <div className="text-sm font-semibold text-slate-900">{value ?? "—"}</div>
                  <div className="text-[11px] text-slate-500">{note}</div>
                </div>
              ))}
            </div>
            <div className="mt-2 text-[11px] text-slate-600 flex flex-wrap gap-x-4 gap-y-1">
              {Object.keys(ret).map((k) => <span key={k}><span className="font-medium">{k}:</span> {String(ret[k])}</span>)}
              {lat.p50 != null && <span><span className="font-medium">p50 latency:</span> {lat.p50} ms</span>}
              {lat.p95 != null && <span><span className="font-medium">p95 latency:</span> {lat.p95} ms</span>}
              {lat.mean != null && <span><span className="font-medium">mean latency:</span> {lat.mean} ms</span>}
              {qual.invalid_citation_count_total != null && <span><span className="font-medium">invalid citations:</span> {qual.invalid_citation_count_total}</span>}
            </div>
          </div>
        );
      })}
    </div>
  );
}

function AdminPage({ admin, setAdmin }) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState(null);
  const [tab, setTab] = useState("traces");
  const [traces, setTraces] = useState([]);
  const [feedback, setFeedback] = useState([]);
  const [evaluations, setEvaluations] = useState([]);
  const [experiments, setExperiments] = useState([]);
  const [selectedTrace, setSelectedTrace] = useState(null);

  async function login(e) {
    e?.preventDefault();
    setError(null);
    try {
      const data = await apiFetch("/admin/login", { method: "POST", body: JSON.stringify({ username, password }) });
      setAdmin({ username: data.username }); setPassword("");
    } catch (err) { setError(err.message); }
  }
  async function logout() { try { await apiFetch("/admin/logout", { method: "POST" }); } catch {} setAdmin(null); }
  async function loadAll() {
    try {
      const [t, f, ev, ex] = await Promise.all([
        apiFetch("/admin/traces?limit=50"), apiFetch("/admin/feedback?limit=50"), apiFetch("/admin/evaluations"), apiFetch("/admin/experiments")
      ]);
      setTraces(t.items || []); setFeedback(f.items || []); setEvaluations(ev.items || []); setExperiments(ex.items || []);
    } catch (e) { setError(e.message); }
  }
  useEffect(() => { if (admin) loadAll(); }, [admin]);

  if (!admin) {
    return (
      <div className="max-w-md mx-auto">
        <Card className="bg-white border-slate-200">
          <CardHeader><CardTitle>Admin sign in</CardTitle><CardDescription>Admin access is required for traces, evaluations, and experiment details.</CardDescription></CardHeader>
          <CardContent>
            <form onSubmit={login} className="space-y-3">
              <div><label className="text-xs text-slate-600" htmlFor="admin-username">Username</label><Input id="admin-username" value={username} onChange={(e) => setUsername(e.target.value)} autoComplete="username" /></div>
              <div><label className="text-xs text-slate-600" htmlFor="admin-password">Password</label><Input id="admin-password" type="password" value={password} onChange={(e) => setPassword(e.target.value)} autoComplete="current-password" /></div>
              {error ? <div className="text-sm text-red-600">{error}</div> : null}
              <Button type="submit" className="bg-slate-900 hover:bg-slate-800 text-white w-full">Sign in</Button>
            </form>
          </CardContent>
        </Card>
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-semibold text-slate-900">Admin</h2>
          <p className="text-sm text-slate-500">Private operational views. Detailed traces may contain redacted request/response diagnostics.</p>
        </div>
        <div className="flex gap-2"><Button variant="outline" onClick={loadAll}>Refresh</Button><Button variant="outline" onClick={logout}>Sign out</Button></div>
      </div>
      {error ? <Alert className="bg-red-50 border-red-200"><AlertDescription className="text-red-700 text-sm">{error}</AlertDescription></Alert> : null}
      <div className="flex gap-2 flex-wrap">
        {["traces","feedback","evaluations","experiments"].map((t) => (
          <button key={t} onClick={() => setTab(t)} className={`px-3 py-2 text-sm rounded-md border ${tab===t?"bg-slate-900 text-white border-slate-900":"bg-white text-slate-700 border-slate-200"}`}>{t[0].toUpperCase()+t.slice(1)}</button>
        ))}
      </div>

      {tab === "traces" && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <Card className="bg-white border-slate-200"><CardHeader><CardTitle className="text-base">Recent traces</CardTitle><CardDescription>Click a trace to inspect details.</CardDescription></CardHeader>
            <CardContent className="space-y-2 max-h-[70vh] overflow-auto">
              {traces.length === 0 ? <div className="text-sm text-slate-500">No traces stored yet.</div> : traces.map((t) => (
                <button key={t.request_id} onClick={() => setSelectedTrace(t)} className="w-full text-left border border-slate-200 rounded p-3 hover:bg-slate-50">
                  <div className="flex items-center justify-between gap-2"><span className="text-sm font-medium text-slate-800">{t.request_id}</span><StatusBadge status={t.status} abstained={t.abstained} /></div>
                  <div className="text-xs text-slate-500 mt-1">{t.timestamp || t.created_at || ""}</div>
                  <div className="text-xs text-slate-600 mt-1 line-clamp-2">{t.question || ""}</div>
                </button>
              ))}
            </CardContent>
          </Card>
          <Card className="bg-white border-slate-200"><CardHeader><CardTitle className="text-base">Trace detail</CardTitle></CardHeader>
            <CardContent><pre className="text-xs bg-slate-50 border border-slate-200 rounded p-3 overflow-auto max-h-[70vh]">{JSON.stringify(selectedTrace, null, 2)}</pre></CardContent>
          </Card>
        </div>
      )}

      {tab === "feedback" && (
        <Card className="bg-white border-slate-200"><CardHeader><CardTitle className="text-base">User feedback</CardTitle><CardDescription>Feedback is not ground truth; review before using for improvements.</CardDescription></CardHeader>
          <CardContent className="space-y-2">{feedback.length === 0 ? <div className="text-sm text-slate-500">No feedback yet.</div> : feedback.map((f, i) => (
            <div key={i} className="border border-slate-200 rounded p-3 text-sm"><div className="font-medium text-slate-800">{f.sentiment} {f.report_type ? `· ${f.report_type}` : ""}</div><div className="text-xs text-slate-500">{f.created_at} · request {f.request_id || "n/a"}</div>{f.comment ? <div className="text-slate-700 mt-1 whitespace-pre-wrap">{f.comment}</div> : null}</div>
          ))}</CardContent>
        </Card>
      )}

      {tab === "evaluations" && (
        <Card className="bg-white border-slate-200"><CardHeader><CardTitle className="text-base">Evaluation artifacts</CardTitle><CardDescription>Available local evaluation reports. Missing/inconclusive evaluations must be treated as not passing quality gates. Count-based metrics are shown as actual fractions where counts are available; raw JSON is preserved below.</CardDescription></CardHeader>
          <CardContent className="space-y-3">{evaluations.length === 0 ? <div className="text-sm text-slate-500">No evaluation report artifacts found.</div> : evaluations.map((e, i) => (
            <details key={i} className="border border-slate-200 rounded p-3">
              <summary className="cursor-pointer text-sm font-medium text-slate-800">{e.path}</summary>
              <div className="mt-3">
                <EvalSummary data={e.data} />
                <div className="text-xs font-medium text-slate-600 mb-1">Raw JSON (machine-readable)</div>
                <pre className="text-xs bg-slate-50 border border-slate-200 rounded p-3 overflow-auto max-h-[60vh]">{JSON.stringify(e.data, null, 2)}</pre>
              </div>
            </details>
          ))}</CardContent>
        </Card>
      )}

      {tab === "experiments" && (
        <Card className="bg-white border-slate-200"><CardHeader><CardTitle className="text-base">Experiment history</CardTitle><CardDescription>Experiment docs found in the repository. Original conclusions should be preserved.</CardDescription></CardHeader>
          <CardContent className="space-y-2">{experiments.length === 0 ? <div className="text-sm text-slate-500">No EXP docs found.</div> : experiments.map((e) => (
            <div key={e.path} className="border border-slate-200 rounded p-3 text-sm text-slate-800">{e.name} <span className="text-xs text-slate-500">({e.path})</span></div>
          ))}</CardContent>
        </Card>
      )}
    </div>
  );
}

export default function App() {
  const [path, nav] = usePath();
  const [admin, setAdmin] = useState(null);

  useEffect(() => { apiFetch("/admin/me").then((d) => setAdmin({ username: d.username })).catch(() => {}); }, []);

  let page = <ChatPage />;
  if (path === "/dashboard") page = <DashboardPage />;
  if (path.startsWith("/admin")) page = <AdminPage admin={admin} setAdmin={setAdmin} />;

  return <Layout path={path} nav={nav} admin={admin}>{page}</Layout>;
}
