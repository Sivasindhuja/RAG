const JSON_HEADERS = { 'content-type': 'application/json; charset=utf-8' };
const MAX_BODY_BYTES = 256 * 1024;
const MAX_TRACE_LIMIT = 500;
const MAX_FEEDBACK_LIMIT = 1000;
const CLEANUP_BATCH_SIZE = 100;
const CLEANUP_MAX_BATCHES = 20;
const DEFAULT_TRACE_RETENTION_DAYS = 7;
const DEFAULT_FEEDBACK_RETENTION_DAYS = 30;

function json(data, status = 200) {
  return new Response(JSON.stringify(data), { status, headers: JSON_HEADERS });
}

function constantTimeEqual(left, right) {
  const a = new TextEncoder().encode(String(left));
  const b = new TextEncoder().encode(String(right));
  let diff = a.length ^ b.length;
  const n = Math.max(a.length, b.length);
  for (let i = 0; i < n; i += 1) diff |= (a[i] || 0) ^ (b[i] || 0);
  return diff === 0;
}

function authorized(request, env) {
  const token = String(env.API_TOKEN || '');
  const header = request.headers.get('Authorization') || '';
  if (!token || !header.startsWith('Bearer ')) return false;
  return constantTimeEqual(header.slice(7), token);
}

function boundedInt(value, fallback, min, max) {
  const parsed = Number.parseInt(String(value ?? ''), 10);
  if (!Number.isFinite(parsed)) return fallback;
  return Math.max(min, Math.min(parsed, max));
}

async function readJson(request) {
  const declaredLength = Number.parseInt(request.headers.get('content-length') || '0', 10);
  if (declaredLength > MAX_BODY_BYTES) return { error: 'payload_too_large', status: 413 };
  const raw = await request.text();
  if (new TextEncoder().encode(raw).length > MAX_BODY_BYTES) return { error: 'payload_too_large', status: 413 };
  try {
    const value = JSON.parse(raw || '{}');
    if (!value || typeof value !== 'object' || Array.isArray(value)) {
      return { error: 'json_object_required', status: 400 };
    }
    return { value };
  } catch {
    return { error: 'invalid_json', status: 400 };
  }
}

function isoCutoff(days) {
  return new Date(Date.now() - days * 86400 * 1000).toISOString();
}

async function deleteExpiredInBatches(db, table, timeColumn, cutoff) {
  let deleted = 0;
  let batches = 0;
  for (; batches < CLEANUP_MAX_BATCHES; batches += 1) {
    const result = await db.prepare(
      `DELETE FROM ${table} WHERE rowid IN (SELECT rowid FROM ${table} WHERE ${timeColumn} < ? LIMIT ?)`
    ).bind(cutoff, CLEANUP_BATCH_SIZE).run();
    const changed = Number(result.meta?.changes || 0);
    deleted += changed;
    if (changed < CLEANUP_BATCH_SIZE) {
      batches += 1;
      return { deleted, batches, complete: true };
    }
  }
  return { deleted, batches, complete: false };
}

async function runRetentionCleanup(env, options = {}) {
  const traceDays = boundedInt(options.traceRetentionDays, DEFAULT_TRACE_RETENTION_DAYS, 1, 365);
  const feedbackDays = boundedInt(options.feedbackRetentionDays, DEFAULT_FEEDBACK_RETENTION_DAYS, 1, 3650);
  const traceCutoff = isoCutoff(traceDays);
  const feedbackCutoff = isoCutoff(feedbackDays);
  const traces = await deleteExpiredInBatches(env.DB, 'traces', 'created_at', traceCutoff);
  const feedback = await deleteExpiredInBatches(env.DB, 'feedback', 'created_at', feedbackCutoff);
  const result = {
    status: traces.complete && feedback.complete ? 'ok' : 'partial',
    trace_retention_days: traceDays,
    feedback_retention_days: feedbackDays,
    trace_cutoff: traceCutoff,
    feedback_cutoff: feedbackCutoff,
    deleted_traces: traces.deleted,
    deleted_feedback: feedback.deleted,
    trace_cleanup_complete: traces.complete,
    feedback_cleanup_complete: feedback.complete,
    ran_at: new Date().toISOString(),
  };
  await env.DB.prepare(
    `INSERT INTO worker_meta (key, value) VALUES ('last_cleanup', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value`
  ).bind(JSON.stringify(result)).run();
  return result;
}

export default {
  async fetch(request, env) {
    if (!authorized(request, env)) return json({ error: 'unauthorized' }, 401);
    if (!env.DB) return json({ error: 'database_unavailable' }, 503);

    const url = new URL(request.url);
    const method = request.method.toUpperCase();

    try {
      if (method === 'POST' && url.pathname === '/traces') {
        const parsed = await readJson(request);
        if (parsed.error) return json({ error: parsed.error }, parsed.status);
        const body = parsed.value;
        const requestId = String(body.request_id || body.id || '').trim();
        if (!requestId || requestId.length > 128) return json({ error: 'valid_request_id_required' }, 400);
        const createdAt = String(body.timestamp || body.created_at || new Date().toISOString());
        const timings = (body.timings_ms && typeof body.timings_ms === 'object') ? body.timings_ms : {};
        const usage = (body.token_usage && typeof body.token_usage === 'object') ? body.token_usage : {};
        const asNum = (v) => (Number.isFinite(Number(v)) ? Number(v) : null);
        const asInt = (v) => (Number.isFinite(Number(v)) ? Math.trunc(Number(v)) : null);
        const totalMs = asNum(timings.total);
        const retrievalMs = asNum(timings.retrieval);
        const selectionMs = asNum(timings.selection_and_extractive ?? timings.selection);
        const generationMs = asNum(timings.gemini_generation ?? timings.generation);
        const promptTokens = asInt(usage.prompt_tokens ?? usage.prompt_token_count ?? usage.input_tokens);
        const completionTokens = asInt(usage.completion_tokens ?? usage.candidates_token_count ?? usage.output_tokens);
        const totalTokens = asInt(usage.total_tokens ?? usage.total_token_count ?? ((promptTokens != null && completionTokens != null) ? (promptTokens + completionTokens) : null));
        const estimatedCost = asNum(body.estimated_cost_usd ?? body.cost_usd);
        const citationCount = Array.isArray(body.citations) ? body.citations.length : asInt(body.citation_count) ?? 0;
        const retrievedCount = Array.isArray(body.retrieved) ? body.retrieved.length : asInt(body.retrieved_count) ?? 0;
        const selectedCount = Array.isArray(body.selected_evidence_ids) ? body.selected_evidence_ids.length : asInt(body.selected_count) ?? 0;
        const errorCount = Array.isArray(body.errors) ? body.errors.length : asInt(body.error_count) ?? 0;
        await env.DB.prepare(`INSERT OR IGNORE INTO traces (request_id, created_at, session_id, question, status, abstained, total_ms, retrieval_ms, selection_ms, generation_ms, prompt_tokens, completion_tokens, total_tokens, estimated_cost_usd, citation_count, retrieved_count, selected_count, error_count, payload_json)
          VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`)
          .bind(requestId, createdAt, body.session_id || null, body.question || null, body.status || null, body.abstained ? 1 : 0, totalMs, retrievalMs, selectionMs, generationMs, promptTokens, completionTokens, totalTokens, estimatedCost, citationCount, retrievedCount, selectedCount, errorCount, JSON.stringify(body))
          .run();
        return json({ status: 'ok', request_id: requestId });
      }

      if (method === 'GET' && url.pathname === '/traces') {
        const limit = boundedInt(url.searchParams.get('limit'), 50, 1, MAX_TRACE_LIMIT);
        const rows = await env.DB.prepare(`SELECT payload_json FROM traces ORDER BY created_at DESC LIMIT ?`).bind(limit).all();
        return json({ items: (rows.results || []).map((row) => JSON.parse(row.payload_json)) });
      }

      if (method === 'GET' && url.pathname.startsWith('/traces/')) {
        let requestId;
        try { requestId = decodeURIComponent(url.pathname.slice('/traces/'.length)); }
        catch { return json({ error: 'invalid_request_id' }, 400); }
        if (!requestId || requestId.length > 128 || requestId.includes('/')) return json({ error: 'invalid_request_id' }, 400);
        const row = await env.DB.prepare(`SELECT payload_json FROM traces WHERE request_id = ?`).bind(requestId).first();
        if (!row) return json({ error: 'not_found' }, 404);
        return json({ item: JSON.parse(row.payload_json) });
      }

      if (method === 'POST' && url.pathname === '/feedback') {
        const parsed = await readJson(request);
        if (parsed.error) return json({ error: parsed.error }, parsed.status);
        const body = parsed.value;
        const createdAt = String(body.created_at || new Date().toISOString());
        await env.DB.prepare(`INSERT INTO feedback (created_at, request_id, session_id, sentiment, comment, report_type, payload_json)
          VALUES (?, ?, ?, ?, ?, ?, ?)`)
          .bind(createdAt, body.request_id || null, body.session_id || null, body.sentiment || null,
            typeof body.comment === 'string' ? body.comment.slice(0, 2000) : null,
            body.report_type || null, JSON.stringify(body)).run();
        return json({ status: 'ok' });
      }

      if (method === 'GET' && url.pathname === '/feedback') {
        const limit = boundedInt(url.searchParams.get('limit'), 100, 1, MAX_FEEDBACK_LIMIT);
        const rows = await env.DB.prepare(`SELECT payload_json FROM feedback ORDER BY id DESC LIMIT ?`).bind(limit).all();
        return json({ items: (rows.results || []).map((row) => JSON.parse(row.payload_json)) });
      }

      if (method === 'POST' && url.pathname === '/cleanup') {
        const parsed = await readJson(request);
        if (parsed.error) return json({ error: parsed.error }, parsed.status);
        const body = parsed.value;
        const result = await runRetentionCleanup(env, {
          traceRetentionDays: body.trace_retention_days ?? body.retention_days,
          feedbackRetentionDays: body.feedback_retention_days,
        });
        return json(result);
      }

      if (method === 'GET' && url.pathname === '/metrics') {
        const aggregate = await env.DB.prepare(`SELECT
          COUNT(*) AS requests_total,
          SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END) AS failures_total,
          SUM(CASE WHEN abstained = 1 OR status = 'abstained' THEN 1 ELSE 0 END) AS abstentions_total,
          SUM(CASE WHEN status = 'answered' AND abstained = 0 THEN 1 ELSE 0 END) AS answered_total,
          SUM(CASE WHEN status = 'answered' AND abstained = 0 AND citation_count > 0 THEN 1 ELSE 0 END) AS answered_with_citations_total,
          SUM(error_count) AS errors_total,
          SUM(prompt_tokens) AS prompt_tokens_total,
          SUM(completion_tokens) AS completion_tokens_total,
          SUM(total_tokens) AS total_tokens_total,
          SUM(estimated_cost_usd) AS estimated_cost_usd_total
          FROM traces`).first();
        const recent = await env.DB.prepare(`SELECT total_ms, retrieval_ms, selection_ms, generation_ms FROM traces WHERE total_ms IS NOT NULL ORDER BY created_at DESC LIMIT 500`).all();
        const values = (key) => (recent.results || []).map((row) => Number(row[key])).filter(Number.isFinite).sort((a, b) => a - b);
        const percentile = (items, p) => items.length ? Number(items[Math.min(items.length - 1, Math.round((items.length - 1) * p))].toFixed(3)) : null;
        const latency = (key) => {
          const items = values(key);
          return { count: items.length, mean: items.length ? Number((items.reduce((a, b) => a + b, 0) / items.length).toFixed(3)) : null, p50: percentile(items, 0.5), p95: percentile(items, 0.95) };
        };
        const total = Number(aggregate?.requests_total || 0);
        const answered = Number(aggregate?.answered_total || 0);
        const feedbackCount = await env.DB.prepare(`SELECT COUNT(*) as c FROM feedback`).first();
        return json({
          source: 'cloudflare_d1',
          totals: {
            requests_total: total,
            failures_total: Number(aggregate?.failures_total || 0),
            abstentions_total: Number(aggregate?.abstentions_total || 0),
            answered_total: answered,
            errors_total: Number(aggregate?.errors_total || 0),
          },
          rates: {
            failure_rate: total ? Number((Number(aggregate?.failures_total || 0) / total).toFixed(4)) : null,
            abstention_rate: total ? Number((Number(aggregate?.abstentions_total || 0) / total).toFixed(4)) : null,
          },
          latency_ms: {
            total: latency('total_ms'),
            retrieval: latency('retrieval_ms'),
            selection: latency('selection_ms'),
            generation: latency('generation_ms'),
            window_note: 'Latency percentiles use the most recent 500 requests with measured total latency.'
          },
          token_consumption: {
            prompt_tokens_total: aggregate?.prompt_tokens_total ?? null,
            completion_tokens_total: aggregate?.completion_tokens_total ?? null,
            total_tokens_total: aggregate?.total_tokens_total ?? null,
          },
          estimated_cost_usd_total: aggregate?.estimated_cost_usd_total ?? null,
          citation_coverage: {
            answered_with_citations: Number(aggregate?.answered_with_citations_total || 0),
            answered_total: answered,
            rate: answered ? Number((Number(aggregate?.answered_with_citations_total || 0) / answered).toFixed(4)) : null,
          },
          feedback: { total: Number(feedbackCount?.c || 0) },
          note: 'Null token/cost values mean the provider did not report usage/pricing; they do not mean zero.'
        });
      }

      if (method === 'GET' && url.pathname === '/stats') {
        const traces = await env.DB.prepare(`SELECT COUNT(*) as c FROM traces`).first();
        const feedback = await env.DB.prepare(`SELECT COUNT(*) as c FROM feedback`).first();
        const last = await env.DB.prepare(`SELECT value FROM worker_meta WHERE key = 'last_cleanup'`).first();
        let lastCleanup = null;
        try { lastCleanup = last?.value ? JSON.parse(last.value) : null; } catch { lastCleanup = null; }
        return json({ backend: 'cloudflare_d1', trace_count: traces?.c ?? 0, feedback_count: feedback?.c ?? 0, last_cleanup: lastCleanup });
      }

      return json({ error: 'not_found' }, 404);
    } catch (error) {
      // Avoid returning database/provider internals to callers.
      return json({ error: 'internal_error', error_type: error?.name || 'Error' }, 500);
    }
  },

  async scheduled(_controller, env, ctx) {
    const task = runRetentionCleanup(env).catch((error) => {
      // Cloudflare's scheduled event log records only a safe error class.
      console.error('D1 retention cleanup failed:', error?.name || 'Error');
      throw error;
    });
    ctx.waitUntil(task);
  },
};
