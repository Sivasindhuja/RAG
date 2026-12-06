export default {
  async fetch(request, env) {
    const auth = request.headers.get('Authorization') || '';
    const expected = env.API_TOKEN ? `Bearer ${env.API_TOKEN}` : '';
    if (!expected || auth !== expected) {
      return new Response(JSON.stringify({ error: 'unauthorized' }), { status: 401, headers: { 'content-type': 'application/json' } });
    }
    const url = new URL(request.url);
    const method = request.method.toUpperCase();
    const json = (data, status = 200) => new Response(JSON.stringify(data), { status, headers: { 'content-type': 'application/json' } });

    if (method === 'POST' && url.pathname === '/traces') {
      const body = await request.json();
      const requestId = String(body.request_id || body.id || '');
      if (!requestId) return json({ error: 'request_id required' }, 400);
      const createdAt = String(body.timestamp || body.created_at || new Date().toISOString());
      await env.DB.prepare(`INSERT OR REPLACE INTO traces (request_id, created_at, session_id, question, status, abstained, payload_json)
        VALUES (?, ?, ?, ?, ?, ?, ?)`)
        .bind(requestId, createdAt, body.session_id || null, body.question || null, body.status || null, body.abstained ? 1 : 0, JSON.stringify(body))
        .run();
      return json({ status: 'ok', request_id: requestId });
    }
    if (method === 'GET' && url.pathname === '/traces') {
      const limit = Math.max(1, Math.min(parseInt(url.searchParams.get('limit') || '50', 10), 500));
      const rows = await env.DB.prepare(`SELECT payload_json FROM traces ORDER BY created_at DESC LIMIT ?`).bind(limit).all();
      return json({ items: (rows.results || []).map(r => JSON.parse(r.payload_json)) });
    }
    if (method === 'GET' && url.pathname.startsWith('/traces/')) {
      const requestId = decodeURIComponent(url.pathname.split('/').pop() || '');
      const row = await env.DB.prepare(`SELECT payload_json FROM traces WHERE request_id = ?`).bind(requestId).first();
      if (!row) return json({ error: 'not_found' }, 404);
      return json({ item: JSON.parse(row.payload_json) });
    }
    if (method === 'POST' && url.pathname === '/feedback') {
      const body = await request.json();
      const createdAt = String(body.created_at || new Date().toISOString());
      await env.DB.prepare(`INSERT INTO feedback (created_at, request_id, session_id, sentiment, comment, report_type, payload_json)
        VALUES (?, ?, ?, ?, ?, ?, ?)`)
        .bind(createdAt, body.request_id || null, body.session_id || null, body.sentiment || null, body.comment || null, body.report_type || null, JSON.stringify(body))
        .run();
      return json({ status: 'ok' });
    }
    if (method === 'GET' && url.pathname === '/feedback') {
      const limit = Math.max(1, Math.min(parseInt(url.searchParams.get('limit') || '100', 10), 1000));
      const rows = await env.DB.prepare(`SELECT payload_json FROM feedback ORDER BY id DESC LIMIT ?`).bind(limit).all();
      return json({ items: (rows.results || []).map(r => JSON.parse(r.payload_json)) });
    }
    if (method === 'POST' && url.pathname === '/cleanup') {
      const body = await request.json().catch(() => ({}));
      const days = Math.max(1, parseInt(body.retention_days || '7', 10));
      const cutoff = new Date(Date.now() - days * 86400 * 1000).toISOString();
      const t = await env.DB.prepare(`DELETE FROM traces WHERE created_at < ?`).bind(cutoff).run();
      const f = await env.DB.prepare(`DELETE FROM feedback WHERE created_at < ?`).bind(cutoff).run();
      return json({ status: 'ok', cutoff, deleted_traces: t.meta?.changes ?? null, deleted_feedback: f.meta?.changes ?? null, ran_at: new Date().toISOString() });
    }
    if (method === 'GET' && url.pathname === '/stats') {
      const t = await env.DB.prepare(`SELECT COUNT(*) as c FROM traces`).first();
      const f = await env.DB.prepare(`SELECT COUNT(*) as c FROM feedback`).first();
      return json({ backend: 'cloudflare_d1', trace_count: t?.c ?? 0, feedback_count: f?.c ?? 0 });
    }
    return json({ error: 'not_found' }, 404);
  }
};
