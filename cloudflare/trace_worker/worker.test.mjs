import test from 'node:test';
import assert from 'node:assert/strict';
import worker from './worker.js';

class FakeDB {
  constructor() { this.calls = []; }
  prepare(sql) {
    const call = { sql, values: [] };
    this.calls.push(call);
    const statement = {
      bind: (...values) => { call.values = values; return statement; },
      run: async () => ({ meta: { changes: 0 } }),
      all: async () => ({ results: [] }),
      first: async () => {
        if (sql.includes('COUNT(*)') && sql.includes('traces')) return { c: 0 };
        if (sql.includes('COUNT(*)') && sql.includes('feedback')) return { c: 0 };
        return null;
      },
    };
    return statement;
  }
}

function env() { return { API_TOKEN: 'test-token', DB: new FakeDB() }; }
function request(path, { method = 'GET', token = 'test-token', body, headers = {} } = {}) {
  const h = new Headers(headers);
  if (token !== null) h.set('Authorization', `Bearer ${token}`);
  if (body !== undefined) h.set('content-type', 'application/json');
  return new Request(`https://worker.test${path}`, { method, headers: h, body: body === undefined ? undefined : (typeof body === 'string' ? body : JSON.stringify(body)) });
}

test('rejects missing and incorrect bearer credentials', async () => {
  const e = env();
  assert.equal((await worker.fetch(request('/stats', { token: null }), e)).status, 401);
  assert.equal((await worker.fetch(request('/stats', { token: 'wrong' }), e)).status, 401);
});

test('rejects malformed JSON and non-object payloads', async () => {
  const e = env();
  const malformed = await worker.fetch(request('/traces', { method: 'POST', body: '{bad' }), e);
  assert.equal(malformed.status, 400);
  assert.equal((await malformed.json()).error, 'invalid_json');
  const array = await worker.fetch(request('/traces', { method: 'POST', body: '[]' }), e);
  assert.equal(array.status, 400);
});

test('rejects oversized payloads before persistence', async () => {
  const e = env();
  const response = await worker.fetch(request('/feedback', { method: 'POST', body: 'x'.repeat(256 * 1024 + 1) }), e);
  assert.equal(response.status, 413);
  assert.equal(e.DB.calls.length, 0);
});

test('trace writes are idempotent and do not overwrite existing request IDs', async () => {
  const e = env();
  const response = await worker.fetch(request('/traces', { method: 'POST', body: { request_id: 'req-1', status: 'answered' } }), e);
  assert.equal(response.status, 200);
  assert.match(e.DB.calls[0].sql, /INSERT OR IGNORE/);
  assert.deepEqual(e.DB.calls[0].values.slice(0, 1), ['req-1']);
});

test('scheduled handler runs bounded retention cleanup and records result', async () => {
  const e = env();
  let awaited;
  await worker.scheduled({}, e, { waitUntil(promise) { awaited = promise; } });
  assert.ok(awaited);
  await awaited;
  const deletes = e.DB.calls.filter((call) => call.sql.startsWith('DELETE FROM'));
  assert.equal(deletes.length, 2);
  assert.ok(deletes.every((call) => call.values[1] === 100));
  assert.ok(e.DB.calls.some((call) => call.sql.includes('worker_meta')));
});

test('manual cleanup defaults to seven-day trace retention and thirty-day feedback retention', async () => {
  const e = env();
  const response = await worker.fetch(request('/cleanup', { method: 'POST', body: {} }), e);
  assert.equal(response.status, 200);
  const body = await response.json();
  assert.equal(body.trace_retention_days, 7);
  assert.equal(body.feedback_retention_days, 30);
  assert.equal(body.status, 'ok');
});

test('stats returns cleanup metadata without exposing database internals', async () => {
  const e = env();
  const response = await worker.fetch(request('/stats'), e);
  assert.equal(response.status, 200);
  const body = await response.json();
  assert.equal(body.backend, 'cloudflare_d1');
  assert.equal(body.trace_count, 0);
  assert.equal(body.feedback_count, 0);
});

test('persistent metrics endpoint reports null rather than zero for unavailable provider usage', async () => {
  const e = env();
  const response = await worker.fetch(request('/metrics'), e);
  assert.equal(response.status, 200);
  const body = await response.json();
  assert.equal(body.source, 'cloudflare_d1');
  assert.equal(body.totals.requests_total, 0);
  assert.equal(body.token_consumption.prompt_tokens_total, null);
  assert.equal(body.estimated_cost_usd_total, null);
  assert.ok(e.DB.calls.some((call) => call.sql.includes('SUM(estimated_cost_usd)')));
});

test('manual cleanup falls back to defaults for invalid retention values', async () => {
  const e = env();
  const response = await worker.fetch(request('/cleanup', { method: 'POST', body: { trace_retention_days: 'abc', feedback_retention_days: null } }), e);
  assert.equal(response.status, 200);
  const body = await response.json();
  assert.equal(body.trace_retention_days, 7);
  assert.equal(body.feedback_retention_days, 30);
  assert.equal(body.status, 'ok');
});

test('cleanup uses separate 7-day trace and 30-day feedback cutoffs', async () => {
  const e = env();
  const realNow = Date.now;
  Date.now = () => Date.parse('2026-12-11T00:00:00Z');
  try {
    const response = await worker.fetch(request('/cleanup', { method: 'POST', body: {} }), e);
    assert.equal(response.status, 200);
    const body = await response.json();
    assert.equal(body.trace_cutoff, '2026-12-04T00:00:00.000Z');
    assert.equal(body.feedback_cutoff, '2026-11-11T00:00:00.000Z');
    assert.equal(body.trace_retention_days, 7);
    assert.equal(body.feedback_retention_days, 30);
    const deletes = e.DB.calls.filter((c) => c.sql.startsWith('DELETE FROM'));
    assert.equal(deletes.length, 2);
    assert.match(deletes[0].sql, /DELETE FROM traces WHERE rowid IN \(SELECT rowid FROM traces WHERE created_at < \? LIMIT \?\)/);
    assert.equal(deletes[0].values[0], '2026-12-04T00:00:00.000Z');
    assert.equal(deletes[0].values[1], 100);
    assert.match(deletes[1].sql, /DELETE FROM feedback WHERE rowid IN \(SELECT rowid FROM feedback WHERE created_at < \? LIMIT \?\)/);
    assert.equal(deletes[1].values[0], '2026-11-11T00:00:00.000Z');
    assert.equal(deletes[1].values[1], 100);
  } finally {
    Date.now = realNow;
  }
});

test('cleanup deletes only records older than cutoff (strict less-than boundary)', async () => {
  const e = env();
  const realNow = Date.now;
  Date.now = () => Date.parse('2026-12-11T00:00:00Z');
  try {
    await worker.fetch(request('/cleanup', { method: 'POST', body: {} }), e);
    const deletes = e.DB.calls.filter((c) => c.sql.startsWith('DELETE FROM'));
    assert.ok(deletes.length >= 2);
    for (const d of deletes) {
      assert.match(d.sql, /WHERE created_at < \?/);
      assert.doesNotMatch(d.sql, /<=/);
    }
  } finally {
    Date.now = realNow;
  }
});

test('repeated cleanup is idempotent', async () => {
  const e = env();
  const r1 = await worker.fetch(request('/cleanup', { method: 'POST', body: {} }), e);
  const r2 = await worker.fetch(request('/cleanup', { method: 'POST', body: {} }), e);
  const b1 = await r1.json();
  const b2 = await r2.json();
  assert.equal(r1.status, 200);
  assert.equal(r2.status, 200);
  assert.equal(b1.status, 'ok');
  assert.equal(b2.status, 'ok');
  assert.equal(b1.deleted_traces, 0);
  assert.equal(b1.deleted_feedback, 0);
  assert.equal(b2.deleted_traces, 0);
  assert.equal(b2.deleted_feedback, 0);
});

test('worker exceptions return sanitized error responses', async () => {
  const e = { API_TOKEN: 'test-token', DB: { prepare() { throw new Error('SECRET SQL DETAIL'); } } };
  const response = await worker.fetch(request('/stats'), e);
  assert.equal(response.status, 500);
  const body = await response.json();
  assert.deepEqual(body, { error: 'internal_error', error_type: 'Error' });
  assert.equal(JSON.stringify(body).includes('SECRET SQL DETAIL'), false);
});

test('partial cleanup is reported when batch limit is reached', async () => {
  class FullDB {
    constructor() { this.calls = []; }
    prepare(sql) {
      const call = { sql, values: [] };
      this.calls.push(call);
      const statement = {
        bind: (...values) => { call.values = values; return statement; },
        run: async () => (sql.startsWith('DELETE FROM') ? { meta: { changes: 100 } } : { meta: { changes: 0 } }),
        all: async () => ({ results: [] }),
        first: async () => null,
      };
      return statement;
    }
  }
  const e = { API_TOKEN: 'test-token', DB: new FullDB() };
  const response = await worker.fetch(request('/cleanup', { method: 'POST', body: {} }), e);
  assert.equal(response.status, 200);
  const body = await response.json();
  assert.equal(body.status, 'partial');
  assert.equal(body.trace_cleanup_complete, false);
  assert.equal(body.feedback_cleanup_complete, false);
  assert.equal(body.deleted_traces, 2000);
  assert.equal(body.deleted_feedback, 2000);
  const deletes = e.DB.calls.filter((c) => c.sql.startsWith('DELETE FROM'));
  assert.equal(deletes.length, 40);
  assert.ok(deletes.every((c) => c.values[1] === 100));
});

test('scheduled cleanup failure is handled safely and rethrown', async () => {
  const errors = [];
  const realError = console.error;
  console.error = (...args) => errors.push(args);
  try {
    const e = { API_TOKEN: 'test-token', DB: { prepare() { throw new Error('sensitive db failure'); } } };
    let awaited;
    await worker.scheduled({}, e, { waitUntil(promise) { awaited = promise; } });
    await assert.rejects(awaited, (err) => err instanceof Error && err.message === 'sensitive db failure');
    assert.equal(errors.length, 1);
    assert.equal(errors[0][0], 'D1 retention cleanup failed:');
    assert.equal(errors[0][1], 'Error');
    assert.equal(JSON.stringify(errors).includes('sensitive db failure'), false);
  } finally {
    console.error = realError;
  }
});
