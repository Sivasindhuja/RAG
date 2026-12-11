-- D1 schema for application-owned observability traces and feedback.
CREATE TABLE IF NOT EXISTS traces (
  request_id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  session_id TEXT,
  question TEXT,
  status TEXT,
  abstained INTEGER,
  total_ms REAL,
  retrieval_ms REAL,
  selection_ms REAL,
  generation_ms REAL,
  prompt_tokens INTEGER,
  completion_tokens INTEGER,
  total_tokens INTEGER,
  estimated_cost_usd REAL,
  citation_count INTEGER NOT NULL DEFAULT 0,
  retrieved_count INTEGER NOT NULL DEFAULT 0,
  selected_count INTEGER NOT NULL DEFAULT 0,
  error_count INTEGER NOT NULL DEFAULT 0,
  payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_traces_created_at ON traces(created_at);

CREATE TABLE IF NOT EXISTS feedback (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  request_id TEXT,
  session_id TEXT,
  sentiment TEXT,
  comment TEXT,
  report_type TEXT,
  payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_feedback_created_at ON feedback(created_at);

CREATE TABLE IF NOT EXISTS worker_meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);
