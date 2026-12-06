-- D1 schema for observability traces/feedback
CREATE TABLE IF NOT EXISTS traces (
  request_id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  session_id TEXT,
  question TEXT,
  status TEXT,
  abstained INTEGER,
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
