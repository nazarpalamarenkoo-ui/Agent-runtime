-- 1. Spec snapshots
CREATE TABLE IF NOT EXISTS spec_snapshots (
    spec_hash TEXT PRIMARY KEY CHECK(length(spec_hash) = 64),
    spec_json TEXT NOT NULL CHECK(json_valid(spec_json)),
    schemas_json TEXT NOT NULL DEFAULT '{}' CHECK(json_valid(schemas_json)),
    created_at TEXT NOT NULL
);

-- 2. Runs
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    pipeline_id TEXT NOT NULL,
    spec_hash TEXT NOT NULL REFERENCES spec_snapshots(spec_hash),
    status TEXT NOT NULL CHECK(status IN ('created','running','paused_auth','waiting_for_approval','recovering','succeeded','failed','cancelled')),
    input TEXT NOT NULL CHECK(json_valid(input)),
    workspace TEXT,
    pinned INTEGER NOT NULL DEFAULT 0 CHECK(pinned IN (0, 1)),
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    error TEXT CHECK(error IS NULL OR json_valid(error))
);

-- 3. Node Executions
CREATE TABLE IF NOT EXISTS node_executions (
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    node_id TEXT NOT NULL,
    iteration INTEGER NOT NULL CHECK(iteration >= 1),
    status TEXT NOT NULL CHECK(status IN ('pending','ready','running','waiting_for_approval','retry_wait','recovering','indeterminate','succeeded','failed','skipped','cancelled')),
    attempt INTEGER NOT NULL CHECK(attempt >= 1),
    started_at TEXT,
    finished_at TEXT,
    retry_at TEXT,
    output TEXT CHECK(output IS NULL OR json_valid(output)),
    output_artifact TEXT,
    error TEXT CHECK(error IS NULL OR json_valid(error)),
    PRIMARY KEY (run_id, node_id, iteration),
    CHECK(output IS NULL OR output_artifact IS NULL)
);

-- 4. Events
CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id) DEFERRABLE INITIALLY DEFERRED,
    ts TEXT NOT NULL,
    type TEXT NOT NULL CHECK(type IN (
        'run.created','run.transition','node.created','node.transition',
        'llm.started','llm.completed','llm.failed',
        'knowledge.started','knowledge.completed','knowledge.failed',
        'tool.intent','tool.result','tool.failed','tool.abandoned',
        'policy.denied',
        'approval.requested','approval.approved','approval.rejected',
        'auth.required','auth.resolved',
        'mcp.connected','mcp.disconnected','mcp.failed'
    )),
    node_id TEXT,
    iteration INTEGER CHECK(iteration IS NULL OR iteration >= 1),
    attempt INTEGER CHECK(attempt IS NULL OR attempt >= 1),
    error_code TEXT,
    data TEXT CHECK(data IS NULL OR json_valid(data)),
    payload_id TEXT
);

CREATE TRIGGER IF NOT EXISTS trg_events_prevent_update
BEFORE UPDATE ON events
BEGIN
    SELECT RAISE(ABORT, 'events table is append-only: UPDATE is forbidden');
END;

CREATE TRIGGER IF NOT EXISTS trg_events_prevent_delete
BEFORE DELETE ON events
FOR EACH ROW
WHEN EXISTS (SELECT 1 FROM runs WHERE run_id = OLD.run_id)
BEGIN
    SELECT RAISE(ABORT, 'events cannot be deleted while run exists');
END;

-- 5. Payloads
CREATE TABLE IF NOT EXISTS payloads (
    payload_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    kind TEXT NOT NULL CHECK(kind IN ('llm_prompt','llm_response','tool_args','tool_result')),
    content TEXT NOT NULL CHECK(json_valid(content)),
    created_at TEXT NOT NULL,
    expires_at TEXT,
    CHECK(expires_at IS NULL OR expires_at >= created_at)
);

-- 6. Artifacts
CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    node_id TEXT NOT NULL,
    iteration INTEGER NOT NULL CHECK(iteration >= 1),
    kind TEXT NOT NULL CHECK(kind IN ('text','json','patch','file','report','link')),
    schema_version INTEGER CHECK(schema_version IS NULL OR schema_version >= 1),
    relative_path TEXT NOT NULL,
    size_bytes INTEGER NOT NULL CHECK(size_bytes >= 0),
    sha256 TEXT NOT NULL CHECK(length(sha256) = 64),
    created_at TEXT NOT NULL,
    validation TEXT CHECK(validation IS NULL OR json_valid(validation))
);

-- 7. Tool Calls
CREATE TABLE IF NOT EXISTS tool_calls (
    call_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    node_id TEXT NOT NULL,
    iteration INTEGER NOT NULL CHECK(iteration >= 1),
    attempt INTEGER NOT NULL CHECK(attempt >= 1),
    tool TEXT NOT NULL,
    operation TEXT NOT NULL,
    effect TEXT NOT NULL CHECK(effect IN ('read','write','destructive')),
    status TEXT NOT NULL CHECK(status IN ('intent','succeeded','failed','abandoned')),
    intent_at TEXT,
    finished_at TEXT,
    args_payload_id TEXT,
    result_payload_id TEXT,
    error TEXT CHECK(error IS NULL OR json_valid(error)),
    CHECK((status = 'intent' AND finished_at IS NULL AND error IS NULL) OR (status != 'intent' AND finished_at IS NOT NULL)),
    CHECK(status != 'succeeded' OR error IS NULL),
    CHECK((effect = 'read' AND intent_at IS NULL AND status != 'intent') OR (effect != 'read' AND intent_at IS NOT NULL))
);

-- 8. Edge traversals
CREATE TABLE IF NOT EXISTS edge_traversals (
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    edge_index INTEGER NOT NULL CHECK(edge_index >= 0),
    count INTEGER NOT NULL CHECK(count >= 1),
    PRIMARY KEY (run_id, edge_index)
);

-- 9. MCP Process Registry
CREATE TABLE IF NOT EXISTS mcp_processes (
    pid INTEGER NOT NULL,
    create_time REAL NOT NULL,
    slug TEXT NOT NULL,
    run_id TEXT,
    started_at REAL NOT NULL,
    PRIMARY KEY (pid, create_time)
);

CREATE TABLE IF NOT EXISTS api_clients (
    client_name TEXT PRIMARY KEY,
    token_sha256 TEXT NOT NULL CHECK(length(token_sha256) = 64),
    created_at TEXT NOT NULL,
    revoked INTEGER NOT NULL DEFAULT 0 CHECK(revoked IN (0, 1)),
    revoked_at TEXT
);


-- Indexes
CREATE INDEX IF NOT EXISTS idx_events_run_seq ON events(run_id, seq);
CREATE INDEX IF NOT EXISTS idx_payloads_retention ON payloads(expires_at) WHERE expires_at IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_tool_calls_open_intent ON tool_calls(run_id, node_id) WHERE status = 'intent';
CREATE INDEX IF NOT EXISTS idx_node_executions_active ON node_executions(run_id, node_id)
WHERE status NOT IN ('succeeded', 'failed', 'skipped', 'cancelled');