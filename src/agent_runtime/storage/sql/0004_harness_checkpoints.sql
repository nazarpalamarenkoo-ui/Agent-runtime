-- Step-level checkpoints for AgentHarness resume across 429/503/restarts.
CREATE TABLE IF NOT EXISTS harness_checkpoints (
    run_id TEXT NOT NULL,
    node_id TEXT NOT NULL,
    iteration INTEGER NOT NULL,
    step_index INTEGER NOT NULL,
    turns_json TEXT NOT NULL,
    action_ledger_json TEXT NOT NULL,
    seen_signatures_json TEXT NOT NULL,
    counters_json TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (run_id, node_id, iteration)
);
