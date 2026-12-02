-- 0003: Extend artifacts.kind CHECK constraint to support multimodal/binary artifacts
CREATE TABLE IF NOT EXISTS artifacts_new (
    artifact_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    node_id TEXT NOT NULL,
    iteration INTEGER NOT NULL CHECK(iteration >= 1),
    kind TEXT NOT NULL CHECK(kind IN ('text','json','patch','file','report','link','image','audio','video','embedding','binary')),
    schema_version INTEGER CHECK(schema_version IS NULL OR schema_version >= 1),
    relative_path TEXT NOT NULL,
    size_bytes INTEGER NOT NULL CHECK(size_bytes >= 0),
    sha256 TEXT NOT NULL CHECK(length(sha256) = 64),
    created_at TEXT NOT NULL,
    validation TEXT CHECK(validation IS NULL OR json_valid(validation))
);

INSERT OR IGNORE INTO artifacts_new
SELECT artifact_id, run_id, node_id, iteration, kind, schema_version, relative_path, size_bytes, sha256, created_at, validation
FROM artifacts;

DROP TABLE artifacts;
ALTER TABLE artifacts_new RENAME TO artifacts;
