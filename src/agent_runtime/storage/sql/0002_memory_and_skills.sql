-- 11. Project Episodes (Cached Context across runs per workspace)
CREATE TABLE IF NOT EXISTS project_episodes (
    episode_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    pipeline_id TEXT NOT NULL,
    workspace TEXT NOT NULL,
    task_summary TEXT NOT NULL,
    outcome_summary TEXT NOT NULL,
    artifacts_json TEXT NOT NULL DEFAULT '[]' CHECK(json_valid(artifacts_json)),
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_project_episodes_workspace
ON project_episodes(workspace, created_at DESC);

-- 12. Learned Skills & Rules (Procedural Memory per workspace / agent profile)
CREATE TABLE IF NOT EXISTS learned_skills (
    skill_id TEXT PRIMARY KEY,
    slug TEXT NOT NULL,
    workspace TEXT NOT NULL DEFAULT '',
    profile TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    source_run_id TEXT,
    utility_score INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(slug, workspace)
);

CREATE INDEX IF NOT EXISTS idx_learned_skills_lookup
ON learned_skills(workspace, profile);