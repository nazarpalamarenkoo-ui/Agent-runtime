-- Skills with the same slug may have distinct content for separate agent profiles.
CREATE TABLE learned_skills_new (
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
    UNIQUE(slug, workspace, profile)
);

INSERT INTO learned_skills_new (
    skill_id, slug, workspace, profile, title, content, source_run_id,
    utility_score, created_at, updated_at
)
SELECT
    skill_id, slug, workspace, profile, title, content, source_run_id,
    utility_score, created_at, updated_at
FROM learned_skills;

DROP TABLE learned_skills;
ALTER TABLE learned_skills_new RENAME TO learned_skills;

CREATE INDEX idx_learned_skills_lookup
ON learned_skills(workspace, profile);
