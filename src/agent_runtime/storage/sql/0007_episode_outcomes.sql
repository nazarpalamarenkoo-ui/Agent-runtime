ALTER TABLE project_episodes
ADD COLUMN outcome_status TEXT NOT NULL DEFAULT 'succeeded'
CHECK(outcome_status IN ('succeeded', 'failed', 'cancelled'));

CREATE INDEX idx_project_episodes_workspace_status
ON project_episodes(workspace, outcome_status, created_at DESC);
