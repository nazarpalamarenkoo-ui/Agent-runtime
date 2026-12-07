# Task hooks

Task hooks are short, reviewed instructions that the harness adds when a task matches a project pattern. They do not execute commands; dependency installation and verification remain explicit graph steps.

Add hooks to `.agent-runtime.yml`:

```yaml
task_hooks:
  - id: react_frontend
    enabled: true
    match_all: [react]
    match_any: [frontend, vite, ui]
    instructions: >-
      Check the existing package manifest and source exports before adding dependencies.
      Keep the current routing and API base URL conventions.
```

`match_all` terms must all occur in the task text. If `match_any` is present, at least one of its terms must occur too. At most five matching hooks are injected per agent. Hook content is limited to prompt instructions; use generated graph nodes for commands and file mutations.

## Automatically suggested hooks

After a successful run, the runtime groups recent successful workspace episodes by task text. When the same task pattern has succeeded at least three times, it writes a review-only proposal to `.agent_memory/hook_proposals.json`. The proposal includes matching terms, repeated run IDs, common artifact paths, and suggested instructions.

Proposals are never enabled automatically. Open **Memory & Skills → Task Hooks**, inspect its matching terms and evidence, then choose **Enable hook** or **Dismiss**. You can also add a rule directly in the same screen by entering a title, match terms, and instructions, or remove an active rule there. Rules are stored in the workspace `.agent-runtime.yml` and are injected only into matching tasks. Hooks contain instructions only and cannot execute tools or commands.

## Parallel phases

Generated blueprint phases can include `depends_on`. Phases with an explicit empty list may run concurrently when their output paths do not overlap. Missing dependency declarations keep legacy blueprints sequential. The compiler serializes phases that write the same path and rejects unknown dependencies or cycles before returning a graph.
