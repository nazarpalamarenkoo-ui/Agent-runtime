export interface RunRecord {
  run_id: string
  pipeline_id: string
  status: string
  workspace: string | null
  created_at: string
  started_at: string | null
  finished_at: string | null
  error?: { code: string; message: string } | null
}

export interface NodeExecution {
  key: { run_id: string; node_id: string; iteration: number }
  status: string
  attempt: number
  started_at: string | null
  finished_at: string | null
  output: unknown
  error?: { code: string; message: string } | null
}

export interface PendingApproval {
  node_id: string
  iteration: number
  attempt: number
  call_id?: string
  tool?: string
  operation?: string
  effect?: string
  arguments?: Record<string, unknown>
  reason?: string
}

export interface RunDetail {
  run: RunRecord
  nodes: NodeExecution[]
  open_intents: Array<{ call_id: string; tool: string; operation: string }>
  pending_approvals: PendingApproval[]
  output?: unknown
  error?: { code: string; message: string } | null
}

export interface RuntimeEvent {
  seq: number
  ts: string
  type: string
  run_id: string
  node_id: string | null
  iteration: number | null
  attempt: number | null
  error_code: string | null
  payload_id: string | null
  data: Record<string, unknown> | null
}

export interface EpisodeItem {
  episode_id: string
  run_id: string
  pipeline_id: string
  workspace: string
  task_summary: string
  outcome_summary: string
  artifacts: string[]
  created_at: string
}

export interface SkillItem {
  skill_id: string
  slug: string
  workspace: string
  profile: string
  title: string
  content: string
  utility_score: number
  updated_at: string
}

export interface McpRecipeInfo {
  slug: string
  version: string
  command: string
  args: string[]
  env?: Record<string, string>
  working_dir: "none" | "workspace"
  operations: Record<string, "read" | "write" | "destructive">
  description?: string
  usage_guide?: string
  operation_hints?: Record<string, string>
  examples?: string[]
  startup_timeout_seconds?: number
  tool_timeout_seconds?: number
  content_hash?: string | null
}

export interface SecretRefItem {
  credentials_ref: string
  allowed_hosts: string[]
}

export interface UiInfo {
  runtime_home: string
  repo_root?: string
  daemon_connected: boolean
  daemon_port: number | null
  device_auth: {
    state: "UNAUTHENTICATED" | "AUTHENTICATED" | "REAUTH_REQUIRED"
    user_id?: string | null
    scope?: string | null
    expires_at?: string | null
    message?: string
  }
}

export type BuilderNodeType =
  | "input"
  | "agent"
  | "validator"
  | "condition"
  | "parallel"
  | "merge"
  | "output"
  | "knowledge_search"
  | "http"
  | "mcp_call"
  | "code"
  | "human_gate"
  | "for_each"
  | "model_infer"

export interface BuilderAgent {
  id: string
  profile: string
  llm_profile: string
  role_instructions: string
  skills: string[]
  allowed_tools: Array<{ tool: string; operations: string[] }>
}

export interface BuilderNode {
  id: string
  type: BuilderNodeType
  agent_id?: string
  strategy?: "all" | "first_success" | "reducer"
  reducer?: string
  task_instructions?: string
  max_iterations?: number
  approval_mode?: "strict" | "destructive_only" | "autonomous"
  allow_ask_human?: boolean
  allow_skill_learning?: boolean
}

export interface BuilderEdge {
  from: string
  to: string
  is_default?: boolean
  condition_field?: string
  condition_op?: string
  condition_value?: string
  is_back_edge?: boolean
  max_traversals?: number
}

export const STATUS_BADGE: Record<string, string> = {
  succeeded: "border-emerald-700/60 bg-emerald-950/40 text-emerald-300",
  running: "border-amber-500/70 bg-amber-950/40 text-amber-200 animate-pulse",
  waiting_for_approval: "border-red-500/70 bg-red-950/40 text-red-200",
  indeterminate: "border-orange-500/70 bg-orange-950/40 text-orange-200",
  failed: "border-red-800/80 bg-red-950/60 text-red-300",
  cancelled: "border-zinc-700 bg-zinc-900 text-zinc-400",
  skipped: "border-zinc-800 bg-zinc-950 text-zinc-500",
  pending: "border-zinc-800 bg-zinc-900/50 text-zinc-400",
  ready: "border-stone-600 bg-stone-900 text-stone-200",
}