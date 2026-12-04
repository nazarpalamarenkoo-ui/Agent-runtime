import type { BuilderNodeType } from "../types"

export interface ModelPreset {
  id: string
  provider: string
  label: string
}

export interface WorkflowNodeData extends Record<string, unknown> {
  id: string
  type: BuilderNodeType
  label?: string
  profile: string
  provider: string
  model: string
  credentials_ref?: string
  context_window: number
  reserved_tokens: number
  max_iterations: number
  role_instructions: string
  task_instructions: string
  tools: string[]
  skills: string[]
  approval_mode: "strict" | "destructive_only" | "autonomous"
  allow_ask_human: boolean
  allow_skill_learning: boolean
  allow_spawn_subagents?: boolean
  is_planner?: boolean
  strategy?: "all" | "first_success" | "reducer"
  reducer?: string
  // Phase C (n8n deterministic nodes) & Phase D (model_infer)
  http_method?: "GET" | "POST" | "PUT" | "PATCH" | "DELETE"
  http_url?: string
  http_body_json?: string
  mcp_tool?: string
  mcp_operation?: string
  mcp_args_json?: string
  code_language?: "python" | "node"
  code_script?: string
  gate_prompt?: string
  foreach_items_field?: string
  foreach_mode?: "code" | "http" | "mcp_call"
  infer_driver?: string
  infer_model?: string
  infer_task?:
    | "text"
    | "image_generate"
    | "image_edit"
    | "audio_tts"
    | "audio_stt"
    | "video_generate"
    | "embedding"
    | "custom"
  infer_endpoint?: string
  infer_params_json?: string
  infer_output_dir?: string
}

export interface WorkflowEdgeData extends Record<string, unknown> {
  is_default?: boolean
  condition_field?: string
  condition_value?: string
  is_back_edge?: boolean
  max_traversals?: number
}

export interface NodeCatalogEntry {
  type: BuilderNodeType
  label: string
  shortLabel: string
  category: "core" | "agents" | "automation" | "models"
  description: string
}

export const NODE_CATALOG: NodeCatalogEntry[] = [
  {
    type: "input",
    label: "Input",
    shortLabel: "IN",
    category: "core",
    description: "Workflow entry point receiving run input payload.",
  },
  {
    type: "output",
    label: "Output",
    shortLabel: "OUT",
    category: "core",
    description: "Terminal node returning the final pipeline result.",
  },
  {
    type: "condition",
    label: "Condition",
    shortLabel: "IF",
    category: "core",
    description: "Branch execution based on upstream JSON fields.",
  },
  {
    type: "parallel",
    label: "Parallel",
    shortLabel: "PAR",
    category: "core",
    description: "Fan-out execution across concurrent branches.",
  },
  {
    type: "merge",
    label: "Merge",
    shortLabel: "MRG",
    category: "core",
    description: "Join parallel branches with reducer or first-success.",
  },
  {
    type: "agent",
    label: "Agent",
    shortLabel: "AGT",
    category: "agents",
    description: "Autonomous LLM agent with MCP tools and memory.",
  },
  {
    type: "validator",
    label: "Validator",
    shortLabel: "VAL",
    category: "agents",
    description: "Deterministic syntax, build, and contract verification.",
  },
  {
    type: "knowledge_search",
    label: "Memory Search",
    shortLabel: "MEM",
    category: "agents",
    description: "Retrieve relevant episodes and workspace skills.",
  },
  {
    type: "http",
    label: "HTTP Request",
    shortLabel: "HTTP",
    category: "automation",
    description: "Call REST/JSON APIs with {{ input.* }} templating.",
  },
  {
    type: "mcp_call",
    label: "MCP Tool",
    shortLabel: "MCP",
    category: "automation",
    description: "Invoke a single MCP tool operation deterministically.",
  },
  {
    type: "code",
    label: "Code",
    shortLabel: "CODE",
    category: "automation",
    description: "Run sandboxed Python or Node.js transform script.",
  },
  {
    type: "for_each",
    label: "For Each",
    shortLabel: "LOOP",
    category: "automation",
    description: "Iterate over an array field with code, HTTP, or MCP.",
  },
  {
    type: "human_gate",
    label: "Human Gate",
    shortLabel: "HITL",
    category: "automation",
    description: "Pause run for operator approval or feedback.",
  },
  {
    type: "model_infer",
    label: "Model Infer",
    shortLabel: "MDL",
    category: "models",
    description: "Run Diffusion, Audio, Video, Ollama, ComfyUI, or local Python models.",
  },
]

export const NODE_CATEGORY_LABELS: Record<NodeCatalogEntry["category"], string> = {
  agents: "Agents & Verification",
  automation: "Automation (n8n)",
  models: "Models & Media",
  core: "Flow Control",
}

export const INITIAL_MODEL_PRESETS: ModelPreset[] = [
  { id: "qwen2.5-coder:7b-instruct-q4_K_M", provider: "ollama", label: "Ollama · qwen2.5-coder:7b-instruct-q4_K_M" },
  { id: "qwen2.5-coder:3b", provider: "ollama", label: "Ollama · qwen2.5-coder:3b" },
  { id: "gemini-3.8-flash", provider: "gemini", label: "Google · gemini-3.8-flash" },
  { id: "gemini-3.6-flash", provider: "gemini", label: "Google · gemini-3.6-flash" },
  { id: "gemini-3.1-pro-preview", provider: "gemini", label: "Google · gemini-3.1-pro-preview" },
  { id: "qwen/qwen3.8-27b", provider: "groq", label: "Groq · qwen/qwen3.8-27b" },
  { id: "openai/gpt-oss-120b", provider: "groq", label: "Groq · openai/gpt-oss-120b" },
]

export const PROVIDER_HOST_HINTS: Record<string, string> = {
  ollama: "127.0.0.1",
  groq: "api.groq.com",
  gemini: "generativelanguage.googleapis.com",
  google: "generativelanguage.googleapis.com",
  openai: "api.openai.com",
  openrouter: "openrouter.ai",
  mistral: "api.mistral.ai",
  cerebras: "api.cerebras.ai",
  grok: "api.x.ai",
  xai: "api.x.ai",
  github: "models.inference.ai.azure.com",
}

export const PROVIDER_BASE_URLS: Record<string, string> = {
  ollama: "http://127.0.0.1:11434/v1",
  groq: "https://api.groq.com/openai/v1",
  gemini: "https://generativelanguage.googleapis.com/v1beta/openai",
  google: "https://generativelanguage.googleapis.com/v1beta/openai",
  openai: "https://api.openai.com/v1",
  openrouter: "https://openrouter.ai/api/v1",
  mistral: "https://api.mistral.ai/v1",
  cerebras: "https://api.cerebras.ai/v1",
  grok: "https://api.x.ai/v1",
  xai: "https://api.x.ai/v1",
  github: "https://models.inference.ai.azure.com",
}

export function createDefaultNodeData(
  id: string,
  type: BuilderNodeType,
  overrides: Partial<WorkflowNodeData> = {},
): WorkflowNodeData {
  return {
    id,
    type,
    profile: type === "agent" ? "developer" : "",
    provider: "groq",
    model: "qwen/qwen3.8-27b",
    context_window: 32768,
    reserved_tokens: 4096,
    max_iterations: type === "agent" ? 30 : 4,
    role_instructions: "",
    task_instructions: "",
    tools: type === "agent" ? ["fs"] : [],
    skills: [],
    approval_mode: "destructive_only",
    allow_ask_human: false,
    allow_skill_learning: type === "agent",
    allow_spawn_subagents: false,
    is_planner: false,
    http_method: type === "http" ? "GET" : type === "for_each" ? "POST" : undefined,
    http_url: type === "http" ? "https://httpbin.org/get" : undefined,
    http_body_json: type === "http" ? "{}" : undefined,
    mcp_tool: type === "mcp_call" ? "fs" : undefined,
    mcp_operation: type === "mcp_call" ? "list_dir" : undefined,
    mcp_args_json: type === "mcp_call" ? '{"path": "."}' : undefined,
    code_language: type === "code" || type === "for_each" ? "python" : undefined,
    code_script:
      type === "code"
        ? "result = {'transformed': input_data}"
        : type === "for_each"
          ? "result = {'item': input_data['item']}"
          : undefined,
    gate_prompt: type === "human_gate" ? "Review upstream output and approve to continue." : undefined,
    foreach_items_field: type === "for_each" ? "items" : undefined,
    foreach_mode: type === "for_each" ? "code" : undefined,
    infer_driver: type === "model_infer" ? "diffusers_http" : undefined,
    infer_model: type === "model_infer" ? "flux-dev" : undefined,
    infer_task: type === "model_infer" ? "image_generate" : undefined,
    infer_endpoint: type === "model_infer" ? "http://127.0.0.1:7860/generate" : undefined,
    infer_params_json: type === "model_infer" ? '{"prompt": "{{ input.prompt }}"}' : undefined,
    infer_output_dir: type === "model_infer" ? "assets" : undefined,
    ...overrides,
  }
}
