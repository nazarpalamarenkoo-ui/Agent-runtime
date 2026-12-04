import dagre from "@dagrejs/dagre"
import type { Edge, Node } from "@xyflow/react"
import type { BuilderNodeType, McpRecipeInfo, SecretRefItem } from "../types"
import {
  createDefaultNodeData,
  PROVIDER_BASE_URLS,
  PROVIDER_HOST_HINTS,
  type WorkflowEdgeData,
  type WorkflowNodeData,
} from "./workflowTypes"

export const NODE_WIDTH = 228
export const NODE_HEIGHT = 74

export function autoLayoutGraph(
  nodes: Node<WorkflowNodeData>[],
  edges: Edge<WorkflowEdgeData>[],
  direction: "LR" | "TB" = "LR",
): Node<WorkflowNodeData>[] {
  const g = new dagre.graphlib.Graph()
  g.setDefaultEdgeLabel(() => ({}))
  g.setGraph({
    rankdir: direction,
    nodesep: 48,
    ranksep: 88,
    marginx: 40,
    marginy: 40,
  })

  for (const n of nodes) {
    g.setNode(n.id, { width: NODE_WIDTH, height: NODE_HEIGHT })
  }
  for (const e of edges) {
    if (!e.data?.is_back_edge) {
      g.setEdge(e.source, e.target)
    }
  }

  dagre.layout(g)

  return nodes.map((n) => {
    const pos = g.node(n.id)
    if (!pos) return n
    return {
      ...n,
      position: {
        x: Math.round(pos.x - NODE_WIDTH / 2),
        y: Math.round(pos.y - NODE_HEIGHT / 2),
      },
    }
  })
}

export function resolveCredentialForProvider(
  provider: string,
  secrets: SecretRefItem[],
  explicitRef?: string,
): string | undefined {
  if (explicitRef && explicitRef.trim()) return explicitRef.trim()
  const p = provider.trim().toLowerCase()
  if (p === "ollama") return "ollama_local"
  const hostHint = PROVIDER_HOST_HINTS[p]
  if (hostHint) {
    const byHost = secrets.find((s) =>
      s.allowed_hosts.some((h) => h.toLowerCase().includes(hostHint)),
    )
    if (byHost) return byHost.credentials_ref
  }
  const byName = secrets.find((s) => s.credentials_ref.toLowerCase().includes(p))
  return byName?.credentials_ref || secrets[0]?.credentials_ref
}

export function compilePipelineSpec(params: {
  pipelineId: string
  nodes: Node<WorkflowNodeData>[]
  edges: Edge<WorkflowEdgeData>[]
  mcpRecipes: Record<string, McpRecipeInfo>
  secrets: SecretRefItem[]
}): { spec: Record<string, unknown>; schemas: Record<string, unknown> } {
  const { pipelineId, nodes, edges, mcpRecipes, secrets } = params
  const llmProfiles: Record<string, Record<string, unknown>> = {}
  const compiledAgents: Array<Record<string, unknown>> = []

  const schemas: Record<string, unknown> = {
    "schemas/step_output.json": {
      type: "object",
      properties: {
        status: { type: "string" },
        summary: { type: "string" },
        shared_contract: { type: "string" },
        subtasks: { type: "object" },
        verdict: { type: "string", enum: ["pass", "fail"] },
        feedback: { type: "string" },
        created_files: { type: "array", items: { type: "string" } },
        items: { type: "array", items: { type: "string" } },
        valid: { type: "boolean" },
        errors: { type: "array", items: { type: "string" } },
        needs_upstream_fix: { type: "boolean" },
        missing_upstream: {
          type: "array",
          items: {
            type: "object",
            properties: {
              target_file: { type: "string" },
              symbol: { type: "string" },
              signature: { type: "string" },
              description: { type: "string" },
            },
          },
        },
      },
    },
  }

  for (const node of nodes) {
    const n = node.data
    if (n.type !== "agent") continue
    const agId = `ag_${node.id}`.slice(0, 60)
    const profId = `llm_${node.id}`.slice(0, 60)
    const effectiveProvider = (n.provider || "groq").trim().toLowerCase()
    const effectiveCredRef = resolveCredentialForProvider(effectiveProvider, secrets, n.credentials_ref)
    const autoBaseUrl = PROVIDER_BASE_URLS[effectiveProvider]

    llmProfiles[profId] = {
      provider: effectiveProvider,
      model: (n.model || "qwen/qwen3.8-27b").trim(),
      credentials_ref: effectiveCredRef,
      ...(autoBaseUrl ? { base_url: autoBaseUrl } : {}),
      context_window: Math.max(2048, Number(n.context_window) || 32768),
      reserved_response_tokens: Math.max(256, Number(n.reserved_tokens) || 4096),
    }

    const allowedTools = (n.tools || []).map((tSlug) => {
      const rec = mcpRecipes[tSlug]
      const ops =
        rec && Object.keys(rec.operations).length > 0
          ? Object.keys(rec.operations)
          : tSlug === "fs"
            ? ["list_dir", "read", "read_outline", "read_range", "grep", "write_file", "patch", "edit_lines", "delete_file", "move_file", "run_check"]
            : tSlug === "web"
              ? ["fetch_page", "search_web", "preview_workspace", "browser_open", "browser_snapshot", "browser_act"]
              : ["read"]
      return { tool: tSlug, operations: ops }
    })

    compiledAgents.push({
      id: agId,
      profile: (n.profile || agId).trim().replace(/[^a-zA-Z0-9_-]/g, "_"),
      llm_profile: profId,
      role_instructions: (n.role_instructions || "").trim(),
      skills: n.skills || [],
      allowed_tools: allowedTools,
    })
  }

  if (Object.keys(llmProfiles).length === 0) {
    llmProfiles["default"] = {
      provider: "groq",
      model: "qwen/qwen3.8-27b",
      credentials_ref: resolveCredentialForProvider("groq", secrets),
    }
  }

  const compiledNodes = nodes.map((node) => {
    const n = node.data
    if (n.type === "input" || n.type === "output" || n.type === "condition" || n.type === "parallel") {
      return { id: node.id, type: n.type }
    }
    if (n.type === "validator" || n.type === "knowledge_search") {
      return { id: node.id, type: n.type, output_schema: { $ref: "schemas/step_output.json" } }
    }
    if (n.type === "merge") {
      return {
        id: node.id,
        type: "merge",
        strategy: n.strategy || "reducer",
        reducer: (n.strategy || "reducer") === "reducer" ? n.reducer || "concat_lists" : undefined,
        output_schema: { $ref: "schemas/step_output.json" },
      }
    }
    if (n.type === "http") {
      let parsedBody: unknown = undefined
      try {
        if (n.http_body_json?.trim() && n.http_method !== "GET") {
          parsedBody = JSON.parse(n.http_body_json)
        }
      } catch {
        parsedBody = n.http_body_json
      }
      return {
        id: node.id,
        type: "http",
        method: n.http_method || "GET",
        url: n.http_url || "https://httpbin.org/get",
        body: parsedBody,
        credentials_ref: n.credentials_ref || undefined,
      }
    }
    if (n.type === "mcp_call") {
      let parsedArgs: Record<string, unknown> = {}
      try {
        parsedArgs = JSON.parse(n.mcp_args_json || "{}")
      } catch {
        parsedArgs = {}
      }
      return {
        id: node.id,
        type: "mcp_call",
        tool: n.mcp_tool || "fs",
        operation: n.mcp_operation || "list_dir",
        arguments: parsedArgs,
      }
    }
    if (n.type === "code") {
      return {
        id: node.id,
        type: "code",
        language: n.code_language || "python",
        script: n.code_script || "result = input_data",
      }
    }
    if (n.type === "human_gate") {
      return {
        id: node.id,
        type: "human_gate",
        prompt: n.gate_prompt || "Review upstream output and approve to continue.",
      }
    }
    if (n.type === "for_each") {
      return {
        id: node.id,
        type: "for_each",
        items_field: n.foreach_items_field || "items",
        mode: n.foreach_mode || "code",
        language: n.code_language || "python",
        script: n.code_script || "result = input_data['item']",
        url: n.http_url || "",
        method: n.http_method || "POST",
      }
    }
    if (n.type === "model_infer") {
      let parsedParams: Record<string, unknown> = {}
      try {
        parsedParams = JSON.parse(n.infer_params_json || "{}")
      } catch {
        parsedParams = {}
      }
      return {
        id: node.id,
        type: "model_infer",
        driver: n.infer_driver || "custom_http",
        model: n.infer_model || "custom-model",
        task: n.infer_task || "custom",
        endpoint: n.infer_endpoint || undefined,
        credentials_ref: n.credentials_ref || undefined,
        params: parsedParams,
        output_dir: n.infer_output_dir || "assets",
      }
    }

    const maxObs = Math.min(
      16384,
      Math.max(1024, ((Number(n.context_window) || 32768) - (Number(n.reserved_tokens) || 4096)) * 2),
    )
    return {
      id: node.id,
      type: "agent",
      agent_id: `ag_${node.id}`.slice(0, 60),
      output_schema: { $ref: "schemas/step_output.json" },
      retry: {
        max_attempts: 2,
        delay_seconds: 3.0,
        backoff_multiplier: 1.5,
        max_delay_seconds: 15.0,
      },
      config: {
        max_iterations: Math.max(1, Number(n.max_iterations) || 30),
        max_tool_calls: Math.max(40, (Number(n.max_iterations) || 30) * 2),
        timeout_seconds: 600.0,
        max_observation_bytes: maxObs,
        task_instructions: (n.task_instructions || "").trim(),
        approval_mode: n.approval_mode || "destructive_only",
        allow_ask_human: Boolean(n.allow_ask_human),
        allow_skill_learning: Boolean(n.allow_skill_learning),
        allow_spawn_subagents: Boolean(n.allow_spawn_subagents),
        is_planner: Boolean(n.is_planner),
      },
    }
  })

  const compiledEdges = edges.map((e) => {
    const d = e.data || {}
    const obj: Record<string, unknown> = { from: e.source, to: e.target }
    if (d.is_default) obj.is_default = true
    if (d.condition_field && !d.is_default) {
      let condVal: unknown = d.condition_value !== undefined ? d.condition_value : "pass"
      if (condVal === "true") condVal = true
      else if (condVal === "false") condVal = false
      else if (condVal !== "" && !Number.isNaN(Number(condVal))) condVal = Number(condVal)
      obj.condition = {
        field: d.condition_field,
        op: "eq",
        value: condVal,
      }
    }
    if (d.is_back_edge) {
      obj.back_edge = {
        max_traversals: Math.max(1, Number(d.max_traversals) || 2),
        on_exhausted: "fail",
      }
    }
    return obj
  })

  const cleanPipelineId =
    pipelineId.trim().replace(/[^a-zA-Z0-9_-]/g, "_").replace(/^[^a-zA-Z]+/, "") || "studio_pipeline"

  const spec: Record<string, unknown> = {
    schema_version: 1,
    pipeline: {
      id: cleanPipelineId,
      name: pipelineId.trim() || "Studio Pipeline",
      version: 1,
    },
    llm_profiles: llmProfiles,
    agents: compiledAgents,
    nodes: compiledNodes,
    edges: compiledEdges,
  }

  return { spec, schemas }
}

export function importSpecToGraph(spec: Record<string, unknown>): {
  pipelineId: string
  nodes: Node<WorkflowNodeData>[]
  edges: Edge<WorkflowEdgeData>[]
} {
  const agentsMap = new Map<string, Record<string, unknown>>()
  if (Array.isArray(spec.agents)) {
    for (const a of spec.agents as Record<string, unknown>[]) {
      if (typeof a.id === "string") agentsMap.set(a.id, a)
    }
  }
  const llmMap = (spec.llm_profiles || {}) as Record<string, Record<string, unknown>>

  const rawNodes = Array.isArray(spec.nodes) ? (spec.nodes as Record<string, unknown>[]) : []
  const rawEdges = Array.isArray(spec.edges) ? (spec.edges as Record<string, unknown>[]) : []

  const rfNodes: Node<WorkflowNodeData>[] = rawNodes.map((rn, idx) => {
    const id = String(rn.id || `node_${idx}`)
    const type = String(rn.type || "agent") as BuilderNodeType
    const ag = typeof rn.agent_id === "string" ? agentsMap.get(rn.agent_id) : undefined
    const llm = ag && typeof ag.llm_profile === "string" ? llmMap[ag.llm_profile] : undefined
    const cfg = (rn.config || {}) as Record<string, unknown>

    const allowedTools = Array.isArray(ag?.allowed_tools)
      ? (ag.allowed_tools as Array<{ tool?: string }>).map((t) => String(t.tool || "")).filter(Boolean)
      : type === "agent"
        ? ["fs"]
        : []

    const data = createDefaultNodeData(id, type, {
      profile: String(ag?.profile || (type === "agent" ? id : "")),
      provider: String(llm?.provider || "groq"),
      model: String(llm?.model || "qwen/qwen3.8-27b"),
      credentials_ref: llm?.credentials_ref
        ? String(llm.credentials_ref)
        : rn.credentials_ref
          ? String(rn.credentials_ref)
          : undefined,
      context_window: Number(llm?.context_window) || 32768,
      reserved_tokens: Number(llm?.reserved_response_tokens) || 4096,
      max_iterations: Number(cfg.max_iterations) || 30,
      role_instructions: String(ag?.role_instructions || ""),
      task_instructions: String(cfg.task_instructions || ""),
      tools: allowedTools,
      skills: Array.isArray(ag?.skills) ? (ag.skills as string[]) : [],
      approval_mode:
        (cfg.approval_mode as WorkflowNodeData["approval_mode"]) || "destructive_only",
      allow_ask_human: Boolean(cfg.allow_ask_human),
      allow_skill_learning: cfg.allow_skill_learning !== undefined ? Boolean(cfg.allow_skill_learning) : type === "agent",
      allow_spawn_subagents: Boolean(cfg.allow_spawn_subagents),
      is_planner: Boolean(cfg.is_planner),
      strategy: rn.strategy as WorkflowNodeData["strategy"],
      reducer: rn.reducer ? String(rn.reducer) : undefined,
      http_method: rn.method as WorkflowNodeData["http_method"],
      http_url: rn.url ? String(rn.url) : undefined,
      http_body_json: rn.body !== undefined ? JSON.stringify(rn.body, null, 2) : undefined,
      mcp_tool: rn.tool ? String(rn.tool) : undefined,
      mcp_operation: rn.operation ? String(rn.operation) : undefined,
      mcp_args_json: rn.arguments ? JSON.stringify(rn.arguments, null, 2) : undefined,
      code_language: rn.language as WorkflowNodeData["code_language"],
      code_script: rn.script ? String(rn.script) : undefined,
      gate_prompt: rn.prompt ? String(rn.prompt) : undefined,
      foreach_items_field: rn.items_field ? String(rn.items_field) : undefined,
      foreach_mode: rn.mode as WorkflowNodeData["foreach_mode"],
      infer_driver: rn.driver ? String(rn.driver) : undefined,
      infer_model: rn.model ? String(rn.model) : undefined,
      infer_task: rn.task as WorkflowNodeData["infer_task"],
      infer_endpoint: rn.endpoint ? String(rn.endpoint) : undefined,
      infer_params_json: rn.params ? JSON.stringify(rn.params, null, 2) : undefined,
      infer_output_dir: rn.output_dir ? String(rn.output_dir) : undefined,
    })

    return {
      id,
      type: "workflowNode",
      position: { x: idx * 280, y: 120 },
      data,
    }
  })

  const rfEdges: Edge<WorkflowEdgeData>[] = rawEdges.map((re, idx) => {
    const source = String(re.from || "")
    const target = String(re.to || "")
    const cond = re.condition as { field?: string; value?: unknown } | undefined
    const backPolicy =
      re.back_edge && typeof re.back_edge === "object"
        ? (re.back_edge as { max_traversals?: number })
        : undefined
    const isBack = Boolean(backPolicy || re.is_back_edge)
    const maxTrav = Number(backPolicy?.max_traversals ?? re.max_traversals) || 2
    const label = isBack
      ? `retry ≤${maxTrav}`
      : re.is_default
        ? "default"
        : cond?.field
          ? `${cond.field} = ${String(cond.value)}`
          : undefined

    return {
      id: `e_${source}_${target}_${idx}`,
      source,
      target,
      animated: isBack,
      label,
      style: isBack ? { strokeDasharray: "5 4" } : undefined,
      data: {
        is_default: Boolean(re.is_default),
        condition_field: cond?.field,
        condition_value: cond?.value !== undefined ? String(cond.value) : undefined,
        is_back_edge: isBack,
        max_traversals: isBack ? maxTrav : undefined,
      },
    }
  })

  const meta = (spec.pipeline || {}) as Record<string, unknown>
  return {
    pipelineId: String(meta.id || spec.id || "studio_pipeline"),
    nodes: autoLayoutGraph(rfNodes, rfEdges),
    edges: rfEdges,
  }
}
