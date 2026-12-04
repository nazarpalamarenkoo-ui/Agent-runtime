import React, { memo } from "react"
import { Handle, Position, type Node, type NodeProps } from "@xyflow/react"
import {
  ArrowRightToLine,
  Bot,
  CheckCircle2,
  Code2,
  Cpu,
  Database,
  Flag,
  GitBranch,
  Globe,
  Hand,
  Layers,
  Merge,
  Repeat,
  Wrench,
} from "lucide-react"
import type { BuilderNodeType } from "../../types"
import type { WorkflowNodeData } from "../../lib/workflowTypes"
import { cn } from "../../lib/cn"

const NODE_ICONS: Record<BuilderNodeType, React.ComponentType<{ className?: string }>> = {
  input: ArrowRightToLine,
  output: Flag,
  agent: Bot,
  validator: CheckCircle2,
  condition: GitBranch,
  parallel: Layers,
  merge: Merge,
  knowledge_search: Database,
  http: Globe,
  mcp_call: Wrench,
  code: Code2,
  human_gate: Hand,
  for_each: Repeat,
  model_infer: Cpu,
}

const NODE_TYPE_LABEL: Record<BuilderNodeType, string> = {
  input: "INPUT",
  output: "OUTPUT",
  agent: "AGENT",
  validator: "VALIDATOR",
  condition: "CONDITION",
  parallel: "PARALLEL",
  merge: "MERGE",
  knowledge_search: "MEMORY",
  http: "HTTP",
  mcp_call: "MCP",
  code: "CODE",
  human_gate: "GATE",
  for_each: "FOR EACH",
  model_infer: "MODEL",
}

function getSubtitle(d: WorkflowNodeData): string {
  switch (d.type) {
    case "agent":
      return `${d.provider || "groq"} · ${(d.model || "").split("/").pop() || "model"}`
    case "http":
      return `${d.http_method || "GET"} ${(d.http_url || "").replace(/^https?:\/\//, "").slice(0, 26)}`
    case "mcp_call":
      return `${d.mcp_tool || "fs"}.${d.mcp_operation || "list_dir"}`
    case "code":
      return `${d.code_language || "python"} script`
    case "for_each":
      return `items.${d.foreach_items_field || "items"} (${d.foreach_mode || "code"})`
    case "human_gate":
      return "Await operator approval"
    case "model_infer":
      return `${d.infer_driver || "custom"} · ${d.infer_model || "model"}`
    case "merge":
      return `${d.strategy || "reducer"}`
    case "input":
      return "Run entry payload"
    case "output":
      return "Final workflow result"
    case "validator":
      return "Build & syntax check"
    case "knowledge_search":
      return "Retrieve skills & memory"
    case "condition":
      return "Branch by JSON field"
    case "parallel":
      return "Concurrent fan-out"
    default:
      return d.type
  }
}

export type WorkflowFlowNode = Node<
  WorkflowNodeData & { liveStatus?: string; liveAction?: string },
  "workflowNode"
>

export const WorkflowNode = memo(function WorkflowNode({
  id,
  data,
  selected,
}: NodeProps<WorkflowFlowNode>) {
  const Icon = NODE_ICONS[data.type] || Bot
  const liveStatus = data.liveStatus
  const liveAction = liveStatus === "running" ? data.liveAction : undefined

  const statusDotClass =
    liveStatus === "succeeded"
      ? "bg-emerald-500"
      : liveStatus === "running"
        ? "bg-amber-400 animate-pulse"
        : liveStatus === "failed" || liveStatus === "waiting_for_approval"
          ? "bg-red-500"
          : liveStatus === "indeterminate"
            ? "bg-orange-400"
            : null

  return (
    <div
      style={{
        boxShadow: selected ? "var(--node-shadow-selected)" : "var(--node-shadow)",
      }}
      className={cn(
        "w-[228px] rounded-lg border bg-elevated transition-colors duration-100 select-none",
        selected ? "border-accent" : "border-line hover:border-line-strong",
      )}
    >
      {data.type !== "input" && (
        <Handle type="target" position={Position.Left} className="!-left-[5px]" />
      )}

      <div className="h-[66px] px-3 flex items-center gap-2.5">
        <div
          className={cn(
            "h-7 w-7 shrink-0 rounded-md border flex items-center justify-center",
            selected
              ? "border-accent/40 bg-accent-soft text-accent"
              : "border-line bg-hover text-muted",
          )}
        >
          <Icon className="h-3.5 w-3.5" />
        </div>

        <div className="min-w-0 flex-1">
          <div className="flex items-center justify-between gap-1.5">
            <span className="text-[12.5px] font-medium text-fg truncate leading-tight">
              {id}
            </span>
            <div className="flex items-center gap-1.5 shrink-0">
              {statusDotClass && (
                <span
                  title={liveStatus}
                  className={cn("h-2 w-2 rounded-full", statusDotClass)}
                />
              )}
              {data.type === "agent" && data.is_planner ? (
                <span className="px-1.5 py-0.5 rounded bg-accent-soft text-accent font-mono text-[9px] uppercase tracking-wider">
                  PLANNER
                </span>
              ) : (
                <span className="font-mono text-[9.5px] tracking-wider text-subtle">
                  {NODE_TYPE_LABEL[data.type]}
                </span>
              )}
            </div>
          </div>

          <p
            className={cn(
              "mt-1 font-mono text-[10.5px] truncate",
              liveAction ? "text-amber-400" : "text-muted",
            )}
            title={liveAction || getSubtitle(data)}
          >
            {liveAction || getSubtitle(data)}
          </p>
        </div>
      </div>

      {data.type !== "output" && (
        <Handle type="source" position={Position.Right} className="!-right-[5px]" />
      )}
    </div>
  )
})
