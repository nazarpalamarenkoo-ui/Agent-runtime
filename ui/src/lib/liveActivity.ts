import type { RuntimeEvent } from "../types"

export interface LiveStreamItem {
  node_id: string
  step: number
  model: string
  text: string
  bytes: number
}

export interface ActivityFeedItem {
  id: string
  ts: string
  node_id: string
  kind: "llm" | "tool" | "error" | "approval" | "system"
  title: string
  detail: string
  fullDetail?: string
  payloadId?: string | null
  status: "running" | "ok" | "error" | "warn"
}

function summarizeArgs(args: unknown): string {
  if (!args || typeof args !== "object") return ""
  const obj = args as Record<string, unknown>
  const pathVal = obj.path || obj.file_path || obj.src_path || obj.dst_path
  if (typeof pathVal === "string" && pathVal.trim()) return pathVal.trim()
  const cmdVal = obj.command
  if (typeof cmdVal === "string" && cmdVal.trim()) {
    const extra = Array.isArray(obj.args) ? " " + obj.args.map(String).join(" ") : ""
    return `${cmdVal}${extra}`.slice(0, 90)
  }
  const urlVal = obj.url
  if (typeof urlVal === "string" && urlVal.trim()) return urlVal.slice(0, 80)
  const queryVal = obj.query || obj.pattern
  if (typeof queryVal === "string" && queryVal.trim()) return `"${queryVal.slice(0, 60)}"`
  try {
    return JSON.stringify(obj).slice(0, 90)
  } catch {
    return ""
  }
}

export function extractLiveStreams(events: RuntimeEvent[]): LiveStreamItem[] {
  const deltaEv = [...events].reverse().find((e) => e.type === "llm.delta")
  if (!deltaEv?.data) return []
  const raw = (deltaEv.data as { streams?: Array<Record<string, unknown>> }).streams
  if (!Array.isArray(raw)) return []
  return raw.map((s) => ({
    node_id: String(s.node_id || ""),
    step: Number(s.step || 1),
    model: String(s.model || ""),
    text: String(s.text_so_far || ""),
    bytes: Number(s.bytes_received || 0),
  }))
}

export function extractNodeLiveActions(events: RuntimeEvent[]): Map<string, string> {
  const map = new Map<string, string>()

  for (const ev of events) {
    const nid = ev.node_id
    if (!nid) continue
    const d = (ev.data || {}) as Record<string, unknown>

    if (ev.type === "llm.started") {
      const step = d.step ?? "?"
      const model = String(d.model || "").split("/").pop() || "LLM"
      map.set(nid, `step ${step} · thinking (${model})`)
    } else if (ev.type === "tool.intent") {
      const tool = String(d.tool || "tool")
      const op = String(d.operation || "")
      const argHint = summarizeArgs(d.arguments)
      map.set(nid, `${tool}.${op}${argHint ? `(${argHint})` : ""}`)
    } else if (ev.type === "tool.result") {
      const tool = String(d.tool || "tool")
      const op = String(d.operation || "")
      map.set(nid, `✓ ${tool}.${op}`)
    } else if (ev.type === "tool.failed") {
      const tool = String(d.tool || "tool")
      const op = String(d.operation || "")
      map.set(nid, `✗ ${tool}.${op}`)
    } else if (ev.type === "approval.requested") {
      const tool = String(d.tool || "")
      const op = String(d.operation || "")
      map.set(nid, `awaiting approval: ${tool}.${op}`)
    } else if (ev.type === "llm.failed") {
      map.set(nid, `error: ${ev.error_code || "llm_failed"}`)
    }
  }

  // Override with real-time llm.delta streams if present
  for (const st of extractLiveStreams(events)) {
    if (!st.node_id) continue
    if (st.text) {
      map.set(st.node_id, `step ${st.step} · ${st.text.slice(0, 64)}`)
    } else if (st.bytes > 0) {
      map.set(st.node_id, `step ${st.step} · streaming (${(st.bytes / 1024).toFixed(1)} KB)`)
    }
  }

  return map
}

export function buildActivityFeed(events: RuntimeEvent[]): ActivityFeedItem[] {
  const items: ActivityFeedItem[] = []

  for (const ev of events) {
    if (ev.type === "llm.delta") continue
    const ts = ev.ts ? ev.ts.slice(11, 19) : `#${ev.seq}`
    const nid = ev.node_id || "engine"
    const d = (ev.data || {}) as Record<string, unknown>

    switch (ev.type) {
      case "llm.started": {
        const step = d.step ?? "?"
        const model = String(d.model || "")
        items.push({
          id: `${ev.seq}`,
          ts,
          node_id: nid,
          kind: "llm",
          title: `Step ${step} · Calling ${model}`,
          detail: "",
          status: "running",
        })
        break
      }
      case "llm.completed": {
        const step = d.step ?? "?"
        const fullThought = typeof d.thought === "string" ? d.thought.trim() : ""
        const tcs = Number(d.tool_calls_count || 0)
        items.push({
          id: `${ev.seq}`,
          ts,
          node_id: nid,
          kind: "llm",
          title: `Step ${step} · Thought${tcs > 0 ? ` → ${tcs} tool call${tcs > 1 ? "s" : ""}` : ""}`,
          detail: fullThought.slice(0, 180),
          fullDetail: fullThought || undefined,
          payloadId: ev.payload_id,
          status: "ok",
        })
        break
      }
      case "llm.failed": {
        const errText = String(d.error || "")
        items.push({
          id: `${ev.seq}`,
          ts,
          node_id: nid,
          kind: "error",
          title: `LLM failed [${ev.error_code || "error"}]`,
          detail: errText.slice(0, 200),
          fullDetail: errText || undefined,
          payloadId: ev.payload_id,
          status: "error",
        })
        break
      }
      case "tool.intent": {
        const tool = String(d.tool || "tool")
        const op = String(d.operation || "")
        const hint = summarizeArgs(d.arguments)
        let argsPretty = ""
        try {
          if (d.arguments) argsPretty = JSON.stringify(d.arguments, null, 2)
        } catch {
          argsPretty = ""
        }
        items.push({
          id: `${ev.seq}`,
          ts,
          node_id: nid,
          kind: "tool",
          title: `${tool}.${op}`,
          detail: hint,
          fullDetail: argsPretty || undefined,
          payloadId: ev.payload_id,
          status: "running",
        })
        break
      }
      case "tool.result": {
        const tool = String(d.tool || "tool")
        const op = String(d.operation || "")
        const dur = d.duration_ms ? `${d.duration_ms}ms` : ""
        const sum = typeof d.summary === "string" ? d.summary : ""
        items.push({
          id: `${ev.seq}`,
          ts,
          node_id: nid,
          kind: "tool",
          title: `✓ ${tool}.${op}${dur ? ` (${dur})` : ""}`,
          detail: sum.slice(0, 180),
          fullDetail: sum || undefined,
          payloadId: ev.payload_id,
          status: "ok",
        })
        break
      }
      case "tool.failed":
      case "policy.denied": {
        const tool = String(d.tool || d.tool_name || "tool")
        const op = String(d.operation || "")
        const errObj = d.error as { message?: string; code?: string } | string | undefined
        const reason =
          typeof d.reason === "string"
            ? d.reason
            : typeof errObj === "string"
              ? errObj
              : typeof errObj?.message === "string"
                ? errObj.message
                : errObj
                  ? JSON.stringify(errObj)
                  : ""
        items.push({
          id: `${ev.seq}`,
          ts,
          node_id: nid,
          kind: "error",
          title: `✗ ${tool}${op ? `.${op}` : ""} [${ev.error_code || ev.type}]`,
          detail: reason.slice(0, 200),
          fullDetail: reason || undefined,
          payloadId: ev.payload_id,
          status: "error",
        })
        break
      }
      case "approval.requested": {
        items.push({
          id: `${ev.seq}`,
          ts,
          node_id: nid,
          kind: "approval",
          title: `Approval required: ${String(d.tool || "")}.${String(d.operation || "")}`,
          detail: summarizeArgs(d.arguments),
          status: "warn",
        })
        break
      }
      case "mcp.connected": {
        items.push({
          id: `${ev.seq}`,
          ts,
          node_id: nid,
          kind: "system",
          title: `MCP connected: ${String(d.slug || "server")}`,
          detail: "",
          status: "ok",
        })
        break
      }
      case "node.transition": {
        const to = String(d.to_status || "")
        if (to === "running" || to === "succeeded" || to === "failed") {
          items.push({
            id: `${ev.seq}`,
            ts,
            node_id: nid,
            kind: "system",
            title: `Node ${to}`,
            detail: String(d.trigger || ""),
            status: to === "failed" ? "error" : to === "succeeded" ? "ok" : "running",
          })
        }
        break
      }
      default:
        break
    }
  }

  return items.slice(-120)
}
