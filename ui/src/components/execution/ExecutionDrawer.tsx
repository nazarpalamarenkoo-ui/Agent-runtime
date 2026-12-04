import React, { useEffect, useMemo, useRef, useState } from "react"
import {
  Activity,
  Check,
  ChevronDown,
  ChevronRight,
  ChevronUp,
  Loader2,
  RotateCcw,
  Square,
  Wrench,
  X,
} from "lucide-react"
import type {
  McpRecipeInfo,
  PendingApproval,
  RunDetail,
  RuntimeEvent,
  SecretRefItem,
} from "../../types"
import { useWorkbenchStore, type DrawerTab } from "../../store/useWorkbenchStore"
import { compilePipelineSpec } from "../../lib/specCompiler"
import { buildActivityFeed, extractLiveStreams } from "../../lib/liveActivity"
import { CodeEditorField } from "../inspector/CodeEditorField"

interface ExecutionDrawerProps {
  runDetail: RunDetail | null
  events: RuntimeEvent[]
  mcpRecipes: Record<string, McpRecipeInfo>
  secrets: SecretRefItem[]
  onCancelRun: () => Promise<void>
  onRetryRun: () => Promise<void>
  onQuickApprove: (req: PendingApproval) => Promise<void>
  onQuickReject: (req: PendingApproval) => Promise<void>
  onOpenFullHitl: () => void
}

function StatusDot({ status }: { status?: string }) {
  const cls =
    status === "succeeded"
      ? "bg-emerald-500"
      : status === "running"
        ? "bg-amber-400 animate-pulse"
        : status === "failed" || status === "waiting_for_approval"
          ? "bg-red-500"
          : "bg-subtle"
  return <span className={`inline-block h-2 w-2 rounded-full ${cls}`} />
}

export function ExecutionDrawer({
  runDetail,
  events,
  mcpRecipes,
  secrets,
  onCancelRun,
  onRetryRun,
  onQuickApprove,
  onQuickReject,
  onOpenFullHitl,
}: ExecutionDrawerProps) {
  const {
    drawerOpen,
    setDrawerOpen,
    drawerTab,
    setDrawerTab,
    nodes,
    edges,
    pipelineId,
  } = useWorkbenchStore()

  const [selectedExecNode, setSelectedExecNode] = useState<string | null>(null)
  const [expandedItems, setExpandedItems] = useState<Record<string, boolean>>({})
  const [payloadCache, setPayloadCache] = useState<Record<string, string>>({})
  const [loadingPayload, setLoadingPayload] = useState<Record<string, boolean>>({})
  const liveEndRef = useRef<HTMLDivElement>(null)

  async function toggleActivityItem(itemId: string, payloadId?: string | null) {
    const nextOpen = !expandedItems[itemId]
    setExpandedItems((prev) => ({ ...prev, [itemId]: nextOpen }))
    if (nextOpen && payloadId && !payloadCache[payloadId] && !loadingPayload[payloadId]) {
      setLoadingPayload((prev) => ({ ...prev, [payloadId]: true }))
      try {
        const r = await fetch(`/v1/payloads/${payloadId}`)
        if (r.ok) {
          const d = await r.json()
          const formatted =
            typeof d === "string"
              ? d
              : JSON.stringify(d?.content ?? d, null, 2)
          setPayloadCache((prev) => ({ ...prev, [payloadId]: formatted }))
        }
      } catch {
        // ignore
      } finally {
        setLoadingPayload((prev) => ({ ...prev, [payloadId]: false }))
      }
    }
  }

  const activityFeed = useMemo(() => buildActivityFeed(events), [events])
  const liveStreams = useMemo(() => extractLiveStreams(events), [events])

  useEffect(() => {
    if (drawerOpen && drawerTab === "live") {
      liveEndRef.current?.scrollIntoView({ behavior: "smooth" })
    }
  }, [activityFeed.length, liveStreams.length, drawerOpen, drawerTab])

  const compiledJson = useMemo(() => {
    if (drawerTab !== "spec") return ""
    const { spec } = compilePipelineSpec({ pipelineId, nodes, edges, mcpRecipes, secrets })
    return JSON.stringify(spec, null, 2)
  }, [drawerTab, pipelineId, nodes, edges, mcpRecipes, secrets])

  const pendingApprovals = runDetail?.pending_approvals || []
  const runNodes = runDetail?.nodes || []
  const activeNodeExec =
    runNodes.find((n) => `${n.key.node_id}#${n.key.iteration}` === selectedExecNode) ||
    runNodes[runNodes.length - 1] ||
    null

  const tabs: Array<{ id: DrawerTab; label: string; badge?: number }> = [
    { id: "live", label: "Live Activity" },
    { id: "output", label: "Output" },
    { id: "events", label: "Raw Events", badge: events.length || undefined },
    { id: "hitl", label: "Approvals", badge: pendingApprovals.length || undefined },
    { id: "spec", label: "Spec JSON" },
  ]

  return (
    <div className="h-full flex flex-col bg-surface border-t border-line">
      {/* Compact Drawer Header */}
      <div className="h-9 px-3 border-b border-line flex items-center justify-between shrink-0 select-none">
        <div className="flex items-center gap-1">
          {tabs.map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => setDrawerTab(t.id)}
              className={`h-6 px-2.5 rounded text-[11.5px] font-medium flex items-center gap-1.5 transition-colors ${
                drawerOpen && drawerTab === t.id
                  ? "bg-hover text-fg"
                  : "text-muted hover:text-fg"
              }`}
            >
              {t.label}
              {t.badge !== undefined && t.badge > 0 && (
                <span
                  className={`font-mono text-[10px] px-1 rounded ${
                    t.id === "hitl"
                      ? "bg-red-500/15 text-red-400"
                      : "bg-canvas text-subtle"
                  }`}
                >
                  {t.badge}
                </span>
              )}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-2">
          {runDetail?.run && (
            <div className="flex items-center gap-2 font-mono text-[11px] text-muted">
              <StatusDot status={runDetail.run.status} />
              <span>{runDetail.run.status}</span>
              <span className="text-subtle">·</span>
              <span className="text-subtle truncate max-w-[140px]">
                {runDetail.run.run_id}
              </span>

              {runDetail.run.status === "running" && (
                <button
                  type="button"
                  onClick={() => void onCancelRun()}
                  title="Cancel run"
                  className="h-6 px-2 rounded border border-line hover:bg-hover text-red-400 flex items-center gap-1"
                >
                  <Square className="h-2.5 w-2.5 fill-current" />
                  Stop
                </button>
              )}
              {(runDetail.run.status === "failed" || runDetail.run.status === "cancelled") && (
                <button
                  type="button"
                  onClick={() => void onRetryRun()}
                  title="Retry failed run"
                  className="h-6 px-2 rounded border border-line hover:bg-hover text-fg flex items-center gap-1"
                >
                  <RotateCcw className="h-2.5 w-2.5" />
                  Retry
                </button>
              )}
            </div>
          )}

          <button
            type="button"
            onClick={() => setDrawerOpen(!drawerOpen)}
            className="p-1 rounded hover:bg-hover text-muted hover:text-fg"
            title={drawerOpen ? "Collapse drawer" : "Expand drawer"}
          >
            {drawerOpen ? (
              <ChevronDown className="h-3.5 w-3.5" />
            ) : (
              <ChevronUp className="h-3.5 w-3.5" />
            )}
          </button>
        </div>
      </div>

      {/* Drawer Content */}
      {drawerOpen && (
        <div className="flex-1 min-h-0 overflow-hidden">
          {drawerTab === "live" && (
            <div className="h-full flex flex-col bg-canvas">
              {/* Active streaming banner */}
              {(runDetail?.run.status === "running" || liveStreams.length > 0) && (
                <div className="px-3.5 py-2 border-b border-line bg-surface space-y-1.5 text-xs shrink-0">
                  <div className="flex flex-wrap items-center gap-2.5">
                    <Loader2 className="h-3.5 w-3.5 animate-spin text-accent shrink-0" />
                    {liveStreams.length > 0 ? (
                      liveStreams.map((st, i) => (
                        <div key={i} className="flex items-center gap-2 font-mono text-[11px] min-w-0">
                          <span className="text-fg font-medium">{st.node_id}</span>
                          <span className="text-subtle">step {st.step}</span>
                          <span className="text-accent">{st.model.split("/").pop()}</span>
                          {st.bytes > 0 && (
                            <span className="text-emerald-400">
                              streaming · {(st.bytes / 1024).toFixed(1)} KB
                            </span>
                          )}
                        </div>
                      ))
                    ) : (
                      <span className="font-mono text-[11px] text-muted">
                        Running {runNodes.find((n) => n.status === "running")?.key.node_id || "pipeline"}...
                      </span>
                    )}
                  </div>
                  {liveStreams.some((s) => s.text) && (
                    <pre className="p-2 rounded border border-line bg-canvas font-mono text-[11px] text-amber-300/90 max-h-24 overflow-y-auto whitespace-pre-wrap break-words">
                      {liveStreams.map((s) => s.text).filter(Boolean).join("\n").slice(-800)}
                    </pre>
                  )}
                </div>
              )}

              {/* Chronological human-readable timeline */}
              <div className="flex-1 overflow-y-auto p-3 space-y-1.5 font-mono text-[11.5px]">
                {activityFeed.length === 0 ? (
                  <div className="h-full flex items-center justify-center text-xs text-subtle font-sans">
                    Press Run to watch live agent steps, thoughts, and tool calls in real time.
                  </div>
                ) : (
                  activityFeed.map((item) => {
                    const isOpen = Boolean(expandedItems[item.id])
                    const expandable = Boolean(item.fullDetail || item.payloadId)
                    const payloadText = item.payloadId ? payloadCache[item.payloadId] : undefined
                    const isLoadingPay = item.payloadId ? Boolean(loadingPayload[item.payloadId]) : false

                    return (
                      <div
                        key={item.id}
                        className="rounded-md border border-line/60 bg-surface/60 overflow-hidden"
                      >
                        <button
                          type="button"
                          onClick={() => expandable && void toggleActivityItem(item.id, item.payloadId)}
                          className={`w-full text-left flex items-start gap-2 px-2.5 py-1.5 transition-colors ${
                            expandable ? "hover:bg-hover/60 cursor-pointer" : "cursor-default"
                          }`}
                        >
                          <span className="pt-0.5 text-subtle shrink-0 w-3.5">
                            {expandable ? (
                              isOpen ? (
                                <ChevronDown className="h-3 w-3" />
                              ) : (
                                <ChevronRight className="h-3 w-3" />
                              )
                            ) : null}
                          </span>
                          <span className="text-subtle text-[10.5px] shrink-0 pt-0.5">{item.ts}</span>
                          <span className="px-1.5 py-0.5 rounded bg-canvas border border-line text-[10px] text-muted shrink-0 max-w-[130px] truncate">
                            {item.node_id}
                          </span>
                          <div className="min-w-0 flex-1">
                            <div className="flex items-center gap-1.5">
                              {item.kind === "tool" && <Wrench className="h-3 w-3 text-accent shrink-0" />}
                              {item.kind === "llm" && <Activity className="h-3 w-3 text-muted shrink-0" />}
                              <span
                                className={
                                  item.status === "error"
                                    ? "text-red-400 font-medium"
                                    : item.status === "warn"
                                      ? "text-amber-400 font-medium"
                                      : item.status === "ok"
                                        ? "text-fg"
                                        : "text-accent"
                                }
                              >
                                {item.title}
                              </span>
                            </div>
                            {!isOpen && item.detail && (
                              <p className="text-[11px] text-muted mt-0.5 truncate">
                                {item.detail}
                              </p>
                            )}
                          </div>
                        </button>

                        {isOpen && (
                          <div className="border-t border-line bg-canvas px-3 py-2.5 space-y-2 text-[11px]">
                            {item.fullDetail && (
                              <pre className="text-fg whitespace-pre-wrap break-words max-h-60 overflow-y-auto leading-relaxed">
                                {item.fullDetail}
                              </pre>
                            )}
                            {item.payloadId && (
                              <div className="space-y-1">
                                <div className="text-[10px] text-subtle uppercase tracking-wider">
                                  Payload · {item.payloadId}
                                </div>
                                {isLoadingPay ? (
                                  <div className="flex items-center gap-1.5 text-muted">
                                    <Loader2 className="h-3 w-3 animate-spin" /> Loading payload...
                                  </div>
                                ) : payloadText ? (
                                  <pre className="p-2 rounded border border-line bg-surface text-fg whitespace-pre-wrap break-words max-h-64 overflow-y-auto leading-relaxed">
                                    {payloadText.slice(0, 8000)}
                                  </pre>
                                ) : null}
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                    )
                  })
                )}
                <div ref={liveEndRef} />
              </div>
            </div>
          )}

          {drawerTab === "output" && (
            <div className="h-full flex">
              <div className="w-56 border-r border-line overflow-y-auto divide-y divide-line">
                {runNodes.length === 0 ? (
                  <div className="p-4 text-xs text-subtle">
                    No node executions yet. Press Run to start.
                  </div>
                ) : (
                  runNodes.map((n) => {
                    const key = `${n.key.node_id}#${n.key.iteration}`
                    const active =
                      activeNodeExec &&
                      `${activeNodeExec.key.node_id}#${activeNodeExec.key.iteration}` === key
                    return (
                      <button
                        key={key}
                        type="button"
                        onClick={() => setSelectedExecNode(key)}
                        className={`w-full text-left px-3 py-2 flex items-center justify-between gap-2 text-xs transition-colors ${
                          active ? "bg-hover text-fg" : "text-muted hover:bg-hover/60"
                        }`}
                      >
                        <span className="font-mono truncate">{n.key.node_id}</span>
                        <div className="flex items-center gap-1.5 shrink-0">
                          <span className="font-mono text-[10px] text-subtle">
                            #{n.key.iteration}
                          </span>
                          <StatusDot status={n.status} />
                        </div>
                      </button>
                    )
                  })
                )}
              </div>

              <div className="flex-1 overflow-y-auto p-3 font-mono text-xs bg-canvas">
                {!activeNodeExec ? (
                  <p className="text-subtle">Select a node execution to inspect its output.</p>
                ) : (
                  <div className="space-y-2.5">
                    <div className="flex items-center justify-between text-[11px] text-muted pb-1.5 border-b border-line">
                      <span>
                        {activeNodeExec.key.node_id} (iter {activeNodeExec.key.iteration}, attempt{" "}
                        {activeNodeExec.attempt})
                      </span>
                      <span>{activeNodeExec.status}</span>
                    </div>
                    {activeNodeExec.error && (
                      <div className="p-2.5 rounded-md border border-red-500/30 bg-red-500/10 text-red-400 whitespace-pre-wrap">
                        [{activeNodeExec.error.code}] {activeNodeExec.error.message}
                      </div>
                    )}
                    <pre className="text-[11.5px] text-fg whitespace-pre-wrap break-words leading-relaxed">
                      {activeNodeExec.output !== undefined && activeNodeExec.output !== null
                        ? JSON.stringify(activeNodeExec.output, null, 2)
                        : "// No output yet"}
                    </pre>
                  </div>
                )}
              </div>
            </div>
          )}

          {drawerTab === "events" && (
            <div className="h-full overflow-y-auto p-3 font-mono text-[11px] bg-canvas space-y-1">
              {events.length === 0 ? (
                <p className="text-subtle">No events streamed yet.</p>
              ) : (
                events.slice(-150).map((ev) => (
                  <div
                    key={`${ev.seq}-${ev.type}`}
                    className="flex items-start gap-2.5 py-0.5 border-b border-line/40"
                  >
                    <span className="text-subtle shrink-0 w-16">
                      {ev.ts ? ev.ts.slice(11, 19) : `#${ev.seq}`}
                    </span>
                    <span className="text-accent shrink-0 w-36 truncate">{ev.type}</span>
                    <span className="text-muted shrink-0 w-32 truncate">
                      {ev.node_id || "—"}
                    </span>
                    <span className="text-fg truncate">
                      {ev.error_code
                        ? `[${ev.error_code}]`
                        : ev.data
                          ? JSON.stringify(ev.data).slice(0, 180)
                          : ""}
                    </span>
                  </div>
                ))
              )}
            </div>
          )}

          {drawerTab === "hitl" && (
            <div className="h-full overflow-y-auto p-3 bg-canvas space-y-2">
              {pendingApprovals.length === 0 ? (
                <p className="text-xs text-subtle">No pending human approvals.</p>
              ) : (
                pendingApprovals.map((req, idx) => (
                  <div
                    key={`${req.node_id}-${req.call_id || idx}`}
                    className="p-3 rounded-lg border border-line bg-surface flex items-center justify-between gap-4"
                  >
                    <div className="min-w-0">
                      <div className="flex items-center gap-2 text-xs font-medium text-fg">
                        <span className="font-mono">{req.node_id}</span>
                        {req.tool && (
                          <span className="font-mono text-[10.5px] px-1.5 py-0.5 rounded bg-hover text-muted">
                            {req.tool}.{req.operation}
                          </span>
                        )}
                      </div>
                      <p className="text-[11.5px] text-muted mt-0.5 truncate">
                        {req.reason || JSON.stringify(req.arguments || {})}
                      </p>
                    </div>
                    <div className="flex items-center gap-1.5 shrink-0">
                      <button
                        type="button"
                        onClick={onOpenFullHitl}
                        className="h-7 px-2.5 rounded-md border border-line hover:bg-hover text-xs text-muted"
                      >
                        Steer…
                      </button>
                      <button
                        type="button"
                        onClick={() => void onQuickReject(req)}
                        className="h-7 px-2.5 rounded-md border border-line hover:bg-red-500/10 text-xs text-red-400 flex items-center gap-1"
                      >
                        <X className="h-3 w-3" /> Reject
                      </button>
                      <button
                        type="button"
                        onClick={() => void onQuickApprove(req)}
                        className="h-7 px-2.5 rounded-md bg-accent hover:bg-accent-hover text-accent-fg text-xs font-medium flex items-center gap-1"
                      >
                        <Check className="h-3 w-3" /> Approve
                      </button>
                    </div>
                  </div>
                ))
              )}
            </div>
          )}

          {drawerTab === "spec" && (
            <div className="h-full overflow-y-auto p-2 bg-canvas">
              <CodeEditorField
                value={compiledJson}
                onChange={() => {}}
                language="json"
                height="100%"
                readOnly
              />
            </div>
          )}
        </div>
      )}
    </div>
  )
}
