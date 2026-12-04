import React, { useCallback, useEffect, useMemo, useState } from "react"
import {
  FileCode,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  Square,
} from "lucide-react"
import type { NodeExecution, RunDetail, RuntimeEvent } from "../../types"

interface RunsViewProps {
  runDetail: RunDetail | null
  events: RuntimeEvent[]
  onOpenHitl: () => void
  onCancelRun: () => Promise<void>
  onOpenPayload: (payloadId: string) => Promise<void>
  onRetryFailedRun?: () => Promise<void>
}

interface WsFileItem {
  path: string
  size_bytes: number
  mtime: number
  has_backup: boolean
}

function StatusPill({ status }: { status: string }) {
  const dot =
    status === "succeeded"
      ? "bg-emerald-500"
      : status === "running"
        ? "bg-amber-400 animate-pulse"
        : status === "failed" || status === "waiting_for_approval"
          ? "bg-red-500"
          : status === "indeterminate"
            ? "bg-orange-400"
            : "bg-subtle"
  return (
    <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-md border border-line bg-canvas font-mono text-[11px] text-fg">
      <span className={`h-1.5 w-1.5 rounded-full ${dot}`} />
      {status}
    </span>
  )
}

export function RunsView({
  runDetail,
  events,
  onOpenHitl,
  onCancelRun,
  onOpenPayload,
  onRetryFailedRun,
}: RunsViewProps) {
  const [subTab, setSubTab] = useState<"nodes" | "files" | "events" | "thoughts">("nodes")
  const [selectedNodeKey, setSelectedNodeKey] = useState<string | null>(null)
  const [wsFiles, setWsFiles] = useState<WsFileItem[]>([])
  const [selectedFile, setSelectedFile] = useState<string | null>(null)
  const [fileView, setFileView] = useState<{
    file: string
    content: string
    backup: string | null
    has_backup: boolean
  } | null>(null)
  const [showDiff, setShowDiff] = useState(true)
  const [reverting, setReverting] = useState(false)

  const workspacePath = runDetail?.run?.workspace || ""

  const fetchWsFiles = useCallback(async () => {
    if (!workspacePath) return
    try {
      const r = await fetch("/__ui/workspace/files", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ workspace: workspacePath }),
      })
      if (r.ok) {
        const d = await r.json()
        const list: WsFileItem[] = d.files || []
        setWsFiles(list)
        if (!selectedFile && list.length > 0) setSelectedFile(list[0].path)
      }
    } catch {
      // ignore
    }
  }, [workspacePath, selectedFile])

  const fetchSingleFile = useCallback(
    async (relPath: string) => {
      if (!workspacePath || !relPath) return
      try {
        const r = await fetch("/__ui/workspace/files", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ workspace: workspacePath, file: relPath }),
        })
        if (r.ok) setFileView(await r.json())
      } catch {
        // ignore
      }
    },
    [workspacePath],
  )

  useEffect(() => {
    if (subTab === "files") void fetchWsFiles()
  }, [subTab, fetchWsFiles, events.length])

  useEffect(() => {
    if (subTab === "files" && selectedFile) void fetchSingleFile(selectedFile)
  }, [subTab, selectedFile, fetchSingleFile, events.length])

  const latestNodes = useMemo(() => {
    if (!runDetail) return []
    const map = new Map<string, NodeExecution>()
    for (const n of runDetail.nodes) {
      const prev = map.get(n.key.node_id)
      if (!prev || n.key.iteration >= prev.key.iteration) map.set(n.key.node_id, n)
    }
    const weight = (id: string, startedAt: string | null) => {
      if (id === "inp" || id === "input") return -1
      if (id === "out" || id === "output") return Number.MAX_SAFE_INTEGER
      return startedAt ? new Date(startedAt).getTime() : Number.MAX_SAFE_INTEGER - 1000
    }
    return Array.from(map.values()).sort(
      (a, b) => weight(a.key.node_id, a.started_at) - weight(b.key.node_id, b.started_at),
    )
  }, [runDetail])

  const selectedNode = useMemo(() => {
    if (!runDetail) return null
    if (selectedNodeKey) {
      const found = runDetail.nodes.find(
        (n) => `${n.key.node_id}:${n.key.iteration}` === selectedNodeKey,
      )
      if (found) return found
    }
    return latestNodes[latestNodes.length - 1] || null
  }, [runDetail, selectedNodeKey, latestNodes])

  const thoughtsList = useMemo(
    () =>
      events
        .filter((e) => e.type === "llm.completed" && e.data && typeof e.data.thought === "string")
        .map((e) => ({
          seq: e.seq,
          node_id: e.node_id,
          step: e.data?.step,
          model: e.data?.model,
          thought: String(e.data?.thought),
        })),
    [events],
  )

  const diffLines = useMemo(() => {
    if (!fileView) return []
    if (!fileView.backup) {
      return fileView.content.split("\n").map((ln) => ({ type: "add" as const, text: `+ ${ln}` }))
    }
    const oldLines = fileView.backup.split("\n")
    const newLines = fileView.content.split("\n")
    const oldSet = new Set(oldLines)
    const newSet = new Set(newLines)
    const result: Array<{ type: "add" | "del" | "same"; text: string }> = []
    let i = 0
    let j = 0
    while (i < oldLines.length || j < newLines.length) {
      if (i < oldLines.length && j < newLines.length && oldLines[i] === newLines[j]) {
        result.push({ type: "same", text: `  ${newLines[j]}` })
        i++
        j++
      } else if (i < oldLines.length && !newSet.has(oldLines[i])) {
        result.push({ type: "del", text: `- ${oldLines[i]}` })
        i++
      } else if (j < newLines.length && !oldSet.has(newLines[j])) {
        result.push({ type: "add", text: `+ ${newLines[j]}` })
        j++
      } else if (i < oldLines.length) {
        result.push({ type: "del", text: `- ${oldLines[i]}` })
        i++
      } else {
        result.push({ type: "add", text: `+ ${newLines[j]}` })
        j++
      }
    }
    return result.slice(0, 600)
  }, [fileView])

  async function handleRevertFile() {
    if (!workspacePath || !fileView?.file) return
    setReverting(true)
    try {
      const r = await fetch("/__ui/workspace/revert", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ workspace: workspacePath, file: fileView.file }),
      })
      if (r.ok) {
        await fetchSingleFile(fileView.file)
        await fetchWsFiles()
      }
    } finally {
      setReverting(false)
    }
  }

  if (!runDetail) {
    return (
      <div className="h-full flex items-center justify-center">
        <div className="rounded-lg border border-dashed border-line px-8 py-10 text-center">
          <p className="text-xs font-medium text-fg">No run selected</p>
          <p className="text-[11.5px] text-muted mt-1">
            Select a run from the history sidebar or start one from the canvas.
          </p>
        </div>
      </div>
    )
  }

  const pendingCount = runDetail.pending_approvals?.length || 0

  return (
    <div className="max-w-6xl mx-auto space-y-5">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-line">
        <div>
          <div className="flex items-center gap-2.5">
            <h2 className="text-base font-semibold text-fg">{runDetail.run.pipeline_id}</h2>
            <StatusPill status={runDetail.run.status} />
          </div>
          <p className="font-mono text-[11px] text-subtle mt-1">
            {runDetail.run.run_id}
            {workspacePath ? ` · ${workspacePath}` : ""}
          </p>
        </div>

        <div className="flex items-center gap-2">
          {pendingCount > 0 && (
            <button
              type="button"
              onClick={onOpenHitl}
              className="h-8 px-3 rounded-md border border-red-500/40 bg-red-500/10 text-xs font-medium text-red-400 flex items-center gap-1.5"
            >
              <ShieldAlert className="h-3.5 w-3.5" />
              {pendingCount} Pending Approval{pendingCount > 1 ? "s" : ""}
            </button>
          )}
          {runDetail.run.status === "running" && (
            <button
              type="button"
              onClick={() => void onCancelRun()}
              className="h-8 px-3 rounded-md border border-line bg-surface hover:bg-hover text-xs text-red-400 flex items-center gap-1.5"
            >
              <Square className="h-3 w-3 fill-current" />
              Cancel
            </button>
          )}
          {onRetryFailedRun &&
            (runDetail.run.status === "failed" || runDetail.run.status === "cancelled") && (
              <button
                type="button"
                onClick={() => void onRetryFailedRun()}
                className="h-8 px-3 rounded-md bg-accent hover:bg-accent-hover text-accent-fg text-xs font-medium flex items-center gap-1.5"
              >
                <RotateCcw className="h-3 w-3" />
                Retry Failed
              </button>
            )}
        </div>
      </div>

      {runDetail.error && (
        <div className="p-3 rounded-lg border border-red-500/30 bg-red-500/10 font-mono text-xs text-red-400">
          [{runDetail.error.code}] {runDetail.error.message}
        </div>
      )}

      {/* Sub-navigation */}
      <div className="flex items-center gap-1 border-b border-line pb-2">
        {(
          [
            ["nodes", `Nodes (${runDetail.nodes.length})`],
            ["files", `Workspace Files (${wsFiles.length})`],
            ["events", `Events (${events.length})`],
            ["thoughts", `Reasoning (${thoughtsList.length})`],
          ] as const
        ).map(([id, label]) => (
          <button
            key={id}
            type="button"
            onClick={() => setSubTab(id)}
            className={`h-7 px-3 rounded-md text-xs font-medium transition-colors ${
              subTab === id
                ? "bg-hover text-fg"
                : "text-muted hover:text-fg hover:bg-hover/50"
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {/* NODES */}
      {subTab === "nodes" && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          <div className="lg:col-span-4 rounded-lg border border-line bg-surface overflow-hidden divide-y divide-line self-start">
            {runDetail.nodes.map((n) => {
              const k = `${n.key.node_id}:${n.key.iteration}`
              const active =
                selectedNode && `${selectedNode.key.node_id}:${selectedNode.key.iteration}` === k
              return (
                <button
                  key={k}
                  type="button"
                  onClick={() => setSelectedNodeKey(k)}
                  className={`w-full text-left px-3.5 py-2.5 flex items-center justify-between gap-2 transition-colors ${
                    active ? "bg-hover" : "hover:bg-hover/50"
                  }`}
                >
                  <div className="min-w-0">
                    <div className="font-mono text-xs text-fg truncate">{n.key.node_id}</div>
                    <div className="font-mono text-[10px] text-subtle mt-0.5">
                      iter {n.key.iteration} · attempt {n.attempt}
                    </div>
                  </div>
                  <StatusPill status={n.status} />
                </button>
              )
            })}
          </div>

          <div className="lg:col-span-8 rounded-lg border border-line bg-surface p-4 space-y-3">
            {!selectedNode ? (
              <p className="text-xs text-subtle">Select a node to inspect output.</p>
            ) : (
              <>
                <div className="flex items-center justify-between pb-2.5 border-b border-line">
                  <span className="font-mono text-xs font-medium text-fg">
                    {selectedNode.key.node_id} (iter {selectedNode.key.iteration})
                  </span>
                  <StatusPill status={selectedNode.status} />
                </div>
                {selectedNode.error && (
                  <div className="p-3 rounded-md border border-red-500/30 bg-red-500/10 font-mono text-xs text-red-400 whitespace-pre-wrap">
                    [{selectedNode.error.code}] {selectedNode.error.message}
                  </div>
                )}
                <pre className="p-3.5 rounded-md border border-line bg-canvas font-mono text-xs text-fg overflow-x-auto max-h-[520px] whitespace-pre-wrap break-words">
                  {selectedNode.output !== undefined && selectedNode.output !== null
                    ? JSON.stringify(selectedNode.output, null, 2)
                    : "// No output yet"}
                </pre>
              </>
            )}
          </div>
        </div>
      )}

      {/* FILES */}
      {subTab === "files" && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          <div className="lg:col-span-4 rounded-lg border border-line bg-surface overflow-hidden">
            <div className="px-3 py-2 border-b border-line flex items-center justify-between">
              <span className="font-mono text-[10.5px] uppercase text-subtle">Files</span>
              <button
                type="button"
                onClick={() => void fetchWsFiles()}
                className="p-1 rounded hover:bg-hover text-muted"
              >
                <RefreshCw className="h-3 w-3" />
              </button>
            </div>
            <div className="max-h-[520px] overflow-y-auto divide-y divide-line">
              {wsFiles.map((f) => (
                <button
                  key={f.path}
                  type="button"
                  onClick={() => setSelectedFile(f.path)}
                  className={`w-full text-left px-3 py-2 font-mono text-[11.5px] flex items-center justify-between gap-2 ${
                    selectedFile === f.path
                      ? "bg-hover text-fg"
                      : "text-muted hover:bg-hover/50"
                  }`}
                >
                  <span className="truncate flex items-center gap-1.5">
                    <FileCode className="h-3.5 w-3.5 text-subtle shrink-0" />
                    {f.path}
                  </span>
                  {f.has_backup && (
                    <span className="text-[9.5px] px-1.5 py-0.5 rounded bg-accent-soft text-accent">
                      modified
                    </span>
                  )}
                </button>
              ))}
              {wsFiles.length === 0 && (
                <p className="p-4 text-xs text-subtle">No workspace files detected.</p>
              )}
            </div>
          </div>

          <div className="lg:col-span-8 rounded-lg border border-line bg-surface overflow-hidden flex flex-col">
            <div className="px-3.5 py-2 border-b border-line flex items-center justify-between gap-2">
              <span className="font-mono text-xs text-fg truncate">
                {fileView?.file || "Select a file"}
              </span>
              {fileView && (
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setShowDiff(!showDiff)}
                    className="h-6 px-2 rounded border border-line bg-canvas text-[11px] font-mono text-muted hover:text-fg"
                  >
                    {showDiff ? "Raw" : "Diff"}
                  </button>
                  {fileView.has_backup && (
                    <button
                      type="button"
                      disabled={reverting}
                      onClick={() => void handleRevertFile()}
                      className="h-6 px-2 rounded border border-line hover:bg-hover text-[11px] font-mono text-red-400"
                    >
                      Revert
                    </button>
                  )}
                </div>
              )}
            </div>
            <div className="p-3 bg-canvas font-mono text-[11.5px] overflow-auto max-h-[520px]">
              {!fileView ? (
                <p className="text-subtle">Select a file from the left panel.</p>
              ) : showDiff ? (
                diffLines.map((ln, idx) => (
                  <div
                    key={idx}
                    className={
                      ln.type === "add"
                        ? "text-emerald-400 bg-emerald-500/10 px-1.5"
                        : ln.type === "del"
                          ? "text-red-400 bg-red-500/10 px-1.5"
                          : "text-muted px-1.5"
                    }
                  >
                    {ln.text}
                  </div>
                ))
              ) : (
                <pre className="text-fg whitespace-pre-wrap">{fileView.content}</pre>
              )}
            </div>
          </div>
        </div>
      )}

      {/* EVENTS */}
      {subTab === "events" && (
        <div className="rounded-lg border border-line bg-surface overflow-hidden">
          <div className="max-h-[560px] overflow-y-auto divide-y divide-line font-mono text-[11px]">
            {events.map((ev) => (
              <div
                key={`${ev.seq}-${ev.type}`}
                className="px-3.5 py-2 flex items-center justify-between gap-3 hover:bg-hover/40"
              >
                <div className="flex items-center gap-3 min-w-0">
                  <span className="text-subtle w-10 shrink-0">#{ev.seq}</span>
                  <span className="text-accent w-36 shrink-0 truncate">{ev.type}</span>
                  <span className="text-muted w-32 shrink-0 truncate">{ev.node_id || "—"}</span>
                  <span className="text-fg truncate">
                    {ev.error_code
                      ? `[${ev.error_code}]`
                      : ev.data
                        ? JSON.stringify(ev.data).slice(0, 140)
                        : ""}
                  </span>
                </div>
                {ev.payload_id && (
                  <button
                    type="button"
                    onClick={() => void onOpenPayload(ev.payload_id!)}
                    className="px-2 py-0.5 rounded border border-line bg-canvas text-[10px] text-muted hover:text-fg shrink-0"
                  >
                    Payload
                  </button>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* THOUGHTS */}
      {subTab === "thoughts" && (
        <div className="space-y-3">
          {thoughtsList.length === 0 ? (
            <p className="text-xs text-subtle">No LLM reasoning traces captured yet.</p>
          ) : (
            thoughtsList.map((t) => (
              <div key={t.seq} className="rounded-lg border border-line bg-surface p-4 space-y-2">
                <div className="flex items-center justify-between font-mono text-[11px] text-muted">
                  <span>
                    {t.node_id} · step {String(t.step ?? "?")}
                  </span>
                  <span>{String(t.model ?? "")}</span>
                </div>
                <pre className="text-xs text-fg whitespace-pre-wrap font-mono bg-canvas p-3 rounded border border-line">
                  {t.thought}
                </pre>
              </div>
            ))
          )}
        </div>
      )}
    </div>
  )
}
