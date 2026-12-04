import React, { useCallback, useEffect, useState } from "react"
import { Plus, X } from "lucide-react"
import { Group, Panel, Separator } from "react-resizable-panels"
import { HitlView } from "./components/hitl/HitlView"
import { ChatView } from "./components/chat/ChatView"
import { McpSecretsView } from "./components/mcp/McpSecretsView"
import { MemorySkillsView } from "./components/memory/MemorySkillsView"
import { RunsView } from "./components/runs/RunsView"
import { SelfUpgradeView } from "./components/upgrade/SelfUpgradeView"
import { WorkflowCanvas } from "./components/canvas/WorkflowCanvas"
import { NodeInspector } from "./components/inspector/NodeInspector"
import { ExecutionDrawer } from "./components/execution/ExecutionDrawer"
import { LeftRail } from "./components/layout/LeftRail"
import { TopHeader } from "./components/layout/TopHeader"
import {
  useWorkbenchStore,
  type ProjectItem,
  type WorkflowItem,
} from "./store/useWorkbenchStore"
import {
  type EpisodeItem,
  type McpRecipeInfo,
  type PendingApproval,
  type RunDetail,
  type RunRecord,
  type RuntimeEvent,
  type SecretRefItem,
  type SkillItem,
  type UiInfo,
} from "./types"

function RunStatusDot({ status }: { status: string }) {
  const cls =
    status === "succeeded"
      ? "bg-emerald-500"
      : status === "running"
        ? "bg-amber-400 animate-pulse"
        : status === "failed" || status === "waiting_for_approval"
          ? "bg-red-500"
          : "bg-subtle"
  return <span className={`inline-block h-2 w-2 rounded-full shrink-0 ${cls}`} />
}

export default function App() {
  const {
    activeView,
    setActiveView,
    selectedNodeId,
    selectedEdgeId,
    drawerOpen,
    modelPresets,
    activeProjectId,
    setProjects,
    setActiveProjectId,
    setWorkflows,
    selectWorkflow,
  } = useWorkbenchStore()

  const [uiInfo, setUiInfo] = useState<UiInfo | null>(null)
  const [workspace, setWorkspace] = useState<string>(() => localStorage.getItem("ar.workspace") || "")
  const [runs, setRuns] = useState<RunRecord[]>([])
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null)
  const [runDetail, setRunDetail] = useState<RunDetail | null>(null)
  const [events, setEvents] = useState<RuntimeEvent[]>([])
  const [mcpRecipes, setMcpRecipes] = useState<Record<string, McpRecipeInfo>>({})
  const [secrets, setSecrets] = useState<SecretRefItem[]>([])
  const [skills, setSkills] = useState<SkillItem[]>([])
  const [episodes, setEpisodes] = useState<EpisodeItem[]>([])

  const [busy, setBusy] = useState(false)
  const [bannerError, setBannerError] = useState<string | null>(null)
  const [payloadModal, setPayloadModal] = useState<{ id: string; content: unknown } | null>(null)
  const [authModalOpen, setAuthModalOpen] = useState(false)
  const [deviceTokenInput, setDeviceTokenInput] = useState("")
  const [hitlDrafts, setHitlDrafts] = useState<
    Record<string, { feedback: string; modifiedArgs: string }>
  >({})

  const [wsModalOpen, setWsModalOpen] = useState(false)
  const [browserDir, setBrowserDir] = useState<{
    current: string
    parent: string | null
    dirs: Array<{ name: string; path: string }>
  } | null>(null)
  const [newFolderName, setNewFolderName] = useState("")

  const updateWorkspace = (nextWs: string) => {
    setWorkspace(nextWs)
    try {
      localStorage.setItem("ar.workspace", nextWs)
    } catch {
      // ignore
    }
  }

  const loadDirEntries = useCallback(async (targetPath?: string, createFolder?: string) => {
    const r = await fetch("/__ui/fs/dirs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: targetPath || "", create_folder: createFolder || "" }),
    })
    if (r.ok) setBrowserDir(await r.json())
  }, [])

  const fetchUiInfo = useCallback(async () => {
    try {
      const r = await fetch("/__ui/info")
      if (r.ok) {
        const d = await r.json()
        setUiInfo(d)
        if (!localStorage.getItem("ar.workspace") && d.default_workspace) {
          updateWorkspace(d.default_workspace)
        }
      }
    } catch {
      // ignore
    }
  }, [])

  const fetchRuns = useCallback(async () => {
    try {
      const r = await fetch("/v1/runs?limit=40")
      if (!r.ok) return
      const d = await r.json()
      const list: RunRecord[] = d.runs || []
      setRuns(list)
      if (!selectedRunId && list.length > 0) setSelectedRunId(list[0].run_id)
    } catch {
      // ignore
    }
  }, [selectedRunId])

  const fetchRunDetail = useCallback(async (runId: string) => {
    try {
      const r = await fetch(`/v1/runs/${runId}`)
      if (r.ok) setRunDetail(await r.json())
    } catch {
      // ignore
    }
  }, [])

  const fetchMcpAndSecrets = useCallback(async () => {
    try {
      const [mRes, sRes] = await Promise.all([
        fetch("/__ui/mcp/list"),
        fetch("/__ui/secrets/list"),
      ])
      if (mRes.ok) setMcpRecipes(await mRes.json())
      if (sRes.ok) {
        const sd = await sRes.json()
        setSecrets(sd.secrets || [])
      }
    } catch {
      // ignore
    }
  }, [])

  const loadProjectWorkflows = useCallback(
    async (projectId: string) => {
      try {
        const r = await fetch(`/v1/projects/${projectId}/workflows`)
        if (!r.ok) return
        const d = await r.json()
        const list: WorkflowItem[] = d.workflows || []
        if (list.length === 0) {
          const cur = useWorkbenchStore.getState()
          const cr = await fetch(`/v1/projects/${projectId}/workflows`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ name: "Main Pipeline", nodes: cur.nodes, edges: cur.edges }),
          })
          if (cr.ok) {
            const cd = await cr.json()
            setWorkflows([cd.workflow])
            selectWorkflow(cd.workflow)
          }
          return
        }
        setWorkflows(list)
        selectWorkflow(list[0])
      } catch {
        // ignore
      }
    },
    [setWorkflows, selectWorkflow],
  )

  const projectsLoadedRef = React.useRef(false)

  const fetchProjects = useCallback(
    async (forceSelectFirst = false) => {
      try {
        const r = await fetch("/v1/projects")
        if (!r.ok) return
        const d = await r.json()
        let list: ProjectItem[] = d.projects || []
        const curWs = localStorage.getItem("ar.workspace") || ""
        if (list.length === 0 && curWs.trim()) {
          const cur = useWorkbenchStore.getState()
          const folderName = curWs.trim().split(/[/\\]/).filter(Boolean).pop() || "Default Project"
          const cr = await fetch("/v1/projects", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              name: folderName,
              workspace_path: curWs.trim(),
              initial_nodes: cur.nodes,
              initial_edges: cur.edges,
            }),
          })
          if (cr.ok) {
            const cd = await cr.json()
            list = [cd.project]
          }
        }
        setProjects(list)
        const curActiveId = useWorkbenchStore.getState().activeProjectId
        if (list.length > 0 && (forceSelectFirst || !curActiveId)) {
          const first = list[0]
          setActiveProjectId(first.project_id)
          if (first.workspace_path) updateWorkspace(first.workspace_path)
          await loadProjectWorkflows(first.project_id)
        }
      } catch {
        // ignore
      }
    },
    [setProjects, setActiveProjectId, loadProjectWorkflows],
  )

  useEffect(() => {
    if (uiInfo?.daemon_connected && !projectsLoadedRef.current) {
      projectsLoadedRef.current = true
      void fetchProjects(true)
    }
  }, [uiInfo?.daemon_connected, fetchProjects])

  const fetchMemory = useCallback(async () => {
    try {
      const q = workspace.trim() ? `?workspace=${encodeURIComponent(workspace.trim())}` : ""
      const [epRes, skRes] = await Promise.all([
        fetch(`/v1/memory/episodes${q}`),
        fetch(`/v1/memory/skills${q}`),
      ])
      if (epRes.ok) setEpisodes((await epRes.json()).episodes || [])
      if (skRes.ok) setSkills((await skRes.json()).skills || [])
    } catch {
      // ignore
    }
  }, [workspace])

  useEffect(() => {
    void fetchUiInfo()
    void fetchRuns()
    void fetchMcpAndSecrets()
    void fetchMemory()
    const timer = setInterval(() => {
      void fetchUiInfo()
      void fetchRuns()
      if (selectedRunId) void fetchRunDetail(selectedRunId)
    }, 1500)
    return () => clearInterval(timer)
  }, [fetchUiInfo, fetchRuns, fetchMcpAndSecrets, fetchMemory, fetchRunDetail, selectedRunId])

  useEffect(() => {
    if (activeView === "canvas" || activeView === "mcp" || activeView === "hitl") {
      void fetchMcpAndSecrets()
    }
    if (activeView === "canvas" || activeView === "memory") {
      void fetchMemory()
    }
  }, [activeView, uiInfo?.daemon_connected, fetchMcpAndSecrets, fetchMemory])

  useEffect(() => {
    if (!selectedRunId) return
    void fetchRunDetail(selectedRunId)
    let cancelled = false
    let maxSeq = 0

    const mergeEvent = (parsed: RuntimeEvent) => {
      if (parsed.seq > maxSeq) maxSeq = parsed.seq
      setEvents((prev) => (prev.some((x) => x.seq === parsed.seq) ? prev : [...prev, parsed]))
    }

    const pollEvents = async () => {
      try {
        const r = await fetch(`/v1/runs/${selectedRunId}/events?after=${maxSeq}&limit=200`)
        if (!r.ok || cancelled) return
        const d = await r.json()
        const list: RuntimeEvent[] = d.events || []
        if (list.length > 0 && !cancelled) {
          for (const ev of list) {
            if (ev.seq > maxSeq) maxSeq = ev.seq
          }
          setEvents((prev) => {
            const seen = new Set(prev.map((x) => x.seq))
            const added = list.filter((x) => !seen.has(x.seq))
            return added.length > 0 ? [...prev, ...added] : prev
          })
        }
      } catch {
        // ignore
      }
    }

    setEvents([])
    void pollEvents()
    const evTimer = setInterval(() => void pollEvents(), 1500)

    const es = new EventSource(`/v1/runs/${selectedRunId}/stream`)
    const onNamedEvent = (ev: MessageEvent) => {
      try {
        const parsed: RuntimeEvent = JSON.parse(ev.data)
        mergeEvent(parsed)
        void fetchRunDetail(selectedRunId)
      } catch {
        // ignore
      }
    }
    es.onmessage = onNamedEvent
    const namedTypes = [
      "run.created",
      "run.transition",
      "node.created",
      "node.transition",
      "llm.started",
      "llm.completed",
      "llm.failed",
      "tool.intent",
      "tool.result",
      "tool.failed",
      "policy.denied",
      "approval.requested",
      "approval.approved",
      "approval.rejected",
      "mcp.connected",
      "mcp.failed",
    ]
    for (const t of namedTypes) {
      es.addEventListener(t, onNamedEvent)
    }
    es.addEventListener("llm.delta", (ev: MessageEvent) => {
      try {
        const parsed: RuntimeEvent = JSON.parse(ev.data)
        setEvents((prev) => [...prev.filter((x) => x.type !== "llm.delta"), parsed])
      } catch {
        // ignore
      }
    })
    return () => {
      cancelled = true
      clearInterval(evTimer)
      es.close()
    }
  }, [selectedRunId, fetchRunDetail])

  async function handleStartRun(
    spec: Record<string, unknown>,
    schemas: Record<string, unknown>,
    runInput: Record<string, unknown>,
  ) {
    setBusy(true)
    setBannerError(null)
    try {
      const body: Record<string, unknown> = { spec, schemas, input: runInput }
      if (workspace.trim()) body.workspace = workspace.trim()
      const r = await fetch("/v1/runs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      })
      const d = await r.json()
      if (!r.ok) {
        setBannerError(d?.error?.message || "Failed to start run")
        return
      }
      await fetchRuns()
      setSelectedRunId(d.run_id)
    } catch (e) {
      setBannerError(String(e))
    } finally {
      setBusy(false)
    }
  }

  async function handleCancelRun() {
    if (!selectedRunId) return
    await fetch(`/v1/runs/${selectedRunId}/cancel`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    })
    await fetchRunDetail(selectedRunId)
    await fetchRuns()
  }

  async function handleRetryRun() {
    if (!selectedRunId) return
    await fetch(`/v1/runs/${selectedRunId}/retry`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    })
    await fetchRunDetail(selectedRunId)
    await fetchRuns()
  }

  async function handleApprove(
    req: PendingApproval,
    feedback = "",
    modArgs = "",
    useMod = false,
  ) {
    if (!selectedRunId) return
    setBusy(true)
    try {
      const body: Record<string, unknown> = {
        node_id: req.node_id,
        iteration: req.iteration,
      }
      if (feedback.trim()) body.feedback = feedback.trim()
      if (useMod && modArgs.trim()) {
        body.modified_args = JSON.parse(modArgs)
      }
      await fetch(`/v1/runs/${selectedRunId}/approve`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      })
      await fetchRunDetail(selectedRunId)
    } finally {
      setBusy(false)
    }
  }

  async function handleReject(req: PendingApproval, comment = "Rejected in Workbench") {
    if (!selectedRunId) return
    setBusy(true)
    try {
      await fetch(`/v1/runs/${selectedRunId}/reject`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          node_id: req.node_id,
          iteration: req.iteration,
          comment: comment.trim() || "Rejected in Workbench",
        }),
      })
      await fetchRunDetail(selectedRunId)
    } finally {
      setBusy(false)
    }
  }

  const pendingCount =
    (runDetail?.pending_approvals?.length ?? 0) +
    (runDetail?.nodes?.filter((n) => n.status === "indeterminate").length ?? 0)

  const hasSelection = Boolean(selectedNodeId || selectedEdgeId)

  return (
    <div className="h-screen w-screen flex bg-canvas text-fg overflow-hidden">
      {/* Left Icon Rail */}
      <LeftRail pendingApprovalsCount={pendingCount} />

      {/* Main Column */}
      <div className="flex-1 min-w-0 flex flex-col overflow-hidden">
        <TopHeader
          workspace={workspace}
          onWorkspaceChange={updateWorkspace}
          onOpenWorkspaceBrowser={async () => {
            await loadDirEntries(workspace || uiInfo?.repo_root || "")
            setWsModalOpen(true)
          }}
          uiInfo={uiInfo}
          onOpenAuthModal={() => setAuthModalOpen(true)}
          onStartDaemon={async () => {
            await fetch("/__ui/daemon/start", { method: "POST" })
            await fetchUiInfo()
          }}
          onSelectProject={async (p) => {
            setActiveProjectId(p.project_id)
            updateWorkspace(p.workspace_path)
            await loadProjectWorkflows(p.project_id)
          }}
          onCreateProject={async (name, wsPath) => {
            const r = await fetch("/v1/projects", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                name,
                workspace_path: wsPath,
                initial_nodes: [],
                initial_edges: [],
              }),
            })
            const d = await r.json()
            if (!r.ok) {
              setBannerError(d?.error?.message || "Failed to create project")
              return
            }
            setActiveProjectId(d.project.project_id)
            updateWorkspace(d.project.workspace_path)
            await fetchProjects(false)
            await loadProjectWorkflows(d.project.project_id)
          }}
          onDeleteProject={async (pid) => {
            await fetch(`/v1/projects/${pid}`, { method: "DELETE" })
            const wasActive = activeProjectId === pid
            if (wasActive) setActiveProjectId(null)
            await fetchProjects(wasActive)
          }}
          onCreateWorkflow={async () => {
            let pid = useWorkbenchStore.getState().activeProjectId
            if (!pid) {
              await fetchProjects(true)
              pid = useWorkbenchStore.getState().activeProjectId
            }
            if (!pid) {
              setBannerError("Create or select a project first.")
              return
            }
            const nextNum = useWorkbenchStore.getState().workflows.length + 1
            const r = await fetch(`/v1/projects/${pid}/workflows`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                name: `Workflow ${nextNum}`,
                nodes: [],
                edges: [],
              }),
            })
            const d = await r.json()
            if (!r.ok) {
              setBannerError(d?.error?.message || "Failed to create workflow")
              return
            }
            const next = [...useWorkbenchStore.getState().workflows, d.workflow]
            setWorkflows(next)
            selectWorkflow(d.workflow)
          }}
          onDeleteWorkflow={async (wf) => {
            await fetch(`/v1/workflows/${wf.workflow_id}`, { method: "DELETE" })
            const rem = useWorkbenchStore
              .getState()
              .workflows.filter((w) => w.workflow_id !== wf.workflow_id)
            setWorkflows(rem)
            if (rem.length > 0) selectWorkflow(rem[0])
          }}
        />

        {bannerError && (
          <div className="border-b border-red-500/30 bg-red-500/10 px-4 py-2 text-xs font-mono text-red-400 flex items-center justify-between shrink-0">
            <span className="truncate">{bannerError}</span>
            <button
              type="button"
              onClick={() => setBannerError(null)}
              className="ml-4 text-muted hover:text-fg"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )}

        {/* Active View */}
        <div className="flex-1 min-h-0 overflow-hidden">
          {activeView === "canvas" && (
            <Group orientation="vertical" className="h-full w-full">
              <Panel id="canvas-area" defaultSize={drawerOpen ? "68%" : "100%"} minSize="30%">
                <Group orientation="horizontal" className="h-full w-full">
                  <Panel id="flow-canvas" defaultSize={hasSelection ? "72%" : "100%"} minSize="45%">
                    <WorkflowCanvas
                      workspace={workspace}
                      mcpRecipes={mcpRecipes}
                      secrets={secrets}
                      runDetail={runDetail}
                      events={events}
                      busy={busy}
                      onStartRun={handleStartRun}
                    />
                  </Panel>

                  {hasSelection && (
                    <>
                      <Separator className="w-[3px] bg-line hover:bg-accent transition-colors cursor-col-resize" />
                      <Panel id="node-inspector" defaultSize="28%" minSize="320px" maxSize="48%">
                        <NodeInspector
                          mcpRecipes={mcpRecipes}
                          secrets={secrets}
                          skills={skills}
                        />
                      </Panel>
                    </>
                  )}
                </Group>
              </Panel>

              {drawerOpen ? (
                <>
                  <Separator className="h-[3px] bg-line hover:bg-accent transition-colors cursor-row-resize" />
                  <Panel id="exec-drawer" defaultSize="32%" minSize="18%" maxSize="65%">
                    <ExecutionDrawer
                      runDetail={runDetail}
                      events={events}
                      mcpRecipes={mcpRecipes}
                      secrets={secrets}
                      onCancelRun={handleCancelRun}
                      onRetryRun={handleRetryRun}
                      onQuickApprove={(req) => handleApprove(req)}
                      onQuickReject={(req) => handleReject(req)}
                      onOpenFullHitl={() => setActiveView("hitl")}
                    />
                  </Panel>
                </>
              ) : (
                <div className="h-9 shrink-0">
                  <ExecutionDrawer
                    runDetail={runDetail}
                    events={events}
                    mcpRecipes={mcpRecipes}
                    secrets={secrets}
                    onCancelRun={handleCancelRun}
                    onRetryRun={handleRetryRun}
                    onQuickApprove={(req) => handleApprove(req)}
                    onQuickReject={(req) => handleReject(req)}
                    onOpenFullHitl={() => setActiveView("hitl")}
                  />
                </div>
              )}
            </Group>
          )}

          <div className={activeView === "chat" ? "h-full w-full" : "hidden"}>
            <ChatView mcpRecipes={mcpRecipes} />
          </div>

          {activeView === "runs" && (
            <div className="h-full flex overflow-hidden">
              <aside className="w-64 shrink-0 border-r border-line bg-surface flex flex-col">
                <div className="h-10 px-3.5 border-b border-line flex items-center justify-between">
                  <span className="font-mono text-[10.5px] uppercase tracking-wider text-subtle">
                    Runs ({runs.length})
                  </span>
                </div>
                <div className="flex-1 overflow-y-auto divide-y divide-line">
                  {runs.map((r) => (
                    <button
                      key={r.run_id}
                      type="button"
                      onClick={() => setSelectedRunId(r.run_id)}
                      className={`w-full text-left px-3.5 py-2.5 transition-colors hover:bg-hover ${
                        r.run_id === selectedRunId
                          ? "bg-hover border-l-2 border-l-accent"
                          : ""
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-medium text-fg truncate">
                          {r.pipeline_id}
                        </span>
                        <RunStatusDot status={r.status} />
                      </div>
                      <p className="font-mono text-[10px] text-subtle truncate mt-1">
                        {r.run_id}
                      </p>
                    </button>
                  ))}
                </div>
              </aside>

              <main className="flex-1 overflow-y-auto p-6 bg-canvas">
                <RunsView
                  runDetail={runDetail}
                  events={events}
                  onOpenHitl={() => setActiveView("hitl")}
                  onCancelRun={handleCancelRun}
                  onOpenPayload={async (pid) => {
                    const r = await fetch(`/v1/payloads/${pid}`)
                    if (r.ok) setPayloadModal({ id: pid, content: await r.json() })
                  }}
                  onRetryFailedRun={handleRetryRun}
                />
              </main>
            </div>
          )}

          {activeView === "hitl" && (
            <main className="h-full overflow-y-auto p-6 bg-canvas">
              <HitlView
                runDetail={runDetail}
                modelPresets={modelPresets}
                secrets={secrets}
                drafts={hitlDrafts}
                onUpdateDraft={(k, d) => setHitlDrafts((prev) => ({ ...prev, [k]: d }))}
                busy={busy}
                onApprove={async (req, feedback, modArgs, useMod) => {
                  await handleApprove(req, feedback, modArgs, useMod)
                  setActiveView("runs")
                }}
                onReject={async (req, comment) => {
                  await handleReject(req, comment)
                  setActiveView("runs")
                }}
                onResolveIndeterminate={async (nodeId, iteration, action) => {
                  if (!selectedRunId) return
                  setBusy(true)
                  try {
                    const resp = await fetch(`/v1/runs/${selectedRunId}/nodes/${nodeId}/resolve`, {
                      method: "POST",
                      headers: { "Content-Type": "application/json" },
                      body: JSON.stringify({ action, iteration }),
                    })
                    if (!resp.ok) {
                      const errData = await resp.json().catch(() => ({}))
                      const msg = errData?.error?.message || `HTTP ${resp.status}`
                      window.alert(`Failed to resolve node '${nodeId}': ${msg}`)
                      return
                    }
                    await fetchRunDetail(selectedRunId)
                    await fetchRuns()
                    setActiveView("runs")
                  } finally {
                    setBusy(false)
                  }
                }}
              />
            </main>
          )}

          {activeView === "mcp" && (
            <main className="h-full overflow-y-auto p-6 bg-canvas">
              <McpSecretsView
                recipes={mcpRecipes}
                secrets={secrets}
                workspace={workspace}
                repoRoot={uiInfo?.repo_root}
                onRefresh={fetchMcpAndSecrets}
              />
            </main>
          )}

          {activeView === "memory" && (
            <main className="h-full overflow-y-auto p-6 bg-canvas">
              <MemorySkillsView
                workspace={workspace}
                skills={skills}
                episodes={episodes}
                onRefresh={fetchMemory}
              />
            </main>
          )}

          {activeView === "upgrade" && (
            <main className="h-full overflow-y-auto p-6 bg-canvas">
              <SelfUpgradeView
                workspace={workspace}
                secrets={secrets}
                onUpgradeStarted={async (runId) => {
                  await fetchRuns()
                  setSelectedRunId(runId)
                  setActiveView("runs")
                }}
              />
            </main>
          )}
        </div>
      </div>

      {/* WORKSPACE DIRECTORY BROWSER MODAL */}
      {wsModalOpen && browserDir && (
        <div
          className="fixed inset-0 bg-black/55 backdrop-blur-[1px] flex items-center justify-center p-6 z-50"
          onClick={() => setWsModalOpen(false)}
        >
          <div
            className="bg-surface border border-line rounded-xl max-w-xl w-full p-5 space-y-4 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-fg">Select Project Workspace</h3>
              <button
                type="button"
                onClick={() => setWsModalOpen(false)}
                className="p-1 rounded hover:bg-hover text-muted"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="rounded-md border border-line bg-canvas px-3 py-2 font-mono text-xs text-fg break-all">
              {browserDir.current}
            </div>

            <div className="max-h-64 overflow-y-auto divide-y divide-line border border-line rounded-md bg-canvas font-mono text-xs">
              {browserDir.parent && (
                <button
                  type="button"
                  onClick={() => void loadDirEntries(browserDir.parent!)}
                  className="w-full text-left px-3 py-2 hover:bg-hover text-muted"
                >
                  .. (Parent directory)
                </button>
              )}
              {browserDir.dirs.map((d) => (
                <button
                  key={d.path}
                  type="button"
                  onClick={() => void loadDirEntries(d.path)}
                  className="w-full text-left px-3 py-2 hover:bg-hover text-fg flex items-center gap-2"
                >
                  <span className="text-subtle">dir</span>
                  <span>{d.name}</span>
                </button>
              ))}
            </div>

            <div className="flex gap-2">
              <input
                type="text"
                placeholder="New folder name..."
                value={newFolderName}
                onChange={(e) => setNewFolderName(e.target.value)}
                className="flex-1 h-8 rounded-md border border-line bg-canvas px-2.5 text-xs font-mono text-fg focus:outline-none focus:border-accent"
              />
              <button
                type="button"
                onClick={async () => {
                  if (!newFolderName.trim()) return
                  await loadDirEntries(browserDir.current, newFolderName.trim())
                  setNewFolderName("")
                }}
                className="h-8 px-3 rounded-md border border-line hover:bg-hover text-xs text-fg flex items-center gap-1"
              >
                <Plus className="h-3.5 w-3.5" /> Create
              </button>
            </div>

            <div className="flex justify-between pt-3 border-t border-line">
              <button
                type="button"
                onClick={async () => {
                  const r = await fetch("/__ui/pick-workspace", { method: "POST" })
                  if (r.ok) {
                    const d = await r.json()
                    if (d.path) {
                      updateWorkspace(d.path)
                      setWsModalOpen(false)
                    }
                  }
                }}
                className="h-8 px-3 rounded-md border border-line hover:bg-hover text-xs text-muted hover:text-fg"
              >
                System Dialog…
              </button>

              <button
                type="button"
                onClick={() => {
                  updateWorkspace(browserDir.current)
                  setWsModalOpen(false)
                }}
                className="h-8 px-4 rounded-md bg-accent hover:bg-accent-hover text-accent-fg font-medium text-xs"
              >
                Use Folder
              </button>
            </div>
          </div>
        </div>
      )}

      {/* PAYLOAD MODAL */}
      {payloadModal && (
        <div
          className="fixed inset-0 bg-black/55 backdrop-blur-[1px] flex items-center justify-center p-6 z-50"
          onClick={() => setPayloadModal(null)}
        >
          <div
            className="bg-surface border border-line rounded-xl max-w-3xl w-full max-h-[80vh] flex flex-col p-5 space-y-3 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between">
              <span className="font-mono text-xs text-fg">Payload · {payloadModal.id}</span>
              <button
                type="button"
                onClick={() => setPayloadModal(null)}
                className="p-1 rounded hover:bg-hover text-muted"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <pre className="flex-1 overflow-auto rounded-md bg-canvas border border-line p-4 font-mono text-xs text-fg">
              {JSON.stringify(payloadModal.content, null, 2)}
            </pre>
          </div>
        </div>
      )}

      {/* DEVICE AUTH MODAL */}
      {authModalOpen && (
        <div
          className="fixed inset-0 bg-black/55 backdrop-blur-[1px] flex items-center justify-center p-6 z-50"
          onClick={() => setAuthModalOpen(false)}
        >
          <div
            className="bg-surface border border-line rounded-xl max-w-md w-full p-5 space-y-4 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-fg">Device Authentication</h3>
              <button
                type="button"
                onClick={() => setAuthModalOpen(false)}
                className="p-1 rounded hover:bg-hover text-muted"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <p className="text-xs text-muted">
              Paste your <code className="font-mono text-fg">device_access_token</code> from Platform Profile.
            </p>
            <input
              type="password"
              value={deviceTokenInput}
              onChange={(e) => setDeviceTokenInput(e.target.value)}
              placeholder="eyJhbGciOiJIUzI1NiIs..."
              className="w-full h-9 rounded-md border border-line bg-canvas px-3 text-xs font-mono text-fg focus:outline-none focus:border-accent"
            />
            <div className="flex justify-between pt-2">
              <button
                type="button"
                onClick={async () => {
                  await fetch("/__ui/auth/logout", { method: "POST" })
                  await fetchUiInfo()
                }}
                className="h-8 px-3 rounded-md border border-line hover:bg-hover text-xs text-muted"
              >
                Logout
              </button>
              <button
                type="button"
                onClick={async () => {
                  if (!deviceTokenInput.trim()) return
                  const r = await fetch("/__ui/auth/login", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ token: deviceTokenInput.trim() }),
                  })
                  if (r.ok) {
                    setDeviceTokenInput("")
                    setAuthModalOpen(false)
                    await fetchUiInfo()
                  } else {
                    const d = await r.json()
                    setBannerError(d.error || "Invalid device token")
                  }
                }}
                className="h-8 px-4 rounded-md bg-accent hover:bg-accent-hover text-accent-fg font-medium text-xs"
              >
                Save Token
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
