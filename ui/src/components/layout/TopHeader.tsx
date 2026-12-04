import React, { useState } from "react"
import {
  ChevronDown,
  FolderOpen,
  KeyRound,
  Play,
  Plus,
  Terminal,
  Trash2,
  X,
} from "lucide-react"
import type { UiInfo } from "../../types"
import {
  useWorkbenchStore,
  type ProjectItem,
  type WorkflowItem,
} from "../../store/useWorkbenchStore"

interface TopHeaderProps {
  workspace: string
  onWorkspaceChange: (ws: string) => void
  onOpenWorkspaceBrowser: () => void
  uiInfo: UiInfo | null
  onOpenAuthModal: () => void
  onStartDaemon: () => Promise<void>
  onSelectProject: (p: ProjectItem) => Promise<void>
  onCreateProject: (name: string, wsPath: string) => Promise<void>
  onDeleteProject: (projectId: string) => Promise<void>
  onCreateWorkflow: () => Promise<void>
  onDeleteWorkflow: (wf: WorkflowItem) => Promise<void>
}

export function TopHeader({
  workspace,
  onWorkspaceChange,
  onOpenWorkspaceBrowser,
  uiInfo,
  onOpenAuthModal,
  onStartDaemon,
  onSelectProject,
  onCreateProject,
  onDeleteProject,
  onCreateWorkflow,
  onDeleteWorkflow,
}: TopHeaderProps) {
  const {
    pipelineId,
    setPipelineId,
    activeView,
    drawerOpen,
    setDrawerOpen,
    projects,
    activeProjectId,
    workflows,
    activeWorkflowId,
    selectWorkflow,
  } = useWorkbenchStore()

  const [projMenuOpen, setProjMenuOpen] = useState(false)
  const [newProjName, setNewProjName] = useState("")
  const [newProjWs, setNewProjWs] = useState("")
  const [creatingProj, setCreatingProj] = useState(false)
  const [creatingWf, setCreatingWf] = useState(false)
  const [projErr, setProjErr] = useState<string | null>(null)

  const activeProject = projects.find((p) => p.project_id === activeProjectId) || null

  return (
    <header className="h-11 shrink-0 border-b border-line bg-surface px-3 flex items-center justify-between gap-3 select-none">
      {/* Left: Project Switcher + Workflow Tabs or Workspace Picker */}
      <div className="flex items-center gap-2 min-w-0 flex-1">
        {/* Project Switcher Dropdown */}
        <div className="relative">
          <button
            type="button"
            onClick={() => {
              setNewProjWs(workspace)
              setProjMenuOpen(!projMenuOpen)
            }}
            className="h-7 px-2.5 rounded-md border border-line bg-canvas hover:bg-hover text-xs font-medium text-fg flex items-center gap-1.5 max-w-[180px]"
          >
            <FolderOpen className="h-3.5 w-3.5 text-accent shrink-0" />
            <span className="truncate">{activeProject?.name || "Workspace"}</span>
            <ChevronDown className="h-3 w-3 text-subtle shrink-0" />
          </button>

          {projMenuOpen && (
            <>
              <div
                className="fixed inset-0 z-30"
                onClick={() => setProjMenuOpen(false)}
              />
              <div className="absolute left-0 top-9 z-40 w-80 rounded-xl border border-line bg-surface shadow-2xl p-2.5 space-y-2.5">
                <div className="px-1.5 py-0.5 font-mono text-[10px] uppercase tracking-wider text-subtle">
                  Projects ({projects.length})
                </div>

                <div className="max-h-52 overflow-y-auto space-y-0.5">
                  {projects.map((p) => (
                    <div
                      key={p.project_id}
                      className={`flex items-center justify-between gap-1 px-2 py-1.5 rounded-md text-xs ${
                        p.project_id === activeProjectId
                          ? "bg-accent-soft text-accent"
                          : "hover:bg-hover text-fg"
                      }`}
                    >
                      <button
                        type="button"
                        onClick={async () => {
                          setProjMenuOpen(false)
                          await onSelectProject(p)
                        }}
                        className="flex-1 text-left min-w-0"
                      >
                        <div className="font-medium truncate">{p.name}</div>
                        <div className="font-mono text-[10px] text-subtle truncate">
                          {p.workspace_path}
                        </div>
                      </button>
                      {projects.length > 1 && (
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation()
                            void onDeleteProject(p.project_id)
                          }}
                          title="Delete project from list (keeps disk files)"
                          className="p-1 rounded hover:bg-red-500/10 text-muted hover:text-red-400 shrink-0"
                        >
                          <Trash2 className="h-3 w-3" />
                        </button>
                      )}
                    </div>
                  ))}
                </div>

                <form
                  onSubmit={async (e) => {
                    e.preventDefault()
                    const ws = newProjWs.trim()
                    if (!ws) {
                      setProjErr("Enter a workspace folder path.")
                      return
                    }
                    const derivedName =
                      newProjName.trim() ||
                      ws.split(/[/\\]/).filter(Boolean).pop() ||
                      "New Project"
                    setProjErr(null)
                    setCreatingProj(true)
                    try {
                      await onCreateProject(derivedName, ws)
                      setNewProjName("")
                      setProjMenuOpen(false)
                    } finally {
                      setCreatingProj(false)
                    }
                  }}
                  className="pt-2 border-t border-line space-y-1.5"
                >
                  <input
                    type="text"
                    value={newProjName}
                    onChange={(e) => setNewProjName(e.target.value)}
                    placeholder="Project name (optional — defaults to folder)"
                    className="w-full h-7 px-2 rounded border border-line bg-canvas text-xs text-fg focus:outline-none focus:border-accent"
                  />
                  <input
                    type="text"
                    value={newProjWs}
                    onChange={(e) => setNewProjWs(e.target.value)}
                    placeholder="Workspace folder path..."
                    className="w-full h-7 px-2 rounded border border-line bg-canvas font-mono text-[11px] text-fg focus:outline-none focus:border-accent"
                  />
                  {projErr && (
                    <p className="text-[11px] font-mono text-red-400">{projErr}</p>
                  )}
                  <button
                    type="submit"
                    disabled={creatingProj}
                    className="w-full h-7 rounded-md bg-accent hover:bg-accent-hover text-accent-fg text-xs font-medium flex items-center justify-center gap-1 disabled:opacity-50"
                  >
                    <Plus className="h-3.5 w-3.5" />
                    {creatingProj ? "Creating..." : "Create Project"}
                  </button>
                </form>
              </div>
            </>
          )}
        </div>

        <span className="text-line-strong">/</span>

        {/* Workflow Tabs (when in canvas view and project has workflows) */}
        {activeView === "canvas" && workflows.length > 0 ? (
          <div className="flex items-center gap-1 overflow-x-auto max-w-[460px]">
            {workflows.map((wf) => {
              const active = wf.workflow_id === activeWorkflowId
              return (
                <div
                  key={wf.workflow_id}
                  className={`h-7 px-2 rounded-md border text-xs flex items-center gap-1.5 shrink-0 transition-colors ${
                    active
                      ? "border-accent/50 bg-accent-soft text-accent font-medium"
                      : "border-line bg-canvas text-muted hover:text-fg hover:bg-hover"
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => selectWorkflow(wf)}
                    className="truncate max-w-[120px]"
                  >
                    {active ? pipelineId : wf.name}
                  </button>
                  {workflows.length > 1 && (
                    <button
                      type="button"
                      onClick={() => void onDeleteWorkflow(wf)}
                      title="Delete workflow"
                      className="text-subtle hover:text-red-400"
                    >
                      <X className="h-3 w-3" />
                    </button>
                  )}
                </div>
              )
            })}
            <button
              type="button"
              disabled={creatingWf}
              onClick={async () => {
                setCreatingWf(true)
                try {
                  await onCreateWorkflow()
                } finally {
                  setCreatingWf(false)
                }
              }}
              title="New workflow graph in this project"
              className="h-7 w-7 rounded-md border border-line bg-canvas hover:bg-hover text-muted hover:text-fg flex items-center justify-center shrink-0 disabled:opacity-50"
            >
              <Plus className="h-3.5 w-3.5" />
            </button>
          </div>
        ) : (
          <input
            type="text"
            value={pipelineId}
            onChange={(e) => setPipelineId(e.target.value)}
            className="w-36 bg-transparent text-xs font-semibold text-fg px-1.5 py-1 rounded hover:bg-hover focus:bg-canvas focus:outline-none focus:ring-1 focus:ring-accent truncate"
            title="Pipeline ID"
          />
        )}

        {/* Workspace path quick-edit */}
        <div className="hidden xl:flex items-center gap-1.5 h-7 px-2 rounded-md border border-line bg-canvas ml-1">
          <input
            type="text"
            value={workspace}
            onChange={(e) => onWorkspaceChange(e.target.value)}
            placeholder="Select workspace..."
            className="w-44 bg-transparent font-mono text-[10.5px] text-muted focus:text-fg focus:outline-none"
          />
          <button
            type="button"
            onClick={onOpenWorkspaceBrowser}
            className="px-1.5 py-0.5 rounded bg-hover hover:bg-line text-[10px] font-mono text-muted hover:text-fg"
          >
            Browse
          </button>
        </div>
      </div>

      {/* Right: Console toggle, Auth, Daemon status */}
      <div className="flex items-center gap-2 shrink-0">
        {activeView === "canvas" && (
          <button
            type="button"
            onClick={() => setDrawerOpen(!drawerOpen)}
            className={`h-7 px-2.5 rounded-md border text-[11px] font-medium flex items-center gap-1.5 transition-colors ${
              drawerOpen
                ? "border-accent/50 bg-accent-soft text-accent"
                : "border-line bg-canvas text-muted hover:text-fg hover:bg-hover"
            }`}
          >
            <Terminal className="h-3.5 w-3.5" />
            Console
          </button>
        )}

        <button
          type="button"
          onClick={onOpenAuthModal}
          className="h-7 px-2.5 rounded-md border border-line bg-canvas hover:bg-hover text-[11px] font-mono text-muted hover:text-fg flex items-center gap-1.5 transition-colors"
        >
          <KeyRound className="h-3 w-3" />
          {uiInfo?.device_auth?.state === "AUTHENTICATED" ? "Authed" : "Auth"}
        </button>

        {uiInfo?.daemon_connected ? (
          <div className="h-7 px-2.5 rounded-md border border-line bg-canvas font-mono text-[11px] text-muted flex items-center gap-1.5">
            <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
            :{uiInfo.daemon_port}
          </div>
        ) : (
          <button
            type="button"
            onClick={() => void onStartDaemon()}
            className="h-7 px-2.5 rounded-md bg-red-600 hover:bg-red-500 text-white text-[11px] font-medium flex items-center gap-1 transition-colors"
          >
            <Play className="h-3 w-3 fill-current" />
            Start Daemon
          </button>
        )}
      </div>
    </header>
  )
}
