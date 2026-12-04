import React, { useCallback, useEffect, useState } from "react"
import {
  Cpu,
  FolderOpen,
  GitBranch,
  GitCommit,
  Play,
  RefreshCw,
  RotateCcw,
} from "lucide-react"
import type { SecretRefItem } from "../../types"
import { useWorkbenchStore } from "../../store/useWorkbenchStore"

interface ProjectManifest {
  name: string
  is_runtime_repo: boolean
  stack: Record<string, string>
  commands: Record<string, string>
  entrypoints: Record<string, string>
  architecture_map: Record<string, string>
  notes: string
}

interface GitCheckpointItem {
  sha: string
  message: string
  date: string
}

interface GitInfo {
  git_initialized: boolean
  head_sha: string | null
  recent_checkpoints: GitCheckpointItem[]
  changed_files: Array<{ status: string; path: string }>
  diff: string
}

interface UpgradePackItem {
  id: string
  title: string
  description: string
  category: string
  scope: string
}

interface SelfUpgradeInfoResponse {
  target_mode: "runtime" | "workspace"
  repo_root: string
  target_dir: string
  manifest: ProjectManifest
  git: GitInfo
  upgrade_packs: UpgradePackItem[]
}

interface SelfUpgradeViewProps {
  workspace: string
  secrets: SecretRefItem[]
  onUpgradeStarted: (runId: string) => void
}

async function safeJson(res: Response): Promise<{ ok: boolean; data: any; rawText: string }> {
  const rawText = await res.text()
  try {
    return { ok: res.ok, data: JSON.parse(rawText), rawText }
  } catch {
    return { ok: false, data: null, rawText }
  }
}

const INPUT_CLS =
  "w-full h-8 px-2.5 rounded-md border border-line bg-canvas text-xs font-mono text-fg placeholder:text-subtle focus:outline-none focus:border-accent"

export function SelfUpgradeView({
  workspace,
  secrets,
  onUpgradeStarted,
}: SelfUpgradeViewProps) {
  const modelPresets = useWorkbenchStore((s) => s.modelPresets)

  const [targetMode, setTargetMode] = useState<"runtime" | "workspace">("runtime")
  const [data, setData] = useState<SelfUpgradeInfoResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [running, setRunning] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)

  const [selectedPackId, setSelectedPackId] = useState("")
  const [prompt, setPrompt] = useState("")
  const [provider, setProvider] = useState("groq")
  const [model, setModel] = useState("qwen/qwen3.8-27b")
  const [credRef, setCredRef] = useState("")
  const [autoCheckpoint, setAutoCheckpoint] = useState(true)
  const [checkpointMsg, setCheckpointMsg] = useState("")

  useEffect(() => {
    if (!credRef && secrets.length > 0) {
      const match = secrets.find((s) =>
        s.credentials_ref.toLowerCase().includes(provider.toLowerCase()),
      )
      setCredRef(match ? match.credentials_ref : secrets[0].credentials_ref)
    }
  }, [secrets, provider, credRef])

  const loadInfo = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const qs = new URLSearchParams({ target: targetMode })
      if (targetMode === "workspace" && workspace.trim()) {
        qs.set("workspace", workspace.trim())
      }
      const r = await fetch(`/v1/runtime/self-upgrade/info?${qs.toString()}`)
      const parsed = await safeJson(r)
      if (!parsed.ok || !parsed.data) {
        setError(
          r.status === 404
            ? "Daemon returned 404 for /v1/runtime/self-upgrade/info — restart the daemon."
            : parsed.data?.error?.message || parsed.rawText || `HTTP ${r.status}`,
        )
        return
      }
      setData(parsed.data)
    } catch (e) {
      setError(String(e))
    } finally {
      setLoading(false)
    }
  }, [targetMode, workspace])

  useEffect(() => {
    void loadInfo()
  }, [loadInfo])

  async function handleRunUpgrade() {
    if (targetMode === "workspace" && !workspace.trim()) {
      setError("Select a workspace first, or switch target to Runtime Self-Upgrade.")
      return
    }
    if (!prompt.trim() && !selectedPackId) {
      setError("Select an Upgrade Pack or enter an instruction.")
      return
    }
    setRunning(true)
    setError(null)
    setNotice(null)
    try {
      const r = await fetch("/v1/runtime/self-upgrade/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          target: targetMode,
          workspace: targetMode === "workspace" ? workspace.trim() : undefined,
          prompt: prompt.trim(),
          upgrade_pack_id: selectedPackId || undefined,
          provider,
          model,
          credentials_ref: credRef || undefined,
          auto_checkpoint: autoCheckpoint,
        }),
      })
      const parsed = await safeJson(r)
      if (!parsed.ok || !parsed.data) {
        setError(parsed.data?.error?.message || parsed.rawText || `HTTP ${r.status}`)
        return
      }
      setNotice(
        `Started upgrade run ${parsed.data.run_id}${
          parsed.data.checkpoint?.sha ? ` (checkpoint ${parsed.data.checkpoint.sha})` : ""
        }`,
      )
      onUpgradeStarted(parsed.data.run_id)
    } catch (e) {
      setError(String(e))
    } finally {
      setRunning(false)
    }
  }

  async function handleManualCheckpoint() {
    setError(null)
    setNotice(null)
    const r = await fetch("/v1/runtime/self-upgrade/checkpoint", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        target: targetMode,
        workspace: targetMode === "workspace" ? workspace.trim() : undefined,
        message: checkpointMsg.trim() || `Manual checkpoint (${targetMode})`,
      }),
    })
    const parsed = await safeJson(r)
    if (!parsed.ok || !parsed.data?.ok) {
      setError(parsed.data?.error || parsed.rawText || "Failed to create checkpoint")
    } else {
      setNotice(
        parsed.data.committed
          ? `Saved checkpoint ${parsed.data.sha}`
          : `Working tree clean (${parsed.data.sha || "no commits"})`,
      )
      setCheckpointMsg("")
      await loadInfo()
    }
  }

  async function handleRollback(ref: string) {
    if (
      !window.confirm(
        `Rollback '${data?.target_dir || targetMode}' to git ref '${ref}'? Uncommitted changes will be discarded.`,
      )
    ) {
      return
    }
    setError(null)
    setNotice(null)
    const r = await fetch("/v1/runtime/self-upgrade/rollback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        target: targetMode,
        workspace: targetMode === "workspace" ? workspace.trim() : undefined,
        ref,
      }),
    })
    const parsed = await safeJson(r)
    if (!parsed.ok || !parsed.data?.ok) {
      setError(parsed.data?.error || parsed.rawText || "Rollback failed")
    } else {
      setNotice(`Rolled back to ${parsed.data.head_sha}`)
      await loadInfo()
    }
  }

  return (
    <div className="max-w-6xl mx-auto space-y-6">
      {/* Header + Target Toggle */}
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-line">
        <div>
          <h2 className="text-base font-semibold text-fg">Runtime Self-Upgrade & Git Safety</h2>
          <p className="text-xs text-muted mt-1">
            Safely extend <span className="font-mono text-fg">agent-runtime</span> itself or your active workspace with automatic Git checkpoints & 1-click rollback.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <div className="inline-flex rounded-md border border-line bg-surface p-0.5 text-xs">
            <button
              type="button"
              onClick={() => {
                setTargetMode("runtime")
                setSelectedPackId("")
              }}
              className={`h-7 px-3 rounded flex items-center gap-1.5 transition-colors ${
                targetMode === "runtime"
                  ? "bg-accent text-accent-fg font-medium"
                  : "text-muted hover:text-fg"
              }`}
            >
              <Cpu className="h-3.5 w-3.5" />
              Runtime Self-Upgrade
            </button>
            <button
              type="button"
              onClick={() => {
                setTargetMode("workspace")
                setSelectedPackId("")
              }}
              className={`h-7 px-3 rounded flex items-center gap-1.5 transition-colors ${
                targetMode === "workspace"
                  ? "bg-accent text-accent-fg font-medium"
                  : "text-muted hover:text-fg"
              }`}
            >
              <FolderOpen className="h-3.5 w-3.5" />
              Target Workspace
            </button>
          </div>

          <button
            type="button"
            onClick={() => void loadInfo()}
            className="h-8 px-2.5 rounded-md border border-line bg-surface hover:bg-hover text-xs text-muted hover:text-fg flex items-center gap-1.5"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          </button>
        </div>
      </div>

      {error && (
        <div className="p-3 rounded-lg border border-red-500/30 bg-red-500/10 font-mono text-xs text-red-400">
          {error}
        </div>
      )}
      {notice && (
        <div className="p-3 rounded-lg border border-emerald-500/30 bg-emerald-500/10 font-mono text-xs text-emerald-400">
          {notice}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Left: Upgrade Builder */}
        <div className="lg:col-span-7 space-y-4">
          {data && (
            <div className="rounded-lg border border-line bg-surface p-4 space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono text-xs font-medium text-fg">
                  {data.manifest.name}
                </span>
                <span className="font-mono text-[10.5px] text-subtle truncate max-w-[340px]">
                  {data.target_dir}
                </span>
              </div>
              {Object.keys(data.manifest.stack || {}).length > 0 && (
                <div className="flex flex-wrap gap-1.5">
                  {Object.entries(data.manifest.stack).map(([k, v]) => (
                    <span
                      key={k}
                      className="font-mono text-[10.5px] px-2 py-0.5 rounded border border-line bg-canvas text-muted"
                    >
                      {k}: <span className="text-fg">{v}</span>
                    </span>
                  ))}
                </div>
              )}
            </div>
          )}

          {data && data.upgrade_packs.length > 0 && (
            <div className="space-y-2">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-muted">
                Upgrade Packs
              </h3>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                {data.upgrade_packs.map((pack) => {
                  const selected = selectedPackId === pack.id
                  return (
                    <button
                      key={pack.id}
                      type="button"
                      onClick={() => setSelectedPackId(selected ? "" : pack.id)}
                      className={`text-left p-3 rounded-lg border transition-colors ${
                        selected
                          ? "border-accent bg-accent-soft"
                          : "border-line bg-surface hover:border-line-strong"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-medium text-fg">{pack.title}</span>
                        <span className="font-mono text-[10px] text-subtle">{pack.category}</span>
                      </div>
                      <p className="text-[11px] text-muted mt-1 line-clamp-2">
                        {pack.description}
                      </p>
                    </button>
                  )
                })}
              </div>
            </div>
          )}

          <div className="rounded-lg border border-line bg-surface p-4 space-y-3">
            <div>
              <label className="block text-[11px] font-medium text-muted mb-1">
                Upgrade Instructions
              </label>
              <textarea
                rows={4}
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                placeholder="Describe the exact capability to add or modify (e.g. add Redis event bus adapter, migrate SQLite storage to PostgreSQL, add a new node type)..."
                className="w-full p-2.5 rounded-md border border-line bg-canvas text-xs text-fg placeholder:text-subtle focus:outline-none focus:border-accent"
              />
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
              <div>
                <label className="block text-[11px] font-medium text-muted mb-1">Model</label>
                <select
                  value={`${provider}::${model}`}
                  onChange={(e) => {
                    const [p, m] = e.target.value.split("::")
                    if (p && m) {
                      setProvider(p)
                      setModel(m)
                    }
                  }}
                  className={INPUT_CLS}
                >
                  {modelPresets.map((m) => (
                    <option key={`${m.provider}::${m.id}`} value={`${m.provider}::${m.id}`}>
                      {m.label}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-[11px] font-medium text-muted mb-1">Credentials</label>
                <select
                  value={credRef}
                  onChange={(e) => setCredRef(e.target.value)}
                  className={INPUT_CLS}
                >
                  <option value="">Auto</option>
                  {secrets.map((s) => (
                    <option key={s.credentials_ref} value={s.credentials_ref}>
                      {s.credentials_ref}
                    </option>
                  ))}
                </select>
              </div>
              <div className="flex items-end">
                <label className="flex items-center gap-2 h-8 text-xs text-fg cursor-pointer">
                  <input
                    type="checkbox"
                    checked={autoCheckpoint}
                    onChange={(e) => setAutoCheckpoint(e.target.checked)}
                    className="accent-accent"
                  />
                  Auto Git checkpoint
                </label>
              </div>
            </div>

            <button
              type="button"
              disabled={running}
              onClick={() => void handleRunUpgrade()}
              className="h-9 px-4 rounded-md bg-accent hover:bg-accent-hover text-accent-fg text-xs font-medium flex items-center gap-1.5 disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5 fill-current" />
              {running ? "Starting Upgrade..." : "Run Self-Upgrade"}
            </button>
          </div>
        </div>

        {/* Right: Git Checkpoints & Diff */}
        <div className="lg:col-span-5 space-y-4">
          <div className="rounded-lg border border-line bg-surface p-4 space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-fg flex items-center gap-1.5">
                <GitBranch className="h-3.5 w-3.5 text-muted" />
                Git Checkpoints
              </span>
              {data?.git.head_sha && (
                <span className="font-mono text-[10.5px] text-subtle">
                  HEAD {data.git.head_sha.slice(0, 7)}
                </span>
              )}
            </div>

            <div className="flex gap-2">
              <input
                type="text"
                value={checkpointMsg}
                onChange={(e) => setCheckpointMsg(e.target.value)}
                placeholder="Checkpoint message..."
                className={INPUT_CLS}
              />
              <button
                type="button"
                onClick={() => void handleManualCheckpoint()}
                className="h-8 px-3 rounded-md border border-line bg-canvas hover:bg-hover text-xs text-fg flex items-center gap-1 shrink-0"
              >
                <GitCommit className="h-3.5 w-3.5" /> Save
              </button>
            </div>

            <div className="max-h-52 overflow-y-auto divide-y divide-line border border-line rounded-md bg-canvas">
              {!data?.git.recent_checkpoints?.length ? (
                <p className="p-3 text-xs text-subtle">No checkpoints recorded yet.</p>
              ) : (
                data.git.recent_checkpoints.map((cp) => (
                  <div
                    key={cp.sha}
                    className="px-3 py-2 flex items-center justify-between gap-2 text-xs"
                  >
                    <div className="min-w-0">
                      <div className="font-mono text-[11px] text-fg truncate">{cp.message}</div>
                      <div className="font-mono text-[10px] text-subtle">
                        {cp.sha.slice(0, 7)} · {cp.date}
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => void handleRollback(cp.sha)}
                      title="Rollback to this checkpoint"
                      className="h-6 px-2 rounded border border-line hover:bg-red-500/10 text-[10.5px] font-mono text-red-400 flex items-center gap-1 shrink-0"
                    >
                      <RotateCcw className="h-2.5 w-2.5" /> Rollback
                    </button>
                  </div>
                ))
              )}
            </div>
          </div>

          {data?.git.diff && (
            <div className="rounded-lg border border-line bg-surface overflow-hidden">
              <div className="px-3.5 py-2 border-b border-line font-mono text-[11px] text-muted">
                Uncommitted Diff ({data.git.changed_files.length} files)
              </div>
              <pre className="p-3 bg-canvas font-mono text-[11px] text-fg overflow-auto max-h-64 whitespace-pre-wrap">
                {data.git.diff.slice(0, 6000)}
              </pre>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
