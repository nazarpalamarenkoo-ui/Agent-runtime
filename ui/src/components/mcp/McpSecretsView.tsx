import React, { useState } from "react"
import { CheckCircle2, KeyRound, Play, Plus, RefreshCw, Search, Trash2 } from "lucide-react"
import type { McpRecipeInfo, SecretRefItem } from "../../types"

interface McpSecretsViewProps {
  recipes: Record<string, McpRecipeInfo>
  secrets: SecretRefItem[]
  workspace: string
  repoRoot?: string
  onRefresh: () => Promise<void>
}

const INPUT_CLS =
  "w-full h-8 px-2.5 rounded-md border border-line bg-canvas text-xs font-mono text-fg placeholder:text-subtle focus:outline-none focus:border-accent"
const LABEL_CLS = "block text-[11px] font-medium text-muted mb-1"

const SECRET_PRESETS = [
  { ref: "groq_api_key", hosts: "api.groq.com" },
  { ref: "gemini_api_key", hosts: "generativelanguage.googleapis.com" },
  { ref: "openai_api_key", hosts: "api.openai.com" },
  { ref: "openrouter_api_key", hosts: "openrouter.ai" },
  { ref: "cerebras_api_key", hosts: "api.cerebras.ai" },
]

export function McpSecretsView({
  recipes,
  secrets,
  workspace,
  onRefresh,
}: McpSecretsViewProps) {
  const [slug, setSlug] = useState("")
  const [command, setCommand] = useState("npx")
  const [args, setArgs] = useState("")
  const [envBindings, setEnvBindings] = useState("")
  const [workingDir, setWorkingDir] = useState<"none" | "workspace">("workspace")
  const [startupTimeout, setStartupTimeout] = useState("15")
  const [operations, setOperations] = useState("")

  const [credRef, setCredRef] = useState("groq_api_key")
  const [hosts, setHosts] = useState("api.groq.com")
  const [secretValue, setSecretValue] = useState("")

  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  async function handleSyncBuiltins() {
    setBusy(true)
    setMessage(null)
    setError(null)
    try {
      const r = await fetch("/__ui/mcp/sync", { method: "POST" })
      const d = await r.json()
      if (!r.ok) {
        setError(d.error || "Failed syncing built-in MCP servers")
        return
      }
      const names = (d.servers || [])
        .map((s: { slug: string; operations?: string[] }) => `${s.slug} (${(s.operations || []).length} ops)`)
        .join(", ")
      setMessage(`Synced built-in MCP servers: ${names}`)
      await onRefresh()
    } finally {
      setBusy(false)
    }
  }

  async function handleProbe() {
    if (!command.trim()) return
    setBusy(true)
    setMessage(null)
    setError(null)
    try {
      const r = await fetch("/__ui/mcp/probe", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          slug: slug.trim() || "probe",
          command: command.trim(),
          args: args.trim(),
          env: envBindings.trim(),
          working_dir: workingDir,
          startup_timeout: startupTimeout,
        }),
      })
      const d = await r.json()
      if (!r.ok || !d.operations) {
        setError(d.error || "Probe failed")
        return
      }
      const pairs = Object.entries(d.operations).map(([op, eff]) => `${op}:${eff}`)
      setOperations(pairs.join(","))
      setMessage(`Discovered ${pairs.length} tool(s): ${Object.keys(d.operations).join(", ")}`)
    } finally {
      setBusy(false)
    }
  }

  async function handleAddMcp(e: React.FormEvent) {
    e.preventDefault()
    if (!slug.trim() || !command.trim()) return
    setBusy(true)
    setMessage(null)
    setError(null)
    try {
      const r = await fetch("/__ui/mcp/add", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          slug: slug.trim(),
          command: command.trim(),
          args: args.trim(),
          env: envBindings.trim(),
          working_dir: workingDir,
          startup_timeout: startupTimeout,
          operations: operations.trim(),
          discover: !operations.trim(),
        }),
      })
      const d = await r.json()
      if (!r.ok || !d.ok) {
        setError(d.error || "Failed to add MCP recipe")
      } else {
        setMessage(`Saved MCP server '${slug.trim()}'.`)
        setSlug("")
        setArgs("")
        setOperations("")
        await onRefresh()
      }
    } finally {
      setBusy(false)
    }
  }

  async function handleTestMcp(targetSlug: string) {
    setBusy(true)
    setMessage(null)
    setError(null)
    try {
      const r = await fetch("/__ui/mcp/test", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ slug: targetSlug, workspace }),
      })
      const d = await r.json()
      if (!r.ok) {
        setError(d.error || `Test failed for '${targetSlug}'`)
      } else {
        setMessage(`'${targetSlug}' healthy · tools: ${(d.tools || []).join(", ")}`)
      }
    } finally {
      setBusy(false)
    }
  }

  async function handleRemoveMcp(targetSlug: string) {
    await fetch("/__ui/mcp/remove", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ slug: targetSlug }),
    })
    await onRefresh()
  }

  async function handleSaveSecret(e: React.FormEvent) {
    e.preventDefault()
    if (!credRef.trim() || !secretValue.trim()) return
    setBusy(true)
    setMessage(null)
    setError(null)
    try {
      const r = await fetch("/__ui/secrets/set", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          credentials_ref: credRef.trim(),
          hosts: hosts.trim(),
          secret: secretValue.trim(),
        }),
      })
      const d = await r.json()
      if (!r.ok || !d.ok) {
        setError(d.error || "Failed saving secret")
      } else {
        setSecretValue("")
        setMessage(`Stored '${credRef.trim()}' in OS Keyring and hot-reloaded daemon.`)
        await onRefresh()
      }
    } finally {
      setBusy(false)
    }
  }

  async function handleDeleteSecret(refName: string) {
    await fetch("/__ui/secrets/delete", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ credentials_ref: refName }),
    })
    await onRefresh()
  }

  const recipeEntries = Object.entries(recipes)

  return (
    <div className="max-w-5xl mx-auto space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-line">
        <div>
          <h2 className="text-base font-semibold text-fg">MCP Servers & Credentials</h2>
          <p className="text-xs text-muted mt-1">
            Manage local MCP tool servers and OS Keyring API secrets bound to allowed hosts.
          </p>
        </div>
        <button
          type="button"
          disabled={busy}
          onClick={() => void handleSyncBuiltins()}
          className="h-8 px-3 rounded-md border border-line bg-surface hover:bg-hover text-xs font-medium text-fg flex items-center gap-1.5 disabled:opacity-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${busy ? "animate-spin" : ""}`} />
          Sync Built-in MCP
        </button>
      </div>

      {error && (
        <div className="p-3 rounded-lg border border-red-500/30 bg-red-500/10 font-mono text-xs text-red-400">
          {error}
        </div>
      )}
      {message && (
        <div className="p-3 rounded-lg border border-emerald-500/30 bg-emerald-500/10 font-mono text-xs text-emerald-400 flex items-center gap-2">
          <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
          <span>{message}</span>
        </div>
      )}

      {/* MCP Servers */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-7 space-y-2.5">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-muted">
            Installed MCP Servers ({recipeEntries.length})
          </h3>
          <div className="rounded-lg border border-line bg-surface divide-y divide-line overflow-hidden">
            {recipeEntries.length === 0 ? (
              <p className="p-4 text-xs text-subtle">
                No MCP servers registered. Click "Sync Built-in MCP" to register fs & web.
              </p>
            ) : (
              recipeEntries.map(([rSlug, info]) => (
                <div key={rSlug} className="p-3.5 flex items-start justify-between gap-3">
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-xs font-semibold text-fg">{rSlug}</span>
                      <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-canvas border border-line text-subtle">
                        {Object.keys(info.operations || {}).length} ops
                      </span>
                    </div>
                    <p className="font-mono text-[11px] text-muted truncate mt-1">
                      {info.command} {(info.args || []).join(" ")}
                    </p>
                    <div className="flex flex-wrap gap-1 mt-2">
                      {Object.keys(info.operations || {}).slice(0, 8).map((op) => (
                        <span
                          key={op}
                          className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-hover text-muted"
                        >
                          {op}
                        </span>
                      ))}
                      {Object.keys(info.operations || {}).length > 8 && (
                        <span className="font-mono text-[10px] text-subtle">
                          +{Object.keys(info.operations || {}).length - 8} more
                        </span>
                      )}
                    </div>
                  </div>
                  <div className="flex items-center gap-1 shrink-0">
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => void handleTestMcp(rSlug)}
                      title="Test MCP server"
                      className="h-7 px-2 rounded border border-line hover:bg-hover text-[11px] text-muted hover:text-fg flex items-center gap-1"
                    >
                      <Play className="h-3 w-3" /> Test
                    </button>
                    <button
                      type="button"
                      onClick={() => void handleRemoveMcp(rSlug)}
                      title="Remove server"
                      className="h-7 w-7 rounded border border-line hover:bg-red-500/10 text-muted hover:text-red-400 flex items-center justify-center"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  </div>
                </div>
              ))
            )}
          </div>
        </div>

        <form
          onSubmit={(e) => void handleAddMcp(e)}
          className="lg:col-span-5 rounded-lg border border-line bg-surface p-4 space-y-3 self-start"
        >
          <h3 className="text-xs font-semibold text-fg">Add MCP Server</h3>
          <div className="grid grid-cols-2 gap-2.5">
            <div>
              <label className={LABEL_CLS}>Slug</label>
              <input
                type="text"
                value={slug}
                onChange={(e) => setSlug(e.target.value)}
                placeholder="github"
                className={INPUT_CLS}
              />
            </div>
            <div>
              <label className={LABEL_CLS}>Command</label>
              <input
                type="text"
                value={command}
                onChange={(e) => setCommand(e.target.value)}
                placeholder="npx / python"
                className={INPUT_CLS}
              />
            </div>
          </div>
          <div>
            <label className={LABEL_CLS}>Args (space-separated)</label>
            <input
              type="text"
              value={args}
              onChange={(e) => setArgs(e.target.value)}
              placeholder="-y @modelcontextprotocol/server-github"
              className={INPUT_CLS}
            />
          </div>
          <div className="grid grid-cols-2 gap-2.5">
            <div>
              <label className={LABEL_CLS}>Working Dir</label>
              <select
                value={workingDir}
                onChange={(e) => setWorkingDir(e.target.value as "none" | "workspace")}
                className={INPUT_CLS}
              >
                <option value="workspace">workspace</option>
                <option value="none">none</option>
              </select>
            </div>
            <div>
              <label className={LABEL_CLS}>Startup Timeout (s)</label>
              <input
                type="number"
                value={startupTimeout}
                onChange={(e) => setStartupTimeout(e.target.value)}
                className={INPUT_CLS}
              />
            </div>
          </div>
          <div>
            <label className={LABEL_CLS}>Env (KEY=VAL, comma-separated)</label>
            <input
              type="text"
              value={envBindings}
              onChange={(e) => setEnvBindings(e.target.value)}
              placeholder="GITHUB_TOKEN=$secret:github_token"
              className={INPUT_CLS}
            />
          </div>
          <div>
            <label className={LABEL_CLS}>Operations (leave empty to auto-discover)</label>
            <input
              type="text"
              value={operations}
              onChange={(e) => setOperations(e.target.value)}
              placeholder="read:read,write:write"
              className={INPUT_CLS}
            />
          </div>
          <div className="flex items-center gap-2 pt-1">
            <button
              type="button"
              disabled={busy}
              onClick={() => void handleProbe()}
              className="h-8 px-3 rounded-md border border-line bg-canvas hover:bg-hover text-xs text-muted hover:text-fg flex items-center gap-1"
            >
              <Search className="h-3 w-3" /> Probe
            </button>
            <button
              type="submit"
              disabled={busy}
              className="flex-1 h-8 px-3 rounded-md bg-accent hover:bg-accent-hover text-accent-fg text-xs font-medium flex items-center justify-center gap-1.5"
            >
              <Plus className="h-3.5 w-3.5" /> Register Server
            </button>
          </div>
        </form>
      </section>

      {/* Secrets */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-5 pt-4 border-t border-line">
        <div className="lg:col-span-7 space-y-2.5">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-muted">
            Keyring Secrets ({secrets.length})
          </h3>
          <div className="rounded-lg border border-line bg-surface divide-y divide-line overflow-hidden">
            {secrets.length === 0 ? (
              <p className="p-4 text-xs text-subtle">No secrets configured yet.</p>
            ) : (
              secrets.map((s) => (
                <div
                  key={s.credentials_ref}
                  className="px-3.5 py-2.5 flex items-center justify-between gap-3"
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-2 font-mono text-xs text-fg">
                      <KeyRound className="h-3.5 w-3.5 text-subtle shrink-0" />
                      <span>{s.credentials_ref}</span>
                    </div>
                    <p className="font-mono text-[10.5px] text-muted mt-0.5 truncate">
                      hosts: {s.allowed_hosts.join(", ")}
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => void handleDeleteSecret(s.credentials_ref)}
                    className="h-7 w-7 rounded border border-line hover:bg-red-500/10 text-muted hover:text-red-400 flex items-center justify-center shrink-0"
                  >
                    <Trash2 className="h-3 w-3" />
                  </button>
                </div>
              ))
            )}
          </div>
        </div>

        <form
          onSubmit={(e) => void handleSaveSecret(e)}
          className="lg:col-span-5 rounded-lg border border-line bg-surface p-4 space-y-3 self-start"
        >
          <h3 className="text-xs font-semibold text-fg">Store API Key</h3>
          <div className="flex flex-wrap gap-1">
            {SECRET_PRESETS.map((p) => (
              <button
                key={p.ref}
                type="button"
                onClick={() => {
                  setCredRef(p.ref)
                  setHosts(p.hosts)
                }}
                className="px-2 py-0.5 rounded border border-line bg-canvas hover:bg-hover font-mono text-[10px] text-muted hover:text-fg"
              >
                {p.ref.replace("_api_key", "")}
              </button>
            ))}
          </div>
          <div>
            <label className={LABEL_CLS}>Credentials Ref</label>
            <input
              type="text"
              value={credRef}
              onChange={(e) => setCredRef(e.target.value)}
              className={INPUT_CLS}
            />
          </div>
          <div>
            <label className={LABEL_CLS}>Allowed Hosts (comma-separated)</label>
            <input
              type="text"
              value={hosts}
              onChange={(e) => setHosts(e.target.value)}
              className={INPUT_CLS}
            />
          </div>
          <div>
            <label className={LABEL_CLS}>Secret Value</label>
            <input
              type="password"
              value={secretValue}
              onChange={(e) => setSecretValue(e.target.value)}
              placeholder="sk-... / gsk_... / AIza..."
              className={INPUT_CLS}
            />
          </div>
          <button
            type="submit"
            disabled={busy}
            className="w-full h-8 rounded-md bg-accent hover:bg-accent-hover text-accent-fg text-xs font-medium"
          >
            Save to OS Keyring
          </button>
        </form>
      </section>
    </div>
  )
}
