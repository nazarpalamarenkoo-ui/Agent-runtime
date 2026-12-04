import React, { useCallback, useEffect, useRef, useState } from "react"
import {
  Bot,
  ChevronDown,
  ChevronRight,
  Loader2,
  MessageSquare,
  Plus,
  Send,
  Trash2,
  User,
  Wrench,
} from "lucide-react"
import type { McpRecipeInfo } from "../../types"
import { useWorkbenchStore } from "../../store/useWorkbenchStore"

interface ChatThread {
  thread_id: string
  project_id: string
  title: string
  mode: string
  provider: string
  model: string
  tools: string[]
  approval_mode: string
  system_prompt: string
  updated_at: string
}

interface ToolTraceItem {
  tool: string
  operation: string
  ok: boolean
  elapsed_ms: number
  args_preview: string
  result_preview: string
}

interface ChatMessageItem {
  message_id: string
  thread_id: string
  role: "user" | "assistant" | "system"
  content: string
  tool_trace?: ToolTraceItem[]
  created_at: string
}

interface ChatViewProps {
  mcpRecipes: Record<string, McpRecipeInfo>
}

export function ChatView({ mcpRecipes }: ChatViewProps) {
  const { activeProjectId, projects, modelPresets } = useWorkbenchStore()
  const activeProject = projects.find((p) => p.project_id === activeProjectId) || null

  const [threads, setThreads] = useState<ChatThread[]>([])
  const [activeThreadId, setActiveThreadId] = useState<string | null>(null)
  const [messages, setMessages] = useState<ChatMessageItem[]>([])
  const [draft, setDraft] = useState("")
  const [sending, setSending] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [expandedTraces, setExpandedTraces] = useState<Record<string, boolean>>({})

  const scrollEndRef = useRef<HTMLDivElement>(null)
  const availableTools = Array.from(new Set(["fs", "shell", "web", ...Object.keys(mcpRecipes)]))
  const activeThread = threads.find((t) => t.thread_id === activeThreadId) || null

  const loadThreads = useCallback(async () => {
    if (!activeProjectId) {
      setThreads([])
      setActiveThreadId(null)
      return
    }
    try {
      const r = await fetch(`/v1/projects/${activeProjectId}/chats`)
      if (!r.ok) return
      const d = await r.json()
      const list: ChatThread[] = d.threads || []
      setThreads(list)
      if (list.length > 0 && !list.some((t) => t.thread_id === activeThreadId)) {
        setActiveThreadId(list[0].thread_id)
      } else if (list.length === 0) {
        setActiveThreadId(null)
      }
    } catch {
      // ignore
    }
  }, [activeProjectId, activeThreadId])

  const loadMessages = useCallback(async (tid: string) => {
    try {
      const r = await fetch(`/v1/chats/${tid}/messages`)
      if (r.ok) {
        const d = await r.json()
        setMessages(d.messages || [])
      }
    } catch {
      // ignore
    }
  }, [])

  useEffect(() => {
    void loadThreads()
  }, [loadThreads])

  useEffect(() => {
    if (activeThreadId) {
      void loadMessages(activeThreadId)
    } else {
      setMessages([])
    }
  }, [activeThreadId, loadMessages])

  // If the last persisted message is from the user (e.g. backend still replying after a reload),
  // poll briefly until the assistant reply lands in SQLite.
  useEffect(() => {
    if (!activeThreadId || sending) return
    const last = messages[messages.length - 1]
    if (!last || last.role !== "user") return
    const timer = setInterval(() => {
      void loadMessages(activeThreadId)
    }, 2000)
    return () => clearInterval(timer)
  }, [activeThreadId, messages, sending, loadMessages])

  useEffect(() => {
    scrollEndRef.current?.scrollIntoView({ behavior: "smooth" })
  }, [messages.length, sending])

  async function handleNewThread() {
    if (!activeProjectId) return
    setError(null)
    const firstPreset = modelPresets[0] || { provider: "groq", id: "qwen/qwen3.8-27b" }
    const r = await fetch(`/v1/projects/${activeProjectId}/chats`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        title: "New Chat",
        provider: firstPreset.provider,
        model: firstPreset.id,
        tools: ["fs", "shell"],
      }),
    })
    if (r.ok) {
      const d = await r.json()
      await loadThreads()
      setActiveThreadId(d.thread.thread_id)
    }
  }

  async function handleDeleteThread(tid: string) {
    await fetch(`/v1/chats/${tid}`, { method: "DELETE" })
    if (activeThreadId === tid) setActiveThreadId(null)
    await loadThreads()
  }

  async function handlePatchThread(patch: Record<string, unknown>) {
    if (!activeThreadId) return
    const r = await fetch(`/v1/chats/${activeThreadId}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    })
    if (r.ok) {
      const d = await r.json()
      setThreads((prev) => prev.map((t) => (t.thread_id === activeThreadId ? d.thread : t)))
    }
  }

  async function handleSend() {
    if (!draft.trim() || sending) return
    let tid = activeThreadId
    if (!tid) {
      if (!activeProjectId) return
      const firstPreset = modelPresets[0] || { provider: "groq", id: "qwen/qwen3.8-27b" }
      const cr = await fetch(`/v1/projects/${activeProjectId}/chats`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: "New Chat",
          provider: firstPreset.provider,
          model: firstPreset.id,
          tools: ["fs", "shell"],
        }),
      })
      if (!cr.ok) return
      const cd = await cr.json()
      tid = cd.thread.thread_id
      setActiveThreadId(tid)
      await loadThreads()
    }

    const content = draft.trim()
    setDraft("")
    setError(null)
    setSending(true)

    // Optimistic user message
    const tempId = `temp_${Date.now()}`
    setMessages((prev) => [
      ...prev,
      {
        message_id: tempId,
        thread_id: tid!,
        role: "user",
        content,
        created_at: new Date().toISOString(),
      },
    ])

    try {
      const r = await fetch(`/v1/chats/${tid}/send`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content }),
      })
      const d = await r.json()
      if (!r.ok) {
        setError(d?.error?.message || "Failed to send message")
        setMessages((prev) => prev.filter((m) => m.message_id !== tempId))
        return
      }
      setMessages((prev) => [
        ...prev.filter((m) => m.message_id !== tempId),
        d.user_message,
        d.assistant_message,
      ])
      await loadThreads()
    } catch (err) {
      setError(String(err))
      setMessages((prev) => prev.filter((m) => m.message_id !== tempId))
    } finally {
      setSending(false)
    }
  }

  return (
    <div className="h-full flex overflow-hidden bg-canvas">
      {/* Left Threads Sidebar */}
      <aside className="w-60 shrink-0 border-r border-line bg-surface flex flex-col">
        <div className="h-11 px-3 border-b border-line flex items-center justify-between">
          <span className="font-mono text-[10.5px] uppercase tracking-wider text-subtle">
            Chats ({threads.length})
          </span>
          <button
            type="button"
            onClick={() => void handleNewThread()}
            disabled={!activeProjectId}
            className="h-6 px-2 rounded border border-line bg-canvas hover:bg-hover text-[11px] text-fg flex items-center gap-1 disabled:opacity-40"
          >
            <Plus className="h-3 w-3" /> New
          </button>
        </div>

        <div className="flex-1 overflow-y-auto divide-y divide-line">
          {threads.length === 0 ? (
            <p className="p-4 text-xs text-subtle">
              No chats in {activeProject?.name || "this project"} yet.
            </p>
          ) : (
            threads.map((th) => (
              <div
                key={th.thread_id}
                className={`px-3 py-2.5 flex items-center justify-between gap-2 transition-colors ${
                  th.thread_id === activeThreadId
                    ? "bg-hover border-l-2 border-l-accent"
                    : "hover:bg-hover/60"
                }`}
              >
                <button
                  type="button"
                  onClick={() => setActiveThreadId(th.thread_id)}
                  className="flex-1 text-left min-w-0"
                >
                  <div className="text-xs font-medium text-fg truncate flex items-center gap-1.5">
                    <MessageSquare className="h-3 w-3 text-subtle shrink-0" />
                    <span className="truncate">{th.title}</span>
                  </div>
                  <div className="font-mono text-[10px] text-subtle truncate mt-0.5">
                    {th.provider} · {th.model.split("/").pop()}
                  </div>
                </button>
                <button
                  type="button"
                  onClick={() => void handleDeleteThread(th.thread_id)}
                  className="p-1 rounded hover:bg-red-500/10 text-subtle hover:text-red-400 shrink-0"
                >
                  <Trash2 className="h-3 w-3" />
                </button>
              </div>
            ))
          )}
        </div>
      </aside>

      {/* Main Chat Pane */}
      <div className="flex-1 min-w-0 flex flex-col">
        {/* Config Header */}
        <div className="h-11 px-4 border-b border-line bg-surface flex items-center justify-between gap-3 shrink-0">
          <div className="flex items-center gap-2 min-w-0">
            <span className="text-xs font-medium text-fg truncate">
              {activeThread?.title || "Agent Chat"}
            </span>
            {activeProject && (
              <span className="font-mono text-[10.5px] text-subtle truncate hidden md:inline">
                · {activeProject.workspace_path}
              </span>
            )}
          </div>

          {activeThread && (
            <div className="flex items-center gap-2 shrink-0">
              {/* Tool toggles */}
              <div className="flex items-center gap-1">
                {availableTools.map((tool) => {
                  const enabled = (activeThread.tools || []).includes(tool)
                  return (
                    <button
                      key={tool}
                      type="button"
                      onClick={() => {
                        const next = enabled
                          ? activeThread.tools.filter((t) => t !== tool)
                          : [...(activeThread.tools || []), tool]
                        void handlePatchThread({ tools: next })
                      }}
                      className={`h-6 px-2 rounded border font-mono text-[10.5px] transition-colors ${
                        enabled
                          ? "border-accent bg-accent-soft text-accent"
                          : "border-line bg-canvas text-subtle hover:text-fg"
                      }`}
                    >
                      {tool}
                    </button>
                  )
                })}
              </div>

              {/* Model selector */}
              <select
                value={`${activeThread.provider}::${activeThread.model}`}
                onChange={(e) => {
                  const [provider, model] = e.target.value.split("::")
                  if (provider && model) void handlePatchThread({ provider, model })
                }}
                className="h-7 px-2 rounded-md border border-line bg-canvas font-mono text-[11px] text-fg focus:outline-none focus:border-accent"
              >
                {modelPresets.map((m) => (
                  <option key={`${m.provider}::${m.id}`} value={`${m.provider}::${m.id}`}>
                    {m.label}
                  </option>
                ))}
                {!modelPresets.some(
                  (m) => m.provider === activeThread.provider && m.id === activeThread.model,
                ) && (
                  <option value={`${activeThread.provider}::${activeThread.model}`}>
                    {activeThread.provider} · {activeThread.model}
                  </option>
                )}
              </select>
            </div>
          )}
        </div>

        {/* Messages Stream */}
        <div className="flex-1 overflow-y-auto px-6 py-5">
          <div className="max-w-3xl mx-auto space-y-5">
            {messages.length === 0 && !sending && (
              <div className="py-16 text-center space-y-2">
                <p className="text-sm font-medium text-fg">
                  Talk to your workspace agent directly
                </p>
                <p className="text-xs text-muted max-w-md mx-auto">
                  Ask questions, inspect files, patch code, or run shell commands inside{" "}
                  <span className="font-mono text-fg">
                    {activeProject?.name || "your workspace"}
                  </span>
                  . Toggle MCP tools above to switch between pure LLM chat and full agent mode.
                </p>
              </div>
            )}

            {messages.map((msg) => {
              const isUser = msg.role === "user"
              const traces = msg.tool_trace || []
              const traceOpen = Boolean(expandedTraces[msg.message_id])

              return (
                <div key={msg.message_id} className="flex items-start gap-3">
                  <div
                    className={`h-7 w-7 rounded-md border flex items-center justify-center shrink-0 mt-0.5 ${
                      isUser
                        ? "border-line bg-surface text-muted"
                        : "border-accent/40 bg-accent-soft text-accent"
                    }`}
                  >
                    {isUser ? <User className="h-3.5 w-3.5" /> : <Bot className="h-3.5 w-3.5" />}
                  </div>

                  <div className="min-w-0 flex-1 space-y-2">
                    <div className="flex items-center gap-2 text-[11px] text-subtle font-mono">
                      <span className="text-fg font-sans font-medium">
                        {isUser ? "You" : "Agent"}
                      </span>
                      <span>{msg.created_at?.slice(11, 19)}</span>
                    </div>

                    {traces.length > 0 && (
                      <div className="rounded-md border border-line bg-surface overflow-hidden">
                        <button
                          type="button"
                          onClick={() =>
                            setExpandedTraces((prev) => ({
                              ...prev,
                              [msg.message_id]: !prev[msg.message_id],
                            }))
                          }
                          className="w-full px-3 py-1.5 flex items-center justify-between text-[11px] font-mono text-muted hover:text-fg hover:bg-hover/60"
                        >
                          <span className="flex items-center gap-1.5">
                            {traceOpen ? (
                              <ChevronDown className="h-3 w-3" />
                            ) : (
                              <ChevronRight className="h-3 w-3" />
                            )}
                            <Wrench className="h-3 w-3 text-accent" />
                            Used {traces.length} tool{traces.length > 1 ? "s" : ""}:{" "}
                            {traces.map((t) => `${t.tool}.${t.operation}`).join(", ").slice(0, 70)}
                          </span>
                          <span className="text-subtle">
                            {traces.reduce((acc, t) => acc + t.elapsed_ms, 0)}ms
                          </span>
                        </button>
                        {traceOpen && (
                          <div className="border-t border-line divide-y divide-line bg-canvas font-mono text-[11px]">
                            {traces.map((t, i) => (
                              <div key={i} className="p-2.5 space-y-1">
                                <div className="flex items-center justify-between">
                                  <span className={t.ok ? "text-emerald-400" : "text-red-400"}>
                                    {t.tool}.{t.operation}
                                  </span>
                                  <span className="text-subtle">{t.elapsed_ms}ms</span>
                                </div>
                                <div className="text-subtle break-all">args: {t.args_preview}</div>
                                <div className="text-muted break-words whitespace-pre-wrap">
                                  {t.result_preview}
                                </div>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    )}

                    <div className="text-[13px] leading-relaxed text-fg whitespace-pre-wrap break-words">
                      {msg.content}
                    </div>
                  </div>
                </div>
              )
            })}

            {sending && (
              <div className="flex items-center gap-2.5 text-xs text-muted font-mono">
                <Loader2 className="h-3.5 w-3.5 animate-spin text-accent" />
                Agent is thinking and executing tools...
              </div>
            )}

            {error && (
              <div className="p-3 rounded-lg border border-red-500/30 bg-red-500/10 font-mono text-xs text-red-400">
                {error}
              </div>
            )}

            <div ref={scrollEndRef} />
          </div>
        </div>

        {/* Input Composer */}
        <div className="p-3.5 border-t border-line bg-surface shrink-0">
          <div className="max-w-3xl mx-auto flex items-end gap-2 rounded-lg border border-line bg-canvas p-2 focus-within:border-accent transition-colors">
            <textarea
              rows={2}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault()
                  void handleSend()
                }
              }}
              placeholder="Message agent... (Enter to send, Shift+Enter for newline)"
              className="flex-1 bg-transparent px-2 py-1 text-xs text-fg placeholder:text-subtle focus:outline-none resize-none"
            />
            <button
              type="button"
              disabled={sending || !draft.trim()}
              onClick={() => void handleSend()}
              className="h-8 px-3 rounded-md bg-accent hover:bg-accent-hover text-accent-fg text-xs font-medium flex items-center gap-1.5 disabled:opacity-40 shrink-0"
            >
              {sending ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Send className="h-3.5 w-3.5" />}
              Send
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}
