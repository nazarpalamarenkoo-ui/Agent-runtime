import React from "react"
import {
  Activity,
  Brain,
  GitBranch,
  Hand,
  MessageSquare,
  Moon,
  Plug,
  Sparkles,
  Sun,
} from "lucide-react"
import { useWorkbenchStore, type WorkbenchView } from "../../store/useWorkbenchStore"
import { cn } from "../../lib/cn"

interface LeftRailProps {
  pendingApprovalsCount: number
}

const NAV_ITEMS: Array<{
  id: WorkbenchView
  label: string
  icon: React.ComponentType<{ className?: string }>
}> = [
  { id: "canvas", label: "Workflow Canvas", icon: GitBranch },
  { id: "chat", label: "Agent Chat", icon: MessageSquare },
  { id: "runs", label: "Runs & Inspector", icon: Activity },
  { id: "hitl", label: "HITL Approvals", icon: Hand },
  { id: "mcp", label: "MCP & Secrets", icon: Plug },
  { id: "memory", label: "Memory & Skills", icon: Brain },
  { id: "upgrade", label: "Runtime Self-Upgrade", icon: Sparkles },
]

export function LeftRail({ pendingApprovalsCount }: LeftRailProps) {
  const { activeView, setActiveView, theme, toggleTheme } = useWorkbenchStore()

  return (
    <aside className="w-12 shrink-0 border-r border-line bg-surface flex flex-col items-center py-2.5 justify-between select-none">
      <div className="flex flex-col items-center gap-1.5">
        {/* Brand mark */}
        <div
          title="Agent Runtime Workbench"
          className="h-8 w-8 rounded-lg bg-accent text-accent-fg font-mono text-xs font-semibold flex items-center justify-center mb-2"
        >
          AR
        </div>

        {NAV_ITEMS.map((item) => {
          const Icon = item.icon
          const active = activeView === item.id
          return (
            <button
              key={item.id}
              type="button"
              title={item.label}
              onClick={() => setActiveView(item.id)}
              className={cn(
                "relative h-8 w-8 rounded-md flex items-center justify-center transition-colors",
                active
                  ? "bg-accent-soft text-accent"
                  : "text-muted hover:text-fg hover:bg-hover",
              )}
            >
              <Icon className="h-4 w-4" />
              {item.id === "hitl" && pendingApprovalsCount > 0 && (
                <span className="absolute -top-0.5 -right-0.5 h-3.5 min-w-[14px] px-1 rounded-full bg-red-500 text-[9px] font-mono text-white flex items-center justify-center">
                  {pendingApprovalsCount}
                </span>
              )}
            </button>
          )
        })}
      </div>

      <div className="flex flex-col items-center gap-1.5">
        <button
          type="button"
          onClick={toggleTheme}
          title={theme === "dark" ? "Switch to Light Mode" : "Switch to Dark Mode"}
          className="h-8 w-8 rounded-md text-muted hover:text-fg hover:bg-hover flex items-center justify-center transition-colors"
        >
          {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
        </button>
      </div>
    </aside>
  )
}
