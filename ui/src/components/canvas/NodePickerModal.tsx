import React, { useEffect, useRef, useState } from "react"
import { Search, X } from "lucide-react"
import {
  NODE_CATALOG,
  NODE_CATEGORY_LABELS,
  type NodeCatalogEntry,
} from "../../lib/workflowTypes"
import type { BuilderNodeType } from "../../types"

interface NodePickerModalProps {
  open: boolean
  onClose: () => void
  onSelect: (type: BuilderNodeType) => void
}

const CATEGORY_ORDER: NodeCatalogEntry["category"][] = [
  "agents",
  "automation",
  "models",
  "core",
]

export function NodePickerModal({ open, onClose, onSelect }: NodePickerModalProps) {
  const [query, setQuery] = useState("")
  const inputRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    if (open) {
      setQuery("")
      setTimeout(() => inputRef.current?.focus(), 20)
    }
  }, [open])

  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose()
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [open, onClose])

  if (!open) return null

  const q = query.trim().toLowerCase()
  const filtered = NODE_CATALOG.filter(
    (item) =>
      !q ||
      item.label.toLowerCase().includes(q) ||
      item.type.toLowerCase().includes(q) ||
      item.description.toLowerCase().includes(q),
  )

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center pt-[12vh] bg-black/45 backdrop-blur-[1px]"
      onClick={onClose}
    >
      <div
        className="w-full max-w-lg rounded-xl border border-line bg-surface shadow-2xl overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center gap-2.5 px-3.5 py-2.5 border-b border-line">
          <Search className="h-4 w-4 text-subtle shrink-0" />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search nodes (agent, http, code, model_infer, for_each...)"
            className="flex-1 bg-transparent text-sm text-fg placeholder:text-subtle focus:outline-none"
          />
          <button
            type="button"
            onClick={onClose}
            className="p-1 rounded hover:bg-hover text-muted"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>

        <div className="max-h-[420px] overflow-y-auto p-2 space-y-3">
          {CATEGORY_ORDER.map((cat) => {
            const items = filtered.filter((i) => i.category === cat)
            if (items.length === 0) return null
            return (
              <div key={cat}>
                <div className="px-2 py-1 font-mono text-[10px] uppercase tracking-wider text-subtle">
                  {NODE_CATEGORY_LABELS[cat]}
                </div>
                <div className="grid grid-cols-1 gap-0.5">
                  {items.map((item) => (
                    <button
                      key={item.type}
                      type="button"
                      onClick={() => {
                        onSelect(item.type)
                        onClose()
                      }}
                      className="w-full text-left px-2.5 py-2 rounded-lg hover:bg-hover flex items-center justify-between gap-3 transition-colors group"
                    >
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <span className="text-[13px] font-medium text-fg group-hover:text-accent transition-colors">
                            {item.label}
                          </span>
                          <span className="font-mono text-[10px] text-subtle">
                            {item.type}
                          </span>
                        </div>
                        <p className="text-[11.5px] text-muted truncate mt-0.5">
                          {item.description}
                        </p>
                      </div>
                      <span className="font-mono text-[10px] px-1.5 py-0.5 rounded border border-line bg-canvas text-subtle shrink-0">
                        {item.shortLabel}
                      </span>
                    </button>
                  ))}
                </div>
              </div>
            )
          })}
          {filtered.length === 0 && (
            <div className="py-8 text-center text-xs text-muted">
              No matching node types.
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
