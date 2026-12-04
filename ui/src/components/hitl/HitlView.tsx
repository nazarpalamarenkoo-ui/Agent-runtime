import React, { useState } from "react"
import { AlertTriangle, Check, X } from "lucide-react"
import type { PendingApproval, RunDetail, SecretRefItem } from "../../types"
import { CodeEditorField } from "../inspector/CodeEditorField"

interface HitlViewProps {
  runDetail: RunDetail | null
  modelPresets?: Array<{ id: string; provider: string; label: string }>
  secrets?: SecretRefItem[]
  drafts: Record<string, { feedback: string; modifiedArgs: string }>
  onUpdateDraft: (key: string, next: { feedback: string; modifiedArgs: string }) => void
  onApprove: (
    req: PendingApproval,
    feedback: string,
    modifiedArgsJson: string,
    useModified: boolean,
  ) => Promise<void>
  onReject: (req: PendingApproval, comment: string) => Promise<void>
  onResolveIndeterminate: (
    nodeId: string,
    iteration: number,
    action: "retry" | "completed" | "skip",
  ) => Promise<void>
  busy: boolean
}

export function HitlView({
  runDetail,
  drafts,
  onUpdateDraft,
  onApprove,
  onReject,
  onResolveIndeterminate,
  busy,
}: HitlViewProps) {
  const [expandedJson, setExpandedJson] = useState<Record<string, boolean>>({})

  if (!runDetail) {
    return (
      <div className="max-w-4xl mx-auto rounded-lg border border-dashed border-line p-10 text-center">
        <p className="text-xs font-medium text-fg">No active run</p>
        <p className="text-[11.5px] text-muted mt-1">
          Start a workflow or select a run to manage human-in-the-loop approvals.
        </p>
      </div>
    )
  }

  const approvals = runDetail.pending_approvals || []
  const indeterminates = (runDetail.nodes || []).filter((n) => n.status === "indeterminate")

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      <div className="pb-4 border-b border-line">
        <h2 className="text-base font-semibold text-fg">Human-in-the-Loop Approvals</h2>
        <p className="text-xs text-muted mt-1">
          Approve, steer with feedback, modify tool arguments, or resolve indeterminate nodes for{" "}
          <span className="font-mono text-fg">{runDetail.run.run_id}</span>.
        </p>
      </div>

      {approvals.length === 0 && indeterminates.length === 0 && (
        <div className="rounded-lg border border-line bg-surface p-8 text-center">
          <p className="text-xs font-medium text-fg">All clear</p>
          <p className="text-[11.5px] text-muted mt-1">
            No pending approvals or indeterminate states for this run.
          </p>
        </div>
      )}

      {/* Pending Approvals */}
      {approvals.map((req, idx) => {
        const key = `${req.node_id}:${req.iteration}:${req.call_id || idx}`
        const defaultArgs = JSON.stringify(req.arguments || {}, null, 2)
        const draft = drafts[key] || { feedback: "", modifiedArgs: defaultArgs }
        const editArgs = Boolean(expandedJson[key])

        return (
          <div
            key={key}
            className="rounded-lg border border-line bg-surface p-4 space-y-4"
          >
            <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-line">
              <div className="flex items-center gap-2">
                <span className="font-mono text-xs font-medium text-fg">{req.node_id}</span>
                {req.tool && (
                  <span className="font-mono text-[11px] px-2 py-0.5 rounded bg-hover border border-line text-muted">
                    {req.tool}.{req.operation}
                  </span>
                )}
                {req.effect && (
                  <span className="font-mono text-[10px] uppercase px-1.5 py-0.5 rounded bg-red-500/10 text-red-400">
                    {req.effect}
                  </span>
                )}
              </div>
              <span className="font-mono text-[11px] text-subtle">
                iter {req.iteration} · attempt {req.attempt}
              </span>
            </div>

            {req.reason && (
              <p className="text-xs text-fg bg-canvas border border-line rounded-md p-3">
                {req.reason}
              </p>
            )}

            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-medium text-muted">Tool Arguments</span>
                <label className="flex items-center gap-1.5 text-[11px] text-muted cursor-pointer">
                  <input
                    type="checkbox"
                    checked={editArgs}
                    onChange={(e) =>
                      setExpandedJson((prev) => ({ ...prev, [key]: e.target.checked }))
                    }
                    className="accent-accent"
                  />
                  Modify arguments before approving
                </label>
              </div>
              <CodeEditorField
                language="json"
                height="150px"
                readOnly={!editArgs}
                value={draft.modifiedArgs}
                onChange={(v) => onUpdateDraft(key, { ...draft, modifiedArgs: v })}
              />
            </div>

            <div>
              <label className="block text-[11px] font-medium text-muted mb-1">
                Operator Steering Feedback (optional — skips write and redirects agent if set)
              </label>
              <textarea
                rows={2}
                value={draft.feedback}
                onChange={(e) => onUpdateDraft(key, { ...draft, feedback: e.target.value })}
                placeholder="e.g. Use PostgreSQL instead of SQLite, or change the endpoint path..."
                className="w-full p-2.5 rounded-md border border-line bg-canvas text-xs text-fg placeholder:text-subtle focus:outline-none focus:border-accent"
              />
            </div>

            <div className="flex items-center justify-end gap-2 pt-2 border-t border-line">
              <button
                type="button"
                disabled={busy}
                onClick={() => void onReject(req, draft.feedback)}
                className="h-8 px-3 rounded-md border border-line hover:bg-red-500/10 text-xs text-red-400 flex items-center gap-1.5 disabled:opacity-50"
              >
                <X className="h-3.5 w-3.5" />
                Reject
              </button>
              <button
                type="button"
                disabled={busy}
                onClick={() =>
                  void onApprove(req, draft.feedback, draft.modifiedArgs, editArgs)
                }
                className="h-8 px-4 rounded-md bg-accent hover:bg-accent-hover text-accent-fg text-xs font-medium flex items-center gap-1.5 disabled:opacity-50"
              >
                <Check className="h-3.5 w-3.5" />
                {draft.feedback.trim() && !editArgs ? "Send Steering Feedback" : "Approve"}
              </button>
            </div>
          </div>
        )
      })}

      {/* Indeterminate Nodes */}
      {indeterminates.length > 0 && (
        <div className="space-y-3">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-muted flex items-center gap-1.5">
            <AlertTriangle className="h-3.5 w-3.5 text-orange-400" />
            Indeterminate Nodes ({indeterminates.length})
          </h3>
          {indeterminates.map((n) => (
            <div
              key={`${n.key.node_id}:${n.key.iteration}`}
              className="rounded-lg border border-orange-500/30 bg-surface p-4 flex flex-wrap items-center justify-between gap-3"
            >
              <div>
                <div className="font-mono text-xs font-medium text-fg">
                  {n.key.node_id} (iter {n.key.iteration})
                </div>
                <p className="text-[11.5px] text-muted mt-0.5">
                  Side-effect outcome was interrupted before completion. Choose how to reconcile.
                </p>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={busy}
                  onClick={() =>
                    void onResolveIndeterminate(n.key.node_id, n.key.iteration, "retry")
                  }
                  className="h-7 px-2.5 rounded-md border border-line hover:bg-hover text-xs text-fg disabled:opacity-50"
                >
                  Retry
                </button>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() =>
                    void onResolveIndeterminate(n.key.node_id, n.key.iteration, "completed")
                  }
                  className="h-7 px-2.5 rounded-md border border-line hover:bg-hover text-xs text-emerald-400 disabled:opacity-50"
                >
                  Mark Succeeded
                </button>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() =>
                    void onResolveIndeterminate(n.key.node_id, n.key.iteration, "skip")
                  }
                  className="h-7 px-2.5 rounded-md border border-line hover:bg-hover text-xs text-red-400 disabled:opacity-50"
                >
                  Skip / Mark Failed
                </button>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
