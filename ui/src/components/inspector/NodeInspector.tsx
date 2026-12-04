import React, { useEffect, useState } from "react"
import { Trash2, X } from "lucide-react"
import type { McpRecipeInfo, SecretRefItem, SkillItem } from "../../types"
import { useWorkbenchStore } from "../../store/useWorkbenchStore"
import { CodeEditorField } from "./CodeEditorField"

interface NodeInspectorProps {
  mcpRecipes: Record<string, McpRecipeInfo>
  secrets: SecretRefItem[]
  skills: SkillItem[]
}

const INPUT_CLS =
  "w-full h-8 px-2.5 rounded-md border border-line bg-canvas text-xs text-fg placeholder:text-subtle focus:outline-none focus:border-accent transition-colors"
const SELECT_CLS =
  "w-full h-8 px-2 rounded-md border border-line bg-canvas text-xs text-fg focus:outline-none focus:border-accent transition-colors"
const TEXTAREA_CLS =
  "w-full p-2.5 rounded-md border border-line bg-canvas text-xs text-fg placeholder:text-subtle focus:outline-none focus:border-accent transition-colors resize-y"
const LABEL_CLS = "block text-[11px] font-medium text-muted mb-1"

export function NodeInspector({ mcpRecipes, secrets, skills }: NodeInspectorProps) {
  const {
    nodes,
    edges,
    selectedNodeId,
    selectedEdgeId,
    setSelectedNodeId,
    setSelectedEdgeId,
    updateNodeData,
    renameNode,
    deleteNode,
    updateEdgeData,
    deleteEdge,
    modelPresets,
  } = useWorkbenchStore()

  const selectedNode = nodes.find((n) => n.id === selectedNodeId) || null
  const selectedEdge = edges.find((e) => e.id === selectedEdgeId) || null

  const [idDraft, setIdDraft] = useState("")

  useEffect(() => {
    setIdDraft(selectedNode?.id || "")
  }, [selectedNode?.id])

  if (!selectedNode && !selectedEdge) {
    return (
      <div className="h-full flex flex-col items-center justify-center p-6 text-center bg-surface border-l border-line">
        <p className="text-xs font-medium text-muted">No selection</p>
        <p className="text-[11px] text-subtle mt-1 max-w-[200px]">
          Click any node or edge on the canvas to inspect and edit its configuration.
        </p>
      </div>
    )
  }

  // Edge Inspector
  if (selectedEdge) {
    const ed = selectedEdge.data || {}
    return (
      <div className="h-full flex flex-col bg-surface border-l border-line">
        <div className="h-11 px-4 border-b border-line flex items-center justify-between shrink-0">
          <div className="min-w-0">
            <span className="text-xs font-medium text-fg">Edge</span>
            <span className="ml-2 font-mono text-[10.5px] text-subtle">
              {selectedEdge.source} → {selectedEdge.target}
            </span>
          </div>
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() => deleteEdge(selectedEdge.id)}
              title="Delete edge"
              className="p-1.5 rounded hover:bg-hover text-muted hover:text-red-400"
            >
              <Trash2 className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => setSelectedEdgeId(null)}
              className="p-1.5 rounded hover:bg-hover text-muted"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        <div className="flex-1 overflow-y-auto p-4 space-y-4">
          <label className="flex items-center gap-2 text-xs text-fg cursor-pointer">
            <input
              type="checkbox"
              checked={Boolean(ed.is_default)}
              onChange={(e) => updateEdgeData(selectedEdge.id, { is_default: e.target.checked })}
              className="rounded border-line accent-accent"
            />
            Default fallback branch
          </label>

          {!ed.is_default && (
            <div className="space-y-3">
              <div>
                <label className={LABEL_CLS}>Condition field (JSON key)</label>
                <input
                  type="text"
                  value={ed.condition_field || ""}
                  onChange={(e) =>
                    updateEdgeData(selectedEdge.id, { condition_field: e.target.value })
                  }
                  placeholder="e.g. verdict or valid"
                  className={INPUT_CLS}
                />
              </div>
              <div>
                <label className={LABEL_CLS}>Expected value (eq)</label>
                <input
                  type="text"
                  value={ed.condition_value || ""}
                  onChange={(e) =>
                    updateEdgeData(selectedEdge.id, { condition_value: e.target.value })
                  }
                  placeholder="e.g. pass, fail, true"
                  className={INPUT_CLS}
                />
              </div>
            </div>
          )}

          <div className="pt-3 border-t border-line space-y-3">
            <label className="flex items-center gap-2 text-xs text-fg cursor-pointer">
              <input
                type="checkbox"
                checked={Boolean(ed.is_back_edge)}
                onChange={(e) => updateEdgeData(selectedEdge.id, { is_back_edge: e.target.checked })}
                className="rounded border-line accent-accent"
              />
              Back-edge (retry loop)
            </label>
            {ed.is_back_edge && (
              <div>
                <label className={LABEL_CLS}>Max traversals</label>
                <input
                  type="number"
                  min={1}
                  max={20}
                  value={ed.max_traversals || 2}
                  onChange={(e) =>
                    updateEdgeData(selectedEdge.id, { max_traversals: Number(e.target.value) || 2 })
                  }
                  className={INPUT_CLS}
                />
              </div>
            )}
          </div>
        </div>
      </div>
    )
  }

  // Node Inspector
  const d = selectedNode!.data
  const availableTools = Array.from(new Set(["fs", "shell", "web", ...Object.keys(mcpRecipes)]))
  const selectedToolRecipe = d.mcp_tool ? mcpRecipes[d.mcp_tool] : undefined
  const mcpOperations = selectedToolRecipe
    ? Object.keys(selectedToolRecipe.operations)
    : ["list_dir", "read", "write_file", "run_check"]

  return (
    <div className="h-full flex flex-col bg-surface border-l border-line">
      {/* Header */}
      <div className="h-11 px-4 border-b border-line flex items-center justify-between shrink-0">
        <div className="flex items-center gap-2 min-w-0">
          <span className="font-mono text-[10px] uppercase px-1.5 py-0.5 rounded bg-hover border border-line text-muted">
            {d.type}
          </span>
          <span className="text-xs font-medium text-fg truncate">{selectedNode!.id}</span>
        </div>
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => deleteNode(selectedNode!.id)}
            title="Delete node"
            className="p-1.5 rounded hover:bg-hover text-muted hover:text-red-400"
          >
            <Trash2 className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setSelectedNodeId(null)}
            className="p-1.5 rounded hover:bg-hover text-muted"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Body */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {/* Node ID */}
        <div>
          <label className={LABEL_CLS}>Node ID</label>
          <input
            type="text"
            value={idDraft}
            onChange={(e) => setIdDraft(e.target.value)}
            onBlur={() => renameNode(selectedNode!.id, idDraft)}
            onKeyDown={(e) => {
              if (e.key === "Enter") renameNode(selectedNode!.id, idDraft)
            }}
            className={`${INPUT_CLS} font-mono`}
          />
        </div>

        {/* AGENT */}
        {d.type === "agent" && (
          <>
            <div className="grid grid-cols-2 gap-2.5">
              <div>
                <label className={LABEL_CLS}>Profile</label>
                <input
                  type="text"
                  value={d.profile}
                  onChange={(e) => updateNodeData(selectedNode!.id, { profile: e.target.value })}
                  className={INPUT_CLS}
                />
              </div>
              <div>
                <label className={LABEL_CLS}>Max Steps</label>
                <input
                  type="number"
                  min={1}
                  max={100}
                  value={d.max_iterations}
                  onChange={(e) =>
                    updateNodeData(selectedNode!.id, {
                      max_iterations: Number(e.target.value) || 30,
                    })
                  }
                  className={INPUT_CLS}
                />
              </div>
            </div>

            <div>
              <label className={LABEL_CLS}>Model Preset</label>
              <select
                value={`${d.provider}::${d.model}`}
                onChange={(e) => {
                  const [provider, model] = e.target.value.split("::")
                  if (provider && model) {
                    updateNodeData(selectedNode!.id, { provider, model })
                  }
                }}
                className={SELECT_CLS}
              >
                {modelPresets.map((m) => (
                  <option key={`${m.provider}::${m.id}`} value={`${m.provider}::${m.id}`}>
                    {m.label}
                  </option>
                ))}
                {!modelPresets.some((m) => m.provider === d.provider && m.id === d.model) && (
                  <option value={`${d.provider}::${d.model}`}>
                    {d.provider} · {d.model}
                  </option>
                )}
              </select>
            </div>

            <div className="grid grid-cols-2 gap-2.5">
              <div>
                <label className={LABEL_CLS}>Provider</label>
                <input
                  type="text"
                  value={d.provider}
                  onChange={(e) => updateNodeData(selectedNode!.id, { provider: e.target.value })}
                  className={`${INPUT_CLS} font-mono`}
                />
              </div>
              <div>
                <label className={LABEL_CLS}>Model ID</label>
                <input
                  type="text"
                  value={d.model}
                  onChange={(e) => updateNodeData(selectedNode!.id, { model: e.target.value })}
                  className={`${INPUT_CLS} font-mono`}
                />
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2.5">
              <div>
                <label className={LABEL_CLS}>Credentials Ref</label>
                <select
                  value={d.credentials_ref || ""}
                  onChange={(e) =>
                    updateNodeData(selectedNode!.id, {
                      credentials_ref: e.target.value || undefined,
                    })
                  }
                  className={SELECT_CLS}
                >
                  <option value="">Auto-match by provider</option>
                  {secrets.map((s) => (
                    <option key={s.credentials_ref} value={s.credentials_ref}>
                      {s.credentials_ref}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className={LABEL_CLS}>Approval Mode</label>
                <select
                  value={d.approval_mode}
                  onChange={(e) =>
                    updateNodeData(selectedNode!.id, {
                      approval_mode: e.target.value as typeof d.approval_mode,
                    })
                  }
                  className={SELECT_CLS}
                >
                  <option value="autonomous">autonomous</option>
                  <option value="destructive_only">destructive_only</option>
                  <option value="strict">strict</option>
                </select>
              </div>
            </div>

            {/* Flags */}
            <div className="space-y-1.5 pt-1">
              <label className="flex items-center gap-2 text-xs text-fg cursor-pointer">
                <input
                  type="checkbox"
                  checked={Boolean(d.is_planner)}
                  onChange={(e) => updateNodeData(selectedNode!.id, { is_planner: e.target.checked })}
                  className="accent-accent"
                />
                Planner node (architecture & contract)
              </label>
              <label className="flex items-center gap-2 text-xs text-fg cursor-pointer">
                <input
                  type="checkbox"
                  checked={Boolean(d.allow_skill_learning)}
                  onChange={(e) =>
                    updateNodeData(selectedNode!.id, { allow_skill_learning: e.target.checked })
                  }
                  className="accent-accent"
                />
                Allow skill learning
              </label>
              <label className="flex items-center gap-2 text-xs text-fg cursor-pointer">
                <input
                  type="checkbox"
                  checked={Boolean(d.allow_ask_human)}
                  onChange={(e) =>
                    updateNodeData(selectedNode!.id, { allow_ask_human: e.target.checked })
                  }
                  className="accent-accent"
                />
                Allow ask human (HITL)
              </label>
              <label className="flex items-center gap-2 text-xs text-fg cursor-pointer">
                <input
                  type="checkbox"
                  checked={Boolean(d.allow_spawn_subagents)}
                  onChange={(e) =>
                    updateNodeData(selectedNode!.id, {
                      allow_spawn_subagents: e.target.checked,
                    })
                  }
                  className="accent-accent"
                />
                Allow spawn subagents
              </label>
            </div>

            {/* MCP Tools */}
            <div>
              <label className={LABEL_CLS}>MCP Tools</label>
              <div className="flex flex-wrap gap-1.5">
                {availableTools.map((tool) => {
                  const active = (d.tools || []).includes(tool)
                  return (
                    <button
                      key={tool}
                      type="button"
                      onClick={() => {
                        const next = active
                          ? d.tools.filter((t) => t !== tool)
                          : [...d.tools, tool]
                        updateNodeData(selectedNode!.id, { tools: next })
                      }}
                      className={`px-2 py-1 rounded text-[11px] font-mono border transition-colors ${
                        active
                          ? "border-accent bg-accent-soft text-accent"
                          : "border-line bg-canvas text-muted hover:text-fg"
                      }`}
                    >
                      {tool}
                    </button>
                  )
                })}
              </div>
            </div>

            {skills.length > 0 && (
              <div>
                <label className={LABEL_CLS}>Skills</label>
                <div className="flex flex-wrap gap-1.5">
                  {skills.map((sk) => {
                    const active = (d.skills || []).includes(sk.slug)
                    return (
                      <button
                        key={sk.skill_id}
                        type="button"
                        onClick={() => {
                          const next = active
                            ? d.skills.filter((s) => s !== sk.slug)
                            : [...d.skills, sk.slug]
                          updateNodeData(selectedNode!.id, { skills: next })
                        }}
                        className={`px-2 py-1 rounded text-[11px] font-mono border transition-colors ${
                          active
                            ? "border-accent bg-accent-soft text-accent"
                            : "border-line bg-canvas text-muted hover:text-fg"
                        }`}
                      >
                        {sk.slug}
                      </button>
                    )
                  })}
                </div>
              </div>
            )}

            <div>
              <label className={LABEL_CLS}>Role Instructions</label>
              <textarea
                rows={3}
                value={d.role_instructions}
                onChange={(e) =>
                  updateNodeData(selectedNode!.id, { role_instructions: e.target.value })
                }
                placeholder="System persona and responsibilities..."
                className={TEXTAREA_CLS}
              />
            </div>

            <div>
              <label className={LABEL_CLS}>Task Instructions</label>
              <textarea
                rows={4}
                value={d.task_instructions}
                onChange={(e) =>
                  updateNodeData(selectedNode!.id, { task_instructions: e.target.value })
                }
                placeholder="Specific step goal or deliverables..."
                className={TEXTAREA_CLS}
              />
            </div>
          </>
        )}

        {/* HTTP */}
        {d.type === "http" && (
          <>
            <div className="grid grid-cols-3 gap-2">
              <div>
                <label className={LABEL_CLS}>Method</label>
                <select
                  value={d.http_method || "GET"}
                  onChange={(e) =>
                    updateNodeData(selectedNode!.id, {
                      http_method: e.target.value as typeof d.http_method,
                    })
                  }
                  className={SELECT_CLS}
                >
                  {["GET", "POST", "PUT", "PATCH", "DELETE"].map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
              </div>
              <div className="col-span-2">
                <label className={LABEL_CLS}>Credentials Ref</label>
                <select
                  value={d.credentials_ref || ""}
                  onChange={(e) =>
                    updateNodeData(selectedNode!.id, {
                      credentials_ref: e.target.value || undefined,
                    })
                  }
                  className={SELECT_CLS}
                >
                  <option value="">None</option>
                  {secrets.map((s) => (
                    <option key={s.credentials_ref} value={s.credentials_ref}>
                      {s.credentials_ref}
                    </option>
                  ))}
                </select>
              </div>
            </div>
            <div>
              <label className={LABEL_CLS}>URL (supports {"{{ input.* }}"})</label>
              <input
                type="text"
                value={d.http_url || ""}
                onChange={(e) => updateNodeData(selectedNode!.id, { http_url: e.target.value })}
                className={`${INPUT_CLS} font-mono`}
              />
            </div>
            {d.http_method !== "GET" && (
              <div>
                <label className={LABEL_CLS}>JSON Body</label>
                <CodeEditorField
                  language="json"
                  value={d.http_body_json || "{}"}
                  onChange={(v) => updateNodeData(selectedNode!.id, { http_body_json: v })}
                />
              </div>
            )}
          </>
        )}

        {/* MCP CALL */}
        {d.type === "mcp_call" && (
          <>
            <div className="grid grid-cols-2 gap-2.5">
              <div>
                <label className={LABEL_CLS}>Tool</label>
                <select
                  value={d.mcp_tool || "fs"}
                  onChange={(e) => updateNodeData(selectedNode!.id, { mcp_tool: e.target.value })}
                  className={SELECT_CLS}
                >
                  {availableTools.map((t) => (
                    <option key={t} value={t}>
                      {t}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className={LABEL_CLS}>Operation</label>
                <select
                  value={d.mcp_operation || mcpOperations[0]}
                  onChange={(e) =>
                    updateNodeData(selectedNode!.id, { mcp_operation: e.target.value })
                  }
                  className={SELECT_CLS}
                >
                  {mcpOperations.map((op) => (
                    <option key={op} value={op}>
                      {op}
                    </option>
                  ))}
                </select>
              </div>
            </div>
            <div>
              <label className={LABEL_CLS}>Arguments (JSON)</label>
              <CodeEditorField
                language="json"
                value={d.mcp_args_json || "{}"}
                onChange={(v) => updateNodeData(selectedNode!.id, { mcp_args_json: v })}
              />
            </div>
          </>
        )}

        {/* CODE & FOR_EACH */}
        {(d.type === "code" || d.type === "for_each") && (
          <>
            {d.type === "for_each" && (
              <div className="grid grid-cols-2 gap-2.5">
                <div>
                  <label className={LABEL_CLS}>Items Field</label>
                  <input
                    type="text"
                    value={d.foreach_items_field || "items"}
                    onChange={(e) =>
                      updateNodeData(selectedNode!.id, { foreach_items_field: e.target.value })
                    }
                    className={`${INPUT_CLS} font-mono`}
                  />
                </div>
                <div>
                  <label className={LABEL_CLS}>Mode</label>
                  <select
                    value={d.foreach_mode || "code"}
                    onChange={(e) =>
                      updateNodeData(selectedNode!.id, {
                        foreach_mode: e.target.value as typeof d.foreach_mode,
                      })
                    }
                    className={SELECT_CLS}
                  >
                    <option value="code">code</option>
                    <option value="http">http</option>
                    <option value="mcp_call">mcp_call</option>
                  </select>
                </div>
              </div>
            )}

            {(d.type === "code" || d.foreach_mode === "code") && (
              <>
                <div>
                  <label className={LABEL_CLS}>Language</label>
                  <select
                    value={d.code_language || "python"}
                    onChange={(e) =>
                      updateNodeData(selectedNode!.id, {
                        code_language: e.target.value as "python" | "node",
                      })
                    }
                    className={SELECT_CLS}
                  >
                    <option value="python">Python</option>
                    <option value="node">Node.js</option>
                  </select>
                </div>
                <div>
                  <label className={LABEL_CLS}>Script (set `result = ...`)</label>
                  <CodeEditorField
                    language={d.code_language === "node" ? "plain" : "python"}
                    height="200px"
                    value={d.code_script || ""}
                    onChange={(v) => updateNodeData(selectedNode!.id, { code_script: v })}
                  />
                </div>
              </>
            )}

            {d.type === "for_each" && d.foreach_mode === "http" && (
              <div>
                <label className={LABEL_CLS}>Per-item URL (use {"{{ item }}"})</label>
                <input
                  type="text"
                  value={d.http_url || ""}
                  onChange={(e) => updateNodeData(selectedNode!.id, { http_url: e.target.value })}
                  className={`${INPUT_CLS} font-mono`}
                />
              </div>
            )}
          </>
        )}

        {/* HUMAN GATE */}
        {d.type === "human_gate" && (
          <div>
            <label className={LABEL_CLS}>Approval Prompt</label>
            <textarea
              rows={4}
              value={d.gate_prompt || ""}
              onChange={(e) => updateNodeData(selectedNode!.id, { gate_prompt: e.target.value })}
              className={TEXTAREA_CLS}
            />
          </div>
        )}

        {/* MODEL INFER */}
        {d.type === "model_infer" && (
          <>
            <div className="grid grid-cols-2 gap-2.5">
              <div>
                <label className={LABEL_CLS}>Driver</label>
                <select
                  value={d.infer_driver || "diffusers_http"}
                  onChange={(e) =>
                    updateNodeData(selectedNode!.id, { infer_driver: e.target.value })
                  }
                  className={SELECT_CLS}
                >
                  {[
                    "diffusers_http",
                    "comfyui",
                    "ollama",
                    "openai_compat",
                    "python_local",
                    "custom_http",
                  ].map((drv) => (
                    <option key={drv} value={drv}>
                      {drv}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className={LABEL_CLS}>Task</label>
                <select
                  value={d.infer_task || "image_generate"}
                  onChange={(e) =>
                    updateNodeData(selectedNode!.id, {
                      infer_task: e.target.value as typeof d.infer_task,
                    })
                  }
                  className={SELECT_CLS}
                >
                  {[
                    "image_generate",
                    "image_edit",
                    "audio_tts",
                    "audio_stt",
                    "video_generate",
                    "embedding",
                    "text",
                    "custom",
                  ].map((t) => (
                    <option key={t} value={t}>
                      {t}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2.5">
              <div>
                <label className={LABEL_CLS}>Model</label>
                <input
                  type="text"
                  value={d.infer_model || ""}
                  onChange={(e) => updateNodeData(selectedNode!.id, { infer_model: e.target.value })}
                  className={`${INPUT_CLS} font-mono`}
                />
              </div>
              <div>
                <label className={LABEL_CLS}>Output Dir</label>
                <input
                  type="text"
                  value={d.infer_output_dir || "assets"}
                  onChange={(e) =>
                    updateNodeData(selectedNode!.id, { infer_output_dir: e.target.value })
                  }
                  className={`${INPUT_CLS} font-mono`}
                />
              </div>
            </div>

            <div>
              <label className={LABEL_CLS}>Endpoint URL / Local Script</label>
              <input
                type="text"
                value={d.infer_endpoint || ""}
                onChange={(e) =>
                  updateNodeData(selectedNode!.id, { infer_endpoint: e.target.value })
                }
                placeholder="http://127.0.0.1:7860/generate"
                className={`${INPUT_CLS} font-mono`}
              />
            </div>

            <div>
              <label className={LABEL_CLS}>Parameters (JSON)</label>
              <CodeEditorField
                language="json"
                value={d.infer_params_json || "{}"}
                onChange={(v) => updateNodeData(selectedNode!.id, { infer_params_json: v })}
              />
            </div>
          </>
        )}

        {/* MERGE */}
        {d.type === "merge" && (
          <div className="grid grid-cols-2 gap-2.5">
            <div>
              <label className={LABEL_CLS}>Strategy</label>
              <select
                value={d.strategy || "reducer"}
                onChange={(e) =>
                  updateNodeData(selectedNode!.id, {
                    strategy: e.target.value as typeof d.strategy,
                  })
                }
                className={SELECT_CLS}
              >
                <option value="reducer">reducer</option>
                <option value="all">all</option>
                <option value="first_success">first_success</option>
              </select>
            </div>
            <div>
              <label className={LABEL_CLS}>Reducer</label>
              <input
                type="text"
                value={d.reducer || "concat_lists"}
                onChange={(e) => updateNodeData(selectedNode!.id, { reducer: e.target.value })}
                className={`${INPUT_CLS} font-mono`}
              />
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
