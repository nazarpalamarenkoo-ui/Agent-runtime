import React, { useCallback, useEffect, useMemo, useState } from "react"
import {
  Background,
  BackgroundVariant,
  Controls,
  MiniMap,
  Panel,
  ReactFlow,
  ReactFlowProvider,
  useReactFlow,
  type NodeTypes,
} from "@xyflow/react"
import "@xyflow/react/dist/style.css"
import {
  LayoutGrid,
  Play,
  Plus,
  RotateCcw,
  Sparkles,
  Loader2,
} from "lucide-react"
import type { McpRecipeInfo, RunDetail, RuntimeEvent, SecretRefItem } from "../../types"
import { useWorkbenchStore } from "../../store/useWorkbenchStore"
import { extractNodeLiveActions } from "../../lib/liveActivity"
import {
  compilePipelineSpec,
  importSpecToGraph,
  resolveCredentialForProvider,
} from "../../lib/specCompiler"
import { WorkflowNode, type WorkflowFlowNode } from "./WorkflowNode"
import { NodePickerModal } from "./NodePickerModal"

interface WorkflowCanvasProps {
  workspace: string
  mcpRecipes: Record<string, McpRecipeInfo>
  secrets: SecretRefItem[]
  runDetail: RunDetail | null
  events: RuntimeEvent[]
  busy: boolean
  onStartRun: (
    spec: Record<string, unknown>,
    schemas: Record<string, unknown>,
    runInput: Record<string, unknown>,
  ) => Promise<void>
}

function WorkflowCanvasInner({
  workspace,
  mcpRecipes,
  secrets,
  runDetail,
  events,
  busy,
  onStartRun,
}: WorkflowCanvasProps) {
  const {
    nodes,
    edges,
    pipelineId,
    taskPrompt,
    setTaskPrompt,
    onNodesChange,
    onEdgesChange,
    onConnect,
    addNode,
    setSelectedNodeId,
    setSelectedEdgeId,
    runAutoLayout,
    resetGraph,
    setGraph,
    setDrawerTab,
    modelPresets,
  } = useWorkbenchStore()

  const { fitView } = useReactFlow()
  const [pickerOpen, setPickerOpen] = useState(false)
  const [generating, setGenerating] = useState(false)
  const [genError, setGenError] = useState<string | null>(null)

  const recenter = useCallback(() => {
    requestAnimationFrame(() => {
      void fitView({ padding: 0.28, maxZoom: 1.05, duration: 180 })
    })
  }, [fitView])

  useEffect(() => {
    const t = setTimeout(recenter, 60)
    return () => clearTimeout(t)
  }, [recenter])

  const nodeTypes: NodeTypes = useMemo(() => ({ workflowNode: WorkflowNode }), [])

  // Merge live run status + current action onto nodes
  const decoratedNodes: WorkflowFlowNode[] = useMemo(() => {
    const statusByNode = new Map<string, string>()
    if (runDetail?.nodes) {
      for (const n of runDetail.nodes) {
        statusByNode.set(n.key.node_id, n.status)
      }
    }
    const actionByNode = extractNodeLiveActions(events)
    return nodes.map((n) => ({
      ...n,
      type: "workflowNode",
      data: {
        ...n.data,
        liveStatus: statusByNode.get(n.id),
        liveAction: actionByNode.get(n.id),
      },
    }))
  }, [nodes, runDetail, events])

  const handleRun = useCallback(async () => {
    const { spec, schemas } = compilePipelineSpec({
      pipelineId,
      nodes,
      edges,
      mcpRecipes,
      secrets,
    })
    setDrawerTab("live")
    await onStartRun(spec, schemas, {
      task: taskPrompt.trim() || "Execute workflow",
      prompt: taskPrompt.trim() || "Execute workflow",
    })
  }, [pipelineId, nodes, edges, mcpRecipes, secrets, taskPrompt, onStartRun, setDrawerTab])

  const handleGeneratePipeline = useCallback(async () => {
    if (!taskPrompt.trim()) {
      setGenError("Enter a task prompt first to generate a pipeline.")
      return
    }
    setGenerating(true)
    setGenError(null)
    try {
      const firstAgent = nodes.find((n) => n.data.type === "agent")
      const selProvider = firstAgent?.data.provider || "groq"
      const selModel = firstAgent?.data.model || "qwen/qwen3.8-27b"
      const credRef = resolveCredentialForProvider(selProvider, secrets, firstAgent?.data.credentials_ref)
      const r = await fetch("/v1/pipelines/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt: taskPrompt.trim(),
          workspace: workspace.trim() || undefined,
          selected_provider: selProvider,
          selected_model: selModel,
          credentials_ref: credRef || "live_key",
          model_presets: modelPresets,
        }),
      })
      const d = await r.json()
      if (!r.ok || !d.spec) {
        setGenError(d?.error?.message || "Pipeline generation failed")
        return
      }
      const imported = importSpecToGraph(d.spec)
      setGraph(imported.pipelineId, imported.nodes, imported.edges)
      recenter()
    } catch (err) {
      setGenError(String(err))
    } finally {
      setGenerating(false)
    }
  }, [taskPrompt, workspace, nodes, secrets, modelPresets, setGraph, recenter])

  return (
    <div className="relative h-full w-full bg-canvas">
      <ReactFlow
        nodes={decoratedNodes}
        edges={edges}
        nodeTypes={nodeTypes}
        onNodesChange={onNodesChange}
        onEdgesChange={onEdgesChange}
        onConnect={onConnect}
        onNodeClick={(_, node) => setSelectedNodeId(node.id)}
        onEdgeClick={(_, edge) => setSelectedEdgeId(edge.id)}
        onPaneClick={() => {
          setSelectedNodeId(null)
          setSelectedEdgeId(null)
        }}
        fitView
        fitViewOptions={{ padding: 0.28, maxZoom: 1.05 }}
        defaultEdgeOptions={{
          type: "smoothstep",
        }}
        proOptions={{ hideAttribution: true }}
      >
        <Background
          variant={BackgroundVariant.Dots}
          gap={20}
          size={1}
          color="var(--dot-color)"
        />
        <Controls position="bottom-left" showInteractive={false} />
        <MiniMap
          position="bottom-right"
          pannable
          zoomable
          nodeColor="var(--border-strong)"
          maskColor="rgba(0, 0, 0, 0.14)"
        />

        {/* Top-left crisp action bar */}
        <Panel position="top-left" className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setPickerOpen(true)}
            className="h-8 px-2.5 rounded-md border border-line bg-surface hover:bg-hover text-xs font-medium text-fg flex items-center gap-1.5 shadow-sm transition-colors"
          >
            <Plus className="h-3.5 w-3.5 text-accent" />
            Add node
          </button>

          <button
            type="button"
            onClick={() => {
              runAutoLayout()
              recenter()
            }}
            title="Auto-layout graph"
            className="h-8 px-2.5 rounded-md border border-line bg-surface hover:bg-hover text-xs text-muted hover:text-fg flex items-center gap-1.5 shadow-sm transition-colors"
          >
            <LayoutGrid className="h-3.5 w-3.5" />
            Tidy
          </button>

          <button
            type="button"
            onClick={() => {
              resetGraph()
              recenter()
            }}
            title="Reset to default workflow"
            className="h-8 px-2 rounded-md border border-line bg-surface hover:bg-hover text-xs text-muted hover:text-fg flex items-center shadow-sm transition-colors"
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>
        </Panel>

        {/* Top-center restrained prompt & Run bar */}
        <Panel position="top-center" className="w-full max-w-xl px-4">
          <div className="flex items-center gap-1.5 rounded-lg border border-line bg-surface/95 backdrop-blur px-2 py-1.5 shadow-sm">
            <input
              type="text"
              value={taskPrompt}
              onChange={(e) => setTaskPrompt(e.target.value)}
              onKeyDown={(e) => {
                if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                  void handleRun()
                }
              }}
              placeholder="Describe task or run input... (Ctrl+Enter to run)"
              className="flex-1 bg-transparent px-2 text-xs text-fg placeholder:text-subtle focus:outline-none"
            />
            <button
              type="button"
              disabled={generating}
              onClick={() => void handleGeneratePipeline()}
              title="Generate multi-agent pipeline from prompt"
              className="h-7 px-2.5 rounded-md border border-line bg-canvas hover:bg-hover text-[11.5px] text-muted hover:text-fg flex items-center gap-1 transition-colors disabled:opacity-50"
            >
              {generating ? (
                <Loader2 className="h-3 w-3 animate-spin" />
              ) : (
                <Sparkles className="h-3 w-3 text-accent" />
              )}
              Generate
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={() => void handleRun()}
              className="h-7 px-3 rounded-md bg-accent hover:bg-accent-hover text-accent-fg text-[11.5px] font-medium flex items-center gap-1.5 transition-colors disabled:opacity-50"
            >
              {busy ? (
                <Loader2 className="h-3 w-3 animate-spin" />
              ) : (
                <Play className="h-3 w-3 fill-current" />
              )}
              Run
            </button>
          </div>
          {genError && (
            <div className="mt-1.5 px-2.5 py-1 rounded-md border border-red-500/30 bg-red-500/10 text-[11px] text-red-400 flex items-center justify-between">
              <span className="truncate">{genError}</span>
              <button
                type="button"
                onClick={() => setGenError(null)}
                className="ml-2 underline shrink-0"
              >
                Dismiss
              </button>
            </div>
          )}
        </Panel>
      </ReactFlow>

      <NodePickerModal
        open={pickerOpen}
        onClose={() => setPickerOpen(false)}
        onSelect={(type) => addNode(type)}
      />
    </div>
  )
}

export function WorkflowCanvas(props: WorkflowCanvasProps) {
  return (
    <ReactFlowProvider>
      <WorkflowCanvasInner {...props} />
    </ReactFlowProvider>
  )
}
