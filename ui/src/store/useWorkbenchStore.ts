import { create } from "zustand"
import {
  addEdge,
  type Connection,
  type Edge,
  type EdgeChangeset,
  type Node,
  type NodeChangeset,
} from "@xyflow/react"
import type { BuilderNodeType } from "../types"
import { autoLayoutGraph } from "../lib/specCompiler"
import {
  createDefaultNodeData,
  INITIAL_MODEL_PRESETS,
  type ModelPreset,
  type WorkflowEdgeData,
  type WorkflowNodeData,
} from "../lib/workflowTypes"

export type WorkbenchView = "canvas" | "chat" | "runs" | "hitl" | "mcp" | "memory" | "upgrade"
export type DrawerTab = "live" | "output" | "events" | "hitl" | "spec"

export interface ProjectItem {
  project_id: string
  name: string
  workspace_path: string
  description: string
  workflow_count?: number
  chat_count?: number
}

export interface WorkflowItem {
  workflow_id: string
  project_id: string
  name: string
  task_prompt: string
  nodes: Node<WorkflowNodeData>[]
  edges: Edge<WorkflowEdgeData>[]
}

const STORAGE_THEME_KEY = "ar.workbench.theme.v1"
const STORAGE_GRAPH_KEY = "ar.workbench.graph.v3"
const STORAGE_MODELS_KEY = "ar.studio.models.v1"

const DEFAULT_NODES: Node<WorkflowNodeData>[] = autoLayoutGraph(
  [
    { id: "inp", type: "workflowNode", position: { x: 0, y: 0 }, data: createDefaultNodeData("inp", "input") },
    {
      id: "principal_architect",
      type: "workflowNode",
      position: { x: 0, y: 0 },
      data: createDefaultNodeData("principal_architect", "agent", {
        profile: "principal_architect",
        is_planner: true,
        role_instructions: "Design clean architecture and shared contracts before implementation.",
      }),
    },
    {
      id: "developer",
      type: "workflowNode",
      position: { x: 0, y: 0 },
      data: createDefaultNodeData("developer", "agent", {
        profile: "developer",
        role_instructions: "Implement the planned feature end-to-end and verify with tests.",
      }),
    },
    { id: "out", type: "workflowNode", position: { x: 0, y: 0 }, data: createDefaultNodeData("out", "output") },
  ],
  [
    { id: "e_inp_arch", source: "inp", target: "principal_architect", data: {} },
    { id: "e_arch_dev", source: "principal_architect", target: "developer", data: {} },
    { id: "e_dev_out", source: "developer", target: "out", data: {} },
  ],
)

const DEFAULT_EDGES: Edge<WorkflowEdgeData>[] = [
  { id: "e_inp_arch", source: "inp", target: "principal_architect", data: {} },
  { id: "e_arch_dev", source: "principal_architect", target: "developer", data: {} },
  { id: "e_dev_out", source: "developer", target: "out", data: {} },
]

function loadInitialTheme(): "dark" | "light" {
  try {
    const saved = localStorage.getItem(STORAGE_THEME_KEY)
    if (saved === "light" || saved === "dark") return saved
  } catch {
    // ignore
  }
  return "dark"
}

function loadInitialGraph(): {
  pipelineId: string
  taskPrompt: string
  nodes: Node<WorkflowNodeData>[]
  edges: Edge<WorkflowEdgeData>[]
} {
  try {
    const raw = localStorage.getItem(STORAGE_GRAPH_KEY)
    if (raw) {
      const parsed = JSON.parse(raw)
      if (Array.isArray(parsed.nodes) && parsed.nodes.length > 0) {
        return {
          pipelineId: parsed.pipelineId || "studio-pipeline",
          taskPrompt: parsed.taskPrompt || "",
          nodes: parsed.nodes,
          edges: Array.isArray(parsed.edges) ? parsed.edges : [],
        }
      }
    }
  } catch {
    // ignore
  }
  return {
    pipelineId: "studio-pipeline",
    taskPrompt: "",
    nodes: DEFAULT_NODES,
    edges: DEFAULT_EDGES,
  }
}

function loadModelPresets(): ModelPreset[] {
  try {
    const raw = localStorage.getItem(STORAGE_MODELS_KEY)
    if (raw) {
      const parsed: ModelPreset[] = JSON.parse(raw)
      if (Array.isArray(parsed) && parsed.length > 0) {
        // Ensure built-in Ollama presets are always available even if localStorage predates them
        const merged = [...parsed]
        for (const preset of INITIAL_MODEL_PRESETS) {
          if (!merged.some((m) => m.provider === preset.provider && m.id === preset.id)) {
            merged.unshift(preset)
          }
        }
        return merged
      }
    }
  } catch {
    // ignore
  }
  return INITIAL_MODEL_PRESETS
}

interface WorkbenchState {
  theme: "dark" | "light"
  activeView: WorkbenchView
  pipelineId: string
  taskPrompt: string
  nodes: Node<WorkflowNodeData>[]
  edges: Edge<WorkflowEdgeData>[]
  selectedNodeId: string | null
  selectedEdgeId: string | null
  drawerOpen: boolean
  drawerTab: DrawerTab
  commandPaletteOpen: boolean
  modelPresets: ModelPreset[]
  projects: ProjectItem[]
  activeProjectId: string | null
  workflows: WorkflowItem[]
  activeWorkflowId: string | null

  setTheme: (theme: "dark" | "light") => void
  toggleTheme: () => void
  setActiveView: (view: WorkbenchView) => void
  setProjects: (projects: ProjectItem[]) => void
  setActiveProjectId: (id: string | null) => void
  setWorkflows: (workflows: WorkflowItem[]) => void
  selectWorkflow: (wf: WorkflowItem) => void
  setPipelineId: (id: string) => void
  setTaskPrompt: (prompt: string) => void
  setSelectedNodeId: (id: string | null) => void
  setSelectedEdgeId: (id: string | null) => void
  setDrawerOpen: (open: boolean) => void
  setDrawerTab: (tab: DrawerTab) => void
  setCommandPaletteOpen: (open: boolean) => void
  addModelPreset: (preset: ModelPreset) => void

  onNodesChange: (changes: NodeChangeset<Node<WorkflowNodeData>>) => void
  onEdgesChange: (changes: EdgeChangeset<Edge<WorkflowEdgeData>>) => void
  onConnect: (connection: Connection) => void
  addNode: (type: BuilderNodeType, position?: { x: number; y: number }) => void
  updateNodeData: (id: string, patch: Partial<WorkflowNodeData>) => void
  renameNode: (oldId: string, newId: string) => void
  deleteNode: (id: string) => void
  updateEdgeData: (id: string, patch: Partial<WorkflowEdgeData>) => void
  deleteEdge: (id: string) => void
  setGraph: (pipelineId: string, nodes: Node<WorkflowNodeData>[], edges: Edge<WorkflowEdgeData>[]) => void
  runAutoLayout: () => void
  resetGraph: () => void
}

let _workflowSaveTimer: ReturnType<typeof setTimeout> | null = null

function persistGraph(
  pipelineId: string,
  taskPrompt: string,
  nodes: Node<WorkflowNodeData>[],
  edges: Edge<WorkflowEdgeData>[],
  activeWorkflowId?: string | null,
) {
  try {
    localStorage.setItem(
      STORAGE_GRAPH_KEY,
      JSON.stringify({ pipelineId, taskPrompt, nodes, edges }),
    )
  } catch {
    // ignore
  }
  if (activeWorkflowId) {
    if (_workflowSaveTimer) clearTimeout(_workflowSaveTimer)
    _workflowSaveTimer = setTimeout(() => {
      void fetch(`/v1/workflows/${activeWorkflowId}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: pipelineId,
          task_prompt: taskPrompt,
          nodes,
          edges,
        }),
      }).catch(() => {})
    }, 500)
  }
}

const initial = loadInitialGraph()
const initialTheme = loadInitialTheme()
if (typeof document !== "undefined") {
  document.documentElement.classList.toggle("dark", initialTheme === "dark")
}

export const useWorkbenchStore = create<WorkbenchState>((set, get) => ({
  theme: initialTheme,
  activeView: "canvas",
  pipelineId: initial.pipelineId,
  taskPrompt: initial.taskPrompt,
  nodes: initial.nodes,
  edges: initial.edges,
  selectedNodeId: null,
  selectedEdgeId: null,
  drawerOpen: false,
  drawerTab: "live",
  commandPaletteOpen: false,
  modelPresets: loadModelPresets(),
  projects: [],
  activeProjectId: null,
  workflows: [],
  activeWorkflowId: null,

  setTheme: (theme) => {
    if (typeof document !== "undefined") {
      document.documentElement.classList.toggle("dark", theme === "dark")
    }
    try {
      localStorage.setItem(STORAGE_THEME_KEY, theme)
    } catch {
      // ignore
    }
    set({ theme })
  },

  toggleTheme: () => {
    const next = get().theme === "dark" ? "light" : "dark"
    get().setTheme(next)
  },

  setActiveView: (activeView) => set({ activeView }),

  setProjects: (projects) => set({ projects }),
  setActiveProjectId: (activeProjectId) => set({ activeProjectId }),
  setWorkflows: (workflows) => set({ workflows }),
  selectWorkflow: (wf) => {
    const nextNodes = Array.isArray(wf.nodes) && wf.nodes.length > 0 ? wf.nodes : DEFAULT_NODES
    const nextEdges = Array.isArray(wf.edges) && wf.nodes?.length > 0 ? wf.edges : DEFAULT_EDGES
    set({
      activeWorkflowId: wf.workflow_id,
      pipelineId: wf.name || "studio-pipeline",
      taskPrompt: wf.task_prompt || "",
      nodes: nextNodes,
      edges: nextEdges,
      selectedNodeId: null,
      selectedEdgeId: null,
    })
  },

  setPipelineId: (pipelineId) => {
    set({ pipelineId })
    const s = get()
    persistGraph(pipelineId, s.taskPrompt, s.nodes, s.edges, s.activeWorkflowId)
  },

  setTaskPrompt: (taskPrompt) => {
    set({ taskPrompt })
    const s = get()
    persistGraph(s.pipelineId, taskPrompt, s.nodes, s.edges, s.activeWorkflowId)
  },

  setSelectedNodeId: (selectedNodeId) =>
    set({ selectedNodeId, selectedEdgeId: selectedNodeId ? null : get().selectedEdgeId }),

  setSelectedEdgeId: (selectedEdgeId) =>
    set({ selectedEdgeId, selectedNodeId: selectedEdgeId ? null : get().selectedNodeId }),

  setDrawerOpen: (drawerOpen) => set({ drawerOpen }),
  setDrawerTab: (drawerTab) => set({ drawerTab, drawerOpen: true }),
  setCommandPaletteOpen: (commandPaletteOpen) => set({ commandPaletteOpen }),

  addModelPreset: (preset) => {
    const existing = get().modelPresets
    if (existing.some((p) => p.id === preset.id && p.provider === preset.provider)) return
    const next = [...existing, preset]
    try {
      localStorage.setItem(STORAGE_MODELS_KEY, JSON.stringify(next))
    } catch {
      // ignore
    }
    set({ modelPresets: next })
  },

  onNodesChange: (changes) => {
    const nextNodes = changes.applyTo(get().nodes)
    set({ nodes: nextNodes })
    const s = get()
    persistGraph(s.pipelineId, s.taskPrompt, nextNodes, s.edges, s.activeWorkflowId)
  },

  onEdgesChange: (changes) => {
    const nextEdges = changes.applyTo(get().edges)
    set({ edges: nextEdges })
    const s = get()
    persistGraph(s.pipelineId, s.taskPrompt, s.nodes, nextEdges, s.activeWorkflowId)
  },

  onConnect: (connection) => {
    if (!connection.source || !connection.target || connection.source === connection.target) return
    const id = `e_${connection.source}_${connection.target}_${Date.now().toString(36)}`
    const nextEdges = addEdge({ ...connection, id, data: {} }, get().edges)
    set({ edges: nextEdges })
    const s = get()
    persistGraph(s.pipelineId, s.taskPrompt, s.nodes, nextEdges, s.activeWorkflowId)
  },

  addNode: (type, position) => {
    const s = get()
    let counter = 1
    let id = `${type}_${counter}`
    while (s.nodes.some((n) => n.id === id)) {
      counter += 1
      id = `${type}_${counter}`
    }
    const lastNode = s.nodes[s.nodes.length - 1]
    const pos = position || {
      x: lastNode ? lastNode.position.x + 260 : 120,
      y: lastNode ? lastNode.position.y + 20 : 120,
    }
    const newNode: Node<WorkflowNodeData> = {
      id,
      type: "workflowNode",
      position: pos,
      data: createDefaultNodeData(id, type),
    }
    const nextNodes = [...s.nodes, newNode]
    set({ nodes: nextNodes, selectedNodeId: id, selectedEdgeId: null })
    persistGraph(s.pipelineId, s.taskPrompt, nextNodes, s.edges, s.activeWorkflowId)
  },

  updateNodeData: (id, patch) => {
    const s = get()
    const nextNodes = s.nodes.map((n) =>
      n.id === id ? { ...n, data: { ...n.data, ...patch } } : n,
    )
    set({ nodes: nextNodes })
    persistGraph(s.pipelineId, s.taskPrompt, nextNodes, s.edges, s.activeWorkflowId)
  },

  renameNode: (oldId, rawNewId) => {
    const newId = rawNewId.trim().replace(/[^a-zA-Z0-9_-]/g, "_")
    if (!newId || newId === oldId) return
    const s = get()
    if (s.nodes.some((n) => n.id === newId)) return
    const nextNodes = s.nodes.map((n) =>
      n.id === oldId ? { ...n, id: newId, data: { ...n.data, id: newId } } : n,
    )
    const nextEdges = s.edges.map((e) => ({
      ...e,
      source: e.source === oldId ? newId : e.source,
      target: e.target === oldId ? newId : e.target,
    }))
    set({
      nodes: nextNodes,
      edges: nextEdges,
      selectedNodeId: s.selectedNodeId === oldId ? newId : s.selectedNodeId,
    })
    persistGraph(s.pipelineId, s.taskPrompt, nextNodes, nextEdges, s.activeWorkflowId)
  },

  deleteNode: (id) => {
    const s = get()
    const nextNodes = s.nodes.filter((n) => n.id !== id)
    const nextEdges = s.edges.filter((e) => e.source !== id && e.target !== id)
    set({
      nodes: nextNodes,
      edges: nextEdges,
      selectedNodeId: s.selectedNodeId === id ? null : s.selectedNodeId,
    })
    persistGraph(s.pipelineId, s.taskPrompt, nextNodes, nextEdges, s.activeWorkflowId)
  },

  updateEdgeData: (id, patch) => {
    const s = get()
    const nextEdges = s.edges.map((e) => {
      if (e.id !== id) return e
      const nextData = { ...(e.data || {}), ...patch }
      const label = nextData.is_back_edge
        ? `retry ≤${nextData.max_traversals || 2}`
        : nextData.is_default
          ? "default"
          : nextData.condition_field
            ? `${nextData.condition_field} = ${nextData.condition_value ?? ""}`
            : undefined
      return {
        ...e,
        data: nextData,
        label,
        animated: Boolean(nextData.is_back_edge),
        style: nextData.is_back_edge ? { strokeDasharray: "5 4" } : undefined,
      }
    })
    set({ edges: nextEdges })
    persistGraph(s.pipelineId, s.taskPrompt, s.nodes, nextEdges, s.activeWorkflowId)
  },

  deleteEdge: (id) => {
    const s = get()
    const nextEdges = s.edges.filter((e) => e.id !== id)
    set({
      edges: nextEdges,
      selectedEdgeId: s.selectedEdgeId === id ? null : s.selectedEdgeId,
    })
    persistGraph(s.pipelineId, s.taskPrompt, s.nodes, nextEdges, s.activeWorkflowId)
  },

  setGraph: (pipelineId, nodes, edges) => {
    set({ pipelineId, nodes, edges, selectedNodeId: null, selectedEdgeId: null })
    const s = get()
    persistGraph(pipelineId, s.taskPrompt, nodes, edges, s.activeWorkflowId)
  },

  runAutoLayout: () => {
    const s = get()
    const laidOut = autoLayoutGraph(s.nodes, s.edges)
    set({ nodes: laidOut })
    persistGraph(s.pipelineId, s.taskPrompt, laidOut, s.edges, s.activeWorkflowId)
  },

  resetGraph: () => {
    set({
      pipelineId: "studio-pipeline",
      nodes: DEFAULT_NODES,
      edges: DEFAULT_EDGES,
      selectedNodeId: null,
      selectedEdgeId: null,
    })
    const s = get()
    persistGraph("studio-pipeline", s.taskPrompt, DEFAULT_NODES, DEFAULT_EDGES, s.activeWorkflowId)
  },
}))
