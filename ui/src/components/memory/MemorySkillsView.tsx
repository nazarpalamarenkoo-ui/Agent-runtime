import React, { useState } from "react"
import { Plus, RefreshCw, Trash2 } from "lucide-react"
import type { EpisodeItem, SkillItem } from "../../types"

interface MemorySkillsViewProps {
  workspace: string
  skills: SkillItem[]
  episodes: EpisodeItem[]
  onRefresh: () => Promise<void>
}

const INPUT_CLS =
  "w-full h-8 px-2.5 rounded-md border border-line bg-canvas text-xs text-fg placeholder:text-subtle focus:outline-none focus:border-accent"

export function MemorySkillsView({
  workspace,
  skills,
  episodes,
  onRefresh,
}: MemorySkillsViewProps) {
  const [slug, setSlug] = useState("")
  const [title, setTitle] = useState("")
  const [profile, setProfile] = useState("")
  const [content, setContent] = useState("")
  const [busy, setBusy] = useState(false)

  async function handleAddSkill(e: React.FormEvent) {
    e.preventDefault()
    if (!slug.trim() || !content.trim()) return
    setBusy(true)
    try {
      const r = await fetch("/v1/memory/skills", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          slug: slug.trim().replace(/[^a-zA-Z0-9_-]/g, "_"),
          title: title.trim() || slug.trim(),
          content: content.trim(),
          profile: profile.trim(),
          workspace: workspace.trim() || undefined,
        }),
      })
      if (r.ok) {
        setSlug("")
        setTitle("")
        setContent("")
        await onRefresh()
      }
    } finally {
      setBusy(false)
    }
  }

  async function handleDeleteSkill(targetSlug: string) {
    const q = workspace.trim() ? `?workspace=${encodeURIComponent(workspace.trim())}` : ""
    await fetch(`/v1/memory/skills/${encodeURIComponent(targetSlug)}${q}`, { method: "DELETE" })
    await onRefresh()
  }

  return (
    <div className="max-w-5xl mx-auto space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-line">
        <div>
          <h2 className="text-base font-semibold text-fg">Memory & Skills</h2>
          <p className="text-xs text-muted mt-1">
            Reusable workspace skills and episodic memory from previous agent runs.
          </p>
        </div>
        <button
          type="button"
          onClick={() => void onRefresh()}
          className="h-8 px-3 rounded-md border border-line bg-surface hover:bg-hover text-xs text-muted hover:text-fg flex items-center gap-1.5"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Refresh
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Skills */}
        <section className="lg:col-span-6 space-y-4">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-muted">
            Skills ({skills.length})
          </h3>

          <form
            onSubmit={(e) => void handleAddSkill(e)}
            className="rounded-lg border border-line bg-surface p-4 space-y-2.5"
          >
            <div className="grid grid-cols-2 gap-2">
              <input
                type="text"
                placeholder="slug (e.g. fastapi_conventions)"
                value={slug}
                onChange={(e) => setSlug(e.target.value)}
                className={`${INPUT_CLS} font-mono`}
              />
              <input
                type="text"
                placeholder="profile (optional)"
                value={profile}
                onChange={(e) => setProfile(e.target.value)}
                className={`${INPUT_CLS} font-mono`}
              />
            </div>
            <input
              type="text"
              placeholder="Title"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              className={INPUT_CLS}
            />
            <textarea
              rows={3}
              placeholder="Skill instructions or conventions..."
              value={content}
              onChange={(e) => setContent(e.target.value)}
              className="w-full p-2.5 rounded-md border border-line bg-canvas text-xs text-fg placeholder:text-subtle focus:outline-none focus:border-accent"
            />
            <button
              type="submit"
              disabled={busy}
              className="h-8 px-3 rounded-md bg-accent hover:bg-accent-hover text-accent-fg text-xs font-medium flex items-center gap-1.5"
            >
              <Plus className="h-3.5 w-3.5" /> Save Skill
            </button>
          </form>

          <div className="rounded-lg border border-line bg-surface divide-y divide-line overflow-hidden">
            {skills.length === 0 ? (
              <p className="p-4 text-xs text-subtle">No skills stored for this workspace.</p>
            ) : (
              skills.map((sk) => (
                <div key={sk.skill_id} className="p-3.5 space-y-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2 min-w-0">
                      <span className="text-xs font-medium text-fg truncate">{sk.title}</span>
                      <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-canvas border border-line text-subtle">
                        {sk.slug}
                      </span>
                    </div>
                    <button
                      type="button"
                      onClick={() => void handleDeleteSkill(sk.slug)}
                      className="p-1 rounded hover:bg-red-500/10 text-muted hover:text-red-400 shrink-0"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                  <p className="text-xs text-muted whitespace-pre-wrap line-clamp-4">
                    {sk.content}
                  </p>
                </div>
              ))
            )}
          </div>
        </section>

        {/* Episodes */}
        <section className="lg:col-span-6 space-y-4">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-muted">
            Episodes ({episodes.length})
          </h3>
          <div className="rounded-lg border border-line bg-surface divide-y divide-line overflow-hidden">
            {episodes.length === 0 ? (
              <p className="p-4 text-xs text-subtle">No past run episodes recorded yet.</p>
            ) : (
              episodes.map((ep) => (
                <div key={ep.episode_id} className="p-3.5 space-y-1.5">
                  <div className="flex items-center justify-between font-mono text-[10.5px] text-subtle">
                    <span>{ep.pipeline_id}</span>
                    <span>{ep.created_at?.slice(0, 19)}</span>
                  </div>
                  <p className="text-xs font-medium text-fg">{ep.task_summary}</p>
                  <p className="text-xs text-muted">{ep.outcome_summary}</p>
                </div>
              ))
            )}
          </div>
        </section>
      </div>
    </div>
  )
}
