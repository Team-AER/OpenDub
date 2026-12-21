// Library view: project gallery + drag-drop upload. First impression of the product.
import type { ChangeEvent, DragEvent } from 'react'
import { StageFailure } from '../components/StageFailure'
import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { api } from '../api/client'
import { Button, Field, Modal, ProgressBar, Select, TextInput } from '../components/primitives'
import { Icon } from '../components/Icon'
import { NavLink, TopBar } from '../components/TopBar'
import { useStore } from '../state/store'
import { formatTime, STAGE_LABELS, STAGE_ORDER } from '../types'
import type { ProjectSummary, ScriptSource, StageKey, StageStatus } from '../types'
import './library.css'

const SOURCE_LANG_OPTIONS = [
  { value: 'auto', label: 'Detect automatically' },
  { value: 'ja', label: 'Japanese' },
  { value: 'zh', label: 'Chinese' },
  { value: 'ko', label: 'Korean' },
  { value: 'en', label: 'English' },
]

const TARGET_LANG_OPTIONS = [{ value: 'en', label: 'English' }]

const STAGE_VISUALS: Record<StageStatus, { background: string; pulse?: boolean }> = {
  pending: { background: 'var(--border-strong)' },
  queued: { background: 'var(--running)', pulse: true },
  running: { background: 'var(--running)', pulse: true },
  done: { background: 'var(--ok)' },
  dirty: { background: 'var(--warn)' },
  error: { background: 'var(--err)' },
  skipped: { background: 'var(--border-strong)' },
}

function stripExt(filename: string): string {
  const idx = filename.lastIndexOf('.')
  return idx > 0 ? filename.slice(0, idx) : filename
}

function formatSize(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

function isProjectActive(p: ProjectSummary): boolean {
  return STAGE_ORDER.some((key) => ['running', 'queued'].includes(p.stages?.[key]?.status ?? ''))
}

export function Library() {
  const projects = useStore((s) => s.projects)
  const projectsStatus = useStore((s) => s.projectsStatus)
  const projectsError = useStore((s) => s.projectsError)
  const loadProjects = useStore((s) => s.loadProjects)
  const setView = useStore((s) => s.setView)
  const [pendingFile, setPendingFile] = useState<File | null>(null)
  const [sourceLang, setSourceLang] = useState('ja')
  const [query, setQuery] = useState('')
  const searchRef = useRef<HTMLInputElement>(null)
  const focusAfterDelete = useRef(false)

  useLayoutEffect(() => {
    if (focusAfterDelete.current) {
      focusAfterDelete.current = false
      searchRef.current?.focus()
    }
  }, [projects])

  useEffect(() => {
    void loadProjects()
  }, [loadProjects])

  // Every 5 s, reload the list while any project has a queued or running stage.
  useEffect(() => {
    const id = setInterval(() => {
      const state = useStore.getState()
      if (state.projectsStatus !== 'loading' && state.projects.some(isProjectActive)) void loadProjects()
    }, 5000)
    return () => clearInterval(id)
  }, [loadProjects])

  const q = query.trim().toLowerCase()
  const shown = q ? projects.filter((p) => p.name.toLowerCase().includes(q)) : projects
  const running = projects.filter(isProjectActive).length

  return (
    <div className="library" style={{ flex: 1, minHeight: 0, display: 'flex', flexDirection: 'column' }}>
      <TopBar padX={48}>
        <NavLink label="Library" active onClick={() => setView('library')} />
        <NavLink label="Settings" onClick={() => setView('settings')} />
        <span className="library-tagline" style={{ fontSize: 12, color: 'var(--text-dim)' }}>voice-preserving dubbing studio</span>
        <div style={{ flex: 1 }} />
        {running > 0 && (
          <span className="timecode" style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 11 }}>
            <span style={{
              width: 7, height: 7, borderRadius: '50%', background: 'var(--accent)',
              animation: 'od-pulse 1200ms ease-in-out infinite',
            }} />
            {running} {running === 1 ? 'job' : 'jobs'} running
          </span>
        )}
      </TopBar>
      <div className="library-scroll">
        <div style={{ maxWidth: 1344, margin: '0 auto', display: 'flex', flexDirection: 'column', gap: 28 }}>
          <div className="library-heading">
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              <h1 className="serif library-title">
                Every line, <span style={{ fontStyle: 'italic', color: 'var(--accent)' }}>their</span> voice.
              </h1>
              <p style={{ margin: 0, fontSize: 14, color: 'var(--text-dim)' }}>
                {projects.length > 0 || projectsStatus === 'success'
                  ? `${projects.length} ${projects.length === 1 ? 'project' : 'projects'} in your studio`
                  : 'Your voice-preserving dubbing studio'}
              </p>
            </div>
            <div style={{ flex: 1 }} />
            <input
              ref={searchRef}
              type="search"
              aria-label="Search projects"
              placeholder="Search projects"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              style={{
                width: 260, maxWidth: '100%', height: 44, padding: '0 14px', borderRadius: 10, fontSize: 13,
                border: '1px solid var(--border-strong)', background: 'var(--bg-raised)',
              }}
            />
          </div>

          {(projectsStatus === 'loading' || projectsStatus === 'idle') && (
            <div className="library-notice" role="status">
              <span className="library-loading-mark" aria-hidden="true" />
              {projects.length ? 'Refreshing your projects…' : 'Loading your projects…'}
            </div>
          )}
          {projectsStatus === 'error' && (
            <div className="library-notice library-error" role="alert">
              <div>
                <strong>{projects.length ? 'Couldn’t refresh projects' : 'Couldn’t load projects'}</strong>
                <p>{projects.length ? 'Showing your last loaded projects. Try again to get the latest changes.' : 'Your projects could not be retrieved. Try again to reconnect.'}</p>
                <details><summary>Error details</summary><p>{projectsError}</p></details>
              </div>
              <Button onClick={() => void loadProjects()}>Retry</Button>
            </div>
          )}
          <div className="library-grid">
            <DropZone onFile={setPendingFile} sourceLang={sourceLang} setSourceLang={setSourceLang} />
            {shown.map((p) => (
              <ProjectCard key={p.id} project={p} onDeleted={() => { focusAfterDelete.current = true }} />
            ))}
          </div>

          {projectsStatus === 'success' && projects.length === 0 ? <EmptyState /> : projects.length > 0 && shown.length === 0 ? (
            <div style={{ fontSize: 13, color: 'var(--text-dim)' }}>No project matches “{query}”.</div>
           ) : projects.length > 0 ? <StageLegend /> : null}
        </div>
      </div>
      {pendingFile && (
        <CreateProjectModal file={pendingFile} initialSourceLang={sourceLang} onClose={() => setPendingFile(null)} />
      )}
    </div>
  )
}

const CARD_H = 296

function DropZone({ onFile, sourceLang, setSourceLang }: {
  onFile: (f: File) => void; sourceLang: string; setSourceLang: (v: string) => void
}) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [dragOver, setDragOver] = useState(false)

  function handleDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault()
    setDragOver(false)
    const file = e.dataTransfer.files?.[0]
    if (file) onFile(file)
  }

  function handleInputChange(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0]
    if (file) onFile(file)
    e.target.value = ''
  }

  return (
    <div
      onDragEnter={(e) => { e.preventDefault(); setDragOver(true) }}
      onDragOver={(e) => { e.preventDefault(); setDragOver(true) }}
      onDragLeave={() => setDragOver(false)}
      onDrop={handleDrop}
      style={{
        minWidth: 0, minHeight: CARD_H, padding: 24, borderRadius: 'var(--r-lg)',
        border: `1.5px dashed ${dragOver ? 'var(--accent)' : 'var(--border-dashed)'}`,
        background: dragOver ? 'var(--accent-dim)' : 'transparent',
        display: 'flex', flexDirection: 'column', gap: 14,
        transition: 'border-color var(--ease), background var(--ease)',
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', gap: 12, color: 'var(--accent)' }}>
        <Icon name="upload" size={28} />
        <div className="serif" style={{ fontSize: 28, lineHeight: 1.05, color: 'var(--text)' }}>
          Drop a video here to start a dub
        </div>
      </div>
      <div style={{ fontSize: 13, color: 'var(--text-dim)' }}>
        mp4, mkv, mov, webm, avi or m4v. It is ingested right away; nothing else runs until you press Run pipeline.
      </div>
      <div style={{ flex: 1 }} />
      <div style={{ display: 'flex', alignItems: 'flex-end', gap: 10 }}>
        <label style={{ flex: 1, minWidth: 0, display: 'flex', flexDirection: 'column', gap: 5 }}>
          <span className="eyebrow">From</span>
          <Select value={sourceLang} onChange={setSourceLang} options={SOURCE_LANG_OPTIONS} style={{ minHeight: 44 }} />
        </label>
        <Icon name="arrow" style={{ color: 'var(--text-dim)', marginBottom: 14 }} />
        <label style={{ flex: 1, minWidth: 0, display: 'flex', flexDirection: 'column', gap: 5 }}>
          <span className="eyebrow">To</span>
          <Select value="en" onChange={() => {}} options={TARGET_LANG_OPTIONS} style={{ minHeight: 44 }} />
        </label>
      </div>
      <Button variant="primary" onClick={() => inputRef.current?.click()} style={{ minHeight: 44 }}>
        Choose a file
      </Button>
      <input
        ref={inputRef}
        type="file"
        accept="video/*,.mkv"
        style={{ display: 'none' }}
        onChange={handleInputChange}
      />
    </div>
  )
}

function EmptyState() {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 4, marginTop: 8 }}>
      <div className="serif" style={{ fontSize: 26 }}>No projects yet</div>
      <div style={{ fontSize: 13, color: 'var(--text-dim)' }}>
        Your dubs will line up here. Every stage has a built-in fallback, so the first one runs without any model installed.
      </div>
    </div>
  )
}

function StageLegend() {
  const items: [string, string][] = [
    ['var(--ok)', 'done'], ['var(--accent)', 'running'], ['var(--warn)', 'needs re-run'],
    ['var(--err)', 'error'], ['var(--border-strong)', 'pending or skipped'],
  ]
  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: 18, fontSize: 12, color: 'var(--text-dim)', flexWrap: 'wrap' }}>
      <span>Stage strip:</span>
      {items.map(([color, label]) => (
        <span key={label} style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <span style={{ width: 14, height: 4, borderRadius: 2, background: color }} />{label}
        </span>
      ))}
    </div>
  )
}

function StageStrip({ project }: { project: ProjectSummary }) {
  return (
    <div style={{ display: 'flex', gap: 3 }}>
      {STAGE_ORDER.map((key) => {
        const status: StageStatus = project.stages?.[key]?.status ?? 'pending'
        const visuals = STAGE_VISUALS[status]
        return (
          <div
            key={key}
            title={`${STAGE_LABELS[key]}: ${status}`}
            style={{
              flex: 1, height: 4, borderRadius: 2, background: visuals.background,
              animation: visuals.pulse ? 'od-pulse 1200ms ease-in-out infinite' : undefined,
            }}
          />
        )
      })}
    </div>
  )
}

/** One human line for where a project stands, worst news first. */
function projectStatus(p: ProjectSummary): { text: string; color: string; detail?: string; failedStage?: StageKey } {
  const st = (k: StageKey): StageStatus => p.stages?.[k]?.status ?? 'pending'
  const failed = STAGE_ORDER.find((k) => st(k) === 'error')
  if (failed) {
    const detail = p.stages?.[failed]?.detail
    return { text: `${STAGE_LABELS[failed]} needs attention`, detail: detail || 'This stage failed. Open the project to review and retry.', failedStage: failed, color: 'var(--err-text)' }
  }
  const active = STAGE_ORDER.find((k) => st(k) === 'running') ?? STAGE_ORDER.find((k) => st(k) === 'queued')
  if (active) return { text: `${STAGE_LABELS[active]} in progress…`, color: 'var(--accent-text)' }
  const dirty = STAGE_ORDER.find((k) => st(k) === 'dirty')
  if (dirty) return { text: `Edited · re-run from ${STAGE_LABELS[dirty]}`, color: 'var(--warn-text)' }
  if (st('render') === 'done') return { text: 'Ready to export', color: 'var(--ok)' }
  if (st('synthesize') === 'done') return { text: 'Voiced · mix and render to finish', color: 'var(--text-dim)' }
  if (st('translate') === 'done') return { text: 'Translated · review the script before voicing', color: 'var(--text-dim)' }
  if (st('transcribe') === 'done') return { text: 'Transcribed · ready to translate', color: 'var(--text-dim)' }
  if (st('ingest') === 'done') return { text: 'Ingested · press Run pipeline to begin', color: 'var(--text-dim)' }
  return { text: 'Waiting for ingest', color: 'var(--text-dim)' }
}

const POSTER_BG = 'repeating-linear-gradient(135deg, #0a0617 0 14px, #130c28 14px 28px)'

function ProjectCard({ project, onDeleted }: { project: ProjectSummary; onDeleted: () => void }) {
  const openProject = useStore((s) => s.openProject)
  const toast = useStore((s) => s.toast)
  const [confirmDelete, setConfirmDelete] = useState(false)
  const status = projectStatus(project)
  const ingest = project.stages?.ingest
  const hasVideo = ingest?.status === 'done'

  async function open() {
    try { await openProject(project.id) }
    catch (error) { toast('error', error instanceof Error ? error.message : 'Couldn’t open project') }
  }

  return (
    <article className="library-card" onClick={() => void open()}>
      <div style={{
        position: 'relative', height: 168, flexShrink: 0, background: POSTER_BG,
        display: 'flex', alignItems: 'center', justifyContent: 'center',
        fontFamily: 'var(--mono)', fontSize: 11, color: '#7a6fa3',
      }}>
        {hasVideo ? (
          <video
            src={`${api.mediaUrl(project.id, 'playback.mp4')}?v=${encodeURIComponent(ingest?.updated_at ?? '')}#t=1`}
            preload="metadata"
            muted
            playsInline
            tabIndex={-1}
            style={{ width: '100%', height: '100%', objectFit: 'cover', pointerEvents: 'none' }}
          />
        ) : 'no preview yet'}
        <span className="timecode" style={{
          position: 'absolute', right: 10, bottom: 10, padding: '2px 7px', borderRadius: 5,
          background: 'rgb(12 7 26 / 0.8)', color: '#f3eeff', fontSize: 11,
        }}>
          {formatTime(project.duration)}
        </span>
      </div>
      <div className="library-card-body">
        <button className="library-card-title" title={project.name} aria-label={project.name} onClick={(e) => { e.stopPropagation(); void open() }}>
          {project.name.split(/(?<=[_:])/).map((part, index) => (
            <span key={index}>{part}<wbr /></span>
          ))}
        </button>
        <div className="library-card-meta">
          <span>→ {project.target_lang.toUpperCase()} · {project.segment_count} {project.segment_count === 1 ? 'line' : 'lines'}</span>
          <time dateTime={project.created_at}>{new Date(project.created_at).toLocaleDateString()}</time>
        </div>
        <StageStrip project={project} />
        <div className="library-card-status" style={{ color: status.color }}>{status.text}</div>
        {status.detail && (
          <details className="library-card-details" onClick={(e) => e.stopPropagation()}>
            <summary>View error details</summary>
            <StageFailure stage={status.failedStage} detail={status.detail} />
            <Button onClick={() => void open()}>Open project</Button>
          </details>
        )}
      </div>
      <button
        className="library-card-delete"
        type="button"
        onClick={(e) => { e.stopPropagation(); setConfirmDelete(true) }}
        title="Delete project"
        aria-label="Delete project"
        style={{
          position: 'absolute', top: 10, right: 10, width: 32, height: 32,
          display: 'flex', alignItems: 'center', justifyContent: 'center',
          borderRadius: 'var(--r-md)', border: 'none', background: 'rgb(12 7 26 / 0.8)',
          color: '#f3eeff', cursor: 'pointer', padding: 0,
          transition: 'opacity var(--ease)',
        }}
      >
        <Icon name="trash" />
      </button>
      {confirmDelete && <DeleteConfirmModal project={project} onClose={() => setConfirmDelete(false)} onDeleted={onDeleted} />}
    </article>
  )
}

function DeleteConfirmModal({ project, onClose, onDeleted }: { project: ProjectSummary; onClose: () => void; onDeleted: () => void }) {
  const loadProjects = useStore((s) => s.loadProjects)
  const toast = useStore((s) => s.toast)
  const [deleting, setDeleting] = useState(false)

  async function handleDelete() {
    setDeleting(true)
    try {
      await api.deleteProject(project.id)
      onDeleted()
      useStore.setState((state) => ({ projects: state.projects.filter((item) => item.id !== project.id) }))
      toast('success', `Deleted "${project.name}"`)
      onClose()
      await loadProjects()
    } catch (e) {
      setDeleting(false)
      toast('error', e instanceof Error ? e.message : 'Failed to delete project')
    }
  }

  return (
    <Modal title="Delete project" onClose={deleting ? () => {} : onClose} width={380}>
      <div style={{ fontSize: 13, color: 'var(--text-dim)', lineHeight: 1.5, marginBottom: 20 }}>
        Delete project — this removes all media. Cannot be undone.
      </div>
      <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8 }}>
        <Button variant="ghost" onClick={onClose} disabled={deleting} autoFocus>
          Cancel
        </Button>
        <Button variant="danger" onClick={() => void handleDelete()} disabled={deleting}>
          {deleting ? 'Deleting…' : 'Delete'}
        </Button>
      </div>
    </Modal>
  )
}

function CreateProjectModal({ file, initialSourceLang, onClose }: {
  file: File; initialSourceLang: string; onClose: () => void
}) {
  const openProject = useStore((s) => s.openProject)
  const toast = useStore((s) => s.toast)
  const [name, setName] = useState(stripExt(file.name))
  const [sourceLang, setSourceLang] = useState(initialSourceLang)
  const [scriptSource, setScriptSource] = useState<ScriptSource>('translation')
  const [subtitleFile, setSubtitleFile] = useState<File | null>(null)
  const [subtitleError, setSubtitleError] = useState('')
  const [creating, setCreating] = useState(false)
  const [progress, setProgress] = useState(0)

  async function handleCreate() {
    if (scriptSource === 'english_srt' && !subtitleFile) return
    const trimmed = name.trim() || stripExt(file.name)
    setCreating(true)
    setProgress(0)
    try {
      const project = await api.createProject(file, trimmed, sourceLang, 'en', setProgress, { scriptSource, subtitleFile: scriptSource === 'english_srt' ? subtitleFile ?? undefined : undefined })
      onClose()
      await openProject(project.id)
    } catch (e) {
      setCreating(false)
      toast('error', e instanceof Error ? e.message : 'Failed to create project')
    }
  }

  return (
    <Modal title="New project" onClose={creating ? () => {} : onClose}>
      <Field label="Name">
        <TextInput value={name} onChange={setName} disabled={creating} />
      </Field>
      <Field label="Source language">
        <Select value={sourceLang} onChange={setSourceLang} disabled={creating} options={SOURCE_LANG_OPTIONS} />
      </Field>
      <Field label="Script source">
        <Select value={scriptSource} onChange={(value) => setScriptSource(value as ScriptSource)} disabled={creating} options={[
          { value: 'translation', label: 'Generate English translation' },
          { value: 'english_srt', label: 'Upload English SRT' },
        ]} />
      </Field>
      {scriptSource === 'english_srt' && <Field label="English SRT file" help="Transcription and speaker detection still run. Your English wording is preserved; translation is off. Review timing matches and fill any missing English lines before voicing.">
        <input type="file" aria-label="English SRT file" accept=".srt" disabled={creating} onChange={(event) => {
          const selected = event.target.files?.[0] ?? null
          if (selected && !selected.name.toLowerCase().endsWith('.srt')) {
            setSubtitleFile(null)
            setSubtitleError('Choose an .srt subtitle file.')
          } else {
            setSubtitleFile(selected)
            setSubtitleError('')
          }
        }} />
        {subtitleError && <p role="alert">{subtitleError}</p>}
      </Field>}
      <Field label="Target language" help="More target languages coming">
        <Select
          value="en"
          onChange={() => {}}
          disabled
          options={TARGET_LANG_OPTIONS}
          style={{ cursor: 'not-allowed', opacity: 0.6 }}
        />
      </Field>
      <div style={{ fontSize: 12, color: 'var(--text-faint)', margin: '4px 0 18px' }}>
        {file.name} · {formatSize(file.size)}
      </div>
      {creating && (
        <div style={{ marginBottom: 16 }}>
          <div style={{ fontSize: 12, color: 'var(--text-dim)', marginBottom: 6 }}>
            Uploading… {Math.round(progress * 100)}%
          </div>
          <ProgressBar value={progress} />
        </div>
      )}
      <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8 }}>
        <Button variant="ghost" onClick={onClose} disabled={creating}>
          Cancel
        </Button>
        <Button variant="primary" onClick={() => void handleCreate()} disabled={creating || !name.trim() || (scriptSource === 'english_srt' && !subtitleFile)}>
          {creating ? 'Creating…' : 'Create project'}
        </Button>
      </div>
    </Modal>
  )
}
