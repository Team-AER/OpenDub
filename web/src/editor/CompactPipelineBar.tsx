// Stage inspection is read-only; execution always requires the labelled Run action.
import { useState } from 'react'
import { api } from '../api/client'
import { Button } from '../components/primitives'
import { Icon } from '../components/Icon'
import { useActiveJob, useProject, useStore } from '../state/store'
import { STAGE_LABELS, STAGE_ORDER, needsDub } from '../types'
import type { Project, StageKey, StageStatus } from '../types'
import { LipSyncControls, RenderWithoutLipSync } from './LipSyncControls'
import { isFaceDetectionFailure, StageFailure } from '../components/StageFailure'
import { dubStatus } from './dubStatus'

export function hasCurrentRender(project: Project) {
  return project.stages.render?.status === 'done'
    && dubStatus(project).complete
    && !Object.entries(project.stages).some(([key, stage]) => !(key === 'translate' && project.script_source === 'english_srt') && ['dirty', 'queued', 'running', 'error'].includes(stage.status))
    && !project.segments.some((segment) => needsDub(project, segment))
}

export function stageDot(status: StageStatus): { fill: string; ring: string; color: string; pulse?: boolean } {
  switch (status) {
    case 'done': return { fill: 'var(--ok)', ring: 'var(--ok)', color: 'var(--text)' }
    case 'dirty': return { fill: 'var(--warn)', ring: 'var(--warn)', color: 'var(--warn-text)' }
    case 'error': return { fill: 'var(--err)', ring: 'var(--err)', color: 'var(--err-text)' }
    case 'queued': return { fill: 'transparent', ring: 'var(--accent)', color: 'var(--accent-text)' }
    case 'running': return { fill: 'var(--accent)', ring: 'var(--accent)', color: 'var(--accent-text)', pulse: true }
    default: return { fill: 'transparent', ring: 'var(--text-faint)', color: 'var(--text-dim)' }
  }
}

export function PipelineStepper() {
  const project = useProject()
  const [inspected, setInspected] = useState<StageKey | null>(null)
  if (!project) return null
  return <div className="pipeline-strip">
    <nav aria-label="Pipeline stages" className="pipeline-stages">
      {STAGE_ORDER.map((key) => {
        const off = key === 'translate' && project.script_source === 'english_srt'
        const status = off ? 'skipped' : project.stages[key]?.status ?? 'pending'
        const dot = stageDot(status)
        return <button key={key} type="button" aria-expanded={inspected === key} aria-controls="pipeline-stage-detail" onClick={() => setInspected(inspected === key ? null : key)} title={`${STAGE_LABELS[key]}: ${off ? 'off — uploaded English SRT' : status} — inspect stage`}>
          <span aria-hidden="true" style={{ width: 8, height: 8, flexShrink: 0, borderRadius: '50%', background: dot.fill, border: `1.5px solid ${dot.ring}`, animation: dot.pulse ? 'od-pulse 1000ms ease-in-out infinite' : undefined }} />
          {STAGE_LABELS[key]}<span className="pipeline-status">{off ? 'off' : status}</span>
        </button>
      })}
    </nav>
    <LipSyncControls />
    {inspected && <div id="pipeline-stage-detail" className="pipeline-detail">
      <div><strong>{STAGE_LABELS[inspected]} · {inspected === 'translate' && project.script_source === 'english_srt' ? 'off' : project.stages[inspected]?.status ?? 'pending'}</strong>{project.stages[inspected]?.status === 'error' && !(inspected === 'translate' && project.script_source === 'english_srt')
        ? <StageFailure stage={inspected} detail={project.stages[inspected]?.detail ?? ''} />
        : <p>{inspected === 'translate' && project.script_source === 'english_srt' ? 'Translation is off. Uploaded English wording is preserved; edit English lines in the inspector.' : project.stages[inspected]?.detail || 'Run this stage using the current project settings.'}</p>}</div>
      <StageRun stage={inspected} />
      <Button variant="ghost" onClick={() => setInspected(null)}>Close details</Button>
    </div>}
  </div>
}

function StageRun({ stage }: { stage: StageKey }) {
  const project = useProject()
  const activeJob = useActiveJob()
  const toast = useStore((s) => s.toast)
  const applyJob = useStore((s) => s.applyJob)
  const [starting, setStarting] = useState(false)
  if (!project) return null
  const pid = project.id
  const off = stage === 'translate' && project.script_source === 'english_srt'
  const needsMix = stage === 'lipsync' && project.stages.mix?.status !== 'done'
  const previewTooLong = stage === 'lipsync' && project.pipeline.lipsync.provider_id === 'lipsync.xdub' && (project.media?.duration ?? 0) > 3
  async function runStage() {
    if (starting || activeJob || off || needsMix || previewTooLong) return
    setStarting(true)
    try {
      applyJob(await api.runPipeline(pid, stage === 'lipsync' ? ['lipsync', 'render'] : [stage]))
    } catch (e) {
      toast('error', e instanceof Error ? e.message : `Failed to run ${STAGE_LABELS[stage]}`)
    } finally {
      setStarting(false)
    }
  }
  const status = project.stages[stage]?.status
  return <Button disabled={off || starting || !!activeJob || !project.media || needsMix || previewTooLong}
    title={needsMix ? 'Run Mix before lip sync.' : previewTooLong ? 'X-Dub preview requires a clip of up to 3 seconds.' : undefined}
    onClick={() => void runStage()}>{off ? 'Translation off' : starting ? 'Starting…' : `${status === 'error' ? 'Retry' : status === 'done' ? 'Re-run' : 'Run'} ${STAGE_LABELS[stage]}${stage === 'lipsync' ? ' & render' : ''}`}</Button>
}

export function PipelineFailures() {
  const project = useProject()
  const setView = useStore((s) => s.setView)
  const setSettingsKind = useStore((s) => s.setSettingsKind)
  if (!project) return null
  const failed = STAGE_ORDER.filter((key) => !(key === 'translate' && project.script_source === 'english_srt') && project.stages[key]?.status === 'error')
  if (!failed.length) return null
  return <section className="pipeline-failures" aria-label="Pipeline failures">
    {failed.map((key) => <div className="pipeline-failure" key={key}>
      <div role="status"><strong>{STAGE_LABELS[key]} failed</strong><StageFailure stage={key} detail={project.stages[key]?.detail ?? ''} /></div>
      <Button onClick={() => { if (key === 'lipsync') setSettingsKind('lipsync'); setView('settings') }}>Check settings</Button>
      {isFaceDetectionFailure(key, project.stages[key]?.detail ?? '') ? <RenderWithoutLipSync /> : <StageRun stage={key} />}
    </div>)}
  </section>
}

export function RunControls() {
  const project = useProject()
  const activeJob = useActiveJob()
  const toast = useStore((s) => s.toast)
  const applyJob = useStore((s) => s.applyJob)
  const setRunViewOpen = useStore((s) => s.setRunViewOpen)
  if (!project) return null
  const pid = project.id

  async function runAll() {
    try {
      applyJob(await api.runPipeline(pid))
    } catch (e) {
      toast('error', e instanceof Error ? e.message : 'Failed to run pipeline')
    }
  }

  async function cancel(jobId: string) {
    try {
      await api.cancelJob(jobId)
    } catch (e) {
      toast('error', e instanceof Error ? e.message : 'Failed to cancel job')
    }
  }

  if (activeJob) {
    const label = activeJob.stage ? STAGE_LABELS[activeJob.stage] : 'Queued'
    return (
      <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexShrink: 0 }}>
        <button
          type="button"
          onClick={() => setRunViewOpen(true)}
          title={activeJob.message || 'Show live progress'}
          style={{
            display: 'flex', alignItems: 'center', gap: 8, height: 36, padding: '0 12px', cursor: 'pointer',
            borderRadius: 'var(--r-md)', border: '1px solid var(--accent)', background: 'var(--accent-dim)',
            color: 'var(--accent-text)', fontSize: 13, fontWeight: 500,
          }}
        >
          <span style={{
            width: 8, height: 8, borderRadius: '50%', background: 'var(--accent)',
            animation: 'od-pulse 1000ms ease-in-out infinite',
          }} />
          {label}
          <span className="timecode" style={{ color: 'inherit' }}>{Math.round(activeJob.progress * 100)}%</span>
        </button>
        <Button variant="danger" onClick={() => void cancel(activeJob.id)}>Cancel</Button>
      </div>
    )
  }

  // kept song lines are skipped by translate/synthesize, so their dirty flags don't count
  const changed = project.segments.filter(
    (s) => needsDub(project, s),
  ).length
  return (
    <Button variant={hasCurrentRender(project) ? 'default' : 'primary'} onClick={() => void runAll()} disabled={!project.media}>
      <Icon name="play" size={12} />
      {changed > 0 ? `Run ${changed} changed ${changed === 1 ? 'line' : 'lines'}` : 'Run pipeline'}
    </Button>
  )
}
