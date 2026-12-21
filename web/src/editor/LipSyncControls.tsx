import { useState } from 'react'
import { api } from '../api/client'
import { Button, Select } from '../components/primitives'
import { useActiveJob, useProject, useStore } from '../state/store'
import { DubCoverage } from './DubCoverage'

/** Choose any registered lip-sync provider, including ones that still need setup. */
export function LipSyncControls() {
  const project = useProject()
  const activeJob = useActiveJob()
  const providers = useStore((s) => s.providers)
  const applyProject = useStore((s) => s.applyProject)
  const applyJob = useStore((s) => s.applyJob)
  const setView = useStore((s) => s.setView)
  const setSettingsKind = useStore((s) => s.setSettingsKind)
  const toast = useStore((s) => s.toast)
  const [saving, setSaving] = useState(false)
  const [starting, setStarting] = useState(false)
  if (!project) return null

  const options = providers.filter((p) => p.meta.kind === 'lipsync')
  const providerId = project.pipeline.lipsync.provider_id
  const selected = options.find((p) => p.meta.id === providerId)
  const disabled = providerId === 'lipsync.none'
  const busy = saving || starting || !!activeJob
  const mixReady = project.stages.mix?.status === 'done'
  const animePreview = providerId === 'lipsync.xdub'
  const previewTooLong = animePreview && (project.media?.duration ?? 0) > 3
  const canRun = !busy && !previewTooLong && !!project.media && mixReady && (disabled || !!selected?.available)

  async function select(provider_id: string) {
    if (!project || busy || provider_id === providerId) return
    setSaving(true)
    try {
      applyProject(await api.updateProject(project.id, {
        pipeline: { lipsync: { provider_id, options: {} } },
      }))
    } catch (e) {
      toast('error', e instanceof Error ? e.message : 'Could not change lip-sync model')
    } finally {
      setSaving(false)
    }
  }

  async function run() {
    if (!project || !canRun) return
    setStarting(true)
    try {
      // Rendering after inference makes the new result available in preview and export.
      applyJob(await api.runPipeline(project.id, ['lipsync', 'render']))
    } catch (e) {
      toast('error', e instanceof Error ? e.message : 'Could not start lip sync')
    } finally {
      setStarting(false)
    }
  }

  return (
    <section className="lipsync-controls" aria-label="Lip sync controls">
      <label className="lipsync-picker">
        <span className="eyebrow">Lip-sync model</span>
        <Select value={providerId} onChange={(value) => void select(value)} disabled={busy || !options.length}
          options={[
            ...(!selected ? [{ value: providerId, label: disabled ? 'No lip sync' : providerId }] : []),
            ...options.map((p) => ({ value: p.meta.id, label: `${p.meta.name}${p.available ? '' : ' — setup needed'}` })),
          ]} />
      </label>
      <div className="lipsync-status" role="status">
        {saving ? 'Saving selection…' : disabled ? 'Original mouth movement.'
          : !selected ? 'Loading provider status…'
          : selected.available ? `${selected.meta.name} is configured.` : `Setup needed: ${selected.reason}`}
        <span>{mixReady ? 'Uses the current mix and updates the preview and export. Lip sync does not translate dialogue or generate voices.' : 'Run Mix before testing lip sync.'}</span>
        <DubCoverage project={project} />
        {animePreview && <span>{previewTooLong
          ? 'This video is too long for X-Dub preview. Upload a clip of up to 3 seconds showing the speaker.'
          : 'Experimental anime preview: up to 3 seconds. Tracks the first clear face; uncertain frames and later shots keep their original animation.'}</span>}
        {animePreview && project.stages.lipsync?.status === 'done' && <span style={{ color: 'var(--warn-text)' }}>
          {project.stages.lipsync.detail} Review appearance and mouth timing.
        </span>}
      </div>
      <Button onClick={() => { setSettingsKind('lipsync'); useStore.setState({ showProviderSettings: true }); setView('settings') }}>Configure lip sync</Button>
      <Button disabled={!canRun} onClick={() => void run()}>
        {starting ? 'Starting…' : disabled ? 'Render without lip sync' : 'Run lip sync & render'}
      </Button>
    </section>
  )
}

/** Explicit recovery: preserve the dub mix and mark lip sync skipped before rendering. */
export function RenderWithoutLipSync() {
  const project = useProject()
  const activeJob = useActiveJob()
  const applyProject = useStore((s) => s.applyProject)
  const applyJob = useStore((s) => s.applyJob)
  const toast = useStore((s) => s.toast)
  const [starting, setStarting] = useState(false)
  const enabled = !!project?.media && project.stages.mix?.status === 'done' && !activeJob && !starting

  async function recover() {
    if (!project || !enabled) return
    setStarting(true)
    try {
      applyProject(await api.updateProject(project.id, {
        pipeline: { lipsync: { provider_id: 'lipsync.none', options: {} } },
      }))
      applyJob(await api.runPipeline(project.id, ['lipsync', 'render']))
    } catch (e) {
      toast('error', e instanceof Error ? e.message : 'Could not render without lip sync')
    } finally {
      setStarting(false)
    }
  }

  return <Button disabled={!enabled} onClick={() => void recover()}>
    {starting ? 'Starting…' : 'Render without lip sync'}
  </Button>
}
