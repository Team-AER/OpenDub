import { useRef, useState } from 'react'
import { api } from '../api/client'
import { Button } from '../components/primitives'
import { useActiveJob, useProject, useStore } from '../state/store'
import { formatTime, keepsOriginal } from '../types'

export function SubtitleImport() {
  const project = useProject()
  const activeJob = useActiveJob()
  const applyProject = useStore((s) => s.applyProject)
  const selectSegment = useStore((s) => s.selectSegment)
  const input = useRef<HTMLInputElement>(null)
  const [uploading, setUploading] = useState(false)
  const [error, setError] = useState('')
  if (!project) return null
  const imported = project.script_source === 'english_srt'
  const unassigned = imported ? project.segments.filter((s) => !keepsOriginal(project, s) && !project.speakers.some((sp) => sp.id === s.speaker_id)) : []
  const missing = imported ? project.segments.filter((s) => !keepsOriginal(project, s) && !s.translated_text.trim()) : []

  async function upload(file: File) {
    if (!project || uploading || activeJob) return
    if (!file.name.toLowerCase().endsWith('.srt')) {
      setError('Choose an .srt subtitle file.')
      return
    }
    setUploading(true)
    setError('')
    try {
      applyProject(await api.importSubtitles(project.id, file))
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not import subtitles.')
    } finally {
      setUploading(false)
    }
  }

  return <div style={{ padding: '10px 16px', borderBottom: '1px solid var(--border-strong)', fontSize: 12, flexShrink: 0 }}>
    <div style={{ display: 'flex', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
      <strong style={{ overflowWrap: 'anywhere' }}>{imported ? `English SRT · ${project.subtitle_filename}` : 'Generated English translation'}</strong>
      <Button disabled={uploading || !!activeJob || project.target_lang !== 'en'} onClick={() => input.current?.click()}>
        {uploading ? 'Importing…' : imported ? 'Replace English SRT' : 'Import English SRT'}
      </Button>
    </div>
    <p style={{ margin: '6px 0', color: 'var(--text-dim)' }}>
      {imported ? 'Translation is off. Transcription and speaker detection still run; English wording comes from your SRT. Replacing the SRT maps it against the original transcript and resets current line edits and voice takes.' : 'Importing an SRT replaces the current English script and voice takes, and turns translation off. Transcription and speaker detection still run.'}
    </p>
    {activeJob && <p style={{ color: 'var(--text-dim)' }}>Wait for the current job to finish before importing subtitles.</p>}
    <input ref={input} type="file" aria-label="Import English SRT file" accept=".srt" hidden onChange={(event) => {
      const file = event.target.files?.[0]
      event.target.value = ''
      if (file) void upload(file)
    }} />
    {error && <p role="alert" style={{ color: 'var(--err-text)', overflowWrap: 'anywhere' }}>{error}</p>}
    {!!project.subtitle_cues.length && <details style={{ maxHeight: 180, overflowY: 'auto' }}>
      <summary>View uploaded English cues ({project.subtitle_cues.length})</summary>
      <ol style={{ paddingLeft: 24 }}>{project.subtitle_cues.map((cue) => <li key={cue.index} value={cue.index} style={{ margin: '8px 0' }}>
        <span className="timecode">{formatTime(cue.start, true)} – {formatTime(cue.end, true)}</span>
        <div style={{ whiteSpace: 'pre-wrap' }}>{cue.text}</div>
      </li>)}</ol>
    </details>}
    {!!project.subtitle_warnings.length && <details open style={{ color: 'var(--warn-text)', maxHeight: 150, overflowY: 'auto' }}>
      <summary>Subtitle mapping warnings ({project.subtitle_warnings.length})</summary>
      <ul style={{ paddingLeft: 18 }}>{project.subtitle_warnings.map((warning, i) => <li key={i}>{warning}</li>)}</ul>
    </details>}
    {!!unassigned.length && <div role="status" style={{ color: 'var(--warn-text)' }}>
      {project.speakers.length === 0 ? <p>No source speakers were detected. Check transcription and speaker detection settings, then rerun Transcribe.</p> : <>
        <p>{unassigned.length} {unassigned.length === 1 ? 'line needs' : 'lines need'} a speaker. Select each line and choose its speaker in the inspector before voicing.</p>
        <Button onClick={() => selectSegment(unassigned[0].id, true)}>Assign first missing speaker</Button>
      </>}
    </div>}
    {!!missing.length && <div role="status" style={{ color: 'var(--warn-text)' }}>
      <p>{missing.length} {missing.length === 1 ? 'line needs' : 'lines need'} English wording. Select each line and enter it in the inspector before voicing.</p>
      <Button onClick={() => selectSegment(missing[0].id, true)}>Edit first missing English line</Button>
    </div>}
  </div>
}
