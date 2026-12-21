// Synced transcript list: click to select + seek, follows the playhead while
// playing, shows per-segment dirty state and a project-wide progress summary.
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { speakerColor, useProject, useStore } from '../state/store'
import { formatTime, keepsOriginal, needsTranslation } from '../types'
import { SubtitleImport } from './SubtitleImport'
import type { Segment, Speaker } from '../types'

export function TranscriptList() {
  const project = useProject()
  const selection = useStore((s) => s.selection)
  const playhead = useStore((s) => s.playhead)
  const playing = useStore((s) => s.playing)
  const selectSegment = useStore((s) => s.selectSegment)
  const rowRefs = useRef(new Map<string, HTMLButtonElement>())
  const listRef = useRef<HTMLDivElement>(null)
  const [rail, setRail] = useState({ top: 0, height: 0 })

  const segments = project?.segments ?? []
  const sorted = useMemo(() => [...segments].sort((a, b) => a.start - b.start), [segments])

  const currentId = useMemo(() => {
    const seg = sorted.find((s) => s.start <= playhead && playhead < s.end)
    return seg?.id ?? null
  }, [sorted, playhead])

  // Follow the playhead while playing: scroll the current row into view when
  // it changes.
  useEffect(() => {
    if (!playing || !currentId) return
    rowRefs.current.get(currentId)?.scrollIntoView({ block: 'nearest' })
  }, [currentId, playing])
  useLayoutEffect(() => {
    const measure = () => {
      const row = selection ? rowRefs.current.get(selection) : null
      setRail(row ? { top: row.offsetTop + 10, height: Math.max(0, row.offsetHeight - 20) } : { top: 0, height: 0 })
    }
    measure()
    const observer = new ResizeObserver(measure)
    if (listRef.current) observer.observe(listRef.current)
    return () => observer.disconnect()
  }, [selection, sorted])

  if (!project) return null

  const translated = segments.filter((s) => s.translated_text.trim() !== '').length
  const voiced = segments.filter((s) => s.active_take_id != null).length
  const kept = segments.filter((s) => keepsOriginal(project, s)).length

  return (
    <div style={{ height: '100%', display: 'flex', flexDirection: 'column' }}>
      <div style={{
        minHeight: 58, flexShrink: 0, padding: '8px 16px', borderBottom: '1px solid var(--border-strong)',
        display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8,
      }}>
        <span className="serif" style={{ fontSize: 20 }}>Script</span>
        {/* wraps onto a second line (the header has room for two) rather than clipping the kept count */}
        <span className="timecode script-summary" style={{ fontSize: 11, lineHeight: 1.5, textAlign: 'right' }}>
          <span>{segments.length} lines</span><span>{translated} {project.script_source === 'english_srt' ? 'English ready' : 'translated'}</span><span>{voiced} voiced</span>{kept > 0 && <span>{kept} kept</span>}
        </span>
      </div>
      <div style={{ flex: 1, minHeight: 0, overflowY: 'auto' }}>
        <SubtitleImport />
        <div ref={listRef} style={{ position: 'relative' }}>
        <span className="script-selection-rail" aria-hidden="true" style={{ transform: `translateY(${rail.top}px)`, height: rail.height }} />
        {sorted.length === 0 && (
          <div style={{ padding: 16, fontSize: 13, color: 'var(--text-dim)' }}>
            {project.separation_target === 'dialogue' && project.stages.transcribe?.status === 'done'
              ? 'No spoken dialogue was detected. The mix keeps the background, including songs.'
              : 'The script appears here once the Transcribe stage has run.'}
          </div>
        )}
        {sorted.map((seg) => (
          <Row
            key={seg.id}
            segment={seg}
            speaker={project.speakers.find((sp) => sp.id === seg.speaker_id)}
            color={speakerColor(project, seg.speaker_id)}
            selected={selection === seg.id}
            current={currentId === seg.id}
            kept={keepsOriginal(project, seg)}
            imported={project.script_source === 'english_srt'}
            translateDirty={needsTranslation(project, seg)}
            onClick={() => selectSegment(seg.id, true)}
            registerRef={(el) => {
              if (el) rowRefs.current.set(seg.id, el)
              else rowRefs.current.delete(seg.id)
            }}
          />
        ))}
        </div>
      </div>
    </div>
  )
}

function Row({ segment, speaker, color, selected, current, kept, imported, translateDirty, onClick, registerRef }: {
  segment: Segment
  speaker: Speaker | undefined
  color: string
  selected: boolean
  current: boolean
  kept: boolean
  imported: boolean
  translateDirty: boolean
  onClick: () => void
  registerRef: (el: HTMLButtonElement | null) => void
}) {
  const flag = kept ? '' : imported && !speaker ? 'assign speaker' : imported && !segment.translated_text.trim() ? 'needs English wording' : translateDirty ? 'needs re-translate' : segment.synth_dirty ? 'needs re-voice' : ''

  return (
    <button
      type="button"
      ref={registerRef}
      className="script-row"
      onClick={onClick}
      aria-pressed={selected}
      style={{
        width: '100%', textAlign: 'left', border: 'none', borderBottom: '1px solid var(--border)',
        background: selected ? 'var(--bg-overlay)' : 'transparent', cursor: 'pointer',
        padding: '10px 16px', display: 'flex', flexDirection: 'column', gap: 4,
      }}
    >
      <span style={{ display: 'flex', alignItems: 'center', flexWrap: 'wrap', gap: 8, fontSize: 11, width: '100%' }}>
        <span className="timecode" style={{ fontSize: 11, color: current ? 'var(--accent)' : 'var(--text-dim)' }}>
          {formatTime(segment.start, true).slice(0, -2)}
        </span>
        <span style={{ width: 7, height: 7, borderRadius: '50%', background: color, flexShrink: 0 }} />
        <span style={{ color, fontWeight: 500 }}>{speaker?.name ?? 'Unknown'}</span>
        <span style={{ flex: 1 }} />
        {kept && <span style={{ color: 'var(--accent-text)' }}>♪ song · kept</span>}
        {flag && <span style={{ color: 'var(--warn-text)' }}>{flag}</span>}
      </span>
      {kept ? (
        <span style={{ fontSize: 13, lineHeight: 1.4, color: 'var(--text-faint)', fontStyle: 'italic' }}>
          — original song kept —
        </span>
      ) : (
        <span style={{
          fontSize: 13, lineHeight: 1.4, color: segment.translated_text ? 'var(--text)' : 'var(--text-faint)',
          fontStyle: segment.translated_text ? 'normal' : 'italic',
        }}>
          {segment.translated_text || (imported ? '— enter English wording —' : '— untranslated —')}
        </span>
      )}
      <span style={{ fontSize: 12, lineHeight: 1.4, color: 'var(--text-dim)' }}>{segment.source_text}</span>
    </button>
  )
}
