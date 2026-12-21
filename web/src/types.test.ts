import { describe, expect, it } from 'vitest'
import type { Project, Segment } from './types'
import {
  PROVIDER_KINDS, SONG_MODE_LABELS, STAGE_LABELS, STAGE_ORDER, formatTime, isSong, keepsOriginal,
} from './types'

describe('formatTime', () => {
  it('formats sub-hour durations as m:ss', () => {
    expect(formatTime(29.4)).toBe('0:29')
    expect(formatTime(75)).toBe('1:15')
  })

  it('formats hour+ durations as h:mm:ss', () => {
    expect(formatTime(3661)).toBe('1:01:01')
  })

  it('clamps negatives and non-finite to zero', () => {
    expect(formatTime(-5)).toBe('0:00')
    expect(formatTime(Infinity)).toBe('0:00')
  })

  it('optionally appends milliseconds', () => {
    expect(formatTime(1.234, true)).toBe('0:01.234')
  })

  it('does not lose a millisecond to float error', () => {
    expect(formatTime(6.3, true)).toBe('0:06.300')
    expect(formatTime(5.8, true)).toBe('0:05.800')
  })
})

describe('stage metadata', () => {
  it('has a label for every stage in order', () => {
    expect(STAGE_ORDER).toHaveLength(11)
    for (const key of STAGE_ORDER) expect(STAGE_LABELS[key]).toBeTruthy()
  })

  it('runs song detection right after transcribe', () => {
    expect(STAGE_ORDER.indexOf('songs')).toBe(STAGE_ORDER.indexOf('transcribe') + 1)
    expect(PROVIDER_KINDS).toContain('song_detection')
    expect(Object.keys(SONG_MODE_LABELS)).toEqual(['dub', 'keep_original'])
  })
})

describe('song gating', () => {
  const seg = (over: Partial<Segment>): Segment => ({
    words: [], skipped: false,
    id: 'seg_1', start: 0, end: 1, speaker_id: '', source_text: '', translated_text: '',
    emotion: '', emotion_detected: '', notes: '', takes: [], active_take_id: null, translate_dirty: false,
    synth_dirty: false, song_detected: false, song_score: null, song_override: null, ...over,
  })
  const proj = (song_mode: Project['song_mode']) => ({ song_mode } as Project)

  it('manual override wins over detection', () => {
    expect(isSong(seg({}))).toBe(false)
    expect(isSong(seg({ song_detected: true }))).toBe(true)
    expect(isSong(seg({ song_detected: true, song_override: false }))).toBe(false)
    expect(isSong(seg({ song_detected: false, song_override: true }))).toBe(true)
  })

  it('keeps original only in keep_original mode', () => {
    const sung = seg({ song_detected: true })
    expect(keepsOriginal(proj('dub'), sung)).toBe(false)
    expect(keepsOriginal(proj('keep_original'), sung)).toBe(true)
    expect(keepsOriginal(proj('keep_original'), seg({}))).toBe(false)
  })

  it('uses produced dialogue stems even after selecting a vocal separator', () => {
    const project = { ...proj('keep_original'), separation_target: 'dialogue' as const }
    expect(keepsOriginal(project, seg({ song_override: true }))).toBe(false)
  })
})
