import { expect, it } from 'vitest'
import { demoProject } from '../test/fixtures'
import { dubStatus } from './dubStatus'

it('does not treat finished empty stages as generated dialogue', () => {
  expect(dubStatus({ ...demoProject, segments: [] })).toMatchObject({ complete: false, voiced: 0, translated: 0 })
  expect(dubStatus({ ...demoProject, segments: [] }).guidance).toContain('Run Transcribe')
})

it('checks the selected take exists and is current, not just the dirty flag', () => {
  const line = { ...demoProject.segments[0], active_take_id: 'selected', takes: [
    { id: 'other', path: 'audio/old.wav', duration: 2, provider_id: 'tts.indextts', rate_factor: 1, created_at: '' },
  ] }
  expect(dubStatus({ ...demoProject, segments: [line] }).voiced).toBe(0)
  const voiced = { ...line, active_take_id: 'other' }
  expect(dubStatus({ ...demoProject, segments: [voiced] }).complete).toBe(true)
  expect(dubStatus({ ...demoProject, segments: [{ ...voiced, synth_dirty: true }] }).complete).toBe(false)
})

it('requires wording even when translation is marked clean and preserves kept songs', () => {
  const line = { ...demoProject.segments[0], translated_text: '' }
  expect(dubStatus({ ...demoProject, segments: [line] }).guidance).toContain('need translation')
  expect(dubStatus({ ...demoProject, script_source: 'english_srt', segments: [line] }).guidance).toContain('English lines are empty')
  expect(dubStatus({ ...demoProject, song_mode: 'keep_original', segments: [{ ...line, song_override: true }] })).toMatchObject({ complete: true, total: 0 })
})
