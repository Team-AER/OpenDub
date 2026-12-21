import { beforeEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { demoProject } from '../test/fixtures'
import type { Job, Project } from '../types'

const { importSubtitles } = vi.hoisted(() => ({ importSubtitles: vi.fn() }))
vi.mock('../api/client', () => ({ api: { importSubtitles }, subscribeProjectEvents: () => () => {} }))
import { useStore } from '../state/store'
import { SubtitleImport } from './SubtitleImport'

const imported: Project = {
  ...demoProject, script_source: 'english_srt', subtitle_filename: 'english.srt',
  subtitle_cues: [{ index: 1, start: 1, end: 3.2, text: 'Original English wording' }],
  subtitle_warnings: ['Cue 1 overlaps multiple spoken lines; enter English wording manually.'],
  segments: [{ ...demoProject.segments[0], translated_text: '' }],
}

beforeEach(() => {
  importSubtitles.mockReset()
  useStore.setState({ project: demoProject, jobs: {}, selection: null })
})

describe('English SRT import', () => {
  it('imports an SRT and exposes mapping warnings, original wording, and a missing-line editor action', async () => {
    importSubtitles.mockResolvedValue(imported)
    render(<SubtitleImport />)
    const file = new File(['English'], 'english.srt')
    await userEvent.upload(screen.getByLabelText('Import English SRT file'), file)
    await waitFor(() => expect(importSubtitles).toHaveBeenCalledWith(demoProject.id, file))
    expect(await screen.findByText('English SRT · english.srt')).toBeInTheDocument()
    expect(screen.getByText(imported.subtitle_warnings[0])).toBeVisible()
    await userEvent.click(screen.getByText('View uploaded English cues (1)'))
    expect(screen.getByText('Original English wording')).toBeVisible()
    await userEvent.click(screen.getByRole('button', { name: 'Edit first missing English line' }))
    expect(useStore.getState().selection).toBe(imported.segments[0].id)
  })

  it('keeps the current project after a rejected replacement and allows retrying the same file', async () => {
    useStore.setState({ project: imported })
    importSubtitles.mockRejectedValueOnce(new Error('Invalid SRT timing')).mockResolvedValueOnce(imported)
    render(<SubtitleImport />)
    const file = new File(['bad'], 'english.srt')
    const input = screen.getByLabelText('Import English SRT file')
    await userEvent.upload(input, file)
    expect(await screen.findByRole('alert')).toHaveTextContent('Invalid SRT timing')
    expect(useStore.getState().project).toBe(imported)
    await userEvent.upload(input, file)
    await waitFor(() => expect(importSubtitles).toHaveBeenCalledTimes(2))
    await waitFor(() => expect(screen.queryByRole('alert')).not.toBeInTheDocument())
  })

  it('blocks imports while a job is active, including direct input changes', () => {
    const job: Job = { id: 'job_1', project_id: demoProject.id, kind: 'pipeline', stages: ['transcribe'], segment_id: null, status: 'running', stage: 'transcribe', progress: 0, message: '', error: null, created_at: '', started_at: null, finished_at: null }
    useStore.setState({ jobs: { [job.id]: job } })
    render(<SubtitleImport />)
    expect(screen.getByRole('button', { name: 'Import English SRT' })).toBeDisabled()
    fireEvent.change(screen.getByLabelText('Import English SRT file'), { target: { files: [new File(['English'], 'english.srt')] } })
    expect(importSubtitles).not.toHaveBeenCalled()
  })
})

it('directs an unmatched English cue to speaker assignment without treating its wording as missing', async () => {
  const segment = { ...demoProject.segments[0], id: 'seg_unmatched', speaker_id: '', source_text: '', translated_text: 'An otherwise missed English line' }
  useStore.setState({ project: { ...imported, segments: [segment] } })
  render(<SubtitleImport />)
  expect(screen.getByRole('status')).toHaveTextContent('1 line needs a speaker')
  expect(screen.queryByRole('button', { name: 'Edit first missing English line' })).not.toBeInTheDocument()
  await userEvent.click(screen.getByRole('button', { name: 'Assign first missing speaker' }))
  expect(useStore.getState().selection).toBe(segment.id)
  expect(screen.getByText(/maps it against the original transcript and resets current line edits/)).toBeVisible()
})

it('explains how to recover when imported cues have no detected source speakers', () => {
  const segment = { ...demoProject.segments[0], speaker_id: '', source_text: '', translated_text: 'An otherwise missed English line' }
  useStore.setState({ project: { ...imported, speakers: [], segments: [segment] } })
  render(<SubtitleImport />)
  expect(screen.getByRole('status')).toHaveTextContent('No source speakers were detected. Check transcription and speaker detection settings, then rerun Transcribe.')
  expect(screen.queryByRole('button', { name: 'Assign first missing speaker' })).not.toBeInTheDocument()
})
