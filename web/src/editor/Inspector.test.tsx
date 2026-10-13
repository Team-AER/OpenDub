import { beforeEach, describe, expect, it, vi } from 'vitest'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { demoProject } from '../test/fixtures'
import type { Project, Segment } from '../types'

// Mock the API layer: the Inspector commits edits through the store, which calls api.updateSegment.
type SegmentPatch = Partial<Segment>
const updateSegment = vi.fn(async (_pid: string, sid: string, patch: SegmentPatch): Promise<Segment> => {
  const seg = useStore.getState().project?.segments.find((s) => s.id === sid)
  if (!seg) throw new Error(`no segment ${sid}`)
  return { ...seg, ...patch }
})
const regenerateSegment = vi.fn()

vi.mock('../api/client', () => ({
  api: {
    updateSegment: (pid: string, sid: string, patch: SegmentPatch) => updateSegment(pid, sid, patch),
    regenerateSegment: () => regenerateSegment(),
    mediaUrl: (pid: string, rel: string) => `/api/media/${pid}/${rel}`,
  },
  ApiError: class ApiError extends Error {},
  subscribeProjectEvents: () => () => {},
}))

// Import AFTER the mock is registered.
import { Inspector } from './Inspector'
import { useStore } from '../state/store'

const base = demoProject.segments[0]
const SID = base.id

function seed(song: Partial<Pick<Segment, 'song_detected' | 'song_score' | 'song_override'>>, song_mode: Project['song_mode'] = 'keep_original') {
  const segment: Segment = { ...base, ...song }
  useStore.setState({
    project: { ...demoProject, song_mode, segments: [segment] },
    selection: SID,
    jobs: {},
  })
}

const checkbox = () => screen.getByRole('checkbox', { name: 'Song — keep original audio' })

describe('Inspector — song handling', () => {
  beforeEach(() => {
    updateSegment.mockClear()
    regenerateSegment.mockClear()
  })

  it('ticking the checkbox sets a manual keep override', async () => {
    seed({ song_detected: false, song_score: 0.12, song_override: null })
    render(<Inspector />)

    expect(checkbox()).not.toBeChecked()
    expect(screen.getByText('auto · 12%')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Reset to auto' })).not.toBeInTheDocument()

    await userEvent.click(checkbox())
    await waitFor(() => expect(updateSegment).toHaveBeenCalledWith(demoProject.id, SID, { song_override: true }))
    // the store merges the PATCH response, so the line is now kept
    await waitFor(() => expect(checkbox()).toBeChecked())
    expect(screen.getByText('manual')).toBeInTheDocument()
  })

  it('a kept line shows the notice and disables regeneration', () => {
    seed({ song_detected: true, song_score: 0.87, song_override: null })
    render(<Inspector />)

    expect(checkbox()).toBeChecked()
    expect(screen.getByText('auto · 87%')).toBeInTheDocument()
    expect(screen.getByRole('status')).toHaveTextContent('Plays the original song — not translated or voiced.')
    expect(screen.getByRole('button', { name: 'Re-translate' })).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Re-translate' })).toHaveAttribute('title', 'kept as original song')
    expect(screen.getByRole('button', { name: 'Re-voice line' })).toBeDisabled()
  })

  it('a dubbed line keeps regeneration enabled', () => {
    seed({ song_detected: false, song_score: null, song_override: null })
    render(<Inspector />)

    expect(screen.queryByRole('status')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Re-translate' })).toBeEnabled()
    expect(screen.getByRole('button', { name: 'Re-voice line' })).toBeEnabled()
  })

  it('dialogue stems ignore stale song overrides and keep dialogue editing available', () => {
    seed({ song_override: true })
    const project = useStore.getState().project!
    useStore.setState({ project: { ...project, separation_target: 'dialogue' } })
    render(<Inspector />)

    expect(screen.queryByRole('checkbox', { name: 'Song — keep original audio' })).not.toBeInTheDocument()
    expect(screen.getByText(/Singing stays in the background track/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Re-translate' })).toBeEnabled()
    expect(screen.getByRole('button', { name: 'Re-voice line' })).toBeEnabled()
  })

  it('is disabled with a hint when the project dubs songs like dialogue', () => {
    seed({ song_detected: true, song_score: 0.9, song_override: null }, 'dub')
    render(<Inspector />)

    expect(checkbox()).toBeDisabled()
    expect(screen.getByText(/Set Songs → "Keep original songs" in Settings/)).toBeInTheDocument()
    // dub mode: nothing is kept, so no notice and regeneration stays available
    expect(screen.queryByRole('status')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Re-translate' })).toBeEnabled()
  })

  it('"Reset to auto" clears the override with an explicit null', async () => {
    seed({ song_detected: false, song_score: 0.3, song_override: true })
    render(<Inspector />)

    expect(checkbox()).toBeChecked()
    expect(screen.getByText('manual')).toBeInTheDocument()

    await userEvent.click(screen.getByRole('button', { name: 'Reset to auto' }))
    await waitFor(() => expect(updateSegment).toHaveBeenCalledWith(demoProject.id, SID, { song_override: null }))
    // back to the detector's verdict (not sung)
    await waitFor(() => expect(checkbox()).not.toBeChecked())
    expect(screen.getByText('auto · 30%')).toBeInTheDocument()
  })
})
