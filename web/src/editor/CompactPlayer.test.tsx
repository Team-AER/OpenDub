import { beforeEach, expect, it, vi } from 'vitest'
import { fireEvent, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { demoProject } from '../test/fixtures'

vi.mock('../api/client', () => ({ api: { mediaUrl: (pid: string, path: string) => `/api/media/${pid}/${path}` } }))
import { useStore } from '../state/store'
import { Player } from './CompactPlayer'

beforeEach(() => {
  useStore.setState({
    project: { ...demoProject,
      pipeline: { ...demoProject.pipeline, lipsync: { provider_id: 'lipsync.latentsync', options: {} } },
      stages: { ...demoProject.stages, lipsync: { status: 'done', detail: '', updated_at: '2026-10-27T12:00:00Z' } },
    },
    playing: false, audioTrack: 'original', playhead: 7, seekRequest: null,
  })
})

it('compares original and lip-synced video while preserving playback position', async () => {
  const { container } = render(<Player />)
  expect(container.querySelector('video')?.src).toContain('/playback.mp4')
  await userEvent.click(screen.getByRole('button', { name: /Dubbed$/ }))
  const synced = container.querySelector('video')!
  expect(synced.src).toContain('/render/lipsync.mp4?v=')
  expect(synced.muted).toBe(true)
  fireEvent.loadedMetadata(synced)
  expect(synced.currentTime).toBe(7)
  await userEvent.click(screen.getByRole('button', { name: /Original$/ }))
  const original = container.querySelector('video')!
  expect(original.src).toContain('/playback.mp4')
  expect(original.muted).toBe(false)
  fireEvent.loadedMetadata(original)
  expect(original.currentTime).toBe(7)
})

it('does not show a stale lip-sync result after the provider changes', () => {
  const project = useStore.getState().project!
  useStore.setState({ audioTrack: 'dub', project: { ...project,
    stages: { ...project.stages, lipsync: { status: 'dirty', detail: '', updated_at: null } },
  } })
  const { container } = render(<Player />)
  expect(container.querySelector('video')?.src).toContain('/playback.mp4')
})

it('labels an existing mix without generated voices and explains how to create them', () => {
  useStore.setState({ audioTrack: 'dub', project: { ...useStore.getState().project!, segments: [] } })
  render(<Player />)
  expect(screen.getByText(/MIX · NO GENERATED VOICES/)).toBeInTheDocument()
  expect(screen.getByRole('status')).toHaveTextContent('Run Transcribe on a clip with audible speech')
})
