import { beforeEach, expect, it, vi } from 'vitest'
import { render, screen } from '@testing-library/react'
import { demoProject } from '../test/fixtures'
import type { Job } from '../types'

vi.mock('../api/client', () => ({ api: {}, subscribeProjectEvents: () => () => {} }))
import { useStore } from '../state/store'
import { RunView } from './RunView'

const run: Job = { id: 'job_preview', project_id: demoProject.id, kind: 'pipeline', stages: ['lipsync', 'render'], segment_id: null,
  status: 'done', stage: 'render', progress: 1, message: '', error: null, created_at: '2026-10-27T12:00:00Z', started_at: '2026-10-27T12:00:00Z', finished_at: '2026-10-27T12:00:01Z' }

beforeEach(() => useStore.setState({ project: { ...demoProject, segments: [], speakers: [] }, jobs: { [run.id]: run }, runViewOpen: true }))

it('explains an empty-script lip-sync preview without claiming dubbing success', () => {
  render(<RunView />)
  expect(screen.getByRole('heading', { name: 'The dub needs attention.' })).toBeInTheDocument()
  expect(screen.getByLabelText('Dub coverage')).toHaveTextContent('0/0 translated lines · 0/0 voiced lines')
  expect(screen.getByText(/This run reused the existing mix/)).toBeInTheDocument()
  expect(screen.queryByText('FINAL CUT READY')).not.toBeInTheDocument()
  expect(screen.queryByText('dubbed.mp4 is ready to watch.')).not.toBeInTheDocument()
  expect(screen.queryByText('Listening for distinct voices…')).not.toBeInTheDocument()
})
