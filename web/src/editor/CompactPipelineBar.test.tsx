import { beforeEach, describe, expect, it, vi } from 'vitest'
import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { demoProject } from '../test/fixtures'
import type { Job } from '../types'

const { runPipeline } = vi.hoisted(() => ({ runPipeline: vi.fn() }))
vi.mock('../api/client', () => ({ api: { runPipeline }, subscribeProjectEvents: () => () => {} }))
import { useStore } from '../state/store'
import { hasCurrentRender, PipelineFailures, PipelineStepper } from './CompactPipelineBar'

const job: Job = { id: 'job-stage', project_id: demoProject.id, kind: 'pipeline', stages: ['translate'], segment_id: null, status: 'queued', progress: 0, stage: null, message: '', error: null, created_at: '', started_at: null, finished_at: null }
const voicedProject = { ...demoProject, segments: [{ ...demoProject.segments[0], active_take_id: 'take_ready',
  takes: [{ id: 'take_ready', path: 'audio/ready.wav', duration: 2, provider_id: 'tts.indextts', rate_factor: 1, created_at: '' }],
}] }

describe('Pipeline stage inspection and execution', () => {
  beforeEach(() => {
    runPipeline.mockReset().mockResolvedValue(job)
    useStore.setState({ project: demoProject, jobs: {}, view: 'editor', runViewOpen: false })
  })

  it('promotes export only when rendered output is current', () => {
    expect(hasCurrentRender(voicedProject)).toBe(true)
    expect(hasCurrentRender(demoProject)).toBe(false)
    expect(hasCurrentRender({ ...demoProject, segments: [] })).toBe(false)
    expect(hasCurrentRender({ ...demoProject, segments: [{ ...demoProject.segments[0], synth_dirty: true }] })).toBe(false)
    expect(hasCurrentRender({ ...demoProject, stages: { ...demoProject.stages, mix: { status: 'dirty', detail: '', updated_at: null } } })).toBe(false)
  })

  it('inspects a completed stage without creating a job, then runs only on the explicit action', async () => {
    render(<PipelineStepper />)
    const stage = within(screen.getByRole('navigation', { name: 'Pipeline stages' })).getByRole('button', { name: /Translate/ })
    await userEvent.click(stage)
    expect(stage).toHaveAttribute('aria-expanded', 'true')
    expect(runPipeline).not.toHaveBeenCalled()
    expect(useStore.getState().jobs).toEqual({})
    await userEvent.click(screen.getByRole('button', { name: 'Re-run Translate' }))
    await waitFor(() => expect(runPipeline).toHaveBeenCalledWith(demoProject.id, ['translate']))
    expect(runPipeline).toHaveBeenCalledTimes(1)
    expect(useStore.getState().jobs[job.id]).toEqual(job)
    expect(screen.getByRole('button', { name: 'Re-run Translate' })).toBeDisabled()
  })

  it('disables translation for uploaded English and ignores stale translation flags', async () => {
    const project = { ...voicedProject, script_source: 'english_srt' as const, segments: [{ ...voicedProject.segments[0], translate_dirty: true }] }
    expect(hasCurrentRender(project)).toBe(true)
    useStore.setState({ project })
    render(<PipelineStepper />)
    await userEvent.click(within(screen.getByRole('navigation', { name: 'Pipeline stages' })).getByRole('button', { name: /Translate off/ }))
    expect(screen.getByRole('button', { name: 'Translation off' })).toBeDisabled()
    expect(screen.getByText(/Uploaded English wording is preserved/)).toBeInTheDocument()
    expect(runPipeline).not.toHaveBeenCalled()
  })

  it('keeps failed-stage details visible with settings and intentional retry actions', async () => {
    useStore.setState({ project: { ...demoProject, stages: { ...demoProject.stages, translate: { status: 'error', detail: 'Provider credentials are missing.', updated_at: null } } } })
    render(<PipelineFailures />)
    expect(screen.getByRole('status')).toHaveTextContent('Provider credentials are missing.')
    expect(runPipeline).not.toHaveBeenCalled()
    await userEvent.click(screen.getByRole('button', { name: 'Check settings' }))
    expect(useStore.getState().view).toBe('settings')
    expect(runPipeline).not.toHaveBeenCalled()
    await userEvent.click(screen.getByRole('button', { name: 'Retry Translate' }))
    expect(runPipeline).toHaveBeenCalledWith(demoProject.id, ['translate'])
  })

  it('offers recovery instead of a blind retry for anime face-detection failures', async () => {
    useStore.setState({ project: { ...demoProject, stages: { ...demoProject.stages, lipsync: {
      status: 'error', detail: 'LatentSync inference failed. Last output:\nRuntimeError: Face not detected', updated_at: null,
    } } } })
    render(<PipelineFailures />)
    expect(screen.getByRole('status')).toHaveTextContent('do not reliably recognize anime faces')
    expect(screen.getByLabelText('Technical error details')).not.toBeVisible()
    expect(screen.queryByRole('button', { name: 'Retry Lip sync' })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Render without lip sync' })).toBeEnabled()
    await userEvent.click(screen.getByRole('button', { name: 'Check settings' }))
    expect(useStore.getState().settingsKind).toBe('lipsync')
    expect(runPipeline).not.toHaveBeenCalled()
  })

  it('rerenders after an explicit lip-sync retry', async () => {
    useStore.setState({ project: { ...demoProject, stages: { ...demoProject.stages,
      lipsync: { status: 'error', detail: 'Worker unavailable', updated_at: null },
    } } })
    render(<PipelineFailures />)
    await userEvent.click(screen.getByRole('button', { name: 'Retry Lip sync & render' }))
    expect(runPipeline).toHaveBeenCalledWith(demoProject.id, ['lipsync', 'render'])
  })

  it('cannot bypass an out-of-date mix through the stage retry', async () => {
    useStore.setState({ project: { ...demoProject, stages: { ...demoProject.stages,
      mix: { status: 'dirty', detail: '', updated_at: null },
      lipsync: { status: 'error', detail: 'Worker unavailable', updated_at: null },
    } } })
    render(<PipelineFailures />)
    const retry = screen.getByRole('button', { name: 'Retry Lip sync & render' })
    expect(retry).toBeDisabled()
    expect(retry).toHaveAttribute('title', 'Run Mix before lip sync.')
    await userEvent.click(retry)
    expect(runPipeline).not.toHaveBeenCalled()
  })
})
