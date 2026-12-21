import { beforeEach, expect, it, vi } from 'vitest'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { demoProject, mockProvider } from '../test/fixtures'
import type { Project, ProviderInfo } from '../types'

const { updateProject, runPipeline } = vi.hoisted(() => ({ updateProject: vi.fn(), runPipeline: vi.fn() }))
vi.mock('../api/client', () => ({ api: { updateProject, runPipeline } }))
import { useStore } from '../state/store'
import { LipSyncControls, RenderWithoutLipSync } from './LipSyncControls'

const providers: ProviderInfo[] = [
  ['none', 'No lip sync'], ['wav2lip', 'Wav2Lip'], ['latentsync', 'LatentSync'], ['xdub', 'X-Dub (anime preview)'], ['replicate', 'Replicate (cloud)'],
].map(([id, name]) => ({
  ...mockProvider,
  meta: { ...mockProvider.meta, id: `lipsync.${id}`, kind: 'lipsync', name },
  available: id !== 'replicate', reason: id === 'replicate' ? 'api_key not configured' : 'ready',
}))

beforeEach(() => {
  useStore.setState({ project: demoProject, providers, jobs: {}, view: 'editor', settingsKind: 'separation', toasts: [] })
  updateProject.mockReset().mockImplementation(async (_id: string, patch: Partial<Project>) => ({ ...demoProject, ...patch, pipeline: { ...demoProject.pipeline, ...patch.pipeline } }))
  runPipeline.mockReset().mockResolvedValue({ id: 'lip-job', status: 'queued', kind: 'pipeline', stages: ['lipsync', 'render'] })
})

it('offers all models, persists each selection, and only runs on request', async () => {
  const user = userEvent.setup()
  render(<LipSyncControls />)
  expect(screen.getAllByRole('option')).toHaveLength(5)
  for (const id of ['wav2lip', 'latentsync', 'xdub', 'replicate', 'none']) {
    await user.selectOptions(screen.getByRole('combobox', { name: 'Lip-sync model' }), `lipsync.${id}`)
    await waitFor(() => expect(useStore.getState().project?.pipeline.lipsync.provider_id).toBe(`lipsync.${id}`))
    expect(useStore.getState().project?.pipeline.tts).toEqual(demoProject.pipeline.tts)
  }
  expect(runPipeline).not.toHaveBeenCalled()
  await user.selectOptions(screen.getByRole('combobox'), 'lipsync.latentsync')
  await user.click(screen.getByRole('button', { name: 'Run lip sync & render' }))
  expect(runPipeline).toHaveBeenCalledWith(demoProject.id, ['lipsync', 'render'])
  expect(screen.getByRole('combobox')).toBeDisabled()
})

it('allows selecting an unconfigured model and opens its settings stage', async () => {
  const user = userEvent.setup()
  render(<LipSyncControls />)
  await user.selectOptions(screen.getByRole('combobox'), 'lipsync.replicate')
  expect(screen.getByRole('status')).toHaveTextContent('api_key not configured')
  expect(screen.getByRole('button', { name: 'Run lip sync & render' })).toBeDisabled()
  await user.click(screen.getByRole('button', { name: 'Configure lip sync' }))
  expect(useStore.getState().view).toBe('settings')
  expect(useStore.getState().settingsKind).toBe('lipsync')
})

it('requires a finished mix and retains the selection when saving fails', async () => {
  useStore.setState({ project: { ...demoProject, stages: { ...demoProject.stages, mix: { status: 'dirty', detail: '', updated_at: null } } } })
  updateProject.mockRejectedValueOnce(new Error('Connection lost'))
  render(<LipSyncControls />)
  expect(screen.getByRole('button', { name: 'Render without lip sync' })).toBeDisabled()
  await userEvent.selectOptions(screen.getByRole('combobox'), 'lipsync.wav2lip')
  await waitFor(() => expect(useStore.getState().toasts.at(-1)?.text).toBe('Connection lost'))
  expect(screen.getByRole('combobox')).toHaveValue('lipsync.none')
  expect(runPipeline).not.toHaveBeenCalled()
})

it('recovers explicitly by switching lip sync off before rerendering the current dub', async () => {
  useStore.setState({ project: { ...demoProject, pipeline: { ...demoProject.pipeline, lipsync: { provider_id: 'lipsync.wav2lip', options: {} } } } })
  render(<RenderWithoutLipSync />)
  expect(updateProject).not.toHaveBeenCalled()
  expect(runPipeline).not.toHaveBeenCalled()
  await userEvent.click(screen.getByRole('button', { name: 'Render without lip sync' }))
  expect(updateProject).toHaveBeenCalledWith(demoProject.id, {
    pipeline: { lipsync: { provider_id: 'lipsync.none', options: {} } },
  })
  expect(updateProject.mock.invocationCallOrder[0]).toBeLessThan(runPipeline.mock.invocationCallOrder[0])
  expect(runPipeline).toHaveBeenCalledWith(demoProject.id, ['lipsync', 'render'])
  expect(screen.getByRole('button', { name: 'Render without lip sync' })).toBeDisabled()
})

it('does not run the failing model again if saving the recovery choice fails', async () => {
  updateProject.mockRejectedValueOnce(new Error('Unable to save'))
  render(<RenderWithoutLipSync />)
  await userEvent.click(screen.getByRole('button', { name: 'Render without lip sync' }))
  await waitFor(() => expect(useStore.getState().toasts.at(-1)?.text).toBe('Unable to save'))
  expect(runPipeline).not.toHaveBeenCalled()
})


it('explains the anime preview limit and prevents running a longer project', async () => {
  render(<LipSyncControls />)
  await userEvent.selectOptions(screen.getByRole('combobox'), 'lipsync.xdub')
  expect(screen.getByRole('status')).toHaveTextContent('Upload a clip of up to 3 seconds')
  expect(screen.getByRole('button', { name: 'Run lip sync & render' })).toBeDisabled()
  expect(runPipeline).not.toHaveBeenCalled()
})


it('keeps partial preview coverage visible after a successful run', () => {
  const detail = 'X-Dub preview: animated 25/38 frames (1.00s). Kept 13 frames (0.52s) unchanged where tracking was uncertain or the shot changed.'
  useStore.setState({ project: {
    ...demoProject,
    pipeline: { ...demoProject.pipeline, lipsync: { provider_id: 'lipsync.xdub', options: {} } },
    stages: { ...demoProject.stages, lipsync: { status: 'done', detail, updated_at: null } },
  } })
  render(<LipSyncControls />)
  expect(screen.getByRole('status')).toHaveTextContent(detail)
})
