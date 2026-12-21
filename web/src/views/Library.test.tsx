import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Library } from './Library'
import { useStore } from '../state/store'
import { demoSummary } from '../test/fixtures'
import type { ProjectSummary } from '../types'

const { listProjects, deleteProject, createProject } = vi.hoisted(() => ({ listProjects: vi.fn(), deleteProject: vi.fn(), createProject: vi.fn() }))
vi.mock('../api/client', () => ({
  api: { listProjects, deleteProject, createProject, mediaUrl: () => '/preview.mp4' },
  subscribeProjectEvents: () => () => {},
}))

beforeEach(() => {
  listProjects.mockReset()
  deleteProject.mockReset()
  useStore.setState({ projects: [], projectsStatus: 'idle', projectsError: null })
})

afterEach(() => { vi.useRealTimers() })

describe('Library retrieval', () => {
  it('shows loading until successful emptiness is known', async () => {
    let resolve!: (projects: ProjectSummary[]) => void
    listProjects.mockImplementation(() => new Promise<ProjectSummary[]>((done) => { resolve = done }))
    render(<Library />)
    expect(screen.getByRole('status')).toHaveTextContent('Loading your projects')
    expect(screen.queryByText('No projects yet')).not.toBeInTheDocument()
    expect(screen.queryByText(/0 projects/)).not.toBeInTheDocument()
    await act(async () => resolve([]))
    expect(await screen.findByText('No projects yet')).toBeInTheDocument()
  })

  it('reports failure and retries successfully instead of claiming emptiness', async () => {
    listProjects.mockRejectedValueOnce(new Error('Service unavailable')).mockResolvedValueOnce([demoSummary])
    render(<Library />)
    expect(await screen.findByRole('alert')).toHaveTextContent('Couldn’t load projects')
    expect(screen.queryByText('No projects yet')).not.toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(await screen.findByRole('button', { name: 'Demo Episode' })).toBeInTheDocument()
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })

  it('keeps previously retrieved projects visible on refresh failure', async () => {
    useStore.setState({ projects: [demoSummary], projectsStatus: 'success' })
    listProjects.mockRejectedValueOnce(new Error('Offline'))
    render(<Library />)
    await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent('Couldn’t refresh projects'))
    expect(screen.getByRole('button', { name: 'Demo Episode' })).toBeInTheDocument()
    expect(useStore.getState().projects).toEqual([demoSummary])
  })

  it('ignores a late failed request after a newer successful response', async () => {
    let reject!: (error: Error) => void
    listProjects.mockImplementationOnce(() => new Promise((_, fail) => { reject = fail }))
      .mockResolvedValueOnce([demoSummary])
    const older = useStore.getState().loadProjects()
    await useStore.getState().loadProjects()
    reject(new Error('Late error'))
    await older
    expect(useStore.getState().projectsStatus).toBe('success')
    expect(useStore.getState().projects).toEqual([demoSummary])
    expect(useStore.getState().projectsError).toBeNull()
  })
})


describe('Library polling and deletion focus', () => {
  it('lets a slow refresh finish instead of superseding it every poll', async () => {
    vi.useFakeTimers()
    const active = { ...demoSummary, stages: { ...demoSummary.stages, synthesize: { status: 'running' as const, detail: '', updated_at: null } } }
    useStore.setState({ projects: [active], projectsStatus: 'success' })
    let resolve!: (projects: ProjectSummary[]) => void
    listProjects.mockImplementationOnce(() => new Promise<ProjectSummary[]>((done) => { resolve = done }))
    render(<Library />)
    await act(async () => { await vi.advanceTimersByTimeAsync(15000) })
    expect(listProjects).toHaveBeenCalledTimes(1)
    await act(async () => resolve([demoSummary]))
    expect(useStore.getState().projectsStatus).toBe('success')
    expect(useStore.getState().projects).toEqual([demoSummary])
  })

  it('focuses Library search after deleting the card that opened the dialog', async () => {
    listProjects.mockResolvedValueOnce([demoSummary]).mockResolvedValueOnce([])
    deleteProject.mockResolvedValueOnce({ ok: true })
    render(<Library />)
    const trigger = await screen.findByRole('button', { name: 'Delete project' })
    trigger.focus()
    fireEvent.click(trigger)
    expect(await screen.findByRole('dialog')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Delete' }))
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
    expect(screen.getByRole('searchbox', { name: 'Search projects' })).toHaveFocus()
    expect(screen.queryByRole('button', { name: 'Demo Episode' })).not.toBeInTheDocument()
  })
})


describe('English SRT project creation', () => {
  it('requires an SRT in upload mode and sends it with the selected source', async () => {
    listProjects.mockResolvedValue([])
    createProject.mockRejectedValue(new Error('Test upload stopped'))
    const { container } = render(<Library />)
    const video = new File(['video'], 'episode.mp4', { type: 'video/mp4' })
    fireEvent.change(container.querySelector('input[type="file"]')!, { target: { files: [video] } })
    await userEvent.selectOptions(screen.getByRole('combobox', { name: 'Script source' }), 'english_srt')
    expect(screen.getByRole('button', { name: 'Create project' })).toBeDisabled()
    expect(screen.getByText(/Transcription and speaker detection still run/)).toBeInTheDocument()
    const subtitle = new File(['English'], 'english.srt')
    await userEvent.upload(screen.getByLabelText('English SRT file'), subtitle)
    await userEvent.click(screen.getByRole('button', { name: 'Create project' }))
    expect(createProject).toHaveBeenCalledWith(video, 'episode', 'ja', 'en', expect.any(Function), { scriptSource: 'english_srt', subtitleFile: subtitle })
  })

  it('rejects an invalid extension and omits a previously chosen SRT after switching back', async () => {
    listProjects.mockResolvedValue([])
    createProject.mockRejectedValue(new Error('Test upload stopped'))
    const { container } = render(<Library />)
    fireEvent.change(container.querySelector('input[type="file"]')!, { target: { files: [new File(['video'], 'episode.mp4')] } })
    await userEvent.selectOptions(screen.getByRole('combobox', { name: 'Script source' }), 'english_srt')
    await userEvent.setup({ applyAccept: false }).upload(screen.getByLabelText('English SRT file'), new File(['bad'], 'script.txt'))
    expect(screen.getByRole('alert')).toHaveTextContent('Choose an .srt subtitle file')
    expect(screen.getByRole('button', { name: 'Create project' })).toBeDisabled()
    await userEvent.upload(screen.getByLabelText('English SRT file'), new File(['English'], 'english.srt'))
    await userEvent.selectOptions(screen.getByRole('combobox', { name: 'Script source' }), 'translation')
    await userEvent.click(screen.getByRole('button', { name: 'Create project' }))
    expect(createProject).toHaveBeenLastCalledWith(expect.any(File), 'episode', 'ja', 'en', expect.any(Function), { scriptSource: 'translation', subtitleFile: undefined })
  })
})
