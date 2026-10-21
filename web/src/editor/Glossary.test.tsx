import { beforeEach, describe, expect, it, vi } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { demoProject } from '../test/fixtures'
import type { GlossaryEntry, Project } from '../types'

// The modal saves through the store, which PATCHes the whole glossary and adopts the project the
// server answers with (a renamed term also rewrites translations server-side).
const updateProject = vi.fn(async (_pid: string, patch: { glossary?: GlossaryEntry[] }): Promise<Project> => ({
  ...demoProject,
  glossary: patch.glossary ?? [],
  segments: demoProject.segments.map((s) => ({ ...s, translated_text: '(en) Uchida-san', synth_dirty: true })),
}))

vi.mock('../api/client', () => ({
  api: { updateProject: (pid: string, patch: { glossary?: GlossaryEntry[] }) => updateProject(pid, patch) },
  ApiError: class ApiError extends Error {},
  subscribeProjectEvents: () => () => {},
}))

import { GlossaryButton, GlossaryModal, cleanEntries } from './Glossary'
import { useStore } from '../state/store'

const entries: GlossaryEntry[] = [
  { source: '内田', target: 'Ueda', kind: 'name', pronunciation: '', notes: '' },
  { source: 'リップリップ', target: 'LipLip', kind: 'group', pronunciation: '', notes: '' },
]

describe('Glossary', () => {
  beforeEach(() => {
    updateProject.mockClear()
    useStore.setState({ project: { ...demoProject, glossary: entries }, toasts: [] })
  })

  it('shows the entry count on the top-bar button and opens the editor', async () => {
    render(<GlossaryButton />)
    await userEvent.click(screen.getByRole('button', { name: 'Glossary (2)' }))
    expect(screen.getByDisplayValue('Ueda')).toBeInTheDocument()
    expect(screen.getByDisplayValue('リップリップ')).toBeInTheDocument()
  })

  it('saves edited renderings and pronunciations and adopts the server project', async () => {
    const onClose = vi.fn()
    render(<GlossaryModal entries={entries} onClose={onClose} />)

    const rendering = screen.getByRole('textbox', { name: 'Rendering 1' })
    await userEvent.clear(rendering)
    await userEvent.type(rendering, 'Uchida')
    await userEvent.type(screen.getByRole('textbox', { name: 'Pronunciation 1' }), 'oo-CHEE-dah')
    await userEvent.click(screen.getByRole('button', { name: 'Remove リップリップ' }))
    await userEvent.click(screen.getByRole('button', { name: 'Add term' }))
    await userEvent.type(screen.getByRole('textbox', { name: 'Source 2' }), ' 大野 ')
    await userEvent.type(screen.getByRole('textbox', { name: 'Rendering 2' }), 'Ono')
    await userEvent.click(screen.getByRole('button', { name: 'Add term' })) // left blank: dropped
    await userEvent.click(screen.getByRole('button', { name: 'Save' }))

    expect(updateProject).toHaveBeenCalledWith(demoProject.id, {
      glossary: [
        { source: '内田', target: 'Uchida', kind: 'name', pronunciation: 'oo-CHEE-dah', notes: '' },
        { source: '大野', target: 'Ono', kind: 'name', pronunciation: '', notes: '' },
      ],
    })
    expect(onClose).toHaveBeenCalled()
    const project = useStore.getState().project
    expect(project?.glossary.map((e) => e.target)).toEqual(['Uchida', 'Ono'])
    expect(project?.segments[0].translated_text).toBe('(en) Uchida-san')
    expect(useStore.getState().toasts.map((t) => t.kind)).toEqual(['success'])
  })

  it('reports a failed save and keeps the modal open', async () => {
    updateProject.mockRejectedValueOnce(new Error('server exploded'))
    const onClose = vi.fn()
    render(<GlossaryModal entries={entries} onClose={onClose} />)
    await userEvent.click(screen.getByRole('button', { name: 'Save' }))
    expect(onClose).not.toHaveBeenCalled()
    expect(useStore.getState().toasts.map((t) => [t.kind, t.text])).toEqual([['error', 'server exploded']])
  })

  it('cleanEntries trims fields and drops incomplete rows', () => {
    expect(cleanEntries([
      { source: ' 内田 ', target: ' Uchida ', kind: 'name', pronunciation: ' oo ', notes: '' },
      { source: 'x', target: '', kind: 'term', pronunciation: '', notes: '' },
    ])).toEqual([{ source: '内田', target: 'Uchida', kind: 'name', pronunciation: 'oo', notes: '' }])
  })
})
