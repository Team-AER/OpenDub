import { beforeEach, expect, it, vi } from 'vitest'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { demoProject, mockProvider } from '../test/fixtures'
import { SECRET_MASK, type ProviderInfo } from '../types'

const provider: ProviderInfo = {
  ...mockProvider,
  meta: { ...mockProvider.meta, id: 'separation.test', kind: 'separation', name: 'Test separator',
    description: 'Separates dialogue. License and model provenance remain available.',
    fields: [
      { key: 'repo_dir', label: 'Model repository', type: 'string', default: '/models/test', placeholder: '', options: [], help: 'Full model path' },
      { key: 'api_key', label: 'API key', type: 'secret', default: '', placeholder: '', options: [], help: 'Connection credential' },
    ],
  },
  configured_options: { api_key: SECRET_MASK },
}
const updateProject = vi.fn()
const saveProviderOptions = vi.fn(async (..._args: unknown[]) => ({}))
vi.mock('../api/client', () => ({ api: {
  listProviders: async () => useStore.getState().providers,
  updateProject: (...args: unknown[]) => updateProject(...args),
  saveProviderOptions: (...args: unknown[]) => saveProviderOptions(...args),
} }))
import { ProviderSettings as Settings } from './ProviderSettings'
import { useStore } from '../state/store'

beforeEach(() => {
  useStore.setState({ providers: [provider], project: null })
  saveProviderOptions.mockClear()
})

it('preserves an unsaved configuration through collapse and makes closed controls inert', async () => {
  const user = userEvent.setup()
  render(<Settings />)
  const toggle = screen.getByRole('button', { name: 'Configure' })
  const panel = document.getElementById(toggle.getAttribute('aria-controls')!)!
  expect(panel).toHaveAttribute('inert')
  await user.click(toggle)
  expect(toggle).toHaveAttribute('aria-expanded', 'true')
  expect(panel).not.toHaveAttribute('inert')
  const repository = screen.getByLabelText(/Model repository/)
  await user.clear(repository)
  await user.type(repository, '/models/changed')
  await user.click(toggle)
  expect(panel).toHaveAttribute('inert')
  await user.click(toggle)
  expect(screen.getByLabelText(/Model repository/)).toHaveValue('/models/changed')
  expect(screen.getByText('Model files')).toBeInTheDocument()
  expect(screen.getByText('Runtime & connection')).toBeInTheDocument()
})

it('retains full provider details and saves configuration without changing the provider selection', async () => {
  const user = userEvent.setup()
  render(<Settings />)
  await user.click(screen.getByText('Provider details & licensing'))
  expect(screen.getByText(provider.meta.description)).toBeVisible()
  await user.click(screen.getByRole('button', { name: 'Configure' }))
  await user.click(screen.getByRole('button', { name: 'Save' }))
  await waitFor(() => expect(saveProviderOptions).toHaveBeenCalledWith('separation.test', { repo_dir: '/models/test' }))
  expect(useStore.getState().project).toBeNull()
})


it('disables project translation selection when the English SRT supplies the script', async () => {
  useStore.setState({ project: { ...demoProject, script_source: 'english_srt' }, settingsKind: 'translation', providers: [mockProvider] })
  render(<Settings />)
  expect(screen.getByRole('status')).toHaveTextContent('Translation is off for this project')
  const choice = screen.getByRole('radio', { name: 'Use Mock translator for Translation' })
  expect(choice).toBeDisabled()
  await userEvent.click(choice)
  expect(updateProject).not.toHaveBeenCalled()
})
