import { expect, it } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { StageFailure, stageFailureSummary } from './StageFailure'

it.each(['Wav2Lip', 'LatentSync'])("explains %s's saved traceback while keeping diagnostics accessible", async (model) => {
  const detail = `${model} inference failed (exit code 1). Last output:\nTraceback\nRuntimeError: Face not detected`
  render(<StageFailure stage="lipsync" detail={detail} />)
  expect(screen.getByText(/could not detect a usable face/)).toBeVisible()
  expect(screen.getByLabelText('Technical error details')).not.toBeVisible()
  await userEvent.click(screen.getByText('Technical details'))
  expect(screen.getByLabelText('Technical error details')).toBeVisible()
  expect(screen.getByLabelText('Technical error details').textContent).toBe(detail)
})

it('preserves actionable plain errors and does not mislabel other stages', () => {
  expect(stageFailureSummary('translate', 'API token missing')).toBe('API token missing')
  expect(stageFailureSummary('transcribe', 'Face not detected')).toBe('Face not detected')
  expect(stageFailureSummary('lipsync', 'Traceback\nCUDA out of memory')).not.toContain('anime')
})
