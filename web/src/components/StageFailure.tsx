import { STAGE_LABELS, type StageKey } from '../types'

export function isFaceDetectionFailure(stage: StageKey | null | undefined, detail: string) {
  return stage === 'lipsync' && /face not detected/i.test(detail)
}

/** Also recognizes failures saved before friendly messages were introduced. */
export function stageFailureSummary(stage: StageKey | null | undefined, detail: string) {
  if (isFaceDetectionFailure(stage, detail)) {
    return 'The model could not detect a usable face in this clip. These face detectors do not reliably recognize anime faces. Retrying the same settings is unlikely to help. Choose “Render without lip sync” to keep the original animation with your dubbed audio.'
  }
  if (/Traceback|Last output:/i.test(detail)) {
    return `${stage ? STAGE_LABELS[stage] : 'The run'} could not finish. Open technical details to inspect the error.`
  }
  return detail || 'The stage could not finish. Check provider settings before retrying.'
}

export function StageFailure({ stage, detail }: { stage?: StageKey | null; detail: string }) {
  const summary = stageFailureSummary(stage, detail)
  return <>
    <p style={{ fontSize: 13, lineHeight: 1.5, margin: '4px 0' }}>{summary}</p>
    {summary !== detail && detail && <details style={{ fontSize: 12, marginTop: 8 }}>
      <summary style={{ cursor: 'pointer' }}>Technical details</summary>
      <pre tabIndex={0} aria-label="Technical error details" style={{
        maxHeight: 180, overflow: 'auto', whiteSpace: 'pre-wrap', overflowWrap: 'anywhere',
        fontFamily: 'var(--mono)', fontSize: 11, lineHeight: 1.5, padding: 10,
        background: 'var(--bg-raised)', borderRadius: 6,
      }}>{detail}</pre>
    </details>}
  </>
}
