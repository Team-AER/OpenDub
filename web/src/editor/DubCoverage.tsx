import type { Project } from '../types'
import { dubStatus } from './dubStatus'

export function DubCoverage({ project }: { project: Project }) {
  const status = dubStatus(project)
  return <div aria-label="Dub coverage" style={{ fontSize: 12, lineHeight: 1.5, color: status.complete ? 'var(--text-dim)' : 'var(--warn-text)' }}>
    <strong>{status.translated}/{status.total} {project.script_source === 'english_srt' ? 'English' : 'translated'} lines · {status.voiced}/{status.total} voiced lines</strong>
    {status.guidance && <div>{status.guidance}</div>}
  </div>
}
