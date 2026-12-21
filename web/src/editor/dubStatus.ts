import { keepsOriginal, needsTranslation } from '../types'
import type { Project, Segment } from '../types'

export function hasCurrentVoice(segment: Segment): boolean {
  return !segment.synth_dirty && segment.takes.some((take) =>
    take.id === segment.active_take_id && !!take.path && take.duration > 0)
}

/** Stage completion alone does not establish that any translated speech exists. */
export function dubStatus(project: Project) {
  const lines = project.segments.filter((segment) => !keepsOriginal(project, segment))
  const translated = lines.filter((segment) => segment.translated_text.trim() && !needsTranslation(project, segment)).length
  const voiced = lines.filter(hasCurrentVoice).length
  const complete = project.segments.length > 0 && translated === lines.length && voiced === lines.length
  let guidance = ''
  if (!project.segments.length) {
    guidance = 'No dialogue lines: this project has no translated script or generated voices. Run Transcribe on a clip with audible speech, or import an English SRT, then run the pipeline.'
  } else if (!lines.length) {
    guidance = 'All lines keep their original audio. No translated speech is expected with the current song settings.'
  } else if (translated < lines.length) {
    guidance = project.script_source === 'english_srt'
      ? 'Some English lines are empty. Fill them in or import a corrected SRT, then run the pipeline.'
      : 'Some lines need translation. Check Settings → Translation and run the pipeline to create the script, voices, mix, and video.'
  } else if (voiced < lines.length) {
    guidance = 'Some lines need voicing. Check Settings → Voice and run the pipeline to create the voices, mix, and video.'
  }
  return { total: lines.length, translated, voiced, complete, guidance }
}
