// Settings view: per-stage provider selection + dynamic config forms.
// The configurability heart of the product — every pipeline stage's provider
// (self-hosted OSS vs cloud API) is picked and configured here.
import { useEffect, useId, useRef, useState } from 'react'
import './settings.css'
import { api } from '../api/client'
import { Icon } from '../components/Icon'
import { Badge, Button, Checkbox, Field, Select, Spinner, TextInput } from '../components/primitives'
import { NavLink, TopBar } from '../components/TopBar'
import { useStore } from '../state/store'
import { PROVIDER_KINDS, SECRET_MASK, SONG_MODE_LABELS } from '../types'
import type { ConfigField, Project, ProviderInfo, LegacyKind, SongMode } from '../types'

const KIND_LABELS: Record<LegacyKind, string> = {
  separation: 'Separation',
  asr: 'Transcription',
  diarization: 'Diarization',
  song_detection: 'Songs',
  translation: 'Translation',
  tts: 'Voice',
  lipsync: 'Lip sync',
}

const KIND_DESCRIPTIONS: Record<LegacyKind, string> = {
  separation: 'Splits the voices from the music and effects. Dialogue separators leave singing in the background; vocal separators extract speech and singing together.',
  asr: 'Transcribes the spoken dialogue in the source language to text.',
  diarization: 'Identifies who is speaking and groups lines by speaker.',
  song_detection:
    'Finds sung passages (theme songs, inserts) so they can keep the original vocals instead of being dubbed. Runs only when song handling is set to "Keep original songs".',
  translation: "Translates the transcript into the project's target language.",
  tts: "Synthesizes the dubbed voice, cloning each speaker's tone and emotional delivery.",
  lipsync: 'Re-times mouth movement in the video to match the new dub audio.',
}

/** Draft values keyed by ConfigField.key. Booleans stay booleans; everything
 *  else (string/number/select/secret) is edited as a string and converted on save. */
type Draft = Record<string, string | boolean>

function initDraft(info: ProviderInfo): Draft {
  const draft: Draft = {}
  for (const field of info.meta.fields) {
    const raw = info.configured_options[field.key]
    if (field.type === 'boolean') {
      draft[field.key] = raw !== undefined && raw !== null ? Boolean(raw) : Boolean(field.default)
    } else if (field.type === 'secret') {
      // Never surface the mask (or any prior secret) as an editable value — only the
      // "configured" hint communicates that something is set. Leave blank = unchanged.
      draft[field.key] = raw === SECRET_MASK ? '' : (raw != null ? String(raw) : '')
    } else if (raw !== undefined && raw !== null) {
      draft[field.key] = String(raw)
    } else {
      draft[field.key] = field.default != null ? String(field.default) : ''
    }
  }
  return draft
}

function buildPayload(fields: ConfigField[], draft: Draft): Record<string, unknown> {
  const payload: Record<string, unknown> = {}
  for (const field of fields) {
    const value = draft[field.key]
    if (field.type === 'boolean') {
      payload[field.key] = Boolean(value)
      continue
    }
    const str = typeof value === 'string' ? value : String(value ?? '')
    if (field.type === 'secret') {
      // A blank secret means "leave unchanged" (the saved key is never echoed back
      // into the form), so it must be omitted rather than sent as a clear.
      if (str !== '') payload[field.key] = str
      continue
    }
    if (str === '') {
      payload[field.key] = '' // explicit empty — the server deletes the saved key
      continue
    }
    if (field.type === 'number') {
      const n = parseFloat(str)
      if (!Number.isNaN(n)) payload[field.key] = n
      continue
    }
    payload[field.key] = str
  }
  return payload
}

function truncate(text: string, max: number): string {
  return text.length > max ? `${text.slice(0, max - 1)}…` : text
}

export function ProviderSettings({ onBack }: { onBack?: () => void }) {
  const project = useStore((s) => s.project)
  const providers = useStore((s) => s.providers)
  const loadProviders = useStore((s) => s.loadProviders)
  const setView = useStore((s) => s.setView)
  const closeProject = useStore((s) => s.closeProject)

  const activeKind = useStore((s) => s.settingsKind)
  const setActiveKind = useStore((s) => s.setSettingsKind)

  useEffect(() => {
    void loadProviders()
  }, [loadProviders])

  const kindProviders = providers
    .filter((p) => p.meta.kind === activeKind)
    .sort((a, b) => {
      if (a.meta.runtime !== b.meta.runtime) return a.meta.runtime === 'local' ? -1 : 1
      return a.meta.name.localeCompare(b.meta.name)
    })

  const BUILT_IN = /(mock|passthrough|none|single_speaker|heuristic)$/

  return (
    <div className="settings-view">
      <TopBar padX={48} onBrand={() => (project ? closeProject() : setView('library'))}>
        <NavLink label="Library" onClick={() => (project ? closeProject() : setView('library'))} />
        {project && <NavLink label="Editor" onClick={() => setView('editor')} />}
        {onBack && <NavLink label="Pipeline" onClick={onBack} />}
        <NavLink label="Settings" active onClick={() => setView('settings')} />
        <div style={{ flex: 1 }} />
      </TopBar>

      <div className="settings-layout">
        <nav aria-label="Pipeline stages" className="settings-sidebar">
          <h1 className="serif" style={{ margin: '0 0 4px', fontSize: 40, lineHeight: 1 }}>The signal chain</h1>
          <p style={{ margin: '0 0 14px', fontSize: 13, color: 'var(--text-dim)' }}>
            Each stage hands off to one provider. Mix local models, cloud APIs and built-in fallbacks freely.
          </p>
          <label className="settings-stage-picker">
            <span className="eyebrow">Pipeline stage</span>
            <Select value={activeKind} onChange={(value) => setActiveKind(value as LegacyKind)}
              options={PROVIDER_KINDS.map((kind, i) => ({ value: kind, label: `${String(i + 1).padStart(2, '0')} · ${KIND_LABELS[kind]}` }))} />
          </label>
          <div className="settings-stage-list">
          {PROVIDER_KINDS.map((kind, i) => {
            const active = kind === activeKind
            const selectedId = project?.pipeline[kind]?.provider_id
            const selected = providers.find((p) => p.meta.id === selectedId)
            const tag = !selected ? null : BUILT_IN.test(selected.meta.id) ? 'BUILT-IN' : selected.meta.runtime === 'local' ? 'LOCAL' : 'CLOUD'
            return (
              <button
                key={kind}
                type="button"
                aria-current={active ? 'true' : undefined}
                onClick={() => setActiveKind(kind)}
                style={{
                  minHeight: 58, padding: '0 14px', borderRadius: 10, cursor: 'pointer', textAlign: 'left',
                  display: 'flex', alignItems: 'center', gap: 12, color: 'var(--text)',
                  border: `1px solid ${active ? 'var(--border-strong)' : 'transparent'}`,
                  background: active ? 'var(--bg-raised)' : 'transparent',
                }}
              >
                <span className="timecode" style={{ fontSize: 11, color: active ? 'var(--accent)' : 'var(--text-dim)' }}>
                  {String(i + 1).padStart(2, '0')}
                </span>
                <span style={{ flex: 1, minWidth: 0, display: 'flex', flexDirection: 'column', gap: 2 }}>
                  <span style={{ fontSize: 14, fontWeight: 500 }}>{KIND_LABELS[kind]}</span>
                  {project && (
                    <span style={{
                      fontSize: 12, color: 'var(--text-dim)', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis',
                    }}>
                      {selected?.meta.name ?? '—'}
                    </span>
                  )}
                </span>
                {tag && (
                  <span className="timecode" style={{
                    fontSize: 10, letterSpacing: '0.06em',
                    color: tag === 'LOCAL' ? 'var(--ok)' : tag === 'CLOUD' ? 'var(--accent-text)' : 'var(--text-dim)',
                  }}>
                    {tag}
                  </span>
                )}
              </button>
            )
          })}
          </div>
          <div style={{ flex: 1 }} />
          <p className="settings-storage-note" style={{ margin: '16px 0 0', fontSize: 12, color: 'var(--text-dim)' }}>
            Global provider configuration is saved to <span style={{ fontFamily: 'var(--mono)', fontSize: 11 }}>configs/settings.yaml</span>. Environment
            variables override the file.
          </p>
        </nav>

        <div className="settings-content">
          <div style={{ maxWidth: 920 }}>
            <p className="settings-scope">{project ? <>Provider selection: <strong>{project.name}</strong>. Configuration is shared across projects.</> : <>Global provider configuration. Open a project to choose its providers.</>}</p>
            <div className="timecode" style={{ fontSize: 11, letterSpacing: '0.08em', color: 'var(--accent)' }}>
              STAGE {String(PROVIDER_KINDS.indexOf(activeKind) + 1).padStart(2, '0')}
            </div>
            <h2 className="serif" style={{ fontSize: 40, lineHeight: 1, margin: '6px 0' }}>{KIND_LABELS[activeKind]}</h2>
            <div style={{ fontSize: 14, color: 'var(--text-dim)', marginBottom: 22, maxWidth: 640 }}>
              {KIND_DESCRIPTIONS[activeKind]}
            </div>

            {activeKind === 'translation' && project?.script_source === 'english_srt' && <p role="status" className="settings-scope">Translation is off for this project. The uploaded English SRT supplies the script; edit English wording in the line inspector.</p>}
            {activeKind === 'song_detection' && project && <SongModeField project={project} />}
            {activeKind === 'lipsync' && (
              <p className="settings-scope">
                Wav2Lip and LatentSync run locally and Replicate runs in the cloud; all three expect human faces.
                X-Dub is an experimental anime preview for clips of up to 3 seconds.
                Configure local model files or a Replicate API token below, then select one provider per project.
                In the editor, use “Run lip sync & render” to test it with the current dub mix.
              </p>
            )}

            {kindProviders.length === 0 && (
              <div style={{ fontSize: 13, color: 'var(--text-dim)' }}>No providers registered for this stage.</div>
            )}

            {kindProviders.map((info) => (
              <ProviderCard key={info.meta.id} info={info} kind={activeKind} />
            ))}
          </div>
        </div>
      </div>
    </div>
  )
}

const SONG_MODES = Object.keys(SONG_MODE_LABELS) as SongMode[]

/** Per-project song handling — the switch that makes the Songs stage run at all. */
function SongModeField({ project }: { project: Project }) {
  const applyProject = useStore((s) => s.applyProject)
  const toast = useStore((s) => s.toast)
  const providers = useStore((s) => s.providers)
  const dialogue = providers.find((p) => p.meta.id === project.pipeline.separation.provider_id)
    ?.meta.separation_target === 'dialogue'

  async function selectMode(song_mode: SongMode) {
    if (song_mode === project.song_mode) return
    try {
      applyProject(await api.updateProject(project.id, { song_mode }))
      toast('success', `${SONG_MODE_LABELS[song_mode]} for ‹${project.name}›`)
    } catch (e) {
      toast('error', e instanceof Error ? e.message : 'Failed to update song handling')
    }
  }

  async function setKeepUntranscribed(keep_untranscribed_vocals: boolean) {
    try {
      applyProject(await api.updateProject(project.id, { keep_untranscribed_vocals }))
      toast('success', `${keep_untranscribed_vocals ? 'Keeping' : 'Dropping'} untranscribed vocals for ‹${project.name}›`)
    } catch (e) {
      toast('error', e instanceof Error ? e.message : 'Failed to update vocal handling')
    }
  }

  if (dialogue) {
    return (
      <p style={{ maxWidth: 520, fontSize: 13, color: 'var(--text-dim)' }}>
        The selected dialogue separator keeps songs, including singing, in the background
        automatically. Song detection and per-line song overrides are unused after separation.
        Run the pipeline from Separate to apply a changed separator.
      </p>
    )
  }

  return (
    <div style={{ maxWidth: 420, marginBottom: 18 }}>
      <Field
        label={`Song handling for ‹${project.name}›`}
        help="Keep original songs: sung lines play their original vocals over the music; only spoken lines are dubbed."
      >
        <Select
          value={project.song_mode}
          onChange={(v) => void selectMode(v as SongMode)}
          options={SONG_MODES.map((m) => ({ value: m, label: SONG_MODE_LABELS[m] }))}
        />
      </Field>
      <Checkbox
        checked={project.keep_untranscribed_vocals}
        onChange={(v) => void setKeepUntranscribed(v)}
        label="Keep original vocals no line covers"
        title="Singing, laughs and shouts that no transcribed line covers stay in the mix instead of going silent. Lines the transcription missed then play in the source language — untick to drop them."
      />
    </div>
  )
}

function ProviderCard({ info, kind }: { info: ProviderInfo; kind: LegacyKind }) {
  const project = useStore((s) => s.project)
  const applyProject = useStore((s) => s.applyProject)
  const loadProviders = useStore((s) => s.loadProviders)
  const toast = useStore((s) => s.toast)

  const { meta, available, reason, configured_options: configuredOptions } = info

  const [expanded, setExpanded] = useState(false)
  const configurationId = useId()
  const configurationRef = useRef<HTMLDivElement>(null)
  useEffect(() => {
    configurationRef.current?.toggleAttribute('inert', !expanded)
  }, [expanded])
  const [draft, setDraft] = useState<Draft>(() => initDraft(info))
  const [saving, setSaving] = useState(false)
  const [testing, setTesting] = useState(false)

  // Re-seed the draft only when this specific provider's saved config actually
  // changes (e.g. after this card's own Save), not on unrelated store refreshes.
  const configuredKey = JSON.stringify(configuredOptions)
  useEffect(() => {
    setDraft(initDraft(info))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [meta.id, configuredKey])

  const selected = project?.pipeline[kind]?.provider_id === meta.id

  async function selectProvider() {
    if (!project || (kind === 'translation' && project.script_source === 'english_srt')) return
    try {
      const updated = await api.updateProject(project.id, {
        pipeline: { [kind]: { provider_id: meta.id, options: {} } },
      })
      applyProject(updated)
      toast('success', `${meta.name} set as the ${KIND_LABELS[kind]} provider`)
    } catch (e) {
      toast('error', e instanceof Error ? e.message : 'Failed to update pipeline provider')
    }
  }

  async function save() {
    setSaving(true)
    try {
      await api.saveProviderOptions(meta.id, buildPayload(meta.fields, draft))
      await loadProviders()
      toast('success', `Saved ${meta.name} settings`)
    } catch (e) {
      toast('error', e instanceof Error ? e.message : 'Failed to save settings')
    } finally {
      setSaving(false)
    }
  }

  async function test() {
    setTesting(true)
    try {
      const res = await api.checkProvider(meta.id)
      toast(res.available ? 'success' : 'error', res.reason || (res.available ? `${meta.name} is ready` : 'Not available'))
    } catch (e) {
      toast('error', e instanceof Error ? e.message : 'Check failed')
    } finally {
      setTesting(false)
    }
  }

  function renderField(field: ConfigField) {
    const value = draft[field.key]

    if (field.type === 'boolean') {
      return (
        <label
          key={field.key}
          style={{
            gridColumn: '1 / -1', display: 'flex', alignItems: 'center', gap: 8,
            fontSize: 13, padding: '6px 0', cursor: 'pointer',
          }}
        >
          <input
            type="checkbox"
            checked={Boolean(value)}
            onChange={(e) => setDraft((d) => ({ ...d, [field.key]: e.target.checked }))}
            style={{ width: 16, height: 16, accentColor: 'var(--accent)', cursor: 'pointer' }}
          />
          <span>{field.label}</span>
          {field.help && <span style={{ fontSize: 12, color: 'var(--text-dim)' }}>— {field.help}</span>}
        </label>
      )
    }

    if (field.type === 'select') {
      return (
        <Field key={field.key} label={field.label} help={field.help}>
          <Select
            value={String(value ?? '')}
            onChange={(v) => setDraft((d) => ({ ...d, [field.key]: v }))}
            options={field.options.map((o) => ({ value: o, label: o }))}
          />
        </Field>
      )
    }

    if (field.type === 'secret') {
      const isConfigured = configuredOptions[field.key] === SECRET_MASK
      return (
        <Field key={field.key} label={field.label} help={isConfigured ? 'Configured — write-only, leave blank to keep the saved key.' : field.help}>
          <TextInput
            type="password"
            value={String(value ?? '')}
            onChange={(v) => setDraft((d) => ({ ...d, [field.key]: v }))}
            placeholder={isConfigured ? SECRET_MASK : field.placeholder}
          />
        </Field>
      )
    }

    // string | number
    return (
      <Field key={field.key} label={field.label} help={field.help}>
        <TextInput
          type={field.type === 'number' ? 'number' : 'text'}
          value={String(value ?? '')}
          onChange={(v) => setDraft((d) => ({ ...d, [field.key]: v }))}
          placeholder={field.placeholder}
        />
      </Field>
    )
  }

  const runtimeBadge = meta.runtime === 'local'
    ? <Badge color="var(--ok)" bg="var(--ok-dim)">self-hosted</Badge>
    : <Badge color="var(--accent-text)" bg="var(--accent-dim)">cloud API</Badge>

  const isErrorish = /error|fail|exception/i.test(reason)
  const availColor = available ? 'var(--ok)' : (isErrorish ? 'var(--err-text)' : 'var(--warn-text)')
  const availBg = available ? 'var(--ok-dim)' : (isErrorish ? 'var(--err-dim)' : 'var(--warn-dim)')

  return (
    <div className={`provider-card${selected ? ' is-selected' : ''}`}>
      <div className="provider-overview">
      <div className="provider-heading">
        {project && (
          <input
            type="radio"
            name={`provider-${kind}`}
            disabled={kind === 'translation' && project.script_source === 'english_srt'}
            checked={selected}
            onChange={() => void selectProvider()}
            style={{ cursor: 'pointer', accentColor: 'var(--accent)' }}
            aria-label={`Use ${meta.name} for ${KIND_LABELS[kind]}`}
            title={`Use ${meta.name} for ${KIND_LABELS[kind]}`}
          />
        )}
        <div style={{ fontSize: 15, fontWeight: 500 }}>{meta.name}</div>
        <span className="timecode" style={{ fontSize: 11 }}>{meta.id}</span>
        <div style={{ flex: 1 }} />
        {selected && (
          <span style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 12, color: 'var(--accent-text)' }}>
            <Icon name="check" size={12} /> In use
          </span>
        )}
        {runtimeBadge}
        <span title={reason || undefined}>
          <Badge color={availColor} bg={availBg}>{available ? 'ready' : truncate(reason || 'unavailable', 40)}</Badge>
        </span>
      </div>
      <div className="provider-description">{meta.description.split(/(?<=\.)\s/)[0]}</div>
      {meta.description !== meta.description.split(/(?<=\.)\s/)[0] && (
        <details className="provider-details"><summary>Provider details &amp; licensing</summary>
          <p>{meta.description}</p>
        </details>
      )}
      {!available && reason && <details className="provider-details"><summary>Availability details</summary><p>{reason}</p></details>}

      <button type="button" className="provider-configure" aria-expanded={expanded} aria-controls={configurationId}
        onClick={() => setExpanded((value) => !value)}>
        <Icon name="chevron" size={12} style={{ transform: expanded ? 'none' : 'rotate(-90deg)' }} />
        Configure
      </button>
      </div>
      <div id={configurationId} ref={configurationRef} className={`provider-disclosure${expanded ? ' is-expanded' : ''}`} aria-hidden={!expanded}>
        <div className="provider-disclosure-clip">
        <div className="provider-configuration">
          <p className="provider-config-scope">Shared configuration · applies across projects</p>
          {meta.fields.length === 0 ? (
            <div style={{ fontSize: 12, color: 'var(--text-faint)', marginBottom: 12 }}>
              No configuration required.
            </div>
          ) : (
            <>
              {[
                { label: 'Model files', fields: meta.fields.filter((field) => /(^|_)(path|dir|repo|checkpoint|file)(_|$)/.test(field.key)) },
                { label: 'Runtime & connection', fields: meta.fields.filter((field) => !/(^|_)(path|dir|repo|checkpoint|file)(_|$)/.test(field.key)) },
              ].filter((group) => group.fields.length > 0).map((group) => (
                <fieldset className="provider-field-group" key={group.label}>
                  <legend>{group.label}</legend>
                  <div className="provider-fields">{group.fields.map(renderField)}</div>
                </fieldset>
              ))}
            </>
          )}

          <div className="provider-actions">
            <Button onClick={() => void test()} disabled={testing}>
              {testing ? <Spinner size={12} /> : 'Test connection'}
            </Button>
            <Button variant="primary" onClick={() => void save()} disabled={saving}>
              {saving ? 'Saving…' : 'Save'}
            </Button>
          </div>
        </div>
        </div>
      </div>
    </div>
  )
}
