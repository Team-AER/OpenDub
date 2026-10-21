// Project glossary: one fixed rendering per recurring name/term, built by the translator's
// first pass and curated here. Each entry can also carry how the dub should *say* the name
// (a respelling or phoneme string), which replaces the spelling in the text sent to the TTS.
import type { CSSProperties } from 'react'
import { useState } from 'react'
import { Button, Modal, Select } from '../components/primitives'
import { NavLink } from '../components/TopBar'
import { useProject, useStore } from '../state/store'
import { GLOSSARY_KIND_LABELS } from '../types'
import type { GlossaryEntry, GlossaryKind } from '../types'

const KIND_OPTIONS = (Object.keys(GLOSSARY_KIND_LABELS) as GlossaryKind[]).map((k) => ({
  value: k, label: GLOSSARY_KIND_LABELS[k],
}))

const emptyEntry = (): GlossaryEntry => ({ source: '', target: '', kind: 'name', pronunciation: '', notes: '' })

const cellStyle: CSSProperties = {
  background: 'var(--bg)', border: '1px solid var(--border-strong)', borderRadius: 'var(--r-sm)',
  padding: '0 9px', minHeight: 32, fontSize: 13, width: '100%',
}

function Cell({ value, onChange, label, placeholder }: {
  value: string; onChange: (v: string) => void; label: string; placeholder?: string
}) {
  return (
    <input
      aria-label={label}
      value={value}
      placeholder={placeholder}
      onChange={(e) => onChange(e.target.value)}
      style={cellStyle}
    />
  )
}

/** Trim every field and drop rows the user left without a source or a rendering. */
export function cleanEntries(entries: GlossaryEntry[]): GlossaryEntry[] {
  return entries
    .map((e) => ({
      ...e, source: e.source.trim(), target: e.target.trim(),
      pronunciation: e.pronunciation.trim(), notes: e.notes.trim(),
    }))
    .filter((e) => e.source && e.target)
}

export function GlossaryButton() {
  const project = useProject()
  const [open, setOpen] = useState(false)
  if (!project) return null
  const n = project.glossary.length
  return (
    <>
      <NavLink label={n ? `Glossary (${n})` : 'Glossary'} onClick={() => setOpen(true)} />
      {open && <GlossaryModal entries={project.glossary} onClose={() => setOpen(false)} />}
    </>
  )
}

export function GlossaryModal({ entries, onClose }: { entries: GlossaryEntry[]; onClose: () => void }) {
  const updateGlossary = useStore((s) => s.updateGlossary)
  const toast = useStore((s) => s.toast)
  const [draft, setDraft] = useState<GlossaryEntry[]>(() => entries.map((e) => ({ ...e })))
  const [saving, setSaving] = useState(false)

  const patch = (i: number, p: Partial<GlossaryEntry>) =>
    setDraft((d) => d.map((e, k) => (k === i ? { ...e, ...p } : e)))
  const remove = (i: number) => setDraft((d) => d.filter((_, k) => k !== i))

  async function save() {
    setSaving(true)
    try {
      await updateGlossary(cleanEntries(draft))
      toast('success', 'Glossary saved')
      onClose()
    } catch (e) {
      toast('error', e instanceof Error ? e.message : 'Failed to save the glossary')
    } finally {
      setSaving(false)
    }
  }

  const grid: CSSProperties = {
    display: 'grid', gridTemplateColumns: '1.1fr 1.1fr 96px 1.3fr 32px', gap: 6, alignItems: 'center',
  }

  return (
    <Modal title="Glossary" onClose={onClose} width={760}>
      <p style={{ fontSize: 12, color: 'var(--text-dim)', margin: '0 0 12px', lineHeight: 1.5 }}>
        Names and terms the translator must spell the same way in every line. It fills this in on the
        first translate run; your edits win from then on. Renaming a term rewrites existing
        translations. <em>Pronunciation</em> is what the voice actually says for that spelling
        (a respelling like <code>oo-CHEE-dah</code> or phonemes your TTS understands) — lines that
        use it are re-voiced on the next synthesize run.
      </p>
      <div style={{ ...grid, marginBottom: 4 }}>
        {['Source', 'Rendering', 'Kind', 'Pronunciation', ''].map((h) => (
          <span key={h} className="eyebrow">{h}</span>
        ))}
      </div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
        {draft.map((e, i) => (
          <div key={i} style={grid}>
            <Cell label={`Source ${i + 1}`} value={e.source} placeholder="内田" onChange={(v) => patch(i, { source: v })} />
            <Cell label={`Rendering ${i + 1}`} value={e.target} placeholder="Uchida" onChange={(v) => patch(i, { target: v })} />
            <Select
              value={e.kind}
              options={KIND_OPTIONS}
              onChange={(v) => patch(i, { kind: v as GlossaryKind })}
              style={{ minHeight: 32, padding: '0 6px' }}
            />
            <Cell label={`Pronunciation ${i + 1}`} value={e.pronunciation} placeholder="as spelled" onChange={(v) => patch(i, { pronunciation: v })} />
            <button
              type="button"
              aria-label={`Remove ${e.source || `entry ${i + 1}`}`}
              title="Remove"
              onClick={() => remove(i)}
              style={{ border: 'none', background: 'transparent', color: 'var(--text-dim)', cursor: 'pointer', fontSize: 16, lineHeight: 1 }}
            >
              ×
            </button>
          </div>
        ))}
        {draft.length === 0 && (
          <div style={{ fontSize: 13, color: 'var(--text-dim)', padding: '8px 0' }}>
            No terms yet — run translate to build the glossary, or add one by hand.
          </div>
        )}
      </div>
      <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: 14, gap: 8 }}>
        <Button onClick={() => setDraft((d) => [...d, emptyEntry()])}>Add term</Button>
        <div style={{ display: 'flex', gap: 8 }}>
          <Button variant="ghost" onClick={onClose}>Cancel</Button>
          <Button variant="primary" onClick={() => void save()} disabled={saving}>Save</Button>
        </div>
      </div>
    </Modal>
  )
}
